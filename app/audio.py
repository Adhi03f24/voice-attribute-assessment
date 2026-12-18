"""In-RAM audio loading, decoding, Silero VAD non-speech rejection, and noise suppression.

All decoding and enhancement happen strictly in RAM:
- WAV/FLAC/OGG decoded via soundfile (BytesIO).
- WebM/Opus, MP3, M4A, AAC decoded via ffmpeg subprocess using pipe:0 -> pipe:1.
- Silero VAD ONNX + spectral tonality check reject pure tones, fan hum, and silence.
- Degraded noisy speech is enhanced via fast STFT Wiener spectral-floor filtering.
No temporary audio files are ever written to disk.
"""
from __future__ import annotations

import io
import logging
import math
import os
import subprocess
import tempfile
import threading
import time

import httpx
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import istft, lfilter, resample, resample_poly, stft

logger = logging.getLogger("caller_attribute_inference")

TARGET_SR = 16000
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB hard cap in RAM
FFMPEG_TIMEOUT_SEC = 10
MAX_DECODE_SECONDS = 15  # cap decoding length for bounded latency on long clips
MIN_SAMPLE_RATE = 4000
MAX_SAMPLE_RATE = 192000

SILERO_VAD_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)
DEFAULT_CACHE_DIR = os.path.join(
    os.path.expanduser("~"), ".cache", "caller-attribute-inference"
)

_VAD_LOCK = threading.Lock()
_VAD_SESSION: ort.InferenceSession | None = None


class AudioDecodeError(ValueError):
    """Raised when uploaded audio bytes cannot be decoded into a valid waveform."""


def download_file_atomic(url: str, dst: str, max_retries: int = 5) -> None:
    """Stream download with User-Agent and exponential backoff on HTTP 429/5xx."""
    parent = os.path.dirname(dst)
    os.makedirs(parent, exist_ok=True)
    headers = {"User-Agent": "caller-attribute-inference/1.0 (https://github.com)"}

    for attempt in range(max_retries):
        fd, tmp_file = tempfile.mkstemp(suffix=".part", dir=parent)
        os.close(fd)
        try:
            with httpx.Client(follow_redirects=True, timeout=120.0, headers=headers) as client:
                with client.stream("GET", url) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                        retry_after = resp.headers.get("retry-after")
                        delay = float(retry_after) if (retry_after and retry_after.isdigit()) else (2.0 * (2**attempt))
                        logger.warning("HTTP %s fetching %s, retrying in %.1fs", resp.status_code, url, delay)
                        time.sleep(min(delay, 30.0))
                        continue
                    resp.raise_for_status()
                    total_bytes = 0
                    next_log_mb = 25
                    with open(tmp_file, "wb") as out_fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                            out_fh.write(chunk)
                            total_bytes += len(chunk)
                            if total_bytes >= next_log_mb * 1024 * 1024:
                                logger.info("Downloaded %d MB from %s", total_bytes // (1024 * 1024), url)
                                next_log_mb += 25
            os.replace(tmp_file, dst)
            return
        finally:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)


def ensure_silero_vad_model(cache_dir: str | None = None) -> str:
    """Ensure public Silero VAD ONNX weights (~2.2 MB) are cached locally."""
    base_dir = cache_dir or os.getenv("MODEL_CACHE_DIR", DEFAULT_CACHE_DIR)
    vad_dir = os.path.join(base_dir, "silero-vad")
    vad_path = os.path.join(vad_dir, "silero_vad.onnx")
    if os.path.isfile(vad_path):
        return vad_path

    logger.info("Downloading public silero_vad.onnx weights to %s", vad_dir)
    download_file_atomic(SILERO_VAD_URL, vad_path)
    return vad_path


def _get_vad_session(cache_dir: str | None = None) -> ort.InferenceSession:
    global _VAD_SESSION
    if _VAD_SESSION is not None:
        return _VAD_SESSION
    with _VAD_LOCK:
        if _VAD_SESSION is None:
            vad_path = ensure_silero_vad_model(cache_dir=cache_dir)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            _VAD_SESSION = ort.InferenceSession(
                vad_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
    return _VAD_SESSION


def warm_vad(cache_dir: str | None = None) -> None:
    """Pre-load and warm up the Silero VAD ONNX session."""
    sess = _get_vad_session(cache_dir=cache_dir)
    state = np.zeros((2, 1, 128), dtype=np.float32)
    inp = np.zeros((1, 576), dtype=np.float32)
    sr_arr = np.array(TARGET_SR, dtype=np.int64)
    sess.run(None, {"input": inp, "state": state, "sr": sr_arr})


def _resample(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or wave.size == 0:
        return wave.astype(np.float32, copy=False)
    if orig_sr < MIN_SAMPLE_RATE or orig_sr > MAX_SAMPLE_RATE:
        raise AudioDecodeError(f"Unsupported sample rate: {orig_sr}")
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    if up <= 512 and down <= 512:
        resampled = resample_poly(wave, up, down)
    else:
        target_len = max(1, min(MAX_DECODE_SECONDS * target_sr, int(round(wave.size * target_sr / float(orig_sr)))))
        resampled = resample(wave, target_len)
    return resampled.astype(np.float32, copy=False)


def _looks_like_soundfile_container(raw: bytes) -> bool:
    """Fast magic-byte sniff so WebM/MP3/M4A skip soundfile trial and hit ffmpeg directly."""
    if len(raw) < 4:
        return False
    head = raw[:4]
    return head in (b"RIFF", b"RF64", b"fLaC", b"OggS", b"FORM")


def _decode_with_soundfile(raw: bytes, target_sr: int) -> tuple[np.ndarray, int]:
    with io.BytesIO(raw) as buf:
        with sf.SoundFile(buf) as f:
            sr = int(f.samplerate)
            if sr < MIN_SAMPLE_RATE or sr > MAX_SAMPLE_RATE:
                raise AudioDecodeError("Unsupported sample rate")
            max_frames = MAX_DECODE_SECONDS * sr
            data = f.read(frames=max_frames, dtype="float32", always_2d=True)
    if data.size == 0:
        raise AudioDecodeError("Decoded audio buffer is empty")
    mono = data.mean(axis=1, dtype=np.float32)
    if sr != target_sr:
        mono = _resample(mono, sr, target_sr)
        sr = target_sr
    return np.ascontiguousarray(mono, dtype=np.float32), sr


def _decode_with_ffmpeg_pipe(raw: bytes, target_sr: int) -> tuple[np.ndarray, int]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-probesize",
        "32768",
        "-analyzeduration",
        "0",
        "-i",
        "pipe:0",
        "-t",
        str(MAX_DECODE_SECONDS),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=raw,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SEC,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError("ffmpeg binary is not available for compressed audio decoding") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("ffmpeg decoding timed out") from exc

    if proc.returncode != 0 or not proc.stdout:
        raise AudioDecodeError("ffmpeg failed to decode audio stream")

    usable_len = len(proc.stdout) - (len(proc.stdout) % 4)
    if usable_len <= 0:
        raise AudioDecodeError("ffmpeg returned empty PCM stream")

    mono = np.frombuffer(proc.stdout[:usable_len], dtype=np.float32).copy()
    return np.ascontiguousarray(mono, dtype=np.float32), target_sr


def load_audio(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Decode raw audio bytes in RAM to a mono float32 waveform at `target_sr`."""
    if not raw:
        raise AudioDecodeError("Empty audio payload")

    if _looks_like_soundfile_container(raw):
        try:
            wave, sr = _decode_with_soundfile(raw, target_sr)
        except Exception:
            wave, sr = _decode_with_ffmpeg_pipe(raw, target_sr)
    else:
        try:
            wave, sr = _decode_with_ffmpeg_pipe(raw, target_sr)
        except AudioDecodeError:
            # Fallback to soundfile for uncommon uncompressed formats.
            wave, sr = _decode_with_soundfile(raw, target_sr)

    if wave.size == 0:
        raise AudioDecodeError("Decoded waveform has zero samples")

    np.nan_to_num(wave, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    return wave, sr


def _compute_vad_probs(wave: np.ndarray, sr: int) -> np.ndarray:
    """Compute per-512-sample Silero VAD speech probabilities at 16 kHz."""
    if sr != TARGET_SR:
        wave = _resample(wave, sr, TARGET_SR)
    if wave.size < 512:
        return np.zeros(0, dtype=np.float32)

    sess = _get_vad_session()
    state = np.zeros((2, 1, 128), dtype=np.float32)
    ctx = np.zeros((1, 64), dtype=np.float32)
    sr_arr = np.array(TARGET_SR, dtype=np.int64)

    n_chunks = wave.size // 512
    probs = np.empty(n_chunks, dtype=np.float32)
    for idx in range(n_chunks):
        start = idx * 512
        chunk = wave[start : start + 512].reshape(1, 512)
        inp = np.concatenate((ctx, chunk), axis=1)
        out, state = sess.run(None, {"input": inp, "state": state, "sr": sr_arr})
        probs[idx] = float(out[0][0])
        ctx = chunk[:, -64:]
    return probs


def _is_narrowband_tone(wave: np.ndarray, sr: int) -> bool:
    """Detect pure/modulated single-frequency tones (beeps/hums) without speech formants."""
    n = min(wave.size, sr * 2)
    seg = wave[:n]
    if seg.size < 512:
        return False
    win = np.hanning(seg.size).astype(np.float32)
    power = np.abs(np.fft.rfft(seg * win)) ** 2
    total = float(np.sum(power))
    if total <= 1e-12:
        return True
    # Sum top 5 adjacent FFT bins around peak frequency.
    peak_idx = int(np.argmax(power))
    lo = max(0, peak_idx - 2)
    hi = min(power.size, peak_idx + 3)
    peak_ratio = float(np.sum(power[lo:hi])) / total
    return peak_ratio > 0.70


def denoise_speech(wave: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Fast in-RAM STFT Wiener spectral-floor denoiser (~10-17 ms on 4.5s audio)."""
    if wave.size < 512:
        return wave
    _, _, zxx = stft(wave, fs=sr, nperseg=512, noverlap=256)
    mag2 = np.abs(zxx) ** 2
    # 15th-percentile per frequency bin tracks background noise floor cleanly.
    noise_psd = np.percentile(mag2, 15, axis=1, keepdims=True)
    # Gentle subtraction + 0.20 spectral floor preserves young vocal formants & breathiness.
    gain = np.maximum(0.20, (mag2 - 1.0 * noise_psd) / (mag2 + 1e-10))
    _, cleaned = istft(zxx * gain, fs=sr, nperseg=512, noverlap=256)
    out = cleaned[: wave.size].astype(np.float32, copy=False)
    np.nan_to_num(out, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def select_speech_window(wave: np.ndarray, sr: int, max_seconds: float = 4.0) -> np.ndarray:
    """Select the highest-energy contiguous window up to `max_seconds`."""
    max_samples = int(max_seconds * sr)
    if wave.size <= max_samples or max_samples <= 0:
        return wave

    hop = max(1, int(0.5 * sr))
    best_start = 0
    best_energy = -1.0
    for start in range(0, wave.size - max_samples + 1, hop):
        segment = wave[start : start + max_samples]
        energy = float(np.dot(segment, segment))
        if energy > best_energy:
            best_energy = energy
            best_start = start
    return np.ascontiguousarray(wave[best_start : best_start + max_samples], dtype=np.float32)


def _extract_vad_speech(
    wave: np.ndarray, vad_probs: np.ndarray, sr: int, max_seconds: float = 5.0
) -> np.ndarray:
    """Isolate foreground speaker VAD segments (dropping distant chatter & extreme spikes)."""
    max_samples = int(max_seconds * sr)
    if vad_probs.size == 0 or wave.size <= max_samples:
        return wave

    active = vad_probs >= 0.35
    if not np.any(active):
        return select_speech_window(wave, sr, max_seconds=max_seconds)

    # Foreground speaker isolation: compare chunk RMS across VAD-active frames.
    n_chunks = vad_probs.size
    usable = n_chunks * 512
    chunk_rms = np.sqrt(
        np.mean(np.square(wave[:usable].reshape(n_chunks, 512), dtype=np.float64), axis=1)
    )
    active_rms = chunk_rms[active]
    chatter_filtered = False
    if active_rms.size >= 4:
        fg_ref = float(np.percentile(active_rms, 85))
        med_rms = float(np.median(active_rms))
        fg_mask = active & (chunk_rms >= 0.15 * fg_ref) & (chunk_rms <= 4.0 * max(med_rms, 1e-4))
        fg_sec = float(np.sum(fg_mask)) * (512.0 / float(sr))
        # Fall back to all active chunks if foreground mask leaves < 0.5s.
        if fg_sec >= 0.5 and np.sum(fg_mask) < 0.85 * np.sum(active):
            active = fg_mask
            chatter_filtered = True

    # If the clip is already ~5s of a single clean speaker without distant chatter, preserve natural timing.
    if not chatter_filtered and wave.size <= int((max_seconds + 0.75) * sr):
        speech_ratio = float(np.sum(active)) / max(1, n_chunks)
        if speech_ratio >= 0.55:
            return select_speech_window(wave, sr, max_seconds=max_seconds)

    # Dilate active mask by ~5 chunks (~160ms) on each side to preserve consonant onsets.
    pad_chunks = 5
    dilated = active.copy()
    for offset in range(1, pad_chunks + 1):
        dilated[offset:] |= active[:-offset]
        dilated[:-offset] |= active[offset:]

    active_indices = np.flatnonzero(dilated)
    if active_indices.size == 0:
        return select_speech_window(wave, sr, max_seconds=max_seconds)

    first_sample = int(active_indices[0]) * 512
    last_sample = min(wave.size, (int(active_indices[-1]) + 1) * 512)
    if (last_sample - first_sample) <= max_samples and (last_sample - first_sample) >= int(0.5 * sr):
        return np.ascontiguousarray(wave[first_sample:last_sample], dtype=np.float32)

    pieces = []
    total = 0
    for idx in active_indices:
        start = int(idx) * 512
        end = min(wave.size, start + 512)
        pieces.append(wave[start:end])
        total += end - start
        if total >= max_samples:
            break

    if total < int(0.5 * sr):
        return select_speech_window(wave, sr, max_seconds=max_seconds)
    return np.ascontiguousarray(np.concatenate(pieces)[:max_samples], dtype=np.float32)


def extract_forensic_acoustics(wave: np.ndarray, sr: int = TARGET_SR) -> dict[str, float]:
    """Compute fast (~4ms) forensic voice physics: F0, HNR, voiced ratio, syllabic cadence, centroid."""
    if wave.size < int(0.4 * sr) or sr <= 0:
        return {
            "f0_med": 0.0,
            "f0_iqr": 0.0,
            "hnr_db": 0.0,
            "voiced_ratio": 0.0,
            "syll_ratio": 0.0,
            "centroid_hz": 0.0,
        }

    win = max(1, int(0.020 * sr))
    hop = max(1, int(0.010 * sr))
    frames = np.lib.stride_tricks.sliding_window_view(wave, win)[::hop]
    frms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))

    # 1. 2.5-8.5 Hz syllabic amplitude modulation cadence (distinguishes speech from drones/bursts).
    syll_ratio = 0.0
    if frms.size >= 16:
        env = frms - np.mean(frms)
        spec_env = np.abs(np.fft.rfft(env)) ** 2
        total_env = float(np.sum(spec_env))
        if total_env > 1e-12:
            freqs_env = np.fft.rfftfreq(env.size, d=hop / float(sr))
            syll_mask = (freqs_env >= 2.5) & (freqs_env <= 8.5)
            syll_ratio = float(np.sum(spec_env[syll_mask]) / total_env)

    # 2. Batch FFT autocorrelation F0 & HNR across up to 40 evenly sampled voiced candidate frames (~0.8 ms).
    cand_mask = frms > max(0.01, float(np.percentile(frms, 45)))
    cand_frames = frames[cand_mask]
    if cand_frames.shape[0] > 40:
        sample_idx = np.linspace(0, cand_frames.shape[0] - 1, 40, dtype=int)
        cand_frames = cand_frames[sample_idx]

    min_lag = max(1, int(sr / 320))
    max_lag = max(min_lag + 2, int(sr / 75))
    f0s: list[float] = []
    hnrs: list[float] = []
    if cand_frames.shape[0] > 0 and cand_frames.shape[1] > max_lag:
        fr0 = cand_frames - np.mean(cand_frames, axis=1, keepdims=True)
        energies = np.sum(fr0 * fr0, axis=1)
        n_fft_ac = 1 << int(math.ceil(math.log2(fr0.shape[1] * 2)))
        spec_ac = np.fft.rfft(fr0, n=n_fft_ac, axis=1)
        ac_all = np.fft.irfft(spec_ac.real * spec_ac.real + spec_ac.imag * spec_ac.imag, n=n_fft_ac, axis=1)
        for idx in range(fr0.shape[0]):
            e0 = float(energies[idx])
            if e0 < 1e-8:
                continue
            ac = ac_all[idx]
            seg = ac[min_lag:max_lag]
            if seg.size == 0:
                continue
            lag = int(np.argmax(seg)) + min_lag
            r = float(ac[lag] / e0)
            if r > 0.45:
                # Sub-harmonic check prevents 2x/3x octave doubling on male voices with strong F1.
                if 2 * lag < max_lag and ac[2 * lag] >= 0.78 * ac[lag]:
                    lag = 2 * lag
                    r = float(ac[lag] / e0)
                elif 3 * lag < max_lag and ac[3 * lag] >= 0.78 * ac[lag]:
                    lag = 3 * lag
                    r = float(ac[lag] / e0)
                f0s.append(sr / float(lag))
                hnrs.append(10.0 * math.log10(max(r, 1e-4) / max(1.0 - r, 1e-4)))

    # 3. Pre-emphasized spectral centroid across candidate speech frames.
    centroid_hz = 0.0
    if cand_frames.shape[0] > 0:
        pre_seg = lfilter([1.0, -0.97], [1.0], cand_frames[: min(16, cand_frames.shape[0])].reshape(-1))
        if pre_seg.size >= 128:
            sp = np.abs(np.fft.rfft(pre_seg * np.hanning(pre_seg.size))) ** 2
            fq = np.fft.rfftfreq(pre_seg.size, d=1.0 / float(sr))
            centroid_hz = float(np.sum(fq * sp) / (np.sum(sp) + 1e-12))

    return {
        "f0_med": round(float(np.median(f0s)), 1) if len(f0s) >= 3 else 0.0,
        "f0_iqr": round(float(np.percentile(f0s, 75) - np.percentile(f0s, 25)), 1) if len(f0s) >= 4 else 0.0,
        "hnr_db": round(float(np.median(hnrs)), 2) if hnrs else 0.0,
        "voiced_ratio": round(len(f0s) / max(1, int(cand_frames.shape[0])), 3),
        "syll_ratio": round(syll_ratio, 3),
        "centroid_hz": round(centroid_hz, 0),
    }


def detect_enf_grid(wave: np.ndarray, sr: int = TARGET_SR) -> int:
    """Detect passive 50Hz vs 60Hz mains electrical hum (<0.2ms); returns 50, 60, or 0."""
    n = min(wave.size, sr * 3)
    if n < sr * 2:
        return 0
    # Decimate 10x (1600 Hz effective rate) since mains hum is 50/60 Hz.
    step = max(1, sr // 1600)
    sub = wave[:n:step]
    sub = sub - np.mean(sub)
    eff_sr = float(sr) / float(step)
    power = np.abs(np.fft.rfft(sub * np.hanning(sub.size))) ** 2
    freqs = np.fft.rfftfreq(sub.size, d=1.0 / eff_sr)

    def _band_peak_ratio(center: float) -> float:
        sig_mask = (freqs >= center - 0.5) & (freqs <= center + 0.5)
        ref_mask = ((freqs >= center - 4.0) & (freqs <= center - 1.5)) | (
            (freqs >= center + 1.5) & (freqs <= center + 4.0)
        )
        if not np.any(sig_mask) or not np.any(ref_mask):
            return 0.0
        sig_max = float(np.max(power[sig_mask]))
        ref_med = float(np.median(power[ref_mask])) + 1e-12
        return sig_max / ref_med

    r50 = _band_peak_ratio(50.0)
    r60 = _band_peak_ratio(60.0)
    if r50 > 4.0 and r50 > r60 * 1.5:
        return 50
    if r60 > 4.0 and r60 > r50 * 1.5:
        return 60
    return 0


def analyze_and_prepare(
    wave: np.ndarray,
    sr: int,
    max_speech_seconds: float = 5.0,
    forensics: dict[str, float] | None = None,
) -> tuple[str, np.ndarray, dict[str, int]]:
    """Run Silero VAD + signal quality + forensic cadence gate + denoising."""
    timings = {"vad_ms": 0, "quality_ms": 0, "denoise_ms": 0}

    t_q0 = time.perf_counter()
    if wave.size == 0 or sr <= 0 or (wave.size / float(sr)) < 0.5:
        timings["quality_ms"] = int((time.perf_counter() - t_q0) * 1000)
        return "insufficient", np.zeros(0, dtype=np.float32), timings

    overall_rms = float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))
    peak = float(np.max(np.abs(wave)))
    if overall_rms < 1e-4 or peak < 5e-4:
        timings["quality_ms"] = int((time.perf_counter() - t_q0) * 1000)
        return "insufficient", np.zeros(0, dtype=np.float32), timings

    if _is_narrowband_tone(wave, sr):
        timings["quality_ms"] = int((time.perf_counter() - t_q0) * 1000)
        return "insufficient", np.zeros(0, dtype=np.float32), timings

    win = max(1, int(0.025 * sr))
    hop = max(1, int(0.010 * sr))
    if wave.size < win:
        timings["quality_ms"] = int((time.perf_counter() - t_q0) * 1000)
        return "insufficient", np.zeros(0, dtype=np.float32), timings

    frames = np.lib.stride_tricks.sliding_window_view(wave, win)[::hop]
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    p20, p90, p95 = np.percentile(frame_rms, [20, 90, 95])
    if p95 < 1e-3:
        timings["quality_ms"] = int((time.perf_counter() - t_q0) * 1000)
        return "insufficient", np.zeros(0, dtype=np.float32), timings

    snr_db = 20.0 * math.log10((float(p90) + 1e-9) / (float(p20) + 1e-9))
    clip_ratio = float(np.mean(np.abs(wave) >= 0.99))
    if clip_ratio > 0.05 or (float(p20) > 0.003 and snr_db < 6.0):
        timings["quality_ms"] = int((time.perf_counter() - t_q0) * 1000)
        return "insufficient", np.zeros(0, dtype=np.float32), timings
    timings["quality_ms"] = int((time.perf_counter() - t_q0) * 1000)

    # Neural Silero VAD check rejects fan noise, room hum, clicks, and music without voice.
    t_v0 = time.perf_counter()
    vad_probs = _compute_vad_probs(wave, sr)
    vad_speech_sec = float(np.sum(vad_probs >= 0.40)) * (512.0 / float(TARGET_SR))
    vad_max_prob = float(np.max(vad_probs)) if vad_probs.size else 0.0
    timings["vad_ms"] = int((time.perf_counter() - t_v0) * 1000)

    if vad_speech_sec < 0.45 or vad_max_prob < 0.45:
        return "insufficient", np.zeros(0, dtype=np.float32), timings

    if snr_db < 18.0 or vad_speech_sec < 0.8 or clip_ratio >= 0.005:
        quality = "degraded"
    else:
        quality = "good"

    speech_wave = _extract_vad_speech(wave, vad_probs, sr, max_seconds=max_speech_seconds)

    # Forensic acoustic cues + passive ENF grid check (~4 ms).
    t_f0 = time.perf_counter()
    ac_info = extract_forensic_acoustics(speech_wave, sr)
    ac_info["enf_hz"] = float(detect_enf_grid(wave, sr))
    if forensics is not None:
        forensics.update(ac_info)
    timings["quality_ms"] += int((time.perf_counter() - t_f0) * 1000)

    # Reject non-speech irregular street bursts/drones lacking both voiced harmonics and syllabic rhythm.
    if ac_info["voiced_ratio"] < 0.08 and ac_info["syll_ratio"] < 0.10:
        return "insufficient", np.zeros(0, dtype=np.float32), timings

    # Only denoise heavily noisy calls (<13 dB) so mild room noise doesn't alter age formants.
    if quality == "degraded" and snr_db < 13.0:
        t_d0 = time.perf_counter()
        speech_wave = denoise_speech(speech_wave, sr)
        timings["denoise_ms"] = int((time.perf_counter() - t_d0) * 1000)

    return quality, speech_wave, timings


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Return 'good' | 'degraded' | 'insufficient' using signal metrics + Silero VAD."""
    quality, _, _ = analyze_and_prepare(wave, sr)
    return quality
