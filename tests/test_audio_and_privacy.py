"""Tests for in-RAM audio decoding, signal quality flags, security headers, and zero-disk-write privacy."""
from __future__ import annotations

import io
import os
import subprocess
import tempfile
import uuid

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.audio import MAX_AUDIO_BYTES, TARGET_SR, AudioDecodeError, assess_quality, load_audio
from app.main import app

client = TestClient(app)


def _has_samples(*names: str) -> bool:
    return all(os.path.isfile(os.path.join("samples", name)) for name in names)


def _make_wav_bytes(wave: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.mark.skipif(
    not _has_samples("sample.wav", "male_clean.wav", "female_clean.wav", "noisy_clip.wav", "silent_1s.wav"),
    reason="Sample audio files not present in samples/",
)
def test_quality_on_repo_samples():
    for path in ("samples/sample.wav", "samples/male_clean.wav", "samples/female_clean.wav"):
        with open(path, "rb") as fh:
            wave, sr = load_audio(fh.read())
        assert sr == TARGET_SR
        assert wave.ndim == 1 and wave.dtype == np.float32
        assert assess_quality(wave, sr) == "good"

    with open("samples/noisy_clip.wav", "rb") as fh:
        noisy_wave, sr = load_audio(fh.read())
    assert assess_quality(noisy_wave, sr) == "degraded"

    with open("samples/silent_1s.wav", "rb") as fh:
        silent_wave, sr = load_audio(fh.read())
    assert assess_quality(silent_wave, sr) == "insufficient"


def test_load_audio_resamples_and_downmixes_stereo():
    sr = 44100
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    ch1 = 0.25 * np.sin(2 * np.pi * 220.0 * t)
    ch2 = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    stereo = np.stack([ch1, ch2], axis=1)
    raw = _make_wav_bytes(stereo, sr=sr)

    mono, out_sr = load_audio(raw)
    assert out_sr == TARGET_SR
    assert mono.ndim == 1
    assert mono.dtype == np.float32
    assert abs(len(mono) - int(1.5 * TARGET_SR)) <= 4


def test_load_audio_ffmpeg_pipe_fallback_mp3():
    if _has_samples("male_clean.wav"):
        with open("samples/male_clean.wav", "rb") as fh:
            wav_bytes = fh.read()
        expected_good = True
    else:
        t = np.linspace(0, 2.0, 2 * TARGET_SR, endpoint=False, dtype=np.float32)
        wav_bytes = _make_wav_bytes((0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32), sr=TARGET_SR)
        expected_good = False

    # Transcode WAV -> MP3 purely in RAM via pipes to produce a compressed test payload.
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "mp3", "pipe:1"],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    mp3_bytes = proc.stdout
    assert len(mp3_bytes) > 1000

    res = client.post("/analyze", files={"audio": ("clip.mp3", mp3_bytes, "audio/mpeg")})
    assert res.status_code == 200
    body = res.json()
    if expected_good:
        assert body["audio_quality"] == "good"
    else:
        assert body["audio_quality"] in {"good", "degraded", "insufficient"}


def test_corrupt_and_empty_uploads_fail_gracefully():
    for filename, payload, mime in [
        ("empty.wav", b"", "audio/wav"),
        ("garbage.webm", b"not-valid-audio-bytes-" * 50, "audio/webm"),
    ]:
        res = client.post("/analyze", files={"audio": (filename, payload, mime)})
        assert res.status_code == 200
        body = res.json()
        assert body["audio_quality"] == "insufficient"
        assert body["gender"]["prediction"] == "unknown"
        assert body["age_bracket"]["prediction"] == "unknown"
        assert body["language"]["prediction"] == "unknown"


def test_over_1mb_multipart_upload_never_touches_disk(monkeypatch):
    # Fail immediately if SpooledTemporaryFile is ever instantiated during request handling.
    def _forbid_spool(*args, **kwargs):
        raise AssertionError("SpooledTemporaryFile must not be used for audio uploads")

    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", _forbid_spool)

    # Create a > 2 MB WAV file (> 1 MB threshold where Starlette normally spools to disk).
    if _has_samples("male_clean.wav"):
        with open("samples/male_clean.wav", "rb") as fh:
            base_wave, sr = load_audio(fh.read())
        long_wave = np.tile(base_wave, 15)  # ~81.75s -> ~2.6 MB PCM16 WAV
        has_real_speech = True
    else:
        sr = TARGET_SR
        long_wave = np.zeros(80 * sr, dtype=np.float32)  # ~2.56 MB PCM16 WAV
        has_real_speech = False

    large_wav = _make_wav_bytes(long_wave, sr=sr)
    assert len(large_wav) > 2 * 1024 * 1024

    tmp_dir = tempfile.gettempdir()
    before = set(os.listdir(tmp_dir))

    res = client.post(
        "/analyze",
        files={"audio": (f"privacy_check_{uuid.uuid4().hex}.wav", large_wav, "audio/wav")},
    )
    after = set(os.listdir(tmp_dir))

    assert res.status_code == 200
    if has_real_speech:
        assert res.json()["audio_quality"] == "good"
    assert before == after


def test_payload_over_25mb_rejected_with_413():
    oversized = b"\x00" * (MAX_AUDIO_BYTES + 1024)
    res = client.post(
        "/analyze",
        content=oversized,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert res.status_code == 413


def test_crafted_unsupported_sample_rate_rejected_cleanly():
    from app.audio import _resample

    with pytest.raises(AudioDecodeError):
        _resample(np.zeros(400, dtype=np.float32), 800, TARGET_SR)
    # Coprime sample rate (44101 Hz) should use bounded FFT resample without OOM.
    res_coprime = _resample(np.zeros(44101, dtype=np.float32), 44101, TARGET_SR)
    assert abs(res_coprime.size - TARGET_SR) <= 4

    bad_wav = _make_wav_bytes(np.zeros(400, dtype=np.float32), sr=800)
    res = client.post("/analyze", files={"audio": ("bad_sr.wav", bad_wav, "audio/wav")})
    assert res.status_code == 200
    assert res.json()["audio_quality"] == "insufficient"


def test_security_headers_and_multipart_audio_field_priority():
    ui = client.get("/")
    assert ui.status_code == 200
    assert ui.headers.get("x-content-type-options") == "nosniff"
    assert ui.headers.get("x-frame-options") == "DENY"
    assert "blob:" in ui.headers.get("content-security-policy", "")

    wav = _make_wav_bytes(np.zeros(TARGET_SR, dtype=np.float32), sr=TARGET_SR)
    res = client.post(
        "/analyze",
        files=[
            ("meta", ("meta.txt", b"ignored-first-file", "text/plain")),
            ("audio", ("audio.wav", wav, "audio/wav")),
        ],
    )
    assert res.status_code == 200
    assert res.json()["audio_quality"] == "insufficient"
