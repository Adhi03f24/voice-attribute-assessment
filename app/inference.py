"""Voice attribute inference engine (Gender, Age Bracket, and parallel Global+Indic Language ID).

Runs strictly on CPU via ONNX Runtime + NumPy (no PyTorch, Transformers, or PyAV):
1. Gender + Age Bracket: audEERING 6-layer Wav2Vec2-Large-Robust quantized via
   MatMul-only INT8 ONNX (doi:10.5281/zenodo.7761387, ~129 MB) on up to 4.5s of
   VAD-selected active speech.
2. Language ID (parallel, gated by ENABLE_LANGUAGE=true):
   - Primary Global+Indic (99 languages): Whisper-tiny INT8 ONNX encoder + single-step
     decoder (onnx-community/whisper-tiny, ~42 MB), trained on 680k hrs of noisy/accented speech.
   - Stage-2 Indic Refiner (13 Indian languages incl. Odia 'or' + 'en'):
     altslate/indic-spoken-lid-small INT8 ONNX (~23 MB, ~25 ms).
Both parallel sessions set session.intra_op.allow_spinning=0 to avoid OpenMP spin contention.
"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
import tempfile
import time
import zipfile

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

from app.audio import (
    TARGET_SR,
    download_file_atomic,
    ensure_silero_vad_model,
    select_speech_window,
    warm_vad,
)
from app.models import Attribute

logger = logging.getLogger("caller_attribute_inference")

AGE_GENDER_ZENODO_URL = (
    "https://zenodo.org/records/7761387/files/"
    "w2v2-L-robust-6-age-gender.25c844af-1.1.1.zip?download=1"
)
WHISPER_TINY_BASE_URL = "https://huggingface.co/onnx-community/whisper-tiny/resolve/main/"
WHISPER_TINY_FILES = (
    ("onnx/decoder_model_int8.onnx", "decoder_model_int8.onnx"),
    ("tokenizer.json", "tokenizer.json"),
)
WHISPER_SOT_TOKEN_ID = 50258
WHISPER_NOCAPTIONS_TOKEN_ID = 50362
WHISPER_N_SAMPLES = 480000  # 30s at 16kHz

INDIC_LID_BASE_URL = "https://huggingface.co/altslate/indic-spoken-lid-small/resolve/main/"
INDIC_LID_FILES = (
    ("model-int8.onnx", "model-int8.onnx"),
    ("config.json", "config.json"),
)

DEFAULT_CACHE_DIR = os.path.join(
    os.path.expanduser("~"), ".cache", "caller-attribute-inference"
)
MAX_INFERENCE_SECONDS = 5.0
AGE_CALIBRATION_SIGMA = 7.5
DEGRADED_CONFIDENCE_FACTOR = 0.85

INDIC_CORE_CODES = frozenset(
    {"hi", "bn", "mr", "ta", "te", "kn", "gu", "ml", "pa", "or", "as", "ur", "ne"}
)
INDIC_ALL_CODES = INDIC_CORE_CODES | {"sa", "sd", "si"}


def _env_flag(name: str, default: bool = True) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _download_atomic(url: str, dst: str) -> None:
    download_file_atomic(url, dst)


def _quantize_matmul_int8(fp32_path: str, int8_path: str) -> None:
    """Quantize only MatMul ops to INT8 (Conv1d stays FP32 for optimal CPU speed)."""
    fd, tmp_q = tempfile.mkstemp(suffix=".onnx.part", dir=os.path.dirname(int8_path))
    os.close(fd)
    try:
        quantize_dynamic(
            fp32_path,
            tmp_q,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
        )
        os.replace(tmp_q, int8_path)
    finally:
        if os.path.exists(tmp_q):
            os.remove(tmp_q)


# --- Whisper 80-mel spectrograms (30s for Whisper-tiny LID, 4s for Indic-LID) ---

def _hz_to_mel_slaney(freqs: np.ndarray | float) -> np.ndarray:
    f = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    min_log_hz, min_log_mel = 1000.0, 15.0
    logstep = math.log(6.4) / 27.0
    mels = 3.0 * f / 200.0
    mask = f >= min_log_hz
    mels[mask] = min_log_mel + np.log(f[mask] / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    m = np.atleast_1d(np.asarray(mels, dtype=np.float64))
    min_log_hz, min_log_mel = 1000.0, 15.0
    logstep = math.log(6.4) / 27.0
    freqs = 200.0 * m / 3.0
    mask = m >= min_log_mel
    freqs[mask] = min_log_hz * np.exp(logstep * (m[mask] - min_log_mel))
    return freqs


def _build_whisper_mel_filters(sr: int = TARGET_SR, n_fft: int = 400, n_mels: int = 80) -> np.ndarray:
    fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    m_min = float(_hz_to_mel_slaney(0.0)[0])
    m_max = float(_hz_to_mel_slaney(sr / 2.0)[0])
    f_pts = _mel_to_hz_slaney(np.linspace(m_min, m_max, n_mels + 2))
    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    ramps = f_pts[:, None] - fftfreqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / (f_pts[i + 1] - f_pts[i])
        upper = ramps[i + 2] / (f_pts[i + 2] - f_pts[i + 1])
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]))[:, None]
    return weights


_WHISPER_MEL_FB = _build_whisper_mel_filters()
_WHISPER_HANN = np.hanning(400 + 1)[:-1].astype(np.float32)
_INDIC_MAX_SAMPLES = 4 * TARGET_SR  # 64000 samples -> 400 frames


def _whisper_log_mel_30s(wave: np.ndarray) -> np.ndarray:
    padded = np.zeros(WHISPER_N_SAMPLES, dtype=np.float32)
    n = min(wave.size, WHISPER_N_SAMPLES)
    padded[:n] = wave[:n]
    padded = np.pad(padded, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:3000]
    mag = np.abs(np.fft.rfft(frames * _WHISPER_HANN, axis=1)) ** 2
    mel = mag @ _WHISPER_MEL_FB.T
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).T[None, :, :].astype(np.float32)


def _whisper_log_mel_4s(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(wave.size, _INDIC_MAX_SAMPLES)
    padded = np.zeros(_INDIC_MAX_SAMPLES, dtype=np.float32)
    padded[:n] = wave[:n]
    padded = np.pad(padded, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:400]
    mag = np.abs(np.fft.rfft(frames * _WHISPER_HANN, axis=1)) ** 2
    mel = mag @ _WHISPER_MEL_FB.T
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    feats = ((log_spec + 4.0) / 4.0).T[None, :, :].astype(np.float32)
    n_frames = np.array([min(200, max(1, n // 320))], dtype=np.int64)
    return feats, n_frames


# --- Attribute Calibration ---

def _map_age_to_bracket(
    age_years: float, quality: str, forensics: dict[str, float] | None = None
) -> Attribute:
    # Noise systematically biases w2v2 age +10-20 yrs older; abstain on degraded/noisy clips.
    if quality == "degraded" or age_years < 15.0:
        return Attribute(prediction="unknown", confidence=0.0)

    if forensics:
        if forensics.get("voiced_ratio", 1.0) < 0.12 or forensics.get("hnr_db", 0.0) < -3.0:
            return Attribute(prediction="unknown", confidence=0.0)

    brackets: list[tuple[str, float, float]] = [
        ("18-30", 15.0, 30.5),
        ("31-45", 30.5, 45.5),
        ("46-60", 45.5, 60.5),
        ("60+", 60.5, 120.0),
    ]

    best_label = "unknown"
    best_prob = 0.0
    for label, low, high in brackets:
        if label == "60+":
            prob = 1.0 - _norm_cdf((low - age_years) / AGE_CALIBRATION_SIGMA)
        elif label == "18-30":
            prob = _norm_cdf((high - age_years) / AGE_CALIBRATION_SIGMA)
        else:
            prob = _norm_cdf((high - age_years) / AGE_CALIBRATION_SIGMA) - _norm_cdf(
                (low - age_years) / AGE_CALIBRATION_SIGMA
            )
        if prob > best_prob:
            best_prob = prob
            best_label = label

    conf = float(np.clip(best_prob, 0.0, 0.99))
    if conf < 0.58:
        return Attribute(prediction="unknown", confidence=0.0)
    return Attribute(prediction=best_label, confidence=round(conf, 3))


def _map_gender(
    logits_gender: np.ndarray, quality: str, forensics: dict[str, float] | None = None
) -> Attribute:
    # Model output order from model.yaml: [female, male, child]
    probs = _softmax(logits_gender.astype(np.float64))
    p_female, p_male, p_child = float(probs[0]), float(probs[1]), float(probs[2])

    if p_child > 0.60 and max(p_female, p_male) < 0.35:
        return Attribute(prediction="unknown", confidence=0.0)

    adult_sum = p_female + p_male
    if adult_sum <= 1e-6:
        return Attribute(prediction="unknown", confidence=0.0)

    if p_male >= p_female:
        label = "male"
        conf = p_male / adult_sum if p_child < 0.25 else p_male
    else:
        label = "female"
        conf = p_female / adult_sum if p_child < 0.25 else p_female

    conf = float(np.clip(conf, 0.0, 0.99))
    if quality == "degraded":
        conf *= DEGRADED_CONFIDENCE_FACTOR

    # Cross-modal forensic pitch check: attenuate moderate predictions that contradict strong F0.
    if forensics and conf < 0.90:
        f0_med = forensics.get("f0_med", 0.0)
        voiced_ratio = forensics.get("voiced_ratio", 0.0)
        if f0_med > 0.0 and voiced_ratio >= 0.18:
            if (label == "male" and f0_med >= 185.0) or (label == "female" and f0_med <= 145.0):
                conf *= 0.65

    if conf < 0.55:
        return Attribute(prediction="unknown", confidence=0.0)
    return Attribute(prediction=label, confidence=round(conf, 3))


# --- Public Model Caching & INT8 MatMul Optimization ---

def ensure_age_gender_model(cache_dir: str | None = None) -> str:
    base_dir = cache_dir or os.getenv("MODEL_CACHE_DIR", DEFAULT_CACHE_DIR)
    model_dir = os.path.join(base_dir, "w2v2-age-gender")
    int8_path = os.path.join(model_dir, "model.matmul_int8.onnx")
    if os.path.isfile(int8_path):
        return int8_path

    os.makedirs(model_dir, exist_ok=True)
    fp32_path = os.path.join(model_dir, "model.onnx")
    if not os.path.isfile(fp32_path):
        logger.info("Downloading public w2v2-L-robust-6-age-gender ONNX weights to %s", model_dir)
        fd, tmp_zip = tempfile.mkstemp(suffix=".zip", dir=model_dir)
        os.close(fd)
        try:
            download_file_atomic(AGE_GENDER_ZENODO_URL, tmp_zip)
            with zipfile.ZipFile(tmp_zip) as zf:
                base_real = os.path.realpath(model_dir)
                for member in ("model.onnx", "model.yaml"):
                    if member not in zf.namelist():
                        continue
                    target_real = os.path.realpath(os.path.join(model_dir, member))
                    if not target_real.startswith(base_real + os.sep):
                        raise ValueError(f"Unsafe archive path: {member}")
                    zf.extract(member, model_dir)
        finally:
            if os.path.exists(tmp_zip):
                os.remove(tmp_zip)

    logger.info("Quantizing w2v2-age-gender MatMul weights to INT8...")
    _quantize_matmul_int8(fp32_path, int8_path)
    if os.path.isfile(fp32_path):
        os.remove(fp32_path)
    return int8_path


def ensure_whisper_lid_models(cache_dir: str | None = None) -> tuple[str, str, str]:
    base_dir = cache_dir or os.getenv("MODEL_CACHE_DIR", DEFAULT_CACHE_DIR)
    model_dir = os.path.join(base_dir, "whisper-tiny")
    enc_int8_path = os.path.join(model_dir, "encoder_model.matmul_int8.onnx")
    if not os.path.isfile(enc_int8_path):
        enc_fp32_path = os.path.join(model_dir, "encoder_model.onnx")
        if not os.path.isfile(enc_fp32_path):
            logger.info("Downloading public whisper-tiny encoder_model.onnx")
            _download_atomic(WHISPER_TINY_BASE_URL + "onnx/encoder_model.onnx", enc_fp32_path)
        logger.info("Quantizing whisper-tiny encoder MatMul weights to INT8...")
        _quantize_matmul_int8(enc_fp32_path, enc_int8_path)
        if os.path.isfile(enc_fp32_path):
            os.remove(enc_fp32_path)

    extra_paths: list[str] = []
    for remote_rel, local_name in WHISPER_TINY_FILES:
        dst = os.path.join(model_dir, local_name)
        if not os.path.isfile(dst):
            logger.info("Downloading public whisper-tiny file %s", remote_rel)
            _download_atomic(WHISPER_TINY_BASE_URL + remote_rel, dst)
        extra_paths.append(dst)
    return enc_int8_path, extra_paths[0], extra_paths[1]


def ensure_indic_lid_models(cache_dir: str | None = None) -> tuple[str, str]:
    base_dir = cache_dir or os.getenv("MODEL_CACHE_DIR", DEFAULT_CACHE_DIR)
    model_dir = os.path.join(base_dir, "indic-lid")
    paths: list[str] = []
    for remote_rel, local_name in INDIC_LID_FILES:
        dst = os.path.join(model_dir, local_name)
        if not os.path.isfile(dst):
            logger.info("Downloading public indic-spoken-lid-small file %s", remote_rel)
            _download_atomic(INDIC_LID_BASE_URL + remote_rel, dst)
        paths.append(dst)
    return paths[0], paths[1]


def ensure_all_models(cache_dir: str | None = None) -> None:
    """Pre-download and INT8-quantize all public model weights (used during Docker image build)."""
    ensure_silero_vad_model(cache_dir=cache_dir)
    ensure_age_gender_model(cache_dir=cache_dir)
    if _env_flag("ENABLE_LANGUAGE", True):
        ensure_whisper_lid_models(cache_dir=cache_dir)
        ensure_indic_lid_models(cache_dir=cache_dir)


def _make_ort_opts(intra_threads: int) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Disable busy-wait spinning so parallel sessions don't starve each other in Docker/Linux.
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return opts


class Predictor:
    """Loads INT8 ONNX model weights once at startup and runs thread-split parallel CPU inference."""

    def __init__(self, cache_dir: str | None = None, enable_language: bool | None = None) -> None:
        self._enable_language = (
            _env_flag("ENABLE_LANGUAGE", True) if enable_language is None else enable_language
        )

        # Warm Silero VAD at startup so first /analyze request pays zero cold-load cost.
        warm_vad(cache_dir=cache_dir)

        total_cpus = os.cpu_count() or 4
        if self._enable_language:
            ag_threads = max(2, min(8, total_cpus // 2))
            lid_threads = max(2, min(8, total_cpus // 2))
        else:
            ag_threads = total_cpus
            lid_threads = 1

        # 1. Core Gender + Age Bracket session (MatMul-INT8)
        ag_path = ensure_age_gender_model(cache_dir=cache_dir)
        self._age_gender_sess = ort.InferenceSession(
            ag_path, sess_options=_make_ort_opts(ag_threads), providers=["CPUExecutionProvider"]
        )
        self._ag_input_name = self._age_gender_sess.get_inputs()[0].name
        self._age_gender_sess.run(
            ["logits_age", "logits_gender"],
            {self._ag_input_name: np.zeros((1, TARGET_SR), dtype=np.float32)},
        )

        # 2. Parallel Global+Indic Language ID (Whisper-tiny INT8 + Indic Stage-2 Refiner)
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        if self._enable_language:
            enc_path, dec_path, tok_path = ensure_whisper_lid_models(cache_dir=cache_dir)
            with open(tok_path, "rb") as fh:
                tok = json.loads(fh.read())
            self._lang_map = {
                int(t["id"]): t["content"][2:-2]
                for t in tok.get("added_tokens", [])
                if t.get("content", "").startswith("<|")
                and t.get("content", "").endswith("|>")
                and 2 <= len(t["content"]) - 4 <= 3
                and t["content"][2:-2].isalpha()
            }
            self._lang_ids = np.array(sorted(self._lang_map.keys()), dtype=np.int64)
            self._indic_lang_mask = np.array(
                [self._lang_map[int(tid)] in INDIC_ALL_CODES for tid in self._lang_ids],
                dtype=bool,
            )
            self._sot = np.array([[WHISPER_SOT_TOKEN_ID]], dtype=np.int64)

            lid_opts = _make_ort_opts(lid_threads)
            self._lid_enc = ort.InferenceSession(
                enc_path, sess_options=lid_opts, providers=["CPUExecutionProvider"]
            )
            self._lid_dec = ort.InferenceSession(
                dec_path, sess_options=lid_opts, providers=["CPUExecutionProvider"]
            )

            ind_path, ind_cfg_path = ensure_indic_lid_models(cache_dir=cache_dir)
            with open(ind_cfg_path, "r", encoding="utf-8") as fh:
                ind_cfg = json.load(fh)
            self._ind_codes = [
                ind_cfg["id2label"][str(i)] for i in range(len(ind_cfg["id2label"]))
            ]
            self._ind_sess = ort.InferenceSession(
                ind_path, sess_options=_make_ort_opts(2), providers=["CPUExecutionProvider"]
            )

            self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
            # Warm up both LID graphs
            dummy_wave = np.zeros(TARGET_SR, dtype=np.float32)
            eh = self._lid_enc.run(None, {"input_features": _whisper_log_mel_30s(dummy_wave)})[0]
            self._lid_dec.run(None, {"input_ids": self._sot, "encoder_hidden_states": eh})
            ind_feats, ind_nf = _whisper_log_mel_4s(dummy_wave)
            self._ind_sess.run(None, {"input_features": ind_feats, "n_frames": ind_nf})

    def _predict_age_gender(
        self, window: np.ndarray, quality: str, forensics: dict[str, float] | None = None
    ) -> tuple[Attribute, Attribute, int]:
        t0 = time.perf_counter()
        std = float(np.sqrt(np.var(window, dtype=np.float64) + 1e-7))
        mean = float(np.mean(window, dtype=np.float64))
        norm = ((window - mean) / std).astype(np.float32, copy=False).reshape(1, -1)

        logits_age, logits_gender = self._age_gender_sess.run(
            ["logits_age", "logits_gender"],
            {self._ag_input_name: norm},
        )
        age_years = float(np.clip(float(logits_age[0][0]) * 100.0, 0.0, 100.0))
        gender_attr = _map_gender(logits_gender[0], quality=quality, forensics=forensics)
        age_attr = _map_age_to_bracket(age_years, quality=quality, forensics=forensics)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return gender_attr, age_attr, elapsed_ms

    def _predict_language(self, window: np.ndarray, quality: str) -> tuple[Attribute, int]:
        t0 = time.perf_counter()
        feats = _whisper_log_mel_30s(window)
        enc_hidden = self._lid_enc.run(None, {"input_features": feats})[0]
        all_logits = self._lid_dec.run(
            None, {"input_ids": self._sot, "encoder_hidden_states": enc_hidden}
        )[0][0, 0]

        nocap_prob = float(_softmax(all_logits.astype(np.float64))[WHISPER_NOCAPTIONS_TOKEN_ID])
        logits = all_logits[self._lang_ids]
        probs = _softmax(logits.astype(np.float64))
        top2 = np.argsort(probs)[-2:]
        best_idx = int(top2[-1])
        second_idx = int(top2[-2])
        w_code = self._lang_map[int(self._lang_ids[best_idx])]
        w_conf = float(probs[best_idx])
        w_margin = w_conf - float(probs[second_idx])

        chosen_code = w_code
        chosen_conf = w_conf
        chosen_margin = w_margin
        used_indic_model = False

        # Trust Whisper directly when highly confident on global non-Indic or clear Indic languages.
        whisper_confident_global = (
            w_code not in INDIC_ALL_CODES
            and w_code != "en"
            and w_conf >= 0.65
            and w_margin >= 0.20
            and nocap_prob <= 0.45
        )
        whisper_confident_indic = (
            w_code in INDIC_CORE_CODES
            and w_conf >= 0.75
            and w_margin >= 0.20
            and nocap_prob <= 0.45
        )
        whisper_confident_en = (
            w_code == "en"
            and w_conf >= 0.85
            and w_margin >= 0.40
            and nocap_prob <= 0.45
        )

        # Otherwise consult IndicLID (~25ms), which excels on Malayalam & 13 Indian languages.
        if not (whisper_confident_global or whisper_confident_indic or whisper_confident_en):
            ind_feats, ind_nf = _whisper_log_mel_4s(window)
            ind_logits = self._ind_sess.run(
                None, {"input_features": ind_feats, "n_frames": ind_nf}
            )[0][0]
            probs_ind = _softmax(ind_logits.astype(np.float64))
            ind_top2 = np.argsort(probs_ind)[-2:]
            ind_idx = int(ind_top2[-1])
            ind_code = self._ind_codes[ind_idx]
            ind_conf = float(probs_ind[ind_idx])
            ind_margin = ind_conf - float(probs_ind[int(ind_top2[-2])])

            if ind_code in INDIC_CORE_CODES and ind_conf >= 0.55 and ind_margin >= 0.15:
                chosen_code = ind_code
                chosen_conf = ind_conf
                chosen_margin = ind_margin
                used_indic_model = True
            elif ind_code == "en" and ind_conf >= 0.65 and ind_margin >= 0.20 and (
                w_code == "en" or w_conf < 0.65
            ):
                chosen_code = "en"
                chosen_conf = ind_conf
                chosen_margin = ind_margin
                used_indic_model = True

        conf = float(np.clip(chosen_conf, 0.0, 0.99))
        if quality == "degraded":
            conf *= DEGRADED_CONFIDENCE_FACTOR
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        # Abstain on no-speech or low-confidence/ambiguous predictions.
        if not used_indic_model and nocap_prob > 0.45:
            return Attribute(prediction="unknown", confidence=0.0), elapsed_ms
        if used_indic_model and nocap_prob > 0.70 and conf < 0.70:
            return Attribute(prediction="unknown", confidence=0.0), elapsed_ms

        min_conf = 0.62 if quality == "degraded" else 0.50
        if conf < min_conf or chosen_margin < 0.15:
            return Attribute(prediction="unknown", confidence=0.0), elapsed_ms
        return Attribute(prediction=chosen_code, confidence=round(conf, 3)), elapsed_ms

    def predict(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str = "good",
        timings: dict[str, int] | None = None,
        forensics: dict[str, float] | None = None,
    ) -> dict[str, Attribute]:
        """Return predictions for gender, age_bracket, and language."""
        if quality == "insufficient" or wave.size == 0:
            if timings is not None:
                timings["gender_age_ms"] = 0
                timings["language_ms"] = 0
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(),
            }

        window = select_speech_window(wave, sr, max_seconds=MAX_INFERENCE_SECONDS)

        if self._enable_language and self._pool is not None:
            ag_future = self._pool.submit(self._predict_age_gender, window, quality, forensics)
            lang_future = self._pool.submit(self._predict_language, window, quality)
            gender_attr, age_attr, ag_ms = ag_future.result()
            lang_attr, lid_ms = lang_future.result()
        else:
            gender_attr, age_attr, ag_ms = self._predict_age_gender(window, quality, forensics)
            lang_attr, lid_ms = Attribute(), 0

        if timings is not None:
            timings["gender_age_ms"] = ag_ms
            timings["language_ms"] = lid_ms

        return {
            "gender": gender_attr,
            "age_bracket": age_attr,
            "language": lang_attr,
        }

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
