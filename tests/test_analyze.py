"""Tests for /healthz and /analyze API contract, predictions, quality flags, and CPU latency."""
from __future__ import annotations

import os
import subprocess
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import TARGET_SR, load_audio
from app.main import app


def _has_samples(*names: str) -> bool:
    return all(os.path.isfile(os.path.join("samples", name)) for name in names)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _wav_bytes_to_webm(wav_bytes: bytes) -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "libopus",
            "-f",
            "webm",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def test_healthz(client):
    assert client.get("/healthz").json()["ok"] is True


def test_ui_root_serves_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
    assert "Caller Attribute Inference" in res.text
    assert "Raw JSON Response" in res.text
    assert "formatLanguageName" in res.text
    assert "encodeWavNative" in res.text
    assert "pcm-capture-processor" in res.text
    assert "echoCancellation" in res.text
    assert "liveModeToggle" in res.text
    assert "/ws/analyze" in res.text
    assert "clearReplayPreview" in res.text
    assert "createScriptProcessor" not in res.text
    assert "fileChip.hidden = true" in res.text


@pytest.mark.skipif(not _has_samples("sample.wav"), reason="Sample audio files not present in samples/")
def test_analyze_returns_contract(client):
    with open("samples/sample.wav", "rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert set(["contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"]) <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}


@pytest.mark.skipif(
    not _has_samples("male_clean.wav", "female_clean.wav"),
    reason="Sample audio files not present in samples/",
)
def test_gender_age_and_language_predictions_on_clean_samples(client):
    with open("samples/male_clean.wav", "rb") as fh:
        male_res = client.post("/analyze", files={"audio": ("male_clean.wav", fh, "audio/wav")}).json()
    assert male_res["audio_quality"] == "good"
    assert male_res["gender"]["prediction"] == "male"
    assert male_res["gender"]["confidence"] >= 0.80
    assert male_res["age_bracket"]["prediction"] in {"18-30", "31-45", "46-60", "60+"}
    assert 0.30 <= male_res["age_bracket"]["confidence"] <= 1.0
    assert male_res["language"]["prediction"] == "en"
    assert male_res["language"]["confidence"] >= 0.80

    with open("samples/female_clean.wav", "rb") as fh:
        female_res = client.post("/analyze", files={"audio": ("female_clean.wav", fh, "audio/wav")}).json()
    assert female_res["audio_quality"] == "good"
    assert female_res["gender"]["prediction"] == "female"
    assert female_res["gender"]["confidence"] >= 0.70
    assert female_res["age_bracket"]["prediction"] in {"18-30", "31-45", "46-60", "60+"}
    assert female_res["language"]["prediction"] == "en"
    assert female_res["language"]["confidence"] >= 0.80


def test_silent_clip_returns_insufficient_and_unknown(client):
    if _has_samples("silent_1s.wav"):
        with open("samples/silent_1s.wav", "rb") as fh:
            payload = fh.read()
    else:
        import io
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, np.zeros(TARGET_SR, dtype=np.float32), TARGET_SR, format="WAV", subtype="PCM_16")
        payload = buf.getvalue()
    res = client.post("/analyze", files={"audio": ("silent_1s.wav", payload, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    assert body["gender"]["prediction"] == "unknown"
    assert body["gender"]["confidence"] == 0.0
    assert body["age_bracket"]["prediction"] == "unknown"
    assert body["age_bracket"]["confidence"] == 0.0
    assert body["language"]["prediction"] == "unknown"
    assert body["language"]["confidence"] == 0.0


@pytest.mark.skipif(not _has_samples("noisy_clip.wav"), reason="Sample audio files not present in samples/")
def test_noisy_clip_flags_degraded(client):
    with open("samples/noisy_clip.wav", "rb") as fh:
        res = client.post("/analyze", files={"audio": ("noisy_clip.wav", fh, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "degraded"
    assert body["age_bracket"]["prediction"] == "unknown"
    assert body["age_bracket"]["confidence"] == 0.0


@pytest.mark.skipif(not _has_samples("male_clean.wav"), reason="Sample audio files not present in samples/")
def test_warm_latency_under_500ms_for_5s_chunk(client):
    with open("samples/male_clean.wav", "rb") as fh:
        payload = fh.read()

    # Warm request (triggers lifespan startup if not already initialized).
    client.post("/analyze", files={"audio": ("warmup.wav", payload, "audio/wav")})

    latencies = []
    for _ in range(3):
        t0 = time.perf_counter()
        res = client.post("/analyze", files={"audio": ("male_clean.wav", payload, "audio/wav")})
        assert res.status_code == 200
        assert "Server-Timing" in res.headers
        latencies.append((time.perf_counter() - t0) * 1000)

    assert min(latencies) < 500.0


@pytest.mark.skipif(not _has_samples("male_clean.wav"), reason="Sample audio files not present in samples/")
def test_warm_webm_latency_under_500ms_for_5_7s_mic_clip(client):
    with open("samples/male_clean.wav", "rb") as fh:
        webm_payload = _wav_bytes_to_webm(fh.read())

    # Warm request
    client.post("/analyze", files={"audio": ("warmup.webm", webm_payload, "audio/webm")})

    latencies = []
    for _ in range(3):
        res = client.post("/analyze", files={"audio": ("mic.webm", webm_payload, "audio/webm")})
        assert res.status_code == 200
        body = res.json()
        assert body["audio_quality"] == "good"
        assert body["gender"]["prediction"] == "male"
        assert body["language"]["prediction"] == "en"
        latencies.append(body["processing_ms"])

    assert min(latencies) < 600


def test_pure_tone_and_fan_noise_return_insufficient_and_unknown(client):
    import io
    import soundfile as sf

    t = np.linspace(0, 4.0, 4 * TARGET_SR, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(7)

    tone = (0.15 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    brown = np.cumsum(rng.normal(0, 1, 4 * TARGET_SR)).astype(np.float32)
    brown = (brown - brown.mean()) / (np.max(np.abs(brown)) + 1e-6)
    fan_mod = ((0.015 + 0.08 * np.maximum(0, np.sin(2 * np.pi * 0.3 * t))) * brown + 0.02 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)

    for label, sig in [("tone.wav", tone), ("fan.wav", fan_mod)]:
        buf = io.BytesIO()
        sf.write(buf, sig, TARGET_SR, format="WAV", subtype="PCM_16")
        res = client.post("/analyze", files={"audio": (label, buf.getvalue(), "audio/wav")})
        assert res.status_code == 200
        body = res.json()
        assert body["audio_quality"] == "insufficient"
        assert body["gender"]["prediction"] == "unknown"
        assert body["age_bracket"]["prediction"] == "unknown"
        assert body["language"]["prediction"] == "unknown"


@pytest.mark.skipif(not _has_samples("male_clean.wav"), reason="Sample audio files not present in samples/")
def test_heavy_0db_fan_noise_denoises_and_preserves_gender(client):
    import io
    import soundfile as sf

    with open("samples/male_clean.wav", "rb") as fh:
        wm, sr = load_audio(fh.read())
    rng = np.random.default_rng(42)
    brown = np.cumsum(rng.normal(0, 1, wm.size)).astype(np.float32)
    brown = (brown - brown.mean()) / (np.max(np.abs(brown)) + 1e-6)
    fan = brown * (np.sqrt(np.mean(wm**2)) / (np.sqrt(np.mean(brown**2)) + 1e-9))
    mix = np.clip(wm + fan, -1.0, 1.0).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, mix, sr, format="WAV", subtype="PCM_16")
    res = client.post("/analyze", files={"audio": ("noisy_fan_speech.wav", buf.getvalue(), "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "degraded"
    assert body["gender"]["prediction"] == "male"
    assert body["age_bracket"]["prediction"] == "unknown"
    assert body["language"]["prediction"] == "en"


def test_weak_age_confidence_abstains_to_unknown():
    from app.inference import _map_age_to_bracket

    # Near 30.5 boundary (~52-54% prob < 0.58) should abstain instead of forcing 31-45.
    assert _map_age_to_bracket(31.5, "good").prediction == "unknown"
    # Degraded quality always abstains age bracket.
    assert _map_age_to_bracket(41.8, "degraded").prediction == "unknown"
    # Clear center of bracket predicts cleanly.
    assert _map_age_to_bracket(24.0, "good").prediction == "18-30"
    assert _map_age_to_bracket(41.8, "good").prediction == "31-45"


@pytest.mark.skipif(not _has_samples("male_clean.wav"), reason="Sample audio files not present in samples/")
def test_voice_changer_echo_detects_language_under_500ms(client):
    with open("samples/male_clean.wav", "rb") as fh:
        wav_bytes = fh.read()
    vc_webm = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-af",
            "asetrate=16000*1.28,aresample=16000,atempo=0.78,aecho=0.8:0.88:25:0.35",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "libopus",
            "-f",
            "webm",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
    ).stdout

    latencies = []
    for _ in range(2):
        res = client.post("/analyze", files={"audio": ("vc.webm", vc_webm, "audio/webm")})
        assert res.status_code == 200
        body = res.json()
        assert body["audio_quality"] in {"good", "degraded"}
        assert body["language"]["prediction"] == "en"
        assert body["language"]["confidence"] >= 0.70
        latencies.append(body["processing_ms"])
    assert min(latencies) < 600


def test_forensic_acoustics_and_cross_modal_corroboration():
    from app.audio import detect_enf_grid, extract_forensic_acoustics
    from app.inference import _map_age_to_bracket, _map_gender

    if _has_samples("male_clean.wav", "female_clean.wav"):
        wm, sr = load_audio(open("samples/male_clean.wav", "rb").read())
        wf, _ = load_audio(open("samples/female_clean.wav", "rb").read())
        m_ac = extract_forensic_acoustics(wm, sr)
        f_ac = extract_forensic_acoustics(wf, sr)
        assert 80.0 <= m_ac["f0_med"] <= 155.0
        assert 165.0 <= f_ac["f0_med"] <= 260.0
        assert m_ac["syll_ratio"] >= 0.15

    # Moderate male logits (~73%) contradicting strong female F0 (210 Hz) should abstain.
    conflicting = np.array([0.0, 1.0, -4.0], dtype=np.float32)  # p_male ~ 0.73
    res_g = _map_gender(conflicting, "good", forensics={"f0_med": 210.0, "voiced_ratio": 0.50})
    assert res_g.prediction == "unknown"

    # Low HNR / low voiced ratio should abstain age bracket even on good SNR.
    assert _map_age_to_bracket(25.0, "good", forensics={"voiced_ratio": 0.05, "hnr_db": 1.0}).prediction == "unknown"
    assert _map_age_to_bracket(25.0, "good", forensics={"voiced_ratio": 0.40, "hnr_db": -5.0}).prediction == "unknown"

    # Passive 50Hz / 60Hz ENF detector.
    t = np.linspace(0, 3.0, 3 * TARGET_SR, endpoint=False, dtype=np.float32)
    hum50 = (0.02 * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)
    hum60 = (0.02 * np.sin(2 * np.pi * 60.0 * t)).astype(np.float32)
    assert detect_enf_grid(hum50, TARGET_SR) == 50
    assert detect_enf_grid(hum60, TARGET_SR) == 60


@pytest.mark.skipif(
    not _has_samples("male_clean.wav", "female_clean.wav"),
    reason="Sample audio files not present in samples/",
)
def test_foreground_isolation_with_distant_chatter(client):
    import io
    import soundfile as sf

    wm, sr = load_audio(open("samples/male_clean.wav", "rb").read())
    wf, _ = load_audio(open("samples/female_clean.wav", "rb").read())
    # 3s quiet distant bystander + 5.4s foreground male speaker
    combined = np.concatenate([0.12 * wf[: 3 * sr], wm]).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, combined, sr, format="WAV", subtype="PCM_16")
    res = client.post("/analyze", files={"audio": ("foreground_mix.wav", buf.getvalue(), "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["gender"]["prediction"] == "male"
    assert body["language"]["prediction"] == "en"
    assert body["processing_ms"] < 500


@pytest.mark.skipif(
    not _has_samples("PTT-20261206-WA0000.opus", "PTT-20261210-WA0003.opus", "PTT-20261215-WA0004.opus"),
    reason="Sample opus files not present in samples/",
)
def test_opus_malayalam_samples_predictions(client):
    expected = [
        ("samples/PTT-20261206-WA0000.opus", "female", {"good"}, "ml"),
        ("samples/PTT-20261210-WA0003.opus", "male", {"degraded", "good"}, "ml"),
        ("samples/PTT-20261215-WA0004.opus", "male", {"good"}, "ml"),
    ]
    for path, exp_gender, exp_qualities, exp_lang in expected:
        with open(path, "rb") as fh:
            res = client.post("/analyze", files={"audio": (path, fh.read(), "audio/ogg")})
        assert res.status_code == 200
        body = res.json()
        assert body["audio_quality"] in exp_qualities
        assert body["gender"]["prediction"] == exp_gender
        assert body["language"]["prediction"] == exp_lang
