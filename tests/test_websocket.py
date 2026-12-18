"""Tests for in-RAM WebSocket streaming endpoint WS /ws/analyze."""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.audio import TARGET_SR, _resample, load_audio
from app.main import app


def _has_samples(*names: str) -> bool:
    return all(os.path.isfile(os.path.join("samples", name)) for name in names)


@pytest.fixture(scope="module")
def ws_client():
    with TestClient(app) as c:
        yield c


def _to_int16_bytes(wave: np.ndarray) -> bytes:
    clipped = np.clip(wave, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


@pytest.mark.skipif(not _has_samples("male_clean.wav"), reason="Sample audio files not present in samples/")
def test_ws_analyze_progressive_and_final_updates(ws_client):
    wave, sr = load_audio(open("samples/male_clean.wav", "rb").read())
    assert sr == TARGET_SR
    pcm_bytes = _to_int16_bytes(wave)
    chunk_size = int(0.30 * sr) * 2  # 300ms mono int16 chunks

    updates = []
    with ws_client.websocket_connect("/ws/analyze") as ws:
        ws.send_json({"type": "init", "sample_rate": sr})
        for off in range(0, len(pcm_bytes), chunk_size):
            ws.send_bytes(pcm_bytes[off : off + chunk_size])
            time.sleep(0.28)
        ws.send_json({"type": "stop"})
        while True:
            try:
                updates.append(ws.receive_json())
            except Exception:
                break

    assert len(updates) >= 2
    assert any(not u["is_final"] for u in updates)
    final = updates[-1]
    assert final["is_final"] is True
    assert final["audio_quality"] == "good"
    assert final["gender"]["prediction"] == "male"
    assert final["language"]["prediction"] == "en"
    assert final["buffered_ms"] >= 4500


@pytest.mark.skipif(
    not _has_samples("PTT-20261206-WA0000.opus"),
    reason="Sample opus files not present in samples/",
)
def test_ws_analyze_resamples_48k_malayalam_and_writes_zero_disk(ws_client):
    wave16, sr16 = load_audio(open("samples/PTT-20261206-WA0000.opus", "rb").read())
    wave48 = _resample(wave16, sr16, 48000)
    pcm48 = _to_int16_bytes(wave48)
    chunk_size = int(0.5 * 48000) * 2

    temp_dir = tempfile.gettempdir()
    before = set(os.listdir(temp_dir))

    with ws_client.websocket_connect("/ws/analyze") as ws:
        ws.send_json({"type": "init", "sample_rate": 48000})
        for off in range(0, len(pcm48), chunk_size):
            ws.send_bytes(pcm48[off : off + chunk_size])
        ws.send_json({"type": "stop"})
        final = ws.receive_json()
        while not final.get("is_final"):
            final = ws.receive_json()

    after = set(os.listdir(temp_dir))
    assert after == before
    assert final["is_final"] is True
    assert final["audio_quality"] == "good"
    assert final["gender"]["prediction"] == "female"
    assert final["age_bracket"]["prediction"] == "18-30"
    assert final["language"]["prediction"] == "ml"


def test_ws_analyze_silence_and_bad_json_zero_disk(ws_client):
    temp_dir = tempfile.gettempdir()
    before = set(os.listdir(temp_dir))

    silence = np.zeros(int(1.5 * TARGET_SR), dtype=np.float32)
    pcm = _to_int16_bytes(silence)
    with ws_client.websocket_connect("/ws/analyze") as ws:
        ws.send_text("[1, 2, 3]")
        ws.send_text("not-json")
        ws.send_json({"type": "init", "sample_rate": 48000})
        ws.send_bytes(pcm)
        ws.send_json({"type": "stop"})
        final = ws.receive_json()

    assert set(os.listdir(temp_dir)) == before
    assert final["is_final"] is True
    assert final["audio_quality"] == "insufficient"
    assert final["gender"]["prediction"] == "unknown"
    assert final["age_bracket"]["prediction"] == "unknown"
    assert final["language"]["prediction"] == "unknown"


def test_ws_analyze_rejects_cross_origin(ws_client):
    with pytest.raises(WebSocketDisconnect):
        with ws_client.websocket_connect(
            "/ws/analyze", headers={"Origin": "https://evil.example", "Host": "127.0.0.1:8000"}
        ) as ws:
            ws.receive_json()
