"""POST /analyze and WS /ws/analyze — process caller audio strictly in RAM.

Privacy guarantee:
- HTTP multipart uploads stream strictly into in-memory bytearrays via python-multipart's
  FormParser without using Starlette UploadFile or SpooledTemporaryFile.
- WebSocket audio chunks accumulate only in a bounded 10-second float32 ring buffer in RAM.
- Zero bytes are ever written to disk, even for payloads exceeding 1 MB (up to 25 MB).
- Audio buffers are deleted immediately after inference; only non-PII telemetry is logged.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from python_multipart.multipart import FormParser, FormParserError, parse_options_header

from app.audio import (
    MAX_AUDIO_BYTES,
    TARGET_SR,
    AudioDecodeError,
    _resample,
    analyze_and_prepare,
    load_audio,
)
from app.inference import MAX_INFERENCE_SECONDS, Predictor
from app.models import AnalyzeResponse, Attribute, StreamAnalyzeResponse

logger = logging.getLogger("caller_attribute_inference")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

# Allow small overhead above MAX_AUDIO_BYTES for multipart boundaries/headers.
MAX_MULTIPART_BODY_BYTES = MAX_AUDIO_BYTES + 262_144
WS_MAX_BUFFER_SAMPLES = 10 * TARGET_SR  # 10s sliding window (~625 KB float32 in RAM)
WS_MIN_INFER_SAMPLES = int(0.8 * TARGET_SR)
WS_UPDATE_INTERVAL_SEC = 1.0

predictor: Predictor | None = None


class PayloadTooLargeError(Exception):
    """Raised when uploaded audio exceeds MAX_AUDIO_BYTES."""


class _InMemoryFile:
    """In-RAM file sink for python-multipart; never opens or writes to disk."""

    def __init__(self, file_name: bytes | None, field_name: bytes | None = None, config: dict | None = None) -> None:
        self.file_name = file_name
        self.field_name = field_name
        self._buf = bytearray()
        self._max_bytes = int((config or {}).get("MAX_AUDIO_BYTES", MAX_AUDIO_BYTES))

    def write(self, data: bytes) -> int:
        if len(self._buf) + len(data) > self._max_bytes:
            raise PayloadTooLargeError("Audio payload exceeds maximum allowed size")
        self._buf.extend(data)
        return len(data)

    def finalize(self) -> None:
        pass

    def close(self) -> None:
        self._buf.clear()

    def take_bytes(self) -> bytes:
        data = bytes(self._buf)
        self._buf.clear()
        return data


class _InMemoryField:
    """In-RAM non-file field sink (discarded after parsing)."""

    def __init__(self, field_name: bytes | None = None) -> None:
        self.field_name = field_name

    def write(self, data: bytes) -> int:
        return len(data)

    def finalize(self) -> None:
        pass

    def close(self) -> None:
        pass

    def set_none(self) -> None:
        pass


async def _read_audio_bytes_in_memory(request: Request) -> bytes:
    """Stream multipart/form-data ('audio' field) or raw audio bytes strictly in RAM."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_MULTIPART_BODY_BYTES:
                raise HTTPException(status_code=413, detail="Audio payload exceeds 25 MB limit")
        except ValueError:
            pass

    raw_ct = request.headers.get("content-type", "")
    content_type_bytes, options = parse_options_header(raw_ct.encode("latin-1", errors="ignore"))
    content_type = content_type_bytes.decode("latin-1", errors="ignore").lower()

    if content_type.startswith("audio/") or content_type == "application/octet-stream":
        buf = bytearray()
        async for chunk in request.stream():
            if len(buf) + len(chunk) > MAX_AUDIO_BYTES:
                buf.clear()
                raise HTTPException(status_code=413, detail="Audio payload exceeds 25 MB limit")
            buf.extend(chunk)
        data = bytes(buf)
        buf.clear()
        return data

    if content_type != "multipart/form-data":
        raise HTTPException(status_code=415, detail="Expected multipart/form-data or raw audio upload")

    boundary = options.get(b"boundary")
    if not boundary:
        raise HTTPException(status_code=400, detail="Missing multipart boundary")

    audio_file_bytes: list[bytes] = []
    fallback_file_bytes: list[bytes] = []

    def on_file(file_obj: _InMemoryFile) -> None:
        if file_obj.field_name == b"audio" and not audio_file_bytes:
            audio_file_bytes.append(file_obj.take_bytes())
        elif not fallback_file_bytes:
            fallback_file_bytes.append(file_obj.take_bytes())
        else:
            file_obj.close()

    parser = FormParser(
        content_type="multipart/form-data",
        on_field=None,
        on_file=on_file,
        boundary=boundary,
        FileClass=_InMemoryFile,  # type: ignore[arg-type]
        FieldClass=_InMemoryField,  # type: ignore[arg-type]
        config={
            "MAX_BODY_SIZE": MAX_MULTIPART_BODY_BYTES,
            "MAX_AUDIO_BYTES": MAX_AUDIO_BYTES,
        },
    )

    total_received = 0
    try:
        async for chunk in request.stream():
            total_received += len(chunk)
            if total_received > MAX_MULTIPART_BODY_BYTES:
                raise HTTPException(status_code=413, detail="Audio payload exceeds 25 MB limit")
            parser.write(chunk)
        parser.finalize()
    except PayloadTooLargeError as exc:
        raise HTTPException(status_code=413, detail="Audio payload exceeds 25 MB limit") from exc
    except FormParserError:
        return b""
    finally:
        parser.close()

    if audio_file_bytes:
        return audio_file_bytes[0]
    return fallback_file_bytes[0] if fallback_file_bytes else b""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global predictor
    if predictor is None:
        predictor = Predictor()
    try:
        yield
    finally:
        if predictor is not None:
            predictor.close()
            predictor = None


def _get_predictor() -> Predictor:
    global predictor
    if predictor is None:
        predictor = Predictor()
    return predictor


def _empty_attrs() -> dict[str, Attribute]:
    return {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }


def _run_pipeline_on_waveform(
    wave: np.ndarray, sr: int
) -> tuple[dict[str, Attribute], str, dict[str, int], dict[str, float]]:
    """Synchronous in-RAM analysis + inference shared by POST /analyze and WS /ws/analyze."""
    forensics: dict[str, float] = {}
    timings = {
        "quality_ms": 0,
        "vad_ms": 0,
        "denoise_ms": 0,
        "gender_age_ms": 0,
        "language_ms": 0,
    }
    quality, speech_wave, prep_timings = analyze_and_prepare(
        wave, sr, max_speech_seconds=MAX_INFERENCE_SECONDS, forensics=forensics
    )
    timings.update(prep_timings)

    if quality == "insufficient":
        attrs = _empty_attrs()
    else:
        attrs = _get_predictor().predict(
            speech_wave, sr, quality=quality, timings=timings, forensics=forensics
        )
    return attrs, quality, timings, forensics


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)
_INDEX_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    return resp


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(
        content=_INDEX_HTML_PATH.read_text(encoding="utf-8"),
        headers={
            "Content-Security-Policy": (
                "default-src 'self'; "
                "script-src 'self' 'unsafe-inline' blob:; "
                "worker-src 'self' blob:; "
                "style-src 'self' 'unsafe-inline'; "
                "connect-src 'self' ws: wss:; "
                "media-src 'self' blob:; "
                "frame-ancestors 'none'"
            )
        },
    )


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request, response: Response) -> AnalyzeResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())
    raw: bytes | None = None
    wave = None

    attrs = _empty_attrs()
    forensics: dict[str, float] = {}
    timings = {
        "decode_ms": 0,
        "quality_ms": 0,
        "vad_ms": 0,
        "denoise_ms": 0,
        "gender_age_ms": 0,
        "language_ms": 0,
    }

    try:
        raw = await _read_audio_bytes_in_memory(request)
        t_dec = time.perf_counter()
        wave, sr = await asyncio.to_thread(load_audio, raw)
        timings["decode_ms"] = int((time.perf_counter() - t_dec) * 1000)
        # Drop raw compressed bytes immediately once decoded into waveform.
        raw = None

        attrs, quality, pipe_timings, forensics = await asyncio.to_thread(
            _run_pipeline_on_waveform, wave, sr
        )
        timings.update(pipe_timings)
    except HTTPException:
        raise
    except AudioDecodeError as exc:
        quality = "insufficient"
        attrs = _empty_attrs()
        logger.info("contact_id=%s audio_quality=%s decode_error=%s", contact_id, quality, type(exc).__name__)
    except Exception as exc:
        quality = "insufficient"
        attrs = _empty_attrs()
        logger.exception("contact_id=%s audio_quality=%s unexpected_error=%s", contact_id, quality, type(exc).__name__)
    finally:
        del raw, wave

    processing_ms = int((time.perf_counter() - t0) * 1000)
    response.headers["Server-Timing"] = (
        f"decode;dur={timings['decode_ms']}, "
        f"quality;dur={timings['quality_ms']}, "
        f"vad;dur={timings['vad_ms']}, "
        f"denoise;dur={timings['denoise_ms']}, "
        f"gender_age;dur={timings['gender_age_ms']}, "
        f"language;dur={timings['language_ms']}, "
        f"total;dur={processing_ms}"
    )

    logger.info(
        "contact_id=%s processing_ms=%d decode_ms=%d quality_ms=%d vad_ms=%d "
        "denoise_ms=%d gender_age_ms=%d language_ms=%d audio_quality=%s "
        "f0_hz=%.1f hnr_db=%.1f syll=%.2f enf_hz=%d gender=%s age_bracket=%s language=%s",
        contact_id,
        processing_ms,
        timings["decode_ms"],
        timings["quality_ms"],
        timings["vad_ms"],
        timings["denoise_ms"],
        timings["gender_age_ms"],
        timings["language_ms"],
        quality,
        forensics.get("f0_med", 0.0),
        forensics.get("hnr_db", 0.0),
        forensics.get("syll_ratio", 0.0),
        int(forensics.get("enf_hz", 0)),
        attrs["gender"].prediction,
        attrs["age_bracket"].prediction,
        attrs["language"].prediction,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=quality,
    )


@app.websocket("/ws/analyze")
async def ws_analyze(websocket: WebSocket) -> None:
    """In-RAM WebSocket endpoint accepting live Int16 PCM chunks and emitting ~1s updates."""
    origin = websocket.headers.get("origin")
    host = websocket.headers.get("host")
    if origin and host:
        parsed = urlparse(origin)
        origin_host = parsed.netloc.lower()
        req_host = host.lower()
        local_aliases = {"localhost", "127.0.0.1"}
        if origin_host != req_host and not (
            origin_host.split(":")[0] in local_aliases and req_host.split(":")[0] in local_aliases
        ):
            await websocket.close(code=1008, reason="Cross-origin WebSocket rejected")
            return

    await websocket.accept()
    contact_id = str(uuid.uuid4())
    client_sr = TARGET_SR
    ring_buf = np.zeros(0, dtype=np.float32)
    total_bytes_received = 0
    infer_lock = asyncio.Lock()
    pending_task: asyncio.Task | None = None
    last_emit_at = time.perf_counter()

    async def _emit_snapshot(is_final: bool) -> None:
        snapshot = ring_buf.copy()
        buffered_ms = int((snapshot.size / float(TARGET_SR)) * 1000)
        t0 = time.perf_counter()
        if snapshot.size == 0:
            attrs = _empty_attrs()
            quality = "insufficient"
            forensics: dict[str, float] = {}
        else:
            attrs, quality, _, forensics = await asyncio.to_thread(
                _run_pipeline_on_waveform, snapshot, TARGET_SR
            )
        del snapshot
        processing_ms = int((time.perf_counter() - t0) * 1000)

        payload = StreamAnalyzeResponse(
            contact_id=contact_id,
            gender=attrs["gender"],
            age_bracket=attrs["age_bracket"],
            language=attrs["language"],
            processing_ms=processing_ms,
            audio_quality=quality,
            is_final=is_final,
            buffered_ms=buffered_ms,
        )
        logger.info(
            "ws contact_id=%s is_final=%s buffered_ms=%d processing_ms=%d "
            "audio_quality=%s f0_hz=%.1f gender=%s age_bracket=%s language=%s",
            contact_id,
            is_final,
            buffered_ms,
            processing_ms,
            quality,
            forensics.get("f0_med", 0.0),
            attrs["gender"].prediction,
            attrs["age_bracket"].prediction,
            attrs["language"].prediction,
        )
        await websocket.send_json(payload.model_dump())

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            text_data = msg.get("text")
            if text_data is not None:
                try:
                    ctrl = json.loads(text_data)
                except ValueError:
                    continue
                if not isinstance(ctrl, dict):
                    continue
                msg_type = ctrl.get("type")
                if msg_type == "init":
                    try:
                        sr_val = int(ctrl.get("sample_rate", TARGET_SR))
                        if 8000 <= sr_val <= 96000:
                            client_sr = sr_val
                    except (TypeError, ValueError):
                        pass
                elif msg_type == "stop":
                    if pending_task is not None and not pending_task.done():
                        await pending_task
                    async with infer_lock:
                        await _emit_snapshot(is_final=True)
                    await websocket.close(code=1000)
                    break
                continue

            chunk = msg.get("bytes")
            if chunk:
                total_bytes_received += len(chunk)
                if total_bytes_received > MAX_AUDIO_BYTES:
                    await websocket.close(code=1009, reason="Audio stream exceeds 25 MB limit")
                    break

                usable = len(chunk) - (len(chunk) % 2)
                if usable <= 0:
                    continue

                pcm = np.frombuffer(chunk[:usable], dtype="<i2").astype(np.float32) / 32768.0
                if client_sr != TARGET_SR:
                    pcm = _resample(pcm, client_sr, TARGET_SR)
                ring_buf = np.concatenate((ring_buf, pcm))
                if ring_buf.size > WS_MAX_BUFFER_SAMPLES:
                    ring_buf = ring_buf[-WS_MAX_BUFFER_SAMPLES:].copy()

                now = time.perf_counter()
                if (
                    ring_buf.size >= WS_MIN_INFER_SAMPLES
                    and (now - last_emit_at) >= WS_UPDATE_INTERVAL_SEC
                    and not infer_lock.locked()
                    and (pending_task is None or pending_task.done())
                ):
                    last_emit_at = now

                    async def _bg_emit() -> None:
                        async with infer_lock:
                            try:
                                await _emit_snapshot(is_final=False)
                            except Exception:
                                pass

                    pending_task = asyncio.create_task(_bg_emit())

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("ws contact_id=%s closed_with_error=%s", contact_id, type(exc).__name__)
    finally:
        if pending_task is not None and not pending_task.done():
            pending_task.cancel()
            try:
                await pending_task
            except BaseException:
                pass
        del ring_buf
