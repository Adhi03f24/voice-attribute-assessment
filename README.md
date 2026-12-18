# Caller Attribute Inference

A low-latency, privacy-preserving voice analytics service built with **FastAPI** and **ONNX Runtime** on CPU. Given raw caller audio (live microphone capture, real-time WebSocket stream, or uploaded audio file), it infers caller attributes strictly in RAM without persisting audio to disk:

- **Gender:** `male` | `female` | `unknown`
- **Age Bracket:** `18-30` | `31-45` | `46-60` | `60+` | `unknown`
- **Language:** ISO 639-1 language code (`en`, `ml`, `hi`, `ta`, `te`, `kn`, `bn`, `mr`, `gu`, `pa`, `ur`, `or`, `es`, `fr`, `de`, `ar`, `zh`, `ja`, `pt`, `ru`, ...) | `unknown`
- **Audio Quality:** `good` | `degraded` | `insufficient`

> For the full technical architecture, forensic DSP pipeline, calibration thresholds, and security controls, see [`DOCUMENTATION.md`](./DOCUMENTATION.md).

---

## Key Capabilities

- **Sub-500 ms CPU Inference:** `MatMul`-only INT8 ONNX quantization, thread-split parallel execution (`session.intra_op.allow_spinning=0`), and non-blocking `asyncio.to_thread` offloading keep 5-second speech analysis under **500 ms** on CPU without a GPU or PyTorch runtime.
- **Strict In-RAM Privacy (Zero Disk Persistence):**
  - `POST /analyze` bypasses Starlette's `UploadFile` / `SpooledTemporaryFile` (which spills uploads `> 1 MB` to disk) and streams `multipart/form-data` (prioritizing the `"audio"` field) or raw `audio/*` directly through `python-multipart` (`0.0.20`) `FormParser` into an in-memory `_InMemoryFile` (`bytearray`) up to **25 MB** (`HTTP 413` if exceeded).
  - Decoding uses `soundfile` on `io.BytesIO(raw)` with an `ffmpeg` `pipe:0 -> pipe:1` (`-t 15`) fallback and `4000–192000 Hz` sample-rate validation.
  - `WS /ws/analyze` buffers incoming `int16` PCM chunks in a bounded 10-second `float32` ring buffer in RAM (`25 MB` stream cap) and enforces same-origin validation.
  - Audio buffers are deleted immediately in `finally`; HTTP responses include security headers + CSP on `/`, and logs + `Server-Timing` headers emit only non-PII metrics and labels.
- **Forensic Quality & Non-Speech Gating:**
  - **Silero VAD ONNX + Spectral & Syllabic Gates:** Rejects silence, pure/modulated tones, and fan/room noise lacking `>= 0.45 s` of VAD speech or `2.5–8.5 Hz` syllabic modulation / voiced harmonics (`audio_quality="insufficient"`, all predictions `"unknown"` at `0.0` confidence).
  - **Foreground Isolation & Conditional Denoising:** Filters distant background chatter (`< 0.15 * p85` RMS) when multi-speaker energy is detected. Marks `audio_quality="degraded"` when `SNR < 18.0 dB`, speech `< 0.8 s`, or clipping `>= 0.5%`, and runs gentle STFT Wiener denoising only when `SNR < 13.0 dB` (`0 ms` overhead on clean/mild clips).
- **Audio Studio UI (`GET /`) & Live Streaming Mode:** Dark audio-studio interface using off-main-thread `AudioWorkletNode` capture (with `MediaRecorder` fallback), a **Live** toggle for real-time `WS /ws/analyze` updates (`~1.0 s` cadence), drag-and-drop upload, scrubbable WAV replay, and an expandable Raw JSON Response viewer.

---

## Models & Calibration

| Component | Public Source Model | Format & Size | Role & Calibration |
| :--- | :--- | :--- | :--- |
| **VAD** | `snakers4/silero-vad` | FP32 ONNX (`2.2 MB`) | Speech detection & foreground speech windowing |
| **Gender + Age** | `audeering/wav2vec2-large-robust-6-ft-age-gender` (`doi:10.5281/zenodo.7761387`) | `MatMul`-INT8 ONNX (`129 MB`) | Single-pass gender logits + age regression on up to `5.0 s` of active speech. Gender uses cross-modal `F0` pitch corroboration (`>= 0.55`); age uses Gaussian CDF calibration (`σ = 7.5`) and abstains to `"unknown"` on `degraded` audio, weak harmonics, or `< 0.58` confidence. |
| **Global LID** | `onnx-community/whisper-tiny` | `MatMul`-INT8 Encoder (`~18 MB`) + INT8 Decoder (`30 MB`) | 99-language noisy/accented speech LID with `<\|nocaptions\|>` & margin (`>= 0.15`) gating |
| **Indic LID Refiner** | `altslate/indic-spoken-lid-small` | INT8 ONNX (`23 MB`) | Fast (`~25 ms`) Stage-2 refiner covering 13 Indian languages (incl. Odia `or`) + `en` |

> **Accent Note:** Regional accent classification is intentionally deferred outside the initial MVP to protect the `< 500 ms` CPU latency budget (future path: conditional English accent classifier).

---

## Repository Structure

```text
voice-attribute-assessment-main/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, zero-spooling RAM multipart parser, /analyze, WS /ws/analyze, /healthz, /
│   ├── models.py            # Pydantic contracts (Attribute, AnalyzeResponse, StreamAnalyzeResponse)
│   ├── audio.py             # In-RAM decoding, Silero VAD, foreground isolation, forensic acoustics, denoising
│   ├── inference.py         # ONNX Runtime sessions, MatMul-INT8 caching, parallel Gender/Age + LID fusion
│   └── static/
│       └── index.html       # Self-contained Studio UI (AudioWorklet WAV capture, Live WS toggle, dropzone, JSON view)
├── scripts/
│   └── eval.py              # Offline evaluation harness (accuracy, ECE calibration bins, p50/p95 latency)
├── samples/
│   └── README.md            # Instructions for optional local test clips (audio files excluded via .gitignore)
├── tests/
│   ├── test_analyze.py            # Contract, accuracy, latency (<500ms), tone/fan rejection, forensic & .opus tests
│   ├── test_audio_and_privacy.py  # Resampling, ffmpeg pipe, >1MB zero-disk-write, 25MB limit, security & DoS tests
│   ├── test_eval.py               # Offline eval harness & ECE calibration tests
│   └── test_websocket.py          # In-RAM WS /ws/analyze progressive updates, 48kHz resampling, origin & JSON checks
├── Dockerfile               # python:3.12-slim + ffmpeg + pre-cached public ONNX weights
├── docker-compose.yml       # Service definition on port 8000 with model_cache volume
├── requirements.txt         # Pinned runtime & test dependencies
├── DOCUMENTATION.md         # Complete technical documentation & benchmarks
└── README.md                # Project overview & quickstart (this file)
```

---

## API Overview

| Endpoint | Method / Protocol | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the Audio Studio web UI (`app/static/index.html`) with strict CSP |
| `/healthz` | `GET` | Liveness/readiness probe (`{"ok": true}`) |
| `/analyze` | `POST` | Multipart (`audio` field) or raw `audio/*` upload (`<= 25 MB`); returns `AnalyzeResponse` + `Server-Timing` |
| `/ws/analyze` | `WS` | Real-time streaming (`{"type":"init","sample_rate":48000}`, binary `int16` PCM, `{"type":"stop"}`); emits `StreamAnalyzeResponse` every `~1.0 s` |

### Example `POST /analyze` Response

```json
{
  "contact_id": "3c5d0795-09b7-4453-9069-c616dc3f8fb0",
  "gender": { "prediction": "male", "confidence": 0.99 },
  "age_bracket": { "prediction": "31-45", "confidence": 0.625 },
  "language": { "prediction": "en", "confidence": 0.99 },
  "processing_ms": 431,
  "audio_quality": "good"
}
```

Empty, corrupt, unsupported-sample-rate, or non-speech payloads return HTTP `200` with `audio_quality: "insufficient"` and `"unknown"` (`0.0`) attributes rather than HTTP `500`. Payloads exceeding `25 MB` return HTTP `413`.

---

## Measured Latency Benchmarks (CPU, Linux Docker & Host)

| Input Type | Decode | VAD + Quality + Forensics | Parallel Inference (`w2v2_INT8` + `Whisper-tiny_INT8`) | Total `processing_ms` |
| :--- | :--- | :--- | :--- | :--- |
| **Studio UI Mic (`48 kHz` WAV)** | `~1–8 ms` | `~35 ms` | `~300–350 ms` | **`~340–415 ms`** |
| **5.5s Clean WAV** (`16 kHz`) | `~1 ms` | `~35 ms` | `~300–350 ms` | **`~350–430 ms`** |
| **5.7s WebM/Opus** (`ffmpeg pipe`) | `~90–140 ms` | `~35 ms` | `~300–350 ms` | **`~430–490 ms`** |
| **Non-speech (Tone / Fan Noise)** | `~1–120 ms` | `~35 ms` | `0 ms` (VAD gated) | **`~40–170 ms`** |

---

## Quickstart

### 1. Docker Compose (Recommended)

Pre-fetches and `MatMul`-INT8 quantizes all public ONNX weights during image build and serves on port `8000`:

```bash
docker compose up --build
```

Open `http://localhost:8000` for the Audio Studio UI, or send audio directly:

```bash
curl -X POST http://localhost:8000/analyze -F "audio=@path/to/speech.wav"
```

### 2. Local Python Environment

Requires Python 3.12+ and `ffmpeg` on `PATH` (for WebM/Opus/MP3/M4A decoding):

```bash
python -m venv venv
# Windows: .\venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_CACHE_DIR` | `~/.cache/caller-attribute-inference` (`/app/.model_cache` in Docker) | Directory storing downloaded/quantized ONNX weights |
| `ENABLE_LANGUAGE` | `true` | Enable parallel Language ID (`false` runs Gender + Age only) |

---

## Testing & Evaluation Harness

```bash
# Run unit, contract, latency (<500ms), security, WebSocket, and >1MB zero-disk-write tests
# (Sample-dependent tests skip automatically via @pytest.mark.skipif when samples/ has no audio files)
pytest -v

# Run inside the Docker container:
docker compose exec -T api pytest -v

# Run the offline evaluation harness on labeled clips (CSV/TSV or Common Voice validated.tsv)
python scripts/eval.py --data-dir samples
python scripts/eval.py --data-dir /path/to/clips --manifest /path/to/validated.tsv --limit 200 --json
```
