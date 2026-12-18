# Caller Attribute Inference — Project Documentation

## 1. Overview

**Caller Attribute Inference** is a low-latency, privacy-preserving voice analytics service built with FastAPI and ONNX Runtime on CPU. Given raw caller audio (live microphone recording, real-time WebSocket stream, or uploaded file), it estimates:

- **Gender:** `male` | `female` | `unknown`
- **Age Bracket:** `18-30` | `31-45` | `46-60` | `60+` | `unknown`
- **Language:** ISO 639-1 language code (`en`, `ml`, `hi`, `ta`, `te`, `kn`, `bn`, `mr`, `gu`, `pa`, `ur`, `or`, `es`, `fr`, `de`, `ar`, `zh`, `ja`, `pt`, `ru`, ...) | `unknown`
- **Audio Quality:** `good` | `degraded` | `insufficient`

### Core Design Pillars
1. **Strict In-RAM Privacy (Zero Disk Persistence):** Raw audio bytes, decoded waveforms, resampled buffers, and WebSocket ring buffers live exclusively in RAM for the duration of the request/stream and are deleted immediately on completion or disconnect. Zero temporary files are ever written to disk, even for multi-megabyte uploads up to **25 MB**.
2. **Sub-500 ms CPU Latency:** `MatMul`-only INT8 ONNX quantization combined with thread-split parallel execution, `session.intra_op.allow_spinning=0`, and non-blocking `asyncio.to_thread` offloading keeps 5-second speech analysis under **500 ms** on CPU without requiring a GPU or PyTorch runtime.
3. **Forensic Reliability & Honest Abstention:** Multi-layer acoustic validation (Silero VAD, narrowband tone detection, `2.5–8.5 Hz` syllabic cadence, sub-harmonic `F0` pitch corroboration, and calibrated confidence/margin floors) prevents hallucinations on fan noise, tones, or ambiguous speech.
4. **Clean-Clone & Security Hardened:** Sample audio files are excluded via `.gitignore` and `.dockerignore` (keeping `samples/README.md`), tests gracefully skip missing sample clips with `@pytest.mark.skipif` and synthetic fallbacks, and endpoints enforce security headers, CSP, WebSocket same-origin checks, and sample-rate DoS bounds.

---

## 2. Repository Structure

```text
voice-attribute-assessment-main/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, zero-spooling multipart RAM parser, /analyze, WS /ws/analyze, /healthz, /
│   ├── models.py            # Pydantic response contracts (Attribute, AnalyzeResponse, StreamAnalyzeResponse)
│   ├── audio.py             # In-RAM decoding, Silero VAD, foreground isolation, forensic acoustics, denoising
│   ├── inference.py         # ONNX Runtime sessions, MatMul-INT8 caching, parallel Gender/Age + LID fusion
│   └── static/
│       └── index.html       # Minimal dark audio-studio UI (AudioWorklet WAV capture, Live toggle, dropzone, replay, JSON)
├── scripts/
│   └── eval.py              # Offline evaluation harness (accuracy, ECE calibration bins, p50/p95 latency)
├── samples/
│   └── README.md            # Instructions for optional sample clips (audio files git-ignored)
├── tests/
│   ├── test_analyze.py            # Contract, accuracy, latency (<500ms), tone/fan rejection, forensic & .opus tests
│   ├── test_audio_and_privacy.py  # Resampling, ffmpeg pipe, >1MB zero-disk-write, 25MB limit, security & DoS tests
│   ├── test_eval.py               # Offline eval harness & ECE calibration tests
│   └── test_websocket.py          # In-RAM WS /ws/analyze progressive updates, 48kHz resampling, origin & JSON checks
├── .gitignore               # Ignores venv, caches, and sample audio (samples/*.wav, samples/*.opus via samples/*, keeping samples/README.md)
├── .dockerignore            # Excludes .git, venv, plan.md, and sample audio files from Docker context
├── Dockerfile               # python:3.12-slim + ffmpeg + layer-cached public ONNX weights
├── docker-compose.yml       # Service definition with model_cache volume on port 8000
├── requirements.txt         # Pinned runtime & test dependencies (incl. python-multipart==0.0.20)
├── README.md                # Project overview, API summary, benchmarks, and quickstart commands
├── plan.md                  # Phased engineering & optimization plan
└── DOCUMENTATION.md         # Full technical documentation (this file)
```

---

## 3. System Architecture & Request Lifecycle

```text
Client (Studio UI AudioWorklet 48kHz / Live WS / Dropzone / REST API)
   │
   ├──► POST /analyze (multipart/form-data or raw audio/*, <= 25 MB)
   │       • _read_audio_bytes_in_memory() streams chunks into _InMemoryFile (bytearray)
   │       • Bypasses Starlette UploadFile & SpooledTemporaryFile (0 disk writes)
   │       • Prioritizes field name "audio"; rejects > 25 MB mid-stream with HTTP 413
   │       • asyncio.to_thread(load_audio) -> soundfile (BytesIO) or ffmpeg pipe:0 -> pipe:1 (-t 15)
   │
   └──► WS /ws/analyze (optional {"type":"init","sample_rate":48000} + binary Int16 PCM + {"type":"stop"})
           • Same-origin validation when Origin header is present (1008 on cross-origin)
           • Bounded 10-second float32 sliding ring buffer in RAM (~640 KB, 25 MB stream cap)
           • Progressive non-blocking asyncio.to_thread inference every ~1.0s (>= 0.8s buffered)
           │
           ▼
_run_pipeline_on_waveform(wave, sr)  [app/main.py -> app/audio.py + app/inference.py]
   │  1. Signal checks: duration >= 0.5s, 4k–192kHz SR bounds, RMS/peak, narrowband tone detector, clipping, SNR
   │  2. Silero VAD ONNX (~30 ms, 1 thread): rejects pure tones, fan hum, silence (< 0.45s speech)
   │  3. Foreground Target Isolation: filters distant chatter (< 0.15 * p85 RMS) & outlier spikes
   │  4. Forensic Acoustics (~1 ms): 2.5–8.5 Hz syllabic modulation, batch-FFT sub-harmonic F0, HNR, 50/60Hz ENF
   │  5. Gentle STFT Wiener denoising (~10 ms) ONLY when heavily noisy (SNR < 13 dB)
   │  6. Predictor.predict() (ThreadPoolExecutor, 2 parallel branches):
   │       ├── Branch A: w2v2-L-robust-6-ft-age-gender (MatMul-INT8 ONNX) + F0/HNR corroboration
   │       └── Branch B: Whisper-tiny (MatMul-INT8 ONNX) + Indic-LID (INT8 ONNX Stage-2) + margin gating
   ▼
Response + Scrubbing  [app/main.py]
   │  • Deletes transient raw/waveform/ring buffers immediately in finally
   │  • Logs non-PII stage timings & forensic telemetry; attaches Server-Timing + security headers
   └── Returns AnalyzeResponse (HTTP 200) or StreamAnalyzeResponse (WS JSON)
```

---

## 4. API Reference

### `GET /`
Serves the self-contained dark audio studio web interface (`app/static/index.html`) with a strict `Content-Security-Policy` (`default-src 'self'`, `script-src 'self' 'unsafe-inline' blob:`, `worker-src 'self' blob:`, `connect-src 'self' ws: wss:`, `media-src 'self' blob:`, `frame-ancestors 'none'`).

### `GET /healthz`
Liveness/readiness probe used by Docker `HEALTHCHECK`.
```json
{ "ok": true }
```

### `POST /analyze`
Accepts `multipart/form-data` with field `audio` (or raw `audio/*` / `application/octet-stream` body) up to `25 MB` (`26,214,400` bytes).

#### Response Schema (`AnalyzeResponse`, `app/models.py`)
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
- **Allowed values:**
  - `gender.prediction`: `"male" | "female" | "unknown"`
  - `age_bracket.prediction`: `"18-30" | "31-45" | "46-60" | "60+" | "unknown"`
  - `language.prediction`: ISO 639-1 code (e.g., `"en"`, `"ml"`, `"hi"`, `"ta"`, `"es"`, `"fr"`) or `"unknown"`
  - `confidence`: float in `[0.0, 1.0]`
  - `audio_quality`: `"good" | "degraded" | "insufficient"`
- **Error Resilience:** Empty, truncated, corrupt, unsupported-sample-rate, or non-audio payloads return HTTP `200` with `audio_quality: "insufficient"` and `"unknown"` (`0.0`) attributes rather than HTTP `500`. Payloads exceeding `25 MB` return HTTP `413`.
- **Observability Headers:** Every `/analyze` response includes a `Server-Timing` header breaking down `decode`, `quality`, `vad`, `denoise`, `gender_age`, `language`, and `total` durations in milliseconds.

### `WS /ws/analyze`
In-RAM real-time streaming WebSocket endpoint for live microphone/audio chunk analysis.
- **Origin Guard:** Rejects cross-origin browser connections (`1008`) when an `Origin` header mismatches `Host` (allowing `localhost`/`127.0.0.1` aliases).
- **Client -> Server Protocol:**
  - Optional JSON text handshake: `{"type": "init", "sample_rate": 48000}` (valid range `8000–96000 Hz`, defaults to `16000`). Non-dict/malformed JSON frames are safely ignored.
  - Binary audio frames: little-endian `int16` mono PCM chunks resampled if needed and appended to a bounded 10-second `float32` ring buffer in RAM (`25 MB` total stream limit; closes with `1009` if exceeded).
  - Finalize frame: JSON text `{"type": "stop"}` awaits any active background inference task, runs one final inference pass (`is_final: true`), sends the final payload, and closes with `1000`.
- **Server -> Client Schema (`StreamAnalyzeResponse`):** Extends `AnalyzeResponse` with `is_final: bool` and `buffered_ms: int`, emitted every `~1.0 s` once `>= 0.8 s` of audio is buffered without queuing overlapping runs.

---

## 5. Privacy & Security Controls

FastAPI/Starlette's default `UploadFile` (`request.form()`) relies on `SpooledTemporaryFile(max_size=1_048_576)`, which silently spills any upload larger than **1 MB** to temporary disk storage (`/tmp` or `%TEMP%`).

This service eliminates disk persistence and hardens input handling at every layer:
1. **Zero-Disk Multipart & WebSocket Ingestion (`app/main.py`):** `_read_audio_bytes_in_memory()` streams `request.stream()` directly into `python-multipart` (`0.0.20`, CVE-2024-53981 patched) using custom `_InMemoryFile` (`bytearray`) and `_InMemoryField` sinks, prioritizing the `"audio"` field so preceding file fields cannot shadow it. WebSocket chunks live strictly in a bounded 10s `float32` array in RAM.
2. **Streaming Size Enforcement:** HTTP uploads and WebSocket streams larger than `25 MB` abort mid-stream (`HTTP 413` / `WS 1009`).
3. **In-Memory Decoding & DoS Bounds (`app/audio.py`):**
   - `soundfile.SoundFile(io.BytesIO(raw))` decodes uncompressed/container formats (`WAV`, `FLAC`, `OGG`, `.opus` in Ogg) directly from memory.
   - `ffmpeg` subprocess runs strictly with `pipe:0` (stdin) and `pipe:1` (stdout), `-t 15` duration cap, and a `10 s` timeout.
   - Sample rates outside `4000–192000 Hz` raise `AudioDecodeError`; coprime polyphase ratios (`> 512`) fall back to bounded FFT resampling capped at `MAX_DECODE_SECONDS * target_sr`, preventing sample-rate OOM/CPU bombs.
4. **Archive & HTTP Hardening (`app/inference.py`, `app/main.py`, `app/static/index.html`):**
   - Zip extraction in `ensure_age_gender_model()` validates canonical target paths (`base_real`) against Zip-Slip traversal.
   - All HTTP responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`; `GET /` adds a strict `Content-Security-Policy`; and `app/static/index.html` renders all dynamic values exclusively via `.textContent` (no untrusted `innerHTML`).
5. **Immediate Scrubbing & Non-PII Logs:** Buffers (`raw`, `wave`, `snapshot`, `ring_buf`) are explicitly cleared/deleted in `finally`; logs emit only random UUID `contact_id`, millisecond stage timings, acoustic summary scalars (`f0_hz`, `hnr_db`, `syll`, `enf_hz`), and prediction labels.

---

## 6. Audio Pipeline & Forensic Quality Gating (`app/audio.py`)

1. **Decoding & Resampling:** Magic-byte sniffing (`RIFF`, `RF64`, `fLaC`, `OggS`, `FORM`) routes directly to `soundfile` or `ffmpeg`, caps decoded length at `MAX_DECODE_SECONDS = 15`, downmixes to mono `float32`, sanitizes `NaN`/`Inf`, and resamples via polyphase FIR to `16,000 Hz`.
2. **Signal & Non-Speech Gates (`analyze_and_prepare`):**
   - Rejects clips `< 0.5 s`, near-zero energy (`RMS < 1e-4` or `peak < 5e-4`), severe clipping (`> 5%` samples `>= 0.99`), or unintelligible stationary noise (`p20 > 0.003` and `SNR < 6 dB`).
   - **Narrowband Tone Detector:** Rejects pure/modulated tones and whistles where `>= 70%` of FFT energy concentrates in 5 adjacent frequency bins.
   - **Silero VAD ONNX (`silero_vad.onnx`, 2.2 MB):** Rejects fan noise, room hum, clicks, and music lacking `>= 0.45 s` of neural speech activity (`probs >= 0.40`).
   - **Syllabic Cadence & Harmonic Gate:** Requires either `voiced_ratio >= 0.08` or `2.5–8.5 Hz` amplitude modulation `syll_ratio >= 0.10`.
3. **Foreground Target Isolation (`_extract_vad_speech`):**
   - Filters out distant background chatter (`< 0.15 * p85` active RMS) and extreme impulsive spikes (`> 4x` median RMS) when multi-speaker energy is detected, while preserving full contiguous `5.0 s` windows on clean single-speaker clips.
4. **Forensic Acoustics (`extract_forensic_acoustics`, `detect_enf_grid`, `~1 ms`):**
   - Batch-FFT autocorrelation with `2x`/`3x` sub-harmonic checking extracts true fundamental pitch (`f0_med`, `75–320 Hz`) without octave doubling, plus `hnr_db`, `voiced_ratio`, `syll_ratio`, and pre-emphasized `centroid_hz`.
   - Decimated `1600 Hz` FFT inspects `50 Hz` vs `60 Hz` mains electrical hum (`enf_hz`) for passive scene telemetry.
5. **Conditional Gentle Denoising (`denoise_speech`):**
   - Only when `SNR < 13.0 dB` (heavily noisy calls), applies an STFT Wiener spectral-floor filter (`1.0x` noise PSD, `0.20` floor) so mild room noise does not distort age formants.

---

## 7. Inference Models, Calibration & Threading (`app/inference.py`)

All models run via `onnxruntime` on CPU (`CPUExecutionProvider`) with `session.intra_op.allow_spinning = "0"` to prevent OpenMP busy-wait thread contention inside Docker/Linux containers. Public weights are auto-cached (or pre-baked in Docker) under `MODEL_CACHE_DIR`:

| Component | Source Model | Format & Size | Role |
| :--- | :--- | :--- | :--- |
| **VAD** | `snakers4/silero-vad` | FP32 ONNX (`2.2 MB`) | Speech presence & foreground timestamping |
| **Gender + Age** | `audeering/wav2vec2-large-robust-6-ft-age-gender` | `MatMul`-INT8 ONNX (`129 MB`) | Joint gender logits + continuous age regression |
| **Global LID** | `onnx-community/whisper-tiny` | `MatMul`-INT8 Encoder (`~18 MB`) + INT8 Decoder (`30 MB`) | 99-language multilingual & noisy speech LID + `<|nocaptions|>` |
| **Indic LID Refiner** | `altslate/indic-spoken-lid-small` | INT8 ONNX (`23 MB`) | High-accuracy 13 Indian languages (incl. Odia `or`) + `en` |

### Calibration & Abstention Rules
- **Gender (`_map_gender`):** Softmax over `[female, male, child]` (abstaining if `p_child > 0.60`), `0.85x` confidence attenuation when `degraded`, cross-modal `F0` pitch conflict attenuation (`0.65x` when moderate `< 0.90` prediction contradicts clear voiced `F0`), and final `0.55` confidence floor.
- **Age Bracket (`_map_age_to_bracket`):** Maps continuous age (`0–100`) to brackets using Gaussian CDF integration (`σ = 7.5` years). Abstains to `"unknown"` (`0.0`) whenever `audio_quality == "degraded"` (noise shifts `w2v2` age +10–21 years older), `voiced_ratio < 0.12`, `hnr_db < -3.0`, or calibrated confidence `< 0.58`.
- **Language (`_predict_language`):**
  - Trusts Whisper-tiny directly when highly confident (`>= 0.65` non-Indic global, `>= 0.75` Indic, `>= 0.85` English, `margin >= 0.20`, `nocap <= 0.45`).
  - Otherwise runs `indic-spoken-lid-small` (`~25 ms`) to resolve Malayalam and other Indian languages (`>= 0.55` confidence, `>= 0.15` margin).
  - Enforces final confidence floor (`0.50` good / `0.62` degraded) and top-1 vs. top-2 margin (`>= 0.15`).

---

## 8. Studio Web UI (`app/static/index.html`)

- **Zero External Assets:** Pure HTML, CSS, and vanilla JavaScript with dark matte audio-studio styling.
- **Off-Main-Thread Mic Recording (`AudioWorkletNode`):**
  - Uses an inline `Blob`-URL `AudioWorkletProcessor` (`pcm-capture-processor`) to capture mono-averaged float32 audio on the browser's dedicated audio rendering thread (avoiding main-thread `ScriptProcessorNode` dropouts/clicks) and encodes native-rate PCM16 WAV (`encodeWavNative`) for server-side polyphase anti-aliased resampling.
  - Requests `{ echoCancellation: { ideal: false }, noiseSuppression: { ideal: false }, autoGainControl: { ideal: false }, channelCount: { ideal: 1 } }` so WebRTC voice-call DSP does not muffle vocal harmonics.
  - Falls back to `MediaRecorder` (`128 kbps`) if `AudioWorklet` is unavailable.
- **Live Streaming Toggle:** A compact **Live** switch inside the **Mic Capture** card streams `~250 ms` `Int16` PCM batches over `WS /ws/analyze` (`init` -> binary chunks -> `stop`), smoothly updating prediction cards and bars every `~1 s` without resetting to `0%`, while keeping the full recording in RAM for the replay player.
- **Clean State Resets & Display:** Starting a new mic recording (with or without Live mode) immediately clears the previous replay preview (`clearReplayPreview()`), uploaded file badge (`fileChip`), and stale results; dropping a file resets the recording timer; displays full language names (`English`, `Malayalam`, `Hindi`, etc.), animated confidence bars, quality status dot, scrubbable audio replay bar, and expandable **Raw JSON Response** viewer with copy button.

---

## 9. Offline Evaluation Harness (`scripts/eval.py`)

`scripts/eval.py` benchmarks the in-RAM pipeline directly against labeled audio folders (`labels.csv`, `manifest.csv`, Mozilla Common Voice `validated.tsv`, or filename-inferred labels):

```bash
python scripts/eval.py --data-dir samples
python scripts/eval.py --data-dir /path/to/clips --manifest /path/to/validated.tsv --limit 200 --json
```

Outputs:
- Audio quality distribution (`good`, `degraded`, `insufficient`)
- Warm latency percentiles (`mean`, `p50`, `p95`, `max` in milliseconds)
- Per-attribute `coverage`, overall and predicted accuracy, and **Expected Calibration Error (`ECE`)** across 5 confidence reliability bins (`0.0–1.0`).

---

## 10. Configuration & Deployment

### Environment Variables
| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_CACHE_DIR` | `~/.cache/caller-attribute-inference` (`/app/.model_cache` in Docker) | Directory storing downloaded/quantized ONNX weights |
| `ENABLE_LANGUAGE` | `true` | Enable parallel Language ID (`false` runs Gender + Age only) |

### Running Locally
```bash
python -m venv venv
# Windows: .\venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Running via Docker Compose
```bash
docker compose up --build
```
- `Dockerfile` pre-fetches and `MatMul`-INT8 quantizes all public ONNX models in separate cacheable layers before copying `scripts/`, `tests/`, `samples/`, and `app/static/`, so code/UI/test edits rebuild in a few seconds.
- Open `http://localhost:8000` in a browser for the Studio UI, or send audio to `POST http://localhost:8000/analyze` / `WS ws://localhost:8000/ws/analyze`.

---

## 11. Verification & Measured Benchmarks

### Automated Test Suite
- **Local (with `samples/` populated): `29/29 passed`** (`tests/test_analyze.py`, `tests/test_audio_and_privacy.py`, `tests/test_eval.py`, `tests/test_websocket.py`).
- **Docker Clean-Clone (only `samples/README.md` present): `17 passed, 12 skipped, 0 failed`** (`docker compose exec -T api pytest -v`).
- **Coverage:**
  - Contract, `Server-Timing` headers, HTTP security headers & CSP, clean & `.opus` multilingual predictions (`en`, `ml`), degraded `noisy_clip` & `0 dB` fan-noise age abstention, weak-confidence abstention (`< 0.58`), cross-modal `F0` gender conflict, foreground chatter isolation, and `50/60 Hz` ENF detection.
  - Non-speech & security resilience: silence, pure tones, modulated fan noise, corrupt/empty uploads, crafted `800 Hz` / `44101 Hz` sample-rate DoS guards, multipart `"audio"` field priority, `> 2 MB` zero-disk-write verification (`SpooledTemporaryFile` forbidden), and `> 25 MB` HTTP `413`.
  - WebSocket streaming: progressive `is_final=False` -> `is_final=True` updates, `48 kHz` resampling with zero temp disk writes, malformed/non-dict JSON resilience, and cross-origin rejection (`1008`).

### Live Benchmarks Inside Docker (`http://127.0.0.1:8000`)
| Endpoint / Clip | Predicted Attributes | Quality | `processing_ms` |
| :--- | :--- | :--- | :--- |
| `POST /analyze` · `samples/male_clean.wav` (`en`) | `male (0.99)`, `31-45 (0.625)`, `en (0.99)` | `good` | `382–431 ms` |
| `POST /analyze` · `samples/female_clean.wav` (`en`) | `female (0.845)`, `31-45 (0.677)`, `en (0.99)` | `good` | `380 ms` |
| `POST /analyze` · `samples/noisy_clip.wav` (`en`) | `male (0.743)`, `unknown (0.0)`, `en (0.842)` | `degraded` | `435 ms` |
| `POST /analyze` · Malayalam (`ml` `.opus` / speech) | `female (0.980)`, `18-30 (0.679)`, `ml (0.944)` | `good` | `438 ms` |
| `POST /analyze` · Hindi (`hi`) | `female (0.965)`, `18-30 (0.711)`, `hi (0.813)` | `good` | `385 ms` |
| `POST /analyze` · Tamil (`ta`) | `female (0.941)`, `unknown (0.0)`, `ta (0.983)` | `good` | `405 ms` |
| `POST /analyze` · Telugu (`te`) | `female (0.988)`, `31-45 (0.585)`, `te (0.923)` | `good` | `394 ms` |
| `POST /analyze` · Kannada (`kn`) | `female (0.955)`, `18-30 (0.662)`, `kn (0.968)` | `good` | `417 ms` |
| `POST /analyze` · Spanish (`es`) | `female (0.984)`, `18-30 (0.607)`, `es (0.906)` | `good` | `391 ms` |
| `POST /analyze` · French (`fr`) | `female (0.981)`, `18-30 (0.970)`, `fr (0.984)` | `good` | `411 ms` |
| `WS /ws/analyze` · `PTT-20261206-WA0000.opus` (`ml`) | Progressive `1.5s -> 3.6s -> 4.8s -> final=True`: `female`, `18-30`, `ml (0.945)` | `good` | `382 ms` (final) |

---

## 12. Known Limitations & Future Extensions

- **Age Regression MAE:** `w2v2-L-robust-6-ft-age-gender` carries an inherent ~7.5-year MAE and can vary across room acoustics and accents; borderline predictions (`< 0.58`) or `degraded` clips intentionally abstain to `"unknown"`.
- **Regional Accent Classification:** Deferred to preserve the `< 500 ms` CPU latency budget; can be added as an optional conditional classifier (e.g., `CommonAccent` ECAPA-TDNN ONNX when `language == "en"`).
