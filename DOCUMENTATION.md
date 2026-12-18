# Caller Attribute Inference — Project Documentation

## 1. Overview

**Caller Attribute Inference** is a low-latency, privacy-preserving voice analytics service built with FastAPI and ONNX Runtime on CPU. Given raw caller audio (live microphone recording or uploaded file), it estimates:

- **Gender:** `male` | `female` | `unknown`
- **Age Bracket:** `18-30` | `31-45` | `46-60` | `60+` | `unknown`
- **Language:** ISO 639-1 language code (`en`, `ml`, `hi`, `ta`, `te`, `kn`, `bn`, `mr`, `gu`, `pa`, `ur`, `or`, `es`, `fr`, `de`, `ar`, `zh`, `ja`, `pt`, `ru`, ...) | `unknown`
- **Audio Quality:** `good` | `degraded` | `insufficient`

### Core Design Pillars
1. **Strict In-RAM Privacy (Zero Disk Persistence):** Raw audio bytes, decoded waveforms, and resampled buffers live exclusively in RAM for the duration of the HTTP request and are deleted immediately after inference. Zero temporary files are ever written to disk, even for multi-megabyte uploads up to **25 MB**.
2. **Sub-500 ms CPU Latency:** `MatMul`-only INT8 ONNX quantization combined with thread-split parallel execution and `session.intra_op.allow_spinning=0` keeps 5-second speech analysis under **500 ms** on CPU without requiring a GPU or PyTorch runtime.
3. **Forensic Reliability & Honest Abstention:** Multi-layer acoustic validation (Silero VAD, narrowband tone detection, `2.5–8.5 Hz` syllabic cadence, sub-harmonic `F0` pitch corroboration, and calibrated confidence/margin floors) prevents hallucinations on fan noise, tones, or ambiguous speech.

---

## 2. Repository Structure

```text
voice-attribute-assessment-main/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, zero-spooling multipart RAM parser, /analyze, /healthz, /
│   ├── models.py            # Pydantic response contract (Attribute, AnalyzeResponse)
│   ├── audio.py             # In-RAM decoding, Silero VAD, foreground isolation, forensic acoustics, denoising
│   ├── inference.py         # ONNX Runtime sessions, MatMul-INT8 caching, parallel Gender/Age + LID fusion
│   └── static/
│       └── index.html       # Minimal dark audio-studio UI (AudioWorklet WAV capture, dropzone, replay, JSON)
├── samples/                 # Sample WAV clips for local & automated testing
├── tests/
│   ├── test_analyze.py            # Contract, accuracy, latency (<500ms), tone/fan rejection, forensic tests
│   └── test_audio_and_privacy.py  # Resampling, ffmpeg pipe fallback, >1MB zero-disk-write & 25MB limit tests
├── Dockerfile               # python:3.12-slim + ffmpeg + cached public ONNX weights
├── docker-compose.yml       # Service definition with model_cache volume on port 8000
├── requirements.txt         # Pinned runtime & test dependencies
├── README.md                # Assessment prompt & implementation summary
├── plan.md                  # Phased engineering & optimization plan
└── DOCUMENTATION.md         # Full technical documentation (this file)
```

---

## 3. System Architecture & Request Lifecycle

```text
Client (Studio UI 48kHz WAV / Dropzone / REST API)
   │
   ▼  POST /analyze (multipart/form-data or raw audio/*, <= 25 MB)
_read_audio_bytes_in_memory()  [app/main.py]
   │  • Streams chunks via python-multipart FormParser -> _InMemoryFile (bytearray)
   │  • Bypasses Starlette UploadFile & SpooledTemporaryFile (0 disk writes)
   ▼
load_audio()  [app/audio.py]
   │  • Magic-byte sniff: WAV/FLAC/OGG -> soundfile (io.BytesIO, capped at 15s)
   │  • Compressed (WebM/Opus, MP3, M4A) -> ffmpeg pipe:0 -> pipe:1 (f32le 16kHz mono)
   │  • Polyphase FIR anti-aliased resampling (scipy.signal.resample_poly) -> 16 kHz
   ▼
analyze_and_prepare()  [app/audio.py]
   │  1. Signal checks: duration >= 0.5s, RMS/peak, narrowband tone detector, clipping, p90/p20 SNR
   │  2. Silero VAD ONNX (~30 ms, 1 thread): rejects pure tones, fan hum, silence (< 0.45s speech)
   │  3. Foreground Target Isolation: filters distant chatter (< 0.15 * p85 RMS) & outlier spikes
   │  4. Forensic Acoustics (~1 ms): 2.5-8.5 Hz syllabic modulation, batch-FFT sub-harmonic F0, HNR, 50/60Hz ENF
   │  5. Gentle STFT Wiener denoising (~10 ms) ONLY when heavily noisy (SNR < 13 dB)
   ▼
Predictor.predict()  [app/inference.py]  (ThreadPoolExecutor, 2 parallel branches)
   ├── Branch A: w2v2-L-robust-6-ft-age-gender (MatMul-INT8 ONNX)
   │      • Cross-modal F0 gender corroboration + harmonic/quality age abstention
   └── Branch B: Whisper-tiny (MatMul-INT8 ONNX) + Indic-LID (INT8 ONNX Stage-2)
          • Global + Indian language fusion + <|nocaptions|> & top1-top2 margin gating
   ▼
Response + Scrubbing  [app/main.py]
   │  • Deletes transient raw/waveform buffers immediately
   │  • Logs non-PII stage timings & forensic telemetry; attaches Server-Timing header
   └── Returns AnalyzeResponse JSON (HTTP 200; or HTTP 413 if > 25 MB)
```

---

## 4. API Reference

### `GET /`
Serves the self-contained dark audio studio web interface (`app/static/index.html`).

### `GET /healthz`
Liveness/readiness probe used by Docker `HEALTHCHECK`.
```json
{ "ok": true }
```

### `WS /ws/analyze`
In-RAM real-time streaming WebSocket endpoint for live microphone/audio chunk analysis.
- **Client Handshake:** Optional JSON text frame `{"type": "init", "sample_rate": 48000}` (defaults to `16000`).
- **Audio Frames:** Binary little-endian `int16` mono PCM chunks accumulated strictly in a bounded 10-second `float32` ring buffer in RAM (`25 MB` stream cap).
- **Stop Frame:** JSON text `{"type": "stop"}` triggers one final inference pass (`is_final: true`) and closes cleanly (`1000`).
- **Server Updates:** Emits `StreamAnalyzeResponse` (`AnalyzeResponse` + `is_final` and `buffered_ms`) every `~1.0 s` via non-blocking `asyncio.to_thread` execution.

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
- **Error Resilience:** Empty, truncated, corrupt, or non-audio payloads return HTTP `200` with `audio_quality: "insufficient"` and `"unknown"` (`0.0`) attributes rather than HTTP `500`. Payloads exceeding `25 MB` return HTTP `413`.
- **Observability Headers:** Every `/analyze` response includes a `Server-Timing` header breaking down `decode`, `quality`, `vad`, `denoise`, `gender_age`, `language`, and `total` durations in milliseconds.

---

## 5. In-RAM Privacy Design (Zero Disk Persistence)

FastAPI/Starlette's default `UploadFile` (`request.form()`) relies on `SpooledTemporaryFile(max_size=1_048_576)`, which silently spills any upload larger than **1 MB** to temporary disk storage (`/tmp` or `%TEMP%`).

This project eliminates disk persistence at every layer:
1. **Custom In-Memory Multipart Parser (`app/main.py`):** `_read_audio_bytes_in_memory()` streams `request.stream()` directly into `python-multipart`'s `FormParser` using custom `_InMemoryFile` (`bytearray`) and `_InMemoryField` sinks. No `UploadFile` or `SpooledTemporaryFile` is ever created.
2. **Streaming Size Enforcement:** Uploads larger than `25 MB` abort mid-stream with HTTP `413` before allocating excess memory.
3. **In-Memory Decoding (`app/audio.py`):**
   - `soundfile.SoundFile(io.BytesIO(raw))` decodes uncompressed/container formats (`WAV`, `FLAC`, `OGG`) directly from virtual memory.
   - `ffmpeg` subprocess runs strictly with `pipe:0` (stdin) and `pipe:1` (stdout) (`-f f32le -ac 1 -ar 16000`), never touching temporary files.
4. **Immediate Scrubbing & Redacted Telemetry:** Buffers (`raw`, `wave`, `speech_wave`) are explicitly cleared/deleted in `finally`, and logs record only `contact_id`, millisecond stage timings, acoustic summary scalars (`f0_hz`, `hnr_db`, `syll`, `enf_hz`), and prediction labels.

Verified by `tests/test_audio_and_privacy.py::test_over_1mb_multipart_upload_never_touches_disk`, which monkeypatches `tempfile.SpooledTemporaryFile` to fail if called and asserts zero files are created in `tempfile.gettempdir()` during a `> 2 MB` multipart upload.

---

## 6. Audio Pipeline & Forensic Quality Gating (`app/audio.py`)

1. **Decoding & Resampling:**
   - Sniffs magic bytes (`RIFF`, `RF64`, `fLaC`, `OggS`, `FORM`) to route directly to `soundfile` or `ffmpeg` without wasted trial overhead.
   - Caps decoded length at `MAX_DECODE_SECONDS = 15` to bound latency on large recordings.
   - Downmixes multi-channel audio to mono `float32`, sanitizes non-finite values, and resamples via polyphase FIR (`scipy.signal.resample_poly`) to `16,000 Hz`.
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
- **Controls & Display:** 32-bar Web Audio frequency visualizer, tabular `MM:SS.d` timer, drag-and-drop file bay (`<= 25 MB`), integrated audio replay & seek bar, automatic state reset when switching between file upload and live mic, full language name display (`English`, `Malayalam`, `Hindi`, etc.), animated confidence bars, quality status dot, and expandable **Raw JSON Response** viewer with copy button.

---

## 9. Configuration & Deployment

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
- `Dockerfile` pre-fetches and `MatMul`-INT8 quantizes all public ONNX models in separate cacheable layers before copying `app/static`, so subsequent UI edits rebuild in seconds.
- Open `http://localhost:8000` in a browser for the Studio UI, or send audio to `POST http://localhost:8000/analyze`.

---

## 10. Verification & Measured Benchmarks

### Automated Test Suite (`pytest -v` — 20/20 Passing Locally & Inside Docker)
- **Contract, Predictions & Calibration:** Clean male/female predictions, `Server-Timing` headers, silent `insufficient` gating, degraded `noisy_clip` & `0dB_fan` age abstention, weak-confidence boundary abstention (`< 0.58`), cross-modal `F0` gender conflict test, foreground isolation with distant chatter, and `50/60 Hz` ENF detection.
- **Non-Speech & Failure Resilience:** Pure tones, modulated fan noise, empty bytes, and garbage payloads all return HTTP `200` with `audio_quality: "insufficient"` and `"unknown"` (`0.0`).
- **Privacy & Limits:** `> 2 MB` multipart upload verified to never invoke `SpooledTemporaryFile` and create zero files in `tempfile.gettempdir()`; `> 25 MB` upload rejected with HTTP `413`.
- **Latency:** Warm 5-second WAV, 5.7-second WebM/Opus, and voice-changer echo clips all verified `< 500 ms`.

### Live HTTP Benchmarks Inside Docker (`http://127.0.0.1:8000/analyze`)
| Clip / Language | Predicted Attributes | Quality | `processing_ms` |
| :--- | :--- | :--- | :--- |
| `samples/male_clean.wav` (`en`) | `male (0.99)`, `31-45 (0.625)`, `en (0.99)` | `good` | `431 ms` |
| `samples/female_clean.wav` (`en`) | `female (0.845)`, `31-45 (0.677)`, `en (0.99)` | `good` | `380 ms` |
| `samples/noisy_clip.wav` (`en`) | `male (0.743)`, `unknown (0.0)`, `en (0.842)` | `degraded` | `435 ms` |
| Malayalam (`ml`) | `female (0.941)`, `18-30 (0.729)`, `ml (0.958)` | `good` | `438 ms` |
| Hindi (`hi`) | `female (0.965)`, `18-30 (0.711)`, `hi (0.813)` | `good` | `385 ms` |
| Tamil (`ta`) | `female (0.941)`, `unknown (0.0)`, `ta (0.983)` | `good` | `405 ms` |
| Telugu (`te`) | `female (0.988)`, `31-45 (0.585)`, `te (0.923)` | `good` | `394 ms` |
| Kannada (`kn`) | `female (0.955)`, `18-30 (0.662)`, `kn (0.968)` | `good` | `417 ms` |
| Spanish (`es`) | `female (0.984)`, `18-30 (0.607)`, `es (0.906)` | `good` | `391 ms` |
| French (`fr`) | `female (0.981)`, `18-30 (0.970)`, `fr (0.984)` | `good` | `411 ms` |

---

## 11. Known Limitations & Future Extensions

- **Age Regression MAE:** `w2v2-L-robust-6-ft-age-gender` carries an inherent ~7.5-year MAE and can vary across room acoustics and accents; borderline predictions (`< 0.58`) or `degraded` clips intentionally abstain to `"unknown"`.
- **Regional Accent Classification:** Deferred to preserve the `< 500 ms` CPU latency budget; can be added as an optional conditional classifier (e.g., `CommonAccent` ECAPA-TDNN ONNX when `language == "en"`).
- **Streaming & Evaluation Harness:** Future extensions include a WebSocket streaming endpoint (`WS /ws/analyze`) for progressive turn-level updates and a batch evaluation harness (`scripts/eval.py`) for Common Voice macro-F1 / ECE benchmarking.
