# Project Plan — Caller Attribute Inference (`voice-attribute-assessment`)

## 1. Executive Summary & Goals

Build a low-latency, privacy-preserving voice attribute inference service that estimates caller attributes from raw audio alone and exposes both a REST API (`POST /analyze`) and a minimal browser UI (`GET /`).

### Target Attributes
1. **Gender** *(Core)*: `male | female | unknown`
2. **Age Bracket** *(Core)*: `18-30 | 31-45 | 46-60 | 60+ | unknown`
3. **Language** *(Conditional / Parallel within budget)*: ISO language code (e.g., `en | hi | es | ... | unknown`), run in parallel with Gender+Age only if combined end-to-end latency stays `< 500 ms` on a 5-second chunk.
4. **Accent** *(Deferred / Future Note)*: Regional accent classification (e.g., `en-IN` vs `en-US`) is noted for future work and excluded from the initial build to protect the `< 500 ms` CPU budget.

### Non-Negotiable Constraints (from `README.md` & Project Requirements)
- **Strict In-RAM Privacy (Zero Disk Persistence):** Audio bytes must live *only* in RAM for the lifetime of the request and never touch disk (no temp files, no `SpooledTemporaryFile` rollover, no disk-backed decoding, no audio logging). Supports uploads up to **25 MB** in RAM.
- **Latency:** `< 500 ms` end-to-end inference on a 5-second audio chunk on CPU.
- **Real-World Robustness:** Handle noisy/degraded calls, browser codecs (`webm/opus`, `mp3`, `wav`, `ogg`, `m4a`), and malformed inputs gracefully via `audio_quality` (`good | degraded | insufficient`) rather than HTTP 500s.
- **Portability:** Works cleanly via `docker compose up` using only public model weights.

---

## 2. Current Repository Audit

| Component | File(s) | Current Status | Key Findings & Gaps |
| :--- | :--- | :--- | :--- |
| **API Server** | `app/main.py` | Skeleton | `GET /healthz` works. `POST /analyze` reads `UploadFile`, calls `load_audio` / `assess_quality` / `predictor.predict`, tracks `processing_ms`. Missing `try/except` error handling (bad audio causes HTTP 500) and missing `GET /` UI route. |
| **Data Contract** | `app/models.py` | Defined | `Attribute(prediction, confidence)` and `AnalyzeResponse(contact_id, gender, age_bracket, language, processing_ms, audio_quality)` match the README contract. Lacks strict `Literal` validation and `[0.0, 1.0]` confidence bounds. |
| **Audio Pipeline** | `app/audio.py` | **Stubbed** | `TARGET_SR = 16000`. `load_audio()` raises `NotImplementedError`. `assess_quality()` always returns `"insufficient"`. |
| **Inference Engine** | `app/inference.py` | **Stubbed** | `Predictor.__init__()` is `pass`. `Predictor.predict()` returns `"unknown"` (`0.0`) for all attributes. |
| **Tests & Samples** | `tests/test_analyze.py`, `samples/` | Partial | `test_healthz` passes; `test_analyze_returns_contract` fails with `NotImplementedError`. `samples/` already contains `sample.wav`, `female_clean.wav`, `male_clean.wav`, `noisy_clip.wav`, and `silent_1s.wav` for local testing. |
| **Dependencies** | `requirements.txt` | Minimal | Only `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `numpy==2.1.3`, `pytest`. No audio decoding or ML packages installed yet. Watch `numpy 2.x` ABI compatibility when adding ML/audio packages. |
| **Containerization** | `Dockerfile`, `docker-compose.yml` | Basic | `python:3.12-slim` with `ffmpeg` installed. No model weight caching volume or build-time weight pre-fetch configured yet. |
| **UI** | *(none)* | **Missing** | No frontend exists yet for live mic recording / file upload. |

---

## 3. Privacy & Zero-Disk-Persistence Architecture (In-RAM Only)

A critical finding in the current skeleton (`app/main.py:30`) is that `audio: UploadFile = File(...)`—and even `audio: bytes = File(...)`—goes through FastAPI/Starlette's `request.form()` (`MultiPartParser`), which internally uses `SpooledTemporaryFile(max_size=1_048_576)`. **Any upload over 1 MB automatically spills to OS temporary disk storage (`/tmp` or `%TEMP%`)**.

To guarantee zero disk persistence end-to-end up to **25 MB**:
1. **True In-Memory Multipart Streaming (`MAX_AUDIO_BYTES = 25 * 1024 * 1024`):**
   - Bypass Starlette's `request.form()` / `SpooledTemporaryFile` completely in `POST /analyze`.
   - Stream `request.stream()` directly through `python-multipart`'s low-level `MultipartParser` callbacks into an in-memory `bytearray` / `io.BytesIO`, enforcing the **25 MB** cap on the fly (returning HTTP `413` immediately if exceeded without ever touching disk or exceeding the memory budget).
   - Keep the exact `multipart/form-data` (`audio` field) contract so `curl -F audio=@...`, `TestClient`, and browser `FormData` work seamlessly.
2. **In-Memory Audio Decoding (`soundfile` + `ffmpeg` pipes, no PyAV):**
   - **Fast path (WAV / FLAC / OGG):** Decode directly from `io.BytesIO(raw)` using `soundfile` (`libsndfile` virtual I/O in RAM).
   - **Compressed / Browser path (`webm/opus`, `mp3`, `m4a`, `aac`):** Fallback to an `ffmpeg` subprocess strictly using **`pipe:0` (stdin) -> `pipe:1` (stdout)** (`-f f32le -ac 1 -ar 16000 pipe:1`), passing no file paths and writing nothing to disk. (`ffmpeg` is already installed in `Dockerfile`; skipping PyAV avoids Cython/libav build issues.)
3. **Explicit Buffer Cleanup & Redacted Logging:**
   - Delete transient raw bytes and decoded waveform arrays (`del raw, wave`) immediately after inference.
   - Never log raw audio bytes, base64 payloads, waveforms, or transcripts—log only `contact_id`, `processing_ms`, `audio_quality`, and predicted labels/confidences.
4. **Documentation:**
   - Document this RAM-only lifecycle explicitly in `README.md` (as noted in `app/main.py:7-8`).

---

## 4. Technical Design by Phase

### Phase 1 — In-RAM Audio Ingestion & Quality Assessment (`app/audio.py` & `app/main.py`)
- **Decoding (`load_audio`):**
  - Accept `raw: bytes`, try decoding via `soundfile.read(io.BytesIO(raw), dtype="float32", always_2d=True)` first.
  - On unsupported format/error, fall back to `ffmpeg -hide_banner -loglevel error -i pipe:0 -vn -ac 1 -ar 16000 -f f32le pipe:1` with `input=raw` in memory (and a strict subprocess timeout).
  - Downmix multi-channel audio to mono (`mean` across channels), cast to `np.float32`, clamp/sanitize NaNs, and resample to `16000 Hz` (`scipy.signal.resample_poly`).
  - Window/cap ultra-long recordings during inference (e.g., evaluate the strongest active speech window up to 10–15s) so 25 MB / multi-minute uploads still run within `< 500 ms`.
- **Quality Assessment (`assess_quality`):**
  - Compute objective signal metrics in RAM:
    - **Duration & Active Speech Ratio:** Energy-based VAD / frame RMS threshold; reject `< 0.5 s` of active speech or pure silence (`silent_1s.wav`) as `"insufficient"`.
    - **RMS Energy & Peak Level:** Flag near-zero amplitude as `"insufficient"`.
    - **Clipping Ratio:** Fraction of samples `|x| >= 0.99`; heavy clipping -> `"degraded"` or `"insufficient"`.
    - **Estimated SNR (Signal-to-Noise Ratio):** Ratio of speech-frame energy (90th percentile) to noise floor (10th–20th percentile). Clean speech -> `"good"`; noisy (`noisy_clip.wav`) -> `"degraded"`; unintelligible -> `"insufficient"`.
- **Graceful API Error Handling (`app/main.py`):**
  - Wrap decoding, quality assessment, and inference in exception handling so corrupt/empty/unsupported uploads return HTTP `200` with `audio_quality="insufficient"` and `"unknown"` predictions instead of crashing with HTTP `500`.

### Phase 2 — Inference Engine: Gender, Age Bracket & Conditional Language (`app/inference.py`)
- **Design Goal:** Prioritize **Gender + Age Bracket** accuracy first while keeping total CPU end-to-end latency **`< 500 ms`** on a 5-second chunk.
- **Step 2A — Core Model (Gender + Age Bracket):**
  - Benchmark `audeering/wav2vec2-large-robust-24-ft-age-gender` (and 6-layer / **ONNX INT8** quantized export via `onnxruntime`) on CPU using `samples/*.wav`.
  - *Why:* Single model yields **both** continuous age (mapped to `18-30 | 31-45 | 46-60 | 60+`) and gender (`female | male`) in one forward pass.
  - If FP32 PyTorch `wav2vec2` exceeds the CPU latency budget, use **ONNX Runtime INT8** quantization (or a lighter 6-layer / acoustic hybrid) to hit well under `< 500 ms`.
- **Step 2B — Conditional Parallel Language Detection:**
  - Benchmark a fast language ID model (e.g., `faster-whisper` `tiny` INT8 `detect_language` or lightweight ONNX LID) running **in parallel** (`ThreadPoolExecutor` / `asyncio.gather`) with Gender+Age.
  - **Gate:** Only enable parallel language detection in the active pipeline if **combined** 5-second chunk end-to-end latency remains **`< 500 ms`** on CPU; otherwise keep `language` as `"unknown"` or document a config toggle (`ENABLE_LANGUAGE=true|false`).
  - **Accent Note:** Accent classification is explicitly deferred as a future extension so the `< 500 ms` CPU budget is preserved.
- **Quality & Confidence Gating:**
  - If `audio_quality == "insufficient"`, skip inference and return `Attribute(prediction="unknown", confidence=0.0)` for all attributes.
  - If `audio_quality == "degraded"`, attenuate confidence and emit `"unknown"` below a calibrated threshold.

### Phase 3 — API Contract Hardening (`app/models.py`, `app/main.py`)
- Tighten Pydantic schema in `app/models.py`:
  - `GenderPrediction = Literal["male", "female", "unknown"]`
  - `AgeBracketPrediction = Literal["18-30", "31-45", "46-60", "60+", "unknown"]`
  - `AudioQuality = Literal["good", "degraded", "insufficient"]`
  - `confidence: float = Field(default=0.0, ge=0.0, le=1.0)`
- Load `Predictor` cleanly during FastAPI `lifespan` startup so weights are warm before the first request.

### Phase 4 — Minimal Frontend UI (`GET /`)
- Serve a clean, dependency-free HTML/CSS/JS single-page app at `GET /` (mounted from `app/static/index.html`):
  - **Mic Recording:** Browser `MediaRecorder` (`audio/webm;codecs=opus` or fallback) with start/stop timer and live level indicator.
  - **File Upload:** Drag-and-drop / file picker supporting `.wav`, `.mp3`, `.webm`, `.ogg`, `.m4a` (up to 25 MB).
  - **Results Panel:** Displays Gender, Age Bracket, and Language with confidence bars, an `audio_quality` status badge (`good` / `degraded` / `insufficient`), `processing_ms`, and `contact_id`.
  - Explicitly note in the UI that audio is analyzed in memory and never stored.

### Phase 5 — Reliability, Ops & Containerization
- **Logging:** Structured Python logging with `contact_id`, `audio_quality`, `processing_ms`, and inferred attribute labels (zero PII/audio).
- **Dependencies (`requirements.txt`):** Pin compatible versions for Python 3.12 + `numpy==2.1.3` (`soundfile`, `scipy`, `onnxruntime`, `transformers` / `torch` / `faster-whisper` as selected from benchmarking — no `pyav`).
- **Docker (`Dockerfile`, `docker-compose.yml`):**
  - Pre-bake or cache public model weights (`HF_HOME` volume / build-time fetch) so `docker compose up` starts fast and deterministically with only public weights.
  - Add container `HEALTHCHECK` hitting `/healthz`.

### Phase 6 — Testing & Verification
- Expand `tests/test_analyze.py` (and add `tests/test_audio.py`, `tests/test_privacy.py`):
  - **Existing samples:** Verify `samples/male_clean.wav`, `samples/female_clean.wav`, `samples/sample.wav` produce expected predictions and `"good"` quality.
  - **Edge cases:** `samples/silent_1s.wav` -> `audio_quality="insufficient"` and `"unknown"` attributes; `samples/noisy_clip.wav` -> `"degraded"` or `"insufficient"`.
  - **Codec matrix:** Test WAV via `soundfile` and MP3 / WebM-Opus via `ffmpeg` `pipe:0` -> `pipe:1` purely in RAM.
  - **Failure & Size Limits:** Empty bytes, truncated headers, random non-audio bytes -> HTTP `200` with `audio_quality="insufficient"` (never HTTP `500`); `> 25 MB` upload -> HTTP `413`.
  - **Privacy (>1 MB Zero-Disk-Write Test):** Upload a `> 1 MB` (e.g., 2–3 MB) valid WAV via `POST /analyze` while monitoring `tempfile.gettempdir()` (and monkeypatching/asserting `SpooledTemporaryFile` is never invoked) to prove zero disk writes occur.
  - **Latency benchmark:** Assert 5-second audio chunk processes in `< 500 ms` on CPU (warm).

### Phase 7 — Bonus Extensions (Post-Core)
- **Real-time Streaming (`WS /ws/analyze`):** Accept binary PCM/WebM chunks over WebSocket into an in-RAM ring buffer and emit progressive JSON attribute estimates.
- **Evaluation Harness (`scripts/eval.py`):** CLI script to run batch evaluation against Mozilla Common Voice (or local labeled clips) and print accuracy, macro-F1, confidence calibration (ECE), and p50/p95 latency.

---

## 5. Step-by-Step Execution Order

1. **Step 1 — In-RAM Multipart Upload + `app/audio.py` + `app/models.py` + Graceful `/analyze`:** *(Done)*
2. **Step 2 — Benchmark & Implement Gender + Age Bracket Inference (`app/inference.py`):** *(Done)*
3. **Step 3 — Benchmark & Wire Parallel Language Detection (if combined < 500 ms):** *(Done — initial Whisper-tiny baseline)*
4. **Step 4 — Minimal Browser UI (`app/static/index.html` + `GET /`):** *(Done)*
5. **Step 5 — Ops, Docker, `README.md` & Full Verification:** *(Done — 13/13 tests passing)*
6. **Step 6 — v2 Production Hardening (Latency <500ms on WebM, VAD Non-Speech Gate, Voice Separation, Global+Indic LID):** *(Planned below)*
7. **Step 7 — Bonus:** `WS /ws/analyze` streaming endpoint and `scripts/eval.py` evaluation harness.

---

## 6. v2 Hardening & Optimization Plan (From Live Mic Testing)

### Observed Issues & Empirical Root Causes
1. **Latency (`703 ms` on 5.7s WebM, `631 ms` on fan noise):**
   - `soundfile` fail-then-`ffmpeg` pipe WebM decode takes **~88–93 ms**.
   - `whisper-tiny` pads every clip to **30 seconds (`3000` frames)**, burning **~348–383 ms** per request regardless of clip length.
   - `w2v2-age-gender` on 5.0s takes **~305 ms** (vs **~225 ms** on a 4.0s active-speech window).
2. **Non-Speech False Positives (Pure Tone -> `male 72%`; Fan Noise -> `good`, `male 97%`, `31-45 68%`):**
   - `assess_quality()` relies on `p90/p20` frame-RMS ratio. Modulated fan airflow or AGC ramp yields `SNR >= 22 dB`, passing as `"good"` with zero speech.
   - `w2v2-age-gender` is forced-choice over `[female, male, child]` and hallucinates gender/age on non-speech.
   - `_predict_language()` sliced only the 99 language IDs, ignoring Whisper's `<|nocaptions|>` token (`50362`, which scored `83.7–93.3%` on fan/silence vs `< 0.6%` on speech).
3. **Heavy Background Noise & Global + Indian Language Coverage:**
   - 0 dB fan noise shifts `w2v2` age older (`31-45` -> `46-60`) and lowers confidence.
   - `whisper-tiny` is slow (`371 ms`), weaker on short/noisy Indian speech, and lacks Odia (`or`).

### Targeted Architecture Changes

1. **Per-Stage Observability (`decode_ms`, `vad_ms`, `quality_ms`, `denoise_ms`, `gender_age_ms`, `language_ms`):**
   - Log full millisecond breakdown per `contact_id` (zero PII) and emit standard `Server-Timing` HTTP response headers so UI/DevTools and logs expose every stage without breaking the `AnalyzeResponse` JSON contract.

2. **Neural VAD + Acoustic Non-Speech Gate (`silero_vad.onnx`, 2.2 MB, ~30 ms CPU):**
   - Run **Silero VAD ONNX** (`snakers4/silero-vad`, 1 CPU thread, ~28–36 ms on 5s) + fast spectral flatness / speech-band (`300–3400 Hz`) energy check (< 1 ms):
     - Empirical check: `male_clean` (`4.26s` speech), `female_clean` (`4.32s`), `noisy_clip` (`4.22s`), `male+0dB_fan` (`4.19s`) vs **pure tone (`0.13s`)**, **modulated tone (`0.13s`)**, **modulated fan (`0.00s`)**, **silence (`0.00s`)**.
   - **Hard Gate:** Require `vad_speech_seconds >= 0.45s` and `speech_band_ratio` above floor; otherwise mark `audio_quality="insufficient"` and return `"unknown"` (`0.0`) for **all** attributes (eliminating tone/fan hallucinations).
   - **VAD-Guided Speech Extraction:** Concatenate/select active speech regions (`probs >= 0.4`) up to `4.0s` so leading/trailing silence or fan hum doesn't dilute inference.

3. **In-RAM Voice Separation / Noise Suppression (for `degraded` / noisy calls):**
   - When `quality == "degraded"` (or SNR `< 22 dB`), apply fast STFT Wiener / spectral-floor denoising (`scipy.signal.stft`/`istft`, **~17 ms** on 5s, preserving formants with `0.08` spectral floor) — verified to restore `male+0dB_fan` age `46-60 -> 31-45` and raise noisy confidence without touching clean `"good"` clips (`0 ms` overhead on clean speech).
   - Also benchmark lightweight neural speech enhancement ONNX (e.g., `NSNet2` / `GTCRN`) during Step 6A to verify whether neural separation improves heavy non-stationary chatter/road noise within `< 35 ms`.

4. **Fast Global + Indian Language ID (`< 100 ms`) Replacing 30s-Padded Whisper-Tiny:**
   - Benchmark & adopt **`bragigmbh/voxlingua107-ecapa-onnx`** (Apache-2.0, 85 MB FP32 / INT8, 107 global + 15 Indian languages, ~60–110 ms, no 30s padding) paired with **`altslate/indic-spoken-lid-small`** (Apache-2.0, 23 MB INT8 ONNX, **26 ms**, 13 Indian languages incl. Odia `or` + `en`, 89.3% on 3s 8kHz calls) as a fast Stage-2 Indic refiner when VoxLingua predicts an Indic language or low-confidence South-Asian/English clip.
   - Run LID in parallel with `w2v2-age-gender` (`4.0s` active speech window, **~225 ms**), plus fast magic-byte header sniff + `-threads 1 -probesize 32768 -analyzeduration 0` on `ffmpeg` WebM pipe (**~85 ms**).
   - **Target Total Latency:** **~270–320 ms** on WAV, **~350–410 ms** end-to-end on 5.7s browser WebM/Opus (comfortably `< 500 ms`!).
   - **Accent Note:** Keep `Jzuluaga/accent-id-commonaccent_ecapa` (MIT, INT8 ONNX export, conditional on `language == "en"`) documented for future/optional `ENABLE_ACCENT` extension.

