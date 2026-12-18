# Caller Attribute Inference — Dialflo Engineering Assessment

Thanks for taking the time. This is a **hands-on, AI-assisted build**.

---

## Background

To personalize a voice AI call, our agents need to infer **caller attributes from audio alone**, with no prior data about the contact. Your task is a backend service that takes caller audio and returns an estimated attribute, with a confidence score.

## Your task

**Pick ONE** of these to implement well:

1. **Gender** — `male | female | unknown`
2. **Age bracket** — `18-30 | 31-45 | 46-60 | 60+ | unknown`
3. **Language / accent** — best-effort language or accent of the speaker

Build a service around the attribute you chose:

- **Task 1 — Audio ingestion.** Accept audio over HTTP (`multipart` upload is fine). Handle real-world conditions: noisy environments, compressed codecs.
- **Task 2 — Inference.** Estimate your chosen attribute from the audio. Any approach: a pretrained model, acoustic feature extraction, or a hybrid pipeline. Reason about your choice.
- **Task 3 — API.** Expose a clean `POST /analyze` returning the contract below, with a confidence score and an `audio_quality` flag. Low-latency enough for real-time calls.
- **Task 4 — A simple UI.** A small page where someone can **record or upload audio and see the prediction + confidence**. Wire it front-to-back. Keep it minimal — function over polish.
- **Task 5 — Reliability & ops.** Fail gracefully, add basic logging/timing, and containerize (`docker compose up` should work with only public model weights).

### API contract

`POST /analyze` — multipart audio upload. Return the attribute you implemented; leave the others as `"unknown"`.

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.87 },
  "age_bracket": { "prediction": "18-30|31-45|46-60|60+|unknown", "confidence": 0.63 },
  "language":    { "prediction": "en|hi|...|unknown", "confidence": 0.5 },
  "processing_ms": 142,
  "audio_quality": "good|degraded|insufficient"
}
```

## Constraints & considerations

**Time:** up to **6 hours**\
· **AI:** [Gemini CLI](https://github.com/google-gemini/gemini-cli) routed through a key we give you (see [SETUP.md](https://github.com/digicrowapp/voice-attribute-assessment/blob/main/SETUP.md)).\
Use it however you'd actually work.

- **Real-world audio** — calls have background, road, and environmental noise. Degrade gracefully and surface `audio_quality` rather than silently returning garbage.
- **Latency** — aim for end-to-end inference under **500ms** on a 5-second chunk.
- **Privacy** — treat audio as PII; don't persist it beyond the request. Note how you ensure that.
- **Portability** — runs via `docker compose up` with no external deps beyond public model weights.

## Bonus

- **Real-time streaming** — a WebSocket endpoint emitting progressive predictions as chunks arrive.
- **A second attribute** — add one of the other two.
- **Eval harness** — a script that runs your model against a public dataset (e.g. Mozilla Common Voice) and prints accuracy + confidence calibration.

## Submitting your work

Reply to your invitation email with the repo link and we'll get back to you.

## What's here

```
app/
  main.py        FastAPI skeleton — POST /analyze returning the contract (stubbed)
  inference.py   predict() — IMPLEMENT your chosen attribute here
  audio.py       audio loading/decoding helpers (stubs)
tests/
  test_analyze.py  a stub test to extend
samples/
  README.md      how to grab a sample audio clip (we don't ship audio)
Dockerfile, docker-compose.yml, requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload       # on :8000
# then POST an audio file to /analyze, and build your UI against it
```

## Suggested tools

`pyannote.audio` · `SpeechBrain` · `openSMILE` · `librosa` · `Whisper` · `FastAPI` · `ffmpeg` · Mozilla Common Voice · VoxCeleb — but use anything you like.

## A note

**Use the provided key** (see `SETUP.md`) for your AI usage.

Good luck, and have fun with it.

---

## Implementation Notes

> See [`DOCUMENTATION.md`](./DOCUMENTATION.md) for the complete architecture, API schemas, privacy/security controls, forensic DSP pipeline, and multilingual benchmarks.

### Implemented Attributes
- **Gender** (`male | female | unknown`) & **Age Bracket** (`18-30 | 31-45 | 46-60 | 60+ | unknown`): Single-pass inference via audEERING's public 6-layer `wav2vec2-large-robust-6-ft-age-gender` ONNX model (`doi:10.5281/zenodo.7761387`), dynamically quantized on `MatMul` layers to INT8 (`~129 MB`) on up to `5.0 s` of VAD-selected active speech. Gender uses cross-modal `F0` pitch corroboration; age uses Gaussian CDF calibration (`σ = 7.5`) and strictly abstains to `"unknown"` on `degraded` audio, weak harmonics, or `< 0.58` confidence.
- **Language** (`en | hi | ta | te | ml | kn | bn | mr | gu | pa | ur | or | es | fr | de | ar | zh | ja | pt | ru | ... | unknown`, parallel): `onnx-community/whisper-tiny` (`MatMul`-INT8 encoder + INT8 decoder, `~48 MB`) paired with `altslate/indic-spoken-lid-small` INT8 ONNX (`~23 MB`, `~25 ms`, 13 Indian languages incl. Odia `or` + `en`) as a Stage-2 Indic refiner, with `<|nocaptions|>` and top-1 vs. top-2 margin (`>= 0.15`) gating. Runs in parallel (`ThreadPoolExecutor` with `session.intra_op.allow_spinning=0`).
- **Real-Time Streaming (`WS /ws/analyze`) & Live UI Mode:** Accepts live binary `int16` PCM chunks in a bounded 10-second in-RAM ring buffer (`25 MB` stream cap), emitting progressive `gender`, `age_bracket`, `language`, `confidence`, and `audio_quality` updates every `~1.0 s` (`is_final: true` on `{"type": "stop"}`). Toggle **Live** inside the Mic Capture card in the Studio UI (`AudioWorkletNode` capture) to stream chunks live while preserving full local WAV replay.
- **Accent:** Deferred outside the initial MVP to protect the `< 500 ms` CPU latency budget (future path: conditional English accent classifier).

### Measured Latency Benchmarks (CPU, Linux Docker & Host)
| Input Type | Decode | VAD + Quality + Forensics | Parallel Inference (`w2v2_INT8` + `Whisper-tiny_INT8`) | Total `processing_ms` |
| :--- | :--- | :--- | :--- | :--- |
| **Studio UI Mic (`48 kHz` WAV)** | `~1–8 ms` | `~35 ms` | `~300–350 ms` | **`~340–415 ms`** |
| **5.5s Clean WAV** (`16 kHz`) | `~1 ms` | `~35 ms` | `~300–350 ms` | **`~350–430 ms`** |
| **5.7s WebM/Opus** (`ffmpeg pipe`) | `~90–140 ms` | `~35 ms` | `~300–350 ms` | **`~430–490 ms`** |
| **Non-speech (Tone / Fan Noise)** | `~1–120 ms` | `~35 ms` | `0 ms` (VAD gated) | **`~40–170 ms`** |

### In-RAM Privacy & Security Controls
- FastAPI/Starlette's default `UploadFile` (`request.form()`) uses `SpooledTemporaryFile(max_size=1MB)`, which spills uploads `> 1 MB` to temporary disk storage.
- `POST /analyze` bypasses `request.form()` and `UploadFile` completely, streaming `multipart/form-data` (prioritizing field `"audio"`) or raw `audio/*` directly through `python-multipart` (`0.0.20`) `FormParser` into an in-memory `_InMemoryFile` (`bytearray`) up to **25 MB** (returning HTTP `413` if exceeded).
- Decoding uses `soundfile` on `io.BytesIO(raw)` with an `ffmpeg` `pipe:0 -> pipe:1` (`-t 15`) fallback and `4000–192000 Hz` sample-rate validation. Audio buffers are deleted immediately after inference, `WS /ws/analyze` enforces same-origin validation, HTTP responses include security headers + CSP on `/`, and logs + `Server-Timing` headers contain only non-PII metrics and labels.

### Non-Speech Rejection, Forensics & Quality Gating
- **Silero VAD ONNX + Spectral & Syllabic Gates:** Rejects silence, pure tones/beeps, and modulated fan/room noise with `< 0.45 s` of VAD speech or lacking `2.5–8.5 Hz` syllabic modulation / voiced harmonics (`audio_quality="insufficient"`, all predictions `"unknown"` at `0.0` confidence).
- **Foreground Isolation & Conditional Denoising:** Filters distant quiet chatter (`< 0.15 * p85` RMS) when multi-speaker energy is detected. Marks `audio_quality == "degraded"` when `SNR < 18.0 dB`, speech `< 0.8 s`, or clipping `>= 0.5%`, and `denoise_speech()` runs only when `SNR < 13.0 dB` (gentle STFT Wiener filter; `0 ms` overhead on clean/mild clips).

### Running Tests, Eval Harness & Docker

```bash
# Run unit, contract, latency (<500ms), security, WebSocket, and >1MB zero-disk-write tests
# (Sample-dependent tests skip automatically via @pytest.mark.skipif when samples/ has no audio files)
pytest -v

# Run the offline evaluation harness on labeled clips (CSV/TSV or Common Voice validated.tsv)
python scripts/eval.py --data-dir samples
# With a Common Voice or custom CSV manifest:
python scripts/eval.py --data-dir /path/to/clips --manifest /path/to/validated.tsv --limit 200

# Build and start containerized service (pre-caches public ONNX weights)
docker compose up --build
# Open http://localhost:8000 for the mic-recording & file-upload UI
```

