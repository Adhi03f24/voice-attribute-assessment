FROM python:3.12-slim

# ffmpeg is used strictly via pipe:0 -> pipe:1 in RAM for compressed browser/audio codecs.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV MODEL_CACHE_DIR=/app/.model_cache
ENV ENABLE_LANGUAGE=true
ENV PYTHONUNBUFFERED=1

COPY app/audio.py app/inference.py app/main.py app/models.py app/__init__.py ./app/

# Pre-fetch & INT8-quantize public ONNX weights in separate cacheable layers.
RUN python -c "from app.audio import ensure_silero_vad_model; ensure_silero_vad_model()"
RUN python -c "from app.inference import ensure_indic_lid_models; ensure_indic_lid_models()"
RUN python -c "from app.inference import ensure_whisper_lid_models; ensure_whisper_lid_models()"
RUN python -c "from app.inference import ensure_age_gender_model; ensure_age_gender_model()"

COPY scripts ./scripts
COPY tests ./tests
COPY samples ./samples
COPY app/static ./app/static

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
