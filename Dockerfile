FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    YOLO_CONFIG_DIR=/app/.cache/ultralytics \
    MPLCONFIGDIR=/app/.cache/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY eval/ eval/
COPY scripts/ scripts/
COPY docs/ docs/
COPY README.md LICENSE ./

RUN pip install --no-deps -e . \
    && useradd --create-home --shell /bin/bash streamsense \
    && mkdir -p /app/.cache /app/outputs /app/data /app/reports /app/models \
    && chown -R streamsense:streamsense /app

USER streamsense

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "streamsense.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

