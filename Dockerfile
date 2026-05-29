########################################################################
# Stage 1 — Python dependency builder
########################################################################
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    ffmpeg libsm6 libxext6 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip wheel \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch==2.1.2+cu118 torchvision==0.16.2+cu118 \
       --index-url https://download.pytorch.org/whl/cu118

########################################################################
# Stage 2 — Runtime image
########################################################################
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES=all \
    OMP_NUM_THREADS=8 \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip ffmpeg libsm6 libxext6 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Non-root user
RUN groupadd -r multivid && useradd -r -g multivid -s /sbin/nologin multivid

WORKDIR /app

COPY --chown=multivid:multivid . .

RUN pip install --no-cache-dir -e ".[api]" --no-deps

# Pre-download model weights at build time (optional — set MODEL_CACHE_DIR)
# RUN python scripts/download_weights.py --models visual_encoder,audio_encoder,fusion

USER multivid

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "multivid.api.app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-config", "configs/logging.yaml"]
