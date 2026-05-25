# RTX 5090 (sm_120 / Blackwell) requires CUDA 12.8+.
# Pinning the exact base image so a fresh Vast.ai instance reproduces our build.
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="12.0a" \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-venv python3-pip \
        git build-essential ninja-build \
        libsndfile1 ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --upgrade pip uv hf_transfer \
 && uv pip install --system -e .

COPY . .

# Ollama runs as a separate sidecar in practice; this image is for the
# inference + Pipecat process. See scripts/setup_vastai.sh for the full stack.
EXPOSE 7860

CMD ["python", "-m", "src.bot"]
