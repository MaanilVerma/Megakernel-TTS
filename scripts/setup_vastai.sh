#!/usr/bin/env bash
# One-shot bring-up for a fresh Vast.ai RTX 5090 instance (Ubuntu 22.04, CUDA 12.8+).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo ">>> nvidia-smi"
nvidia-smi || { echo "no GPU visible"; exit 1; }

echo ">>> Verifying sm_120 (Blackwell / RTX 5090)"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | tee /tmp/gpu_info
grep -q "12\.0" /tmp/gpu_info || { echo "Not on an RTX 5090 — megakernel will not compile."; exit 1; }

echo ">>> apt deps"
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3.11-venv python3-pip \
    git build-essential ninja-build \
    libsndfile1 ffmpeg curl ca-certificates

echo ">>> Python venv"
python3.11 -m venv .venv
# shellcheck source=/dev/null
source .venv/bin/activate
pip install --upgrade pip uv hf_transfer

echo ">>> Installing project (editable)"
uv pip install -e ".[dev]"

echo ">>> Installing qwen-tts streaming fork (dffdeeq)"
# The official qwen-tts has no Python streaming API; the fork does.
# We install AFTER the editable install so it wins the qwen_tts namespace.
pip uninstall -y qwen-tts 2>/dev/null || true
pip install "git+https://github.com/dffdeeq/Qwen3-TTS-streaming.git@main"

echo ">>> Installing flash-attn (required by Qwen3-TTS)"
pip install -U flash-attn --no-build-isolation

echo ">>> Pre-downloading model weights"
python scripts/download_weights.py

echo ">>> Building megakernel (JIT, first import ~30s)"
python -c "from megakernel import BaseDecoder; print('megakernel build OK')"

echo
echo "Setup complete. Two terminals to run the demo:"
echo
echo "  terminal 1:   python -m src.megakernel_server --port 8001"
echo "  terminal 2:   python -m src.bot --port 7860"
echo
echo "Then open http://<vastai-ip>:7860 (or via ngrok)."
echo
echo "Bonus optimization: pass --cuda-graph to megakernel_server for"
echo "host-overhead-free decode (see src/cuda_graph.py for details)."
