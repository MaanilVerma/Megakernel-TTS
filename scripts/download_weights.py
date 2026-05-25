"""Pre-download all model weights into the HF cache.

Models:
  - Qwen/Qwen3-0.6B            — served by the megakernel as the chat LLM
  - Qwen/Qwen3-TTS-12Hz-0.6B-Base — TTS model (talker + CodePredictor + Code2Wav)

Reference audio for voice cloning is fetched on first TTS call from the URL
baked into src/tts_service.py (Alibaba-hosted clip from the official examples).
"""

from __future__ import annotations

import argparse
import os
import sys


def _download(model_id: str) -> None:
    from huggingface_hub import snapshot_download

    print(f">>> {model_id}")
    path = snapshot_download(repo_id=model_id, resume_download=True)
    print(f"    {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"],
    )
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    for m in args.models:
        _download(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
