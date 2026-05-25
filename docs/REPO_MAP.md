# Repo map

| Path | Purpose |
|---|---|
| `megakernel/csrc/kernel.cu` | Vendored AlpinDale kernel, untouched |
| `megakernel/build.py` | JIT compile wrapper, env-tunable LDG_* flags |
| `megakernel/decoder.py` | `BaseDecoder` — `step`, `step_sample`, `prefill`, `reset` |
| `src/megakernel_server.py` | OpenAI-compatible FastAPI LLM server |
| `src/tts_service.py` | Pipecat `TTSService` over Qwen3-TTS streaming fork |
| `src/bot.py` | Pipecat pipeline: WS → STT → LLM → TTS → WS |
| `src/cuda_graph.py` | Failed CUDA-graph wrapper attempt, kept with rationale |
| `static/index.html` | Pre-bundled browser client (esbuild output) |
| `docs/DEMO_SCRIPT.md` | Prompts used while recording the demo |
| `docs/REPO_MAP.md` | This file |
| `scripts/setup_vastai.sh` | One-shot box bring-up |
| `scripts/benchmark.py` | LLM TTFT + TTS TTFC/RTF harness |
| `scripts/compare_baseline.py` | Stock PyTorch vs megakernel head-to-head |
| `benchmarks/results.md` | Final numbers + historical runs |
| `tests/` | OpenAI HTTP contract, TTS frame ordering, parity check |
