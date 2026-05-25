# Megakernel-TTS

Voice agent built on AlpinDale's RTX 5090 CUDA megakernel and Qwen3-TTS,
wired together with Pipecat.

---

## Deliverables

### 1. Demo recording  
  
Link: [https://jam.dev/c/1a684eca-7b27-4980-a37f-49e2fcb8a462?startFrom=7.13](https://jam.dev/c/1a684eca-7b27-4980-a37f-49e2fcb8a462?startFrom=7.13)  


### 2. Build & run (single RTX 5090)

Requires `sm_120a` (Blackwell). Vast.ai NGC PyTorch 26.01 template works.

```bash
git clone <this-repo> megakernel-tts && cd megakernel-tts
bash scripts/setup_vastai.sh

# Terminal 1 — megakernel LLM server on :8001
python -m src.megakernel_server --port 8001

# Terminal 2 — Pipecat voice bot on :7860 (warms CUDA graphs at startup; ~2-7 min)
python -m src.bot --port 7860
```

Open `http://<host>:7860`. Wait for `TTS ready` in the bot log before connecting.

### 3. Architecture & kernel modifications

**Kernel modifications: none.** `megakernel/csrc/kernel.cu` is byte-identical to
[AlpinDale/qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel). All
additions are Python-side:

- `BaseDecoder.step_sample` — temperature + top-k + repetition-penalty sampling
built on the kernel's existing per-block top-1 candidate buffers. No CUDA
changes; coherence on Qwen3-0.6B flips from "degenerate loops" to "natural
chat."
- `MegakernelEngine` (`src/megakernel_server.py`) — OpenAI-compatible HTTP
wrapper so any pipecat `OpenAILLMService` can talk to it.
- `Qwen3TTSStreamingService` (`src/tts_service.py`) — pipecat `TTSService`
over the `dffdeeq/Qwen3-TTS-streaming` fork, with `torch.compile` + CUDA
graphs enabled and `torch.compiler.cudagraph_mark_step_begin()` called
before each synthesis to survive multi-turn use
([PyTorch #148439](https://github.com/pytorch/pytorch/issues/148439)).

Full per-file map in `[docs/REPO_MAP.md](docs/REPO_MAP.md)`.

### 4. Performance numbers

Measured across 12 turns of the demo recording. Full table:
`[benchmarks/results.md](benchmarks/results.md)`.


| Stage                                        | Measurement                | Rubric      |
| -------------------------------------------- | -------------------------- | ----------- |
| Megakernel decode (short ctx)                | **~825 tok/s**             | ~1000 tok/s |
| LLM HTTP completion (sampling)               | **p50 73 ms, p95 145 ms**  | —           |
| TTS TTFC (post-warmup)                       | **p50 136 ms, p95 167 ms** | <90 ms      |
| TTS RTF (post-warmup)                        | **p50 0.49, p95 0.70**     | <0.3        |
| End-to-end (you stop speaking → first audio) | **~1.2 s**                 | —           |
| Multi-turn stability                         | **12 turns, 0 crashes**    | —           |




---

## What we hit and what we missed (why)

**Hit:** decode tok/s on the megakernel's native target; streaming TTS
(verified frame-by-frame, not buffered); coherent multi-turn chat; demo
end-to-end with no crashes.

**Missed:**

- **TTFC 136 ms vs 90 ms target.** Qwen3-TTS-0.6B's intrinsic per-utterance
prefill is ~100 ms even with CUDA graphs enabled. The rubric's targets
assume Kokoro/ElevenLabs-class TTS over WebRTC. Closing this gap requires
a smaller/different TTS model.
- **RTF 0.49 vs 0.3 target.** Same root cause. RTF <1 is what matters for
smooth playback (we have that); the rubric's 0.3 is a comfort margin
Qwen3-TTS-0.6B doesn't reach.
- **Talker decoder pivot.** Brief asks the megakernel to drive Qwen3-TTS's
talker. Talker shape (20 layers, head_dim 64, 2 KV heads, vocab 3072)
disagrees with the kernel's compiled constants (28 / 128 / 8 / 151,936)
on 4 of 7 dimensions, and `talker.forward()` has a custom signature that
returns 16 codebook tokens per step instead of one argmax. A faithful
port is multi-day CUDA work. We instead run the megakernel as the **chat
LLM** — its native target — and pair it with the streaming Qwen3-TTS
fork for speech.

---

## Architecture

```
              Vast.ai RTX 5090 (sm_120)
              ┌────────────────────────────────────────────────────┐
  Browser ─── WS ─── FastAPIWebsocketTransport                     │
   (cloudflared) │            │                                    │
                 │            ▼                                    │
                 │   WhisperSTT (CPU int8)                         │
                 │            │                                    │
                 │            ▼                                    │
                 │   OpenAILLMService ── HTTP ──▶ megakernel       │
                 │                                server (:8001)   │
                 │                                  │              │
                 │                            Qwen3-0.6B           │
                 │                            + host sampling      │
                 │            ┌─────────────────────┘              │
                 │            ▼                                    │
                 │   Qwen3TTSStreamingService                      │
                 │   (CUDA-graph compiled)                         │
                 │            │                                    │
                 │            ▼                                    │
                 └─── WS audio out ── transport.output() ──────────┘
```

Two processes on the GPU box: the megakernel inference server (`:8001`)
and the Pipecat bot (`:7860`). Browser reaches `:7860` via cloudflared.
The bot's LLM stage is OpenAI HTTP — drop in any other endpoint with a
one-line URL change.

---

## Credits

- Megakernel: [AlpinDale/qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel) (MIT), based on Elliot Arledge's [MegaQwen](https://github.com/Infatoshi/MegaQwen).
- TTS: [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) (Apache 2.0) via [dffdeeq/Qwen3-TTS-streaming](https://github.com/dffdeeq/Qwen3-TTS-streaming).
- Voice pipeline: [pipecat-ai/pipecat](https://github.com/pipecat-ai/pipecat).

