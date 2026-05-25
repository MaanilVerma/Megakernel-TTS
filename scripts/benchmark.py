"""Benchmark harness.

Measures the three things the rubric asks for, with explicit methodology:

  1. Megakernel decode throughput (tok/s) — pure CUDA-event timing, no codec,
     no HTTP server. The apples-to-apples comparison with AlpinDale's blog.

  2. Megakernel-LLM end-to-end latency over the OpenAI-compatible server:
     TTFT (time-to-first-token), tok/s sustained, with and without --cuda-graph.

  3. Qwen3-TTS streaming TTFC + RTF — per-utterance, measured at the
     Pipecat service boundary (text-in → first audio byte yielded).

Output: benchmarks/results.json + appended human-readable markdown into
benchmarks/results.md.

Run sequence (on the GPU box):
    # baseline kernel (no graph)
    python scripts/benchmark.py --tag baseline

    # with bonus optimization
    python scripts/benchmark.py --tag cuda-graph --cuda-graph

Both runs append to results.md so the diff is visible side-by-side.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

log = logging.getLogger(__name__)

PROMPTS = [
    "Hello.",
    "What's the capital of France?",
    "Explain how a transistor works in one sentence.",
    (
        "Compare CUDA graphs versus stream capture for reducing host-side "
        "overhead in a tight decode loop. Be brief."
    ),
]


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else 0.0


# ----------------------------------------------------------------------------- (1) microbench

def microbench_megakernel(n: int = 2000, use_cuda_graph: bool = False) -> dict[str, Any]:
    """Pure megakernel decode loop, no HTTP, no codec. CUDA events for timing.

    Loops with periodic KV reset since the kernel's KV cache is MAX_SEQ_LEN=2048.
    We measure pure decode throughput, so the reset cost is amortized but small.
    """
    from megakernel import BaseDecoder

    decoder = BaseDecoder(verbose=False)
    runner = None
    if use_cuda_graph:
        try:
            from src.cuda_graph import MegakernelCUDAGraphRunner
            runner = MegakernelCUDAGraphRunner(decoder)
        except Exception as e:
            log.warning("CUDA-graph capture failed (%s) — falling back to vanilla", e)
            runner = None

    step_fn = runner.step if runner is not None else decoder.step
    cache_budget = decoder.config.max_seq_len - 64  # leave room for prefix

    # Reset + prefix
    def _reset_and_prefill() -> int:
        decoder.reset()
        return decoder.prefill(list(range(1, 65)))

    tok = _reset_and_prefill()

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    steps_done = 0
    while steps_done < n:
        steps_this_round = min(cache_budget - decoder.position, n - steps_done)
        for _ in range(steps_this_round):
            tok = step_fn(tok)
        steps_done += steps_this_round
        if steps_done < n:
            tok = _reset_and_prefill()
            if runner is not None:
                runner.recapture()
    end.record()
    torch.cuda.synchronize()
    total_ms = start.elapsed_time(end)

    return {
        "n": n,
        "ms_per_tok": total_ms / n,
        "tok_per_s": n / (total_ms / 1000.0),
        "cuda_graph": use_cuda_graph and runner is not None,
    }


# ----------------------------------------------------------------------------- (2) LLM E2E

async def bench_llm_server(base_url: str, reps: int = 10) -> dict[str, Any]:
    """Call /v1/chat/completions and measure TTFT + tok/s over SSE stream."""
    import httpx

    ttfts: list[float] = []
    tok_per_s: list[float] = []
    async with httpx.AsyncClient(timeout=120) as client:
        for i, prompt in enumerate(PROMPTS * reps):
            t0 = time.perf_counter()
            first_token_time: float | None = None
            tokens_decoded = 0
            async with client.stream(
                "POST",
                f"{base_url}/chat/completions",
                json={
                    "model": "qwen3-0.6b-megakernel",
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": True,
                    "max_tokens": 80,
                },
            ) as r:
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    if delta:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        tokens_decoded += 1
            total = time.perf_counter() - t0
            if first_token_time is not None and tokens_decoded > 0:
                ttfts.append((first_token_time - t0) * 1000)
                tok_per_s.append(tokens_decoded / max(total - (first_token_time - t0), 1e-6))
            if i < 3:
                log.info("warmup %d done", i)

    # Discard 3 warmup runs.
    ttfts = ttfts[3:]
    tok_per_s = tok_per_s[3:]
    return {
        "n_runs": len(ttfts),
        "ttft_ms": {"p50": _pct(ttfts, 50), "p95": _pct(ttfts, 95)},
        "tok_per_s": {"p50": _pct(tok_per_s, 50), "p95": _pct(tok_per_s, 95)},
    }


# ----------------------------------------------------------------------------- (3) TTS E2E

async def bench_tts(reps: int = 5) -> dict[str, Any]:
    """Direct measurement of TTS streaming TTFC and RTF."""
    from src.tts_service import Qwen3TTSStreamingService
    from pipecat.frames.frames import TTSAudioRawFrame

    svc = Qwen3TTSStreamingService()

    ttfcs: list[float] = []
    rtfs: list[float] = []
    for i, prompt in enumerate(PROMPTS * reps):
        t0 = time.perf_counter()
        first_audio_t: float | None = None
        total_audio_s = 0.0
        async for frame in svc.run_tts(prompt):
            if isinstance(frame, TTSAudioRawFrame) and first_audio_t is None:
                first_audio_t = time.perf_counter()
            if isinstance(frame, TTSAudioRawFrame):
                total_audio_s += (len(frame.audio) // 2) / frame.sample_rate
        wall = time.perf_counter() - t0
        if first_audio_t is not None and total_audio_s > 0:
            ttfcs.append((first_audio_t - t0) * 1000)
            rtfs.append(wall / total_audio_s)
        if i < 2:
            log.info("warmup %d done", i)

    ttfcs = ttfcs[2:]
    rtfs = rtfs[2:]
    return {
        "n_runs": len(ttfcs),
        "ttfc_ms": {"p50": _pct(ttfcs, 50), "p95": _pct(ttfcs, 95)},
        "rtf": {"p50": _pct(rtfs, 50), "p95": _pct(rtfs, 95)},
    }


# ----------------------------------------------------------------------------- driver

def _markdown_summary(p: dict[str, Any]) -> str:
    mk = p["microbench"]
    llm = p["llm_e2e"]
    tts = p["tts_e2e"]
    lines = [
        f"\n### Run: {p['tag']}\n\n"
        f"**Megakernel microbench:** {mk['tok_per_s']:.0f} tok/s "
        f"({mk['ms_per_tok']:.3f} ms/tok)"
        f"{' [CUDA graph]' if mk['cuda_graph'] else ''}\n\n"
        f"| Metric | p50 | p95 |\n|---|---|---|\n"
    ]
    if "ttft_ms" in llm:
        lines.append(f"| LLM TTFT | {llm['ttft_ms']['p50']:.0f} ms | {llm['ttft_ms']['p95']:.0f} ms |\n")
        lines.append(f"| LLM tok/s (decode sustained) | {llm['tok_per_s']['p50']:.0f} | {llm['tok_per_s']['p95']:.0f} |\n")
    else:
        lines.append(f"| LLM E2E | _skipped_ | |\n")
    if "ttfc_ms" in tts:
        lines.append(f"| TTS TTFC | {tts['ttfc_ms']['p50']:.0f} ms | {tts['ttfc_ms']['p95']:.0f} ms |\n")
        lines.append(f"| TTS RTF | {tts['rtf']['p50']:.3f} | {tts['rtf']['p95']:.3f} |\n")
    else:
        lines.append(f"| TTS E2E | _skipped_ | |\n")
    return "".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="default", help="run label for results.md")
    parser.add_argument("--llm-url", default="http://localhost:8001/v1")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--skip-llm-e2e", action="store_true",
                        help="Don't call the HTTP server (microbench + TTS only).")
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--out", default="benchmarks/results.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    log.info("microbench: pure megakernel decode")
    # n=1500 fits in one KV-cache pass (max_seq_len=2048, prefix=64) — no reset cost.
    micro = microbench_megakernel(n=1500, use_cuda_graph=args.cuda_graph)
    log.info("  %.0f tok/s  (%.3f ms/tok)", micro["tok_per_s"], micro["ms_per_tok"])

    llm = {"skipped": True}
    if not args.skip_llm_e2e:
        log.info("LLM E2E bench over HTTP")
        try:
            llm = await bench_llm_server(args.llm_url, reps=args.reps)
        except Exception as e:
            log.error("LLM bench failed (is the server running on %s?): %s", args.llm_url, e)
            llm = {"error": str(e)}

    tts = {"skipped": True}
    if not args.skip_tts:
        log.info("TTS streaming bench")
        tts = await bench_tts(reps=args.reps)

    payload = {
        "tag": args.tag,
        "microbench": micro,
        "llm_e2e": llm,
        "tts_e2e": tts,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    log.info("wrote %s", out_path)

    md = out_path.with_suffix(".md")
    with md.open("a") as f:
        f.write(_markdown_summary(payload))
    log.info("appended summary to %s", md)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
