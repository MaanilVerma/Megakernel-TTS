"""Bonus: measure the CUDA-graph optimization win on the megakernel.

Per the take-home rubric ("if you find a way to improve the megakernel's
performance during integration, tell us about it"). This script does an
A/B between vanilla `BaseDecoder.step()` and `MegakernelCUDAGraphRunner.step()`
over a long-ish decode horizon, reports the delta in tok/s and ms/tok.

Hypothesis: the kernel itself is unchanged (still ~0.97 ms compute), but
host-side launch + `.item()` sync overhead is reclaimed. Expect 5-15%
speedup on a long decode, more on a short one where overhead dominates.

If the measured delta is negative or zero, the wrapper is doing nothing
useful and should be removed — log it and we report it honestly in the
README either way.
"""

from __future__ import annotations

import argparse
import logging
import time

import torch

log = logging.getLogger(__name__)


def time_decode(step_fn, n: int, warmup: int = 50) -> dict:
    # Warmup
    tok = 1
    for _ in range(warmup):
        tok = step_fn(tok)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):
        tok = step_fn(tok)
    end.record()
    torch.cuda.synchronize()
    total_ms = start.elapsed_time(end)
    return {
        "n": n,
        "total_ms": total_ms,
        "ms_per_tok": total_ms / n,
        "tok_per_s": n / (total_ms / 1000),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from megakernel import BaseDecoder
    from src.cuda_graph import MegakernelCUDAGraphRunner

    log.info("loading…")
    decoder = BaseDecoder(model_name=args.model, verbose=False)

    log.info("baseline (no graph)…")
    decoder.reset()
    decoder.prefill(list(range(1, 65)))
    baseline = time_decode(decoder.step, args.n)
    log.info("  %.0f tok/s  (%.3f ms/tok)", baseline["tok_per_s"], baseline["ms_per_tok"])

    log.info("capturing CUDA graph…")
    decoder.reset()
    decoder.prefill(list(range(1, 65)))
    runner = MegakernelCUDAGraphRunner(decoder)

    log.info("with CUDA graph…")
    decoder.reset()
    decoder.prefill(list(range(1, 65)))
    runner.recapture()
    graph = time_decode(runner.step, args.n)
    log.info("  %.0f tok/s  (%.3f ms/tok)", graph["tok_per_s"], graph["ms_per_tok"])

    pct = (graph["tok_per_s"] - baseline["tok_per_s"]) / baseline["tok_per_s"] * 100
    log.info("")
    log.info("CUDA-graph delta: %+.1f%% tok/s  (%+.3f ms/tok)",
             pct, graph["ms_per_tok"] - baseline["ms_per_tok"])
    if pct < 0:
        log.warning("CUDA graph SLOWER — wrapper not useful on this workload, remove it.")
    elif pct < 3:
        log.warning("CUDA graph gain ≤3%% — within noise; honest README note required.")
    else:
        log.info("CUDA graph WIN — report in README under bonus optimizations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
