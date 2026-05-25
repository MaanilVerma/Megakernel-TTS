"""Stock PyTorch Qwen3-0.6B vs megakernel Qwen3-0.6B, head-to-head.

Same prompts, same number of decode steps, same machine. Reports:
  - per-token median latency for each backend
  - sustained tok/s
  - argmax parity (megakernel must agree with stock greedy decode for at
    least the first 16 tokens; anything less is a bug)

This is what proves the kernel does what the blog claims. The numbers from
this script should match AlpinDale's published 8.4× ratio.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch

log = logging.getLogger(__name__)

PROMPTS = ["Hello.", "What's two plus two?"]
N_TOKENS = 100


@torch.inference_mode()
def stock_decode(model, tokenizer, prompt: str, n_tokens: int) -> dict:
    ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
    model.eval()
    model(ids)  # warm
    torch.cuda.synchronize()

    times_ms: list[float] = []
    cur = ids
    for _ in range(n_tokens):
        t0 = time.perf_counter()
        out = model(cur)
        logits = out.logits if hasattr(out, "logits") else out[0]
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000)
        cur = torch.cat([cur, nxt], dim=-1)
    return {
        "n_tokens": n_tokens,
        "median_ms": float(sorted(times_ms)[len(times_ms) // 2]),
        "tok_per_s": 1000.0 / (sum(times_ms) / len(times_ms)),
        "last_few_tokens": cur[0, -10:].tolist(),
    }


def megakernel_decode(decoder, tokenizer, prompt: str, n_tokens: int) -> dict:
    decoder.reset()
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    tok = decoder.prefill(ids)
    times_ms: list[float] = []
    out_ids = [tok]
    for _ in range(n_tokens - 1):
        t0 = time.perf_counter()
        tok = decoder.step(tok)
        times_ms.append((time.perf_counter() - t0) * 1000)
        out_ids.append(tok)
    return {
        "n_tokens": n_tokens,
        "median_ms": float(sorted(times_ms)[len(times_ms) // 2]),
        "tok_per_s": 1000.0 / (sum(times_ms) / len(times_ms)),
        "last_few_tokens": out_ids[-10:],
    }


@torch.inference_mode()
def parity_check(stock_model, decoder, tokenizer, prompt: str) -> dict:
    """Stock greedy decode vs megakernel argmax — must agree for ≥16 tokens."""
    ids = tokenizer.encode(prompt, add_special_tokens=True)

    decoder.reset()
    mk = [decoder.prefill(ids)]
    for _ in range(15):
        mk.append(decoder.step(mk[-1]))

    cur = torch.tensor(ids, device="cuda").unsqueeze(0)
    stock_model.eval()
    stock: list[int] = []
    for _ in range(16):
        out = stock_model(cur)
        logits = out.logits if hasattr(out, "logits") else out[0]
        nxt = int(logits[0, -1].argmax().item())
        stock.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], device="cuda")], dim=-1)

    diverged = next(
        (i for i, (a, b) in enumerate(zip(mk, stock)) if a != b),
        None,
    )
    return {
        "matched_prefix_len": diverged if diverged is not None else len(mk),
        "mk": mk,
        "stock": stock,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--stock-only", action="store_true")
    parser.add_argument("--out", default="benchmarks/compare.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    log.info("loading stock %s…", args.model)
    stock_model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    stock_results = []
    for p in PROMPTS:
        log.info("stock: %r", p)
        stock_results.append(stock_decode(stock_model, tokenizer, p, N_TOKENS))

    if args.stock_only:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"stock": stock_results}, indent=2))
        log.info("stock-only median tok/s: %s",
                 [round(r["tok_per_s"], 1) for r in stock_results])
        return 0

    log.info("loading megakernel…")
    from megakernel import BaseDecoder
    decoder = BaseDecoder(model_name=args.model, verbose=True)

    mk_results = []
    for p in PROMPTS:
        log.info("megakernel: %r", p)
        mk_results.append(megakernel_decode(decoder, tokenizer, p, N_TOKENS))

    log.info("parity check…")
    parity = parity_check(stock_model, decoder, tokenizer, PROMPTS[0])

    speedup = [m["tok_per_s"] / s["tok_per_s"] for s, m in zip(stock_results, mk_results)]
    payload = {
        "model": args.model,
        "prompts": PROMPTS,
        "stock": stock_results,
        "megakernel": mk_results,
        "speedup": speedup,
        "parity": parity,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    log.info("speedup: %s", [round(s, 2) for s in speedup])
    log.info("parity matched_prefix_len=%s/16", parity["matched_prefix_len"])
    if parity["matched_prefix_len"] < 16:
        log.error("PARITY FAILURE — megakernel diverged from stock at token %d",
                  parity["matched_prefix_len"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
