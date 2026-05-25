"""Megakernel argmax-parity vs stock Qwen3-0.6B. GPU-only.

The kernel must agree with stock greedy decode for ≥16 tokens. Any earlier
divergence is a bug — there's no acceptable bf16 noise floor at the argmax
level for a deterministic decode.
"""

from __future__ import annotations

import pytest

from .conftest import needs_sm120


@needs_sm120
def test_argmax_matches_stock_for_16_tokens() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from megakernel import BaseDecoder

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    stock = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B", torch_dtype=torch.bfloat16, device_map="cuda"
    )
    decoder = BaseDecoder(verbose=False)

    ids = tokenizer.encode("Hello, world.", add_special_tokens=True)

    decoder.reset()
    mk = [decoder.prefill(ids)]
    for _ in range(15):
        mk.append(decoder.step(mk[-1]))

    with torch.inference_mode():
        cur = torch.tensor(ids, device="cuda").unsqueeze(0)
        ref: list[int] = []
        for _ in range(16):
            out = stock(cur)
            logits = out.logits if hasattr(out, "logits") else out[0]
            nxt = int(logits[0, -1].argmax().item())
            ref.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], device="cuda")], dim=-1)

    diverged = next((i for i, (a, b) in enumerate(zip(mk, ref)) if a != b), None)
    assert diverged is None, (
        f"megakernel diverged from stock at token {diverged}; "
        f"mk={mk[:diverged + 2]}, ref={ref[:diverged + 2]}"
    )


@needs_sm120
def test_kv_cache_resets_cleanly() -> None:
    from megakernel import BaseDecoder
    from transformers import AutoTokenizer

    decoder = BaseDecoder(verbose=False)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    ids = tokenizer.encode("Hello.", add_special_tokens=True)

    decoder.reset()
    a = [decoder.prefill(ids)]
    for _ in range(7):
        a.append(decoder.step(a[-1]))

    decoder.reset()
    b = [decoder.prefill(ids)]
    for _ in range(7):
        b.append(decoder.step(b[-1]))

    assert a == b
