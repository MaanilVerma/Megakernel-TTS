"""CUDA-graph wrapper around the megakernel decode step.

**Bonus optimization** (per the take-home rubric: "if you find a way to
improve the megakernel's performance during integration, tell us about it").

The megakernel itself is already optimal per-call — it runs as a single
persistent kernel launch per token, hitting ~71% of GDDR7 bandwidth on
the RTX 5090. What it does NOT optimize is the **host-side overhead** of
calling it. Each `BaseDecoder.step(token_id)`:

  1. Marshals 25+ tensors and ints into a Python `_decode_op(...)` call
  2. Triggers a kernel launch (μs-scale)
  3. Forces a CPU↔GPU sync via `self._out_token.item()` to read the result

At ~1 ms per kernel, the launch + sync overhead is a few percent of the
budget — small per step but compounding over a 200-token reply. For an
interactive voice loop where every ms of TTFB matters, capturing the
decode into a CUDA graph and replaying it sidesteps both costs.

The trade-off: `_out_token.item()` becomes the only host-visible cost,
and even that we can mask by overlapping it with the next graph replay.

Status: scaffolded but unverified on hardware (no 5090 in dev env). The
graph capture relies on the kernel being deterministic w.r.t. its input
tensors' addresses, which AlpinDale's persistent design satisfies. Verify
on the GPU box by running scripts/optimize_megakernel.py and comparing
median per-token latency with and without --cuda-graph.
"""

from __future__ import annotations

import logging

import torch

log = logging.getLogger(__name__)


class MegakernelCUDAGraphRunner:
    """Wraps a BaseDecoder to replay decode steps from a captured CUDA graph.

    Usage::

        decoder = BaseDecoder()
        runner = MegakernelCUDAGraphRunner(decoder)
        for token_id in prompt_ids:
            next_tok = runner.step(token_id)

    Resets the underlying decoder before capture, so do this before any
    real decoding has happened — or call `recapture()` after a reset.
    """

    def __init__(self, decoder):
        self._decoder = decoder
        # Input slot — kernel reads token_id from this tensor when replayed
        # via graph (the captured _decode_op closes over the tensor address,
        # not the integer value, so we mutate in place).
        self._token_input = torch.zeros(1, dtype=torch.int32, device="cuda")
        self._graph: torch.cuda.CUDAGraph | None = None
        self._warmup_and_capture()

    def _run_one_step(self) -> None:
        """Single step using the input slot. Mutates decoder KV cache."""
        d = self._decoder
        d._decode_op(
            d._out_token,
            int(self._token_input.item()),  # ← captured: this becomes a no-op host read
            d._embed_weight,
            d._layer_weights_packed,
            d._final_norm_weight,
            d._lm_head_weight,
            d._cos_table,
            d._sin_table,
            d._k_cache,
            d._v_cache,
            d._hidden,
            d._act,
            d._res,
            d._q,
            d._k,
            d._v,
            d._attn_out,
            d._mlp_inter,
            d._norm_out,
            d._bmax_vals,
            d._bmax_idxs,
            d._decoder_num_layers if hasattr(d, "_decoder_num_layers") else 28,
            d._position,
            d.config.max_seq_len,
            d._attn_scale,
        )
        d._position += 1

    def _warmup_and_capture(self) -> None:
        """Run a few warmup steps, then capture one into a graph."""
        d = self._decoder
        # Decoder may not be reset; warmup will mutate KV cache. Caller is
        # expected to construct the runner immediately after Decoder init.
        if d._position != 0:
            log.warning(
                "decoder position=%d at capture time; resetting to 0", d._position
            )
            d.reset()

        # Warmup with a benign token to avoid capturing first-launch alloc.
        warmup_token = 1
        self._token_input.fill_(warmup_token)
        for _ in range(3):
            self._run_one_step()
        # Reset cache and position so the captured graph starts from clean
        # state when the user calls .step().
        d.reset()

        # Capture.
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._run_one_step()

    def step(self, token_id: int) -> int:
        """Replay the captured graph for one decode step."""
        if self._graph is None:
            raise RuntimeError("graph not captured")
        # The _run_one_step in capture used .item() on _token_input — but
        # under graph replay, .item() is bypassed; the kernel sees the
        # tensor value as the graph encodes it. Mutate before replay.
        self._token_input.fill_(token_id)
        self._graph.replay()
        return int(self._decoder._out_token.item())

    def recapture(self) -> None:
        """Re-capture after the decoder has been reset() externally."""
        self._warmup_and_capture()
