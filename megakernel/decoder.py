"""Stateful Qwen3-0.6B decoder built on AlpinDale's megakernel torch ops.

This is a thin wrapper over `torch.ops.qwen_megakernel_C.decode`. The kernel
itself is unmodified upstream code — we use it on its native target, which
is Qwen3-0.6B at vocab 151,936 with 28 layers, 1024 hidden, head_dim 128,
8 KV heads, intermediate 3072. Those shapes are baked into the .cu as
`constexpr` and cannot be changed without recompiling.

Use this class to decode chat tokens one at a time. The `MegakernelLLMService`
in src/llm_service.py wraps an instance of this and adapts it to Pipecat's
LLM frame contract.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Optional

import torch

NUM_LAYERS = 28
NUM_Q_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 3072
Q_SIZE = NUM_Q_HEADS * HEAD_DIM  # 2048
KV_SIZE = NUM_KV_HEADS * HEAD_DIM  # 1024
VOCAB_SIZE = 151_936
MAX_SEQ_LEN = 2_048


@dataclass
class DecoderConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = MAX_SEQ_LEN


def _build_rope_tables(max_seq_len: int, base: float = 10_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos = torch.cos(freqs).repeat(1, 2).to(torch.bfloat16).cuda().contiguous()
    sin = torch.sin(freqs).repeat(1, 2).to(torch.bfloat16).cuda().contiguous()
    return cos, sin


def _pack_layer_weights(layer_weights: list[torch.Tensor]) -> torch.Tensor:
    """Pack 11 tensors per layer into the kernel's LDGLayerWeights blob."""
    ptr_size = 8
    n_ptrs = 11
    if len(layer_weights) != NUM_LAYERS * n_ptrs:
        raise ValueError(
            f"expected {NUM_LAYERS * n_ptrs} layer tensors, got {len(layer_weights)}"
        )
    buf = bytearray(NUM_LAYERS * n_ptrs * ptr_size)
    for i in range(NUM_LAYERS):
        for j in range(n_ptrs):
            ptr = layer_weights[i * n_ptrs + j].data_ptr()
            struct.pack_into("Q", buf, (i * n_ptrs + j) * ptr_size, ptr)
    return torch.frombuffer(buf, dtype=torch.uint8).cuda()


def _extract_qwen3_layers(state: dict, prefix: str) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for i in range(NUM_LAYERS):
        p = f"{prefix}layers.{i}."
        out.extend(
            [
                state[p + "input_layernorm.weight"].contiguous(),
                state[p + "self_attn.q_proj.weight"].contiguous(),
                state[p + "self_attn.k_proj.weight"].contiguous(),
                state[p + "self_attn.v_proj.weight"].contiguous(),
                state[p + "self_attn.q_norm.weight"].contiguous(),
                state[p + "self_attn.k_norm.weight"].contiguous(),
                state[p + "self_attn.o_proj.weight"].contiguous(),
                state[p + "post_attention_layernorm.weight"].contiguous(),
                state[p + "mlp.gate_proj.weight"].contiguous(),
                state[p + "mlp.up_proj.weight"].contiguous(),
                state[p + "mlp.down_proj.weight"].contiguous(),
            ]
        )
    return out


def load_base_weights(model_name: str = "Qwen/Qwen3-0.6B", verbose: bool = True) -> tuple[dict, object]:
    """Load Qwen3-0.6B from HF into the layout the kernel expects."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if verbose:
        print(f"Loading {model_name}…")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    state = model.state_dict()
    embed = state["model.embed_tokens.weight"].contiguous()
    cos, sin = _build_rope_tables(MAX_SEQ_LEN)
    weights = dict(
        embed_weight=embed,
        layer_weights=_extract_qwen3_layers(state, prefix="model."),
        final_norm_weight=state["model.norm.weight"].contiguous(),
        lm_head_weight=embed,  # tied
        cos_table=cos,
        sin_table=sin,
        config=DecoderConfig(),
    )
    del model
    torch.cuda.empty_cache()
    return weights, tokenizer


class BaseDecoder:
    """Stateful Qwen3-0.6B decoder. One instance per conversation context.

    Not thread-safe. The KV cache lives on-device and is mutated in place,
    so concurrent calls into the same Decoder will corrupt state.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        verbose: bool = True,
        weights: Optional[dict] = None,
        tokenizer: Optional[object] = None,
    ):
        # JIT-build the kernel on first decoder instantiation (cached after).
        from megakernel.build import get_extension
        get_extension()

        if weights is None:
            weights, tokenizer = load_base_weights(model_name, verbose=verbose)
        self.config: DecoderConfig = weights["config"]
        self.tokenizer = tokenizer
        self._position = 0
        self._weights = weights
        self._decode_op = torch.ops.qwen_megakernel_C.decode

        self._embed_weight = weights["embed_weight"]
        self._final_norm_weight = weights["final_norm_weight"]
        self._lm_head_weight = weights["lm_head_weight"]
        self._cos_table = weights["cos_table"]
        self._sin_table = weights["sin_table"]
        self._layer_weights_packed = _pack_layer_weights(weights["layer_weights"])

        self._attn_scale = 1.0 / math.sqrt(HEAD_DIM)

        cfg = self.config
        self._k_cache = torch.zeros(
            NUM_LAYERS, NUM_KV_HEADS, cfg.max_seq_len, HEAD_DIM,
            dtype=torch.bfloat16, device="cuda",
        )
        self._v_cache = torch.zeros_like(self._k_cache)

        f32 = dict(dtype=torch.float32, device="cuda")
        bf16 = dict(dtype=torch.bfloat16, device="cuda")
        self._hidden = torch.empty(HIDDEN_SIZE, **bf16)
        self._act = torch.empty(HIDDEN_SIZE, **f32)
        self._res = torch.empty(HIDDEN_SIZE, **f32)
        self._q = torch.empty(Q_SIZE, **f32)
        self._k = torch.empty(KV_SIZE, **f32)
        self._v = torch.empty(KV_SIZE, **f32)
        self._attn_out = torch.empty(Q_SIZE, **f32)
        self._mlp_inter = torch.empty(INTERMEDIATE_SIZE, **f32)
        self._norm_out = torch.empty(HIDDEN_SIZE, **f32)
        self._bmax_vals = torch.empty(4096, **f32)
        self._bmax_idxs = torch.empty(4096, dtype=torch.int32, device="cuda")
        self._out_token = torch.empty(1, dtype=torch.int32, device="cuda")

    def step(self, token_id: int) -> int:
        """One decode step. Returns the argmax-sampled next token id."""
        if self._position >= self.config.max_seq_len:
            raise RuntimeError(
                f"KV cache full at {self._position}/{self.config.max_seq_len} — call reset()"
            )
        self._decode_op(
            self._out_token,
            int(token_id),
            self._embed_weight,
            self._layer_weights_packed,
            self._final_norm_weight,
            self._lm_head_weight,
            self._cos_table,
            self._sin_table,
            self._k_cache,
            self._v_cache,
            self._hidden,
            self._act,
            self._res,
            self._q,
            self._k,
            self._v,
            self._attn_out,
            self._mlp_inter,
            self._norm_out,
            self._bmax_vals,
            self._bmax_idxs,
            NUM_LAYERS,
            self._position,
            self.config.max_seq_len,
            self._attn_scale,
        )
        self._position += 1
        return int(self._out_token.item())

    def step_sample(
        self,
        token_id: int,
        temperature: float = 0.7,
        top_k: int = 40,
        repetition_penalty: float = 1.3,
        recent_window: int = 64,
        recent_tokens: list[int] | None = None,
    ) -> int:
        """Decode one token with temperature + top-k + repetition penalty.

        The kernel's LM head runs in two phases: phase 1 emits per-vocab-shard
        top-1 candidates into block_max_vals/idxs (1184 entries), phase 2
        reduces them to a single argmax. By reading the phase-1 output
        directly we get a ~1184-candidate sampling pool with zero CUDA
        changes. Coverage is approximate — each shard contributes its local
        max, not the true global top-1184 — but in practice the top tokens
        scatter across shards (vocab=151k, ~128 tokens/shard) so the pool
        captures the relevant probability mass.

        Sampling itself runs on CPU: keeping it on the GPU stream deadlocks
        against the persistent megakernel launches on turn 2 (observed
        empirically). The CPU hop is ~0.5 ms per token.
        """
        if self._position >= self.config.max_seq_len:
            raise RuntimeError(
                f"KV cache full at {self._position}/{self.config.max_seq_len}"
            )
        self._decode_op(
            self._out_token, int(token_id), self._embed_weight,
            self._layer_weights_packed, self._final_norm_weight,
            self._lm_head_weight, self._cos_table, self._sin_table,
            self._k_cache, self._v_cache, self._hidden, self._act, self._res,
            self._q, self._k, self._v, self._attn_out, self._mlp_inter,
            self._norm_out, self._bmax_vals, self._bmax_idxs,
            NUM_LAYERS, self._position, self.config.max_seq_len, self._attn_scale,
        )
        self._position += 1
        # Cheap sync: .item() forces the kernel queue to drain before we
        # read block_max_vals from the host.
        _ = int(self._out_token.item())

        # Move candidates to CPU and sample.
        N = 1184
        vals = self._bmax_vals[:N].float().cpu()
        idxs = self._bmax_idxs[:N].long().cpu()
        valid = idxs >= 0
        vals = vals[valid]
        idxs = idxs[valid]

        if repetition_penalty != 1.0 and recent_tokens:
            recent = torch.tensor(
                recent_tokens[-recent_window:], dtype=torch.long
            )
            if recent.numel() > 0:
                mask = torch.isin(idxs, recent)
                vals = torch.where(
                    mask,
                    torch.where(
                        vals > 0,
                        vals / repetition_penalty,
                        vals * repetition_penalty,
                    ),
                    vals,
                )

        if 0 < top_k < len(vals):
            top_vals, top_pos = torch.topk(vals, top_k)
            top_idxs = idxs[top_pos]
        else:
            top_vals, top_idxs = vals, idxs

        if temperature <= 0.01:
            return int(top_idxs[top_vals.argmax()].item())

        logits = top_vals / temperature
        probs = torch.softmax(logits, dim=0)
        choice = torch.multinomial(probs, 1).item()
        return int(top_idxs[choice].item())

    def reset(self) -> None:
        self._position = 0
        self._k_cache.zero_()
        self._v_cache.zero_()

    @property
    def position(self) -> int:
        return self._position

    def prefill(self, token_ids: list[int]) -> int:
        """Step through a prompt and return the first generated token.

        Sequential one-token-at-a-time (the megakernel has no batched
        prefill). At ~1 ms/tok this adds ~50-100 ms for a typical chat prompt.
        """
        if not token_ids:
            raise ValueError("prefill needs at least one token")
        last = token_ids[0]
        for tid in token_ids[:-1]:
            last = self.step(tid)
        return self.step(token_ids[-1])
