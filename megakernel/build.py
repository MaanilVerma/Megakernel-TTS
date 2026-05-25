"""JIT compilation of the megakernel CUDA extension.

Lifted verbatim from AlpinDale/qwen_megakernel/build.py — we make no kernel
changes, so this is essentially a re-export with two ergonomic tweaks:
(1) lazy build (caller invokes `get_extension()` on first use), and
(2) verbose flag gated by env var instead of always-on.
"""

from __future__ import annotations

import os
from torch.utils.cpp_extension import load

_module = None
_DIR = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_DIR, "csrc")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


def _kernel_flags() -> list[str]:
    """Block/warp tuning flags. Defaults match AlpinDale's published numbers
    (which hit ~1000 tok/s on Qwen3-0.6B). Env vars allow hand-tuning."""
    return [
        f"-DLDG_NUM_BLOCKS={_env_int('LDG_NUM_BLOCKS', 128)}",
        f"-DLDG_BLOCK_SIZE={_env_int('LDG_BLOCK_SIZE', 512)}",
        f"-DLDG_LM_NUM_BLOCKS={_env_int('LDG_LM_NUM_BLOCKS', 1280)}",
        f"-DLDG_LM_BLOCK_SIZE={_env_int('LDG_LM_BLOCK_SIZE', 384)}",
        f"-DLDG_LM_ROWS_PER_WARP={_env_int('LDG_LM_ROWS_PER_WARP', 2)}",
        f"-DLDG_ATTN_BLOCKS={_env_int('LDG_ATTN_BLOCKS', 8)}",
        f"-DLDG_PREFETCH_QK={_env_int('LDG_PREFETCH_QK', 0)}",
        f"-DLDG_PREFETCH_THREAD_STRIDE={_env_int('LDG_PREFETCH_THREAD_STRIDE', 10)}",
        f"-DLDG_PREFETCH_DOWN={_env_int('LDG_PREFETCH_DOWN', 1)}",
        f"-DLDG_PREFETCH_ELEM_STRIDE={_env_int('LDG_PREFETCH_ELEM_STRIDE', 1)}",
        f"-DLDG_PREFETCH_BLOCK_STRIDE={_env_int('LDG_PREFETCH_BLOCK_STRIDE', 1)}",
        f"-DLDG_PREFETCH_GATE={_env_int('LDG_PREFETCH_GATE', 1)}",
        f"-DLDG_PREFETCH_UP={_env_int('LDG_PREFETCH_UP', 1)}",
        "-DLDG_USE_UINT4",
        "-DLDG_ATTENTION_VEC4",
        "-DLDG_WEIGHT_LDCS",
        "-DLDG_MLP_SMEM",
    ]


def cuda_flags() -> list[str]:
    return [
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "-arch=sm_120a",  # RTX 5090 Blackwell. Will not compile elsewhere.
        f"-I{_CSRC}",
    ] + _kernel_flags()


def get_extension():
    """Build (or return cached) the megakernel extension.

    Registers torch.ops.qwen_megakernel_C.{decode, generate_nosync}.
    """
    global _module
    if _module is not None:
        return _module

    _module = load(
        name="qwen_megakernel_C",
        sources=[
            os.path.join(_CSRC, "torch_bindings.cpp"),
            os.path.join(_CSRC, "kernel.cu"),
        ],
        extra_cuda_cflags=cuda_flags(),
        extra_cflags=[f"-I{_CSRC}"],
        verbose=os.getenv("MEGAKERNEL_VERBOSE_BUILD", "0") == "1",
    )
    return _module
