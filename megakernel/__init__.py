"""Megakernel extension for Qwen3-0.6B.

Vendored verbatim from github.com/AlpinDale/qwen_megakernel @ HEAD (MIT).
**No source-level modifications** — we run the kernel on its native target
(Qwen3-0.6B as our conversational LLM) rather than retargeting it. See
README.md "Pivot" section for why.
"""

from megakernel.build import get_extension  # re-export

# We do NOT JIT-build at import time. The build happens on first Decoder
# instantiation (inside decoder.py) so test files that only import classes
# for type-checking or stubbing don't trigger a CUDA compile.
from megakernel.decoder import BaseDecoder, load_base_weights  # noqa: E402

__all__ = ["BaseDecoder", "load_base_weights"]
