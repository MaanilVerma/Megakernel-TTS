"""Shared fixtures.

GPU tests auto-skip if no sm_120 is present, so the suite still runs
partly on CPU dev boxes for syntax / contract regressions.
"""

from __future__ import annotations

import pytest

try:
    import torch  # type: ignore

    HAS_CUDA = torch.cuda.is_available()
    if HAS_CUDA:
        _major, _minor = torch.cuda.get_device_capability()
        HAS_SM120 = _major >= 12
    else:
        HAS_SM120 = False
except Exception:  # pragma: no cover
    HAS_CUDA = False
    HAS_SM120 = False


needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA GPU")
needs_sm120 = pytest.mark.skipif(
    not HAS_SM120, reason="megakernel needs sm_120 (RTX 5090 / Blackwell)"
)
