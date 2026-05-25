"""TTS service frame contract — CPU-runnable via stubbed Qwen3TTSModel.

We don't load any real model. The test patches `_voice_prompt` and the
`stream_generate_voice_clone` method on the service instance so the frame
ordering, audio-rate negotiation, and interruption cleanup can all be
validated without a GPU.
"""

from __future__ import annotations

from typing import AsyncGenerator

import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (  # noqa: E402
    ErrorFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)

from src.tts_service import Qwen3TTSStreamingService  # noqa: E402


def _make_service(chunks: list[tuple[np.ndarray, int]], raises: Exception | None = None):
    """Build a Qwen3TTSStreamingService without touching CUDA or qwen_tts."""
    svc = Qwen3TTSStreamingService.__new__(Qwen3TTSStreamingService)
    # Manually initialize TTSService parent's minimum required state.
    from pipecat.services.tts_service import TTSService
    TTSService.__init__(svc, sample_rate=24_000)

    svc._language = "English"
    svc._emit_every = 8
    svc._decode_window = 80
    svc._voice_prompt = {"fake": True}

    class _FakeModel:
        def stream_generate_voice_clone(self, *args, **kwargs):
            if raises is not None:
                raise raises
            for c in chunks:
                yield c

    svc._model = _FakeModel()

    # Reset metrics object so the test sees a clean slate.
    from src.tts_service import TTSMetrics
    svc._last_metrics = TTSMetrics()
    return svc


async def _drain(svc, text: str) -> list:
    out = []
    async for frame in svc.run_tts(text):
        out.append(frame)
    return out


@pytest.mark.asyncio
async def test_normal_utterance_frame_order() -> None:
    # 3 chunks of 80 ms each (24 kHz × 0.08 s = 1920 samples)
    chunks = [(np.zeros(1920, dtype=np.float32), 24_000) for _ in range(3)]
    svc = _make_service(chunks)
    frames = await _drain(svc, "hello")
    types = [type(f).__name__ for f in frames]
    assert types[0] == "TTSStartedFrame"
    assert types[-1] == "TTSStoppedFrame"
    audio = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert len(audio) == 3
    for f in audio:
        assert f.sample_rate == 24_000
        assert f.num_channels == 1
        # 1920 samples × 2 bytes/sample
        assert len(f.audio) == 3840


@pytest.mark.asyncio
async def test_metrics_recorded_correctly() -> None:
    chunks = [(np.zeros(1920, dtype=np.float32), 24_000) for _ in range(5)]
    svc = _make_service(chunks)
    async for _ in svc.run_tts("test"):
        pass
    m = svc.last_metrics
    assert m.chunks == 5
    assert m.ttfc_s > 0
    assert m.ttfc_s < m.total_wall_s
    assert m.audio_seconds == pytest.approx(0.4, abs=0.01)  # 5 × 80 ms


@pytest.mark.asyncio
async def test_producer_error_emits_error_frame_and_stop() -> None:
    svc = _make_service([], raises=RuntimeError("model exploded"))
    frames = await _drain(svc, "doomed")
    types = [type(f).__name__ for f in frames]
    assert types[0] == "TTSStartedFrame"
    assert "ErrorFrame" in types
    assert types[-1] == "TTSStoppedFrame"


@pytest.mark.asyncio
async def test_consumer_breakout_doesnt_hang() -> None:
    """Pipecat interruption breaks out of run_tts mid-utterance."""
    chunks = [(np.zeros(1920, dtype=np.float32), 24_000) for _ in range(100)]
    svc = _make_service(chunks)
    received = 0
    async for frame in svc.run_tts("very long utterance"):
        if isinstance(frame, TTSAudioRawFrame):
            received += 1
            if received >= 3:
                break
    # If this returns, cleanup worked. If it hangs, the producer thread is stuck.
    assert received == 3
