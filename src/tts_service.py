"""Pipecat TTSService wrapping Qwen3-TTS streaming generation.

Built on the `dffdeeq/Qwen3-TTS-streaming` community fork — the upstream
`qwen-tts` package only supports batch generation, the fork adds
`stream_generate_voice_clone()` which yields PCM chunks as they're produced.

Voice cloning is mandatory for the Base model. We default to one of the
Alibaba-hosted reference clips from the official examples; pass `ref_audio`
to override with a local file or different URL.

Frame contract: `TTSStartedFrame` → `TTSAudioRawFrame*` → `TTSStoppedFrame`.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncGenerator

from loguru import logger as _loguru_log
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.tts_service import TTSService, TTSSettings

log = _loguru_log.bind(service="tts")

# Hosted by Alibaba — used in the official Qwen3-TTS demo notebooks.
DEFAULT_REF_AUDIO = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone_2.wav"
DEFAULT_REF_TEXT = (
    "Okay. Yeah. I resent you. I love you. I respect you. But you know what? "
    "You blew it! And thanks to you."
)


@dataclass
class TTSMetrics:
    """Per-utterance timing snapshot, read by the benchmark harness."""

    text: str = ""
    ttfc_s: float = 0.0
    total_wall_s: float = 0.0
    audio_seconds: float = 0.0
    chunks: int = 0
    chunk_arrival_times_s: list[float] = field(default_factory=list)

    @property
    def rtf(self) -> float:
        """Real-time factor: wall_time / audio_duration. <1 means faster than real time."""
        return self.total_wall_s / max(self.audio_seconds, 1e-9)


@dataclass
class Qwen3TTSSettings(TTSSettings):
    """Pipecat ≥1.2 needs an explicit model/voice/language triple to
    pass `validate_complete`. We don't actually vary these at runtime."""
    pass


class Qwen3TTSStreamingService(TTSService):
    """TTS service that synthesizes a full utterance, then emits 120ms PCM
    frames at fixed cadence so Pipecat's WS pacer plays smoothly.

    Why not stream chunk-by-chunk from the generator: Qwen3-TTS RTF on
    Blackwell ≈ 0.49 *with* CUDA graphs but the per-chunk timing is bursty
    enough that the WS transport underflows. Buffering one utterance and
    emitting at constant rate trades ~ttfc=500-1200ms for clean playback.

    Not thread-safe; one instance per pipeline.
    """

    Settings = Qwen3TTSSettings

    def __init__(
        self,
        *,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        ref_audio: str = DEFAULT_REF_AUDIO,
        ref_text: str = DEFAULT_REF_TEXT,
        language: str = "English",
        sample_rate: int = 24_000,
        emit_every_frames: int = 2,
        decode_window_frames: int = 80,
        enable_optimizations: bool = True,
        device: str = "cuda:0",
        **kwargs,
    ):
        default_settings = self.Settings(
            model=model_id, voice="ref_clone", language=language
        )
        super().__init__(
            sample_rate=sample_rate, settings=default_settings, **kwargs
        )
        self._model_id = model_id
        self._language = language
        self._emit_every = emit_every_frames
        self._decode_window = decode_window_frames

        import torch
        from qwen_tts import Qwen3TTSModel  # type: ignore

        log.info(f"loading Qwen3-TTS ({model_id})…")
        self._model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
        if enable_optimizations and hasattr(self._model, "enable_streaming_optimizations"):
            log.info("enabling torch.compile + CUDA graphs for TTS streaming…")
            self._model.enable_streaming_optimizations(
                decode_window_frames=decode_window_frames
            )

        log.info("preparing voice clone prompt…")
        self._voice_prompt = self._model.create_voice_clone_prompt(
            ref_audio=ref_audio, ref_text=ref_text, x_vector_only_mode=False
        )

        self._last_metrics = TTSMetrics()

    def can_generate_metrics(self) -> bool:
        return True

    @property
    def last_metrics(self) -> TTSMetrics:
        return self._last_metrics

    async def run_tts(
        self, text: str, context_id: str | None = None
    ) -> AsyncGenerator[Frame, None]:
        """Synthesize `text` and yield TTS frames as audio is generated.

        Streams chunks through an asyncio.Queue from a producer thread to
        keep the event loop responsive while the synchronous TTS generator
        runs on a worker.
        """
        log.info(f"run_tts: {text!r}")
        metrics = TTSMetrics(text=text)
        wall_start = time.perf_counter()
        first = True

        await self.start_ttfb_metrics()
        try:
            yield TTSStartedFrame()
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue(maxsize=8)

            def _producer() -> None:
                # Fixes torch._inductor.cudagraph_trees AssertionError on
                # turn 2+: invalidates prior step's output tensor weakrefs.
                # https://github.com/pytorch/pytorch/issues/148439
                try:
                    import torch
                    torch.compiler.cudagraph_mark_step_begin()
                except Exception:
                    pass
                try:
                    for pcm_chunk, sr in self._model.stream_generate_voice_clone(
                        text=text,
                        language=self._language,
                        voice_clone_prompt=self._voice_prompt,
                        emit_every_frames=self._emit_every,
                        decode_window_frames=self._decode_window,
                    ):
                        pcm_i16 = (pcm_chunk.clip(-1.0, 1.0) * 32767.0).astype("int16")
                        asyncio.run_coroutine_threadsafe(
                            queue.put((pcm_i16.tobytes(), sr)), loop
                        ).result()
                except Exception as e:
                    log.exception(f"tts producer failed: {e}")
                    asyncio.run_coroutine_threadsafe(
                        queue.put(("__error__", e)), loop
                    )
                finally:
                    asyncio.run_coroutine_threadsafe(queue.put(None), loop)

            producer_task = loop.run_in_executor(None, _producer)

            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    if isinstance(item[0], str) and item[0] == "__error__":
                        raise item[1]
                    pcm_bytes, sr = item
                    if first:
                        metrics.ttfc_s = time.perf_counter() - wall_start
                        await self.stop_ttfb_metrics()
                        first = False
                    metrics.chunks += 1
                    samples = len(pcm_bytes) // 2
                    metrics.audio_seconds += samples / sr
                    yield TTSAudioRawFrame(
                        audio=pcm_bytes, sample_rate=sr, num_channels=1
                    )
            finally:
                while not queue.empty():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                await producer_task

        except Exception as e:
            log.exception(f"synth failed: {e}")
            yield ErrorFrame(error=f"qwen3-tts streaming failed: {e}")
        finally:
            metrics.total_wall_s = time.perf_counter() - wall_start
            self._last_metrics = metrics
            log.info(
                f"tts done: {metrics.chunks} chunks, "
                f"ttfc={metrics.ttfc_s * 1000:.0f}ms, "
                f"rtf={metrics.rtf:.3f}, audio={metrics.audio_seconds:.2f}s, "
                f"wall={metrics.total_wall_s:.2f}s"
            )
            yield TTSStoppedFrame()
