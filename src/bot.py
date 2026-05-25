"""Pipecat voice agent over WebSocket (TCP-only).

WebSocket instead of WebRTC because the Vast.ai container only exposes TCP
ports — WebRTC's UDP media flow requires a paid TURN relay we don't have.
WebSocket audio rides the same cloudflared tunnel that proxies the HTTP
signaling. Trade-off: marginally higher latency than WebRTC, but works
across every NAT scenario without external relays.

Pipeline:
    transport.input → WhisperSTT (CPU, int8)
        → user_aggregator → OpenAILLMService (→ megakernel server :8001)
        → Qwen3TTSStreamingService → transport.output → assistant_aggregator

The browser client at static/index.html is a pre-bundled esbuild output of
`@pipecat-ai/client-js` + `@pipecat-ai/websocket-transport` (no npm step).
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from src.tts_service import Qwen3TTSStreamingService

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

SYSTEM_INSTRUCTION = (
    "You are a friendly English-only voice assistant. "
    "ALWAYS respond in English, never in any other language. "
    "Reply with ONE short sentence — under 15 words. "
    "Never repeat yourself. End your reply with a period. "
    "No markdown, no bullet points, no special characters."
)


# --- TTS singleton -----------------------------------------------------------
# Qwen3-TTS load + CUDA-graph capture costs ~75s. Sharing one instance across
# all WS connections is the only way the first user turn isn't catastrophic.

_tts_service: Qwen3TTSStreamingService | None = None


def _get_tts(model_id: str) -> Qwen3TTSStreamingService:
    global _tts_service
    if _tts_service is None:
        _tts_service = Qwen3TTSStreamingService(model_id=model_id)
    return _tts_service


# --- Pipeline ----------------------------------------------------------------


async def run_bot(
    websocket: WebSocket,
    *,
    llm_base_url: str,
    llm_model: str,
    tts_model_id: str,
) -> None:
    """Run one Pipecat pipeline for the lifetime of `websocket`."""
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            # Echo is handled in the browser by muting the mic during TTS
            # playback (static/index.html) — so VAD stays at sensitive defaults.
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(
                    confidence=0.5,
                    start_secs=0.2,
                    stop_secs=0.4,
                    min_volume=0.2,
                )
            ),
            serializer=ProtobufFrameSerializer(),
        ),
    )

    # Whisper on CPU int8: faster-whisper's CTranslate2 wheel links against
    # libcublas.so.12, which isn't in the NGC PyTorch 26.01 image (CUDA 13).
    # CPU tiny.en handles a 2-3 s utterance in ~500 ms — acceptable.
    stt = WhisperSTTService(model="tiny.en", device="cpu", compute_type="int8")
    llm = OpenAILLMService(
        api_key="not-needed", base_url=llm_base_url, model=llm_model
    )
    tts = _get_tts(tts_model_id)

    context = LLMContext(
        [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": "Briefly introduce yourself."},
        ]
    )
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    # DebugObserver defined inline (one fresh class per WS connection).
    # Reusing a module-scope observer broke 2nd connections — Pipecat's
    # BaseObserver appears to carry per-pipeline state we don't see.
    class DebugObserver(BaseObserver):
        _audio_count: dict = {}

        async def on_push_frame(self, data: FramePushed):
            f = data.frame
            t = type(f).__name__
            src = type(data.source).__name__
            if t == "TTSAudioRawFrame":
                k = f"{src}:tts_audio"
                self._audio_count[k] = self._audio_count.get(k, 0) + 1
                n = self._audio_count[k]
                if n <= 3 or n % 25 == 0:
                    logger.info(
                        f"[frame] TTSAudioRawFrame #{n} from {src} "
                        f"({len(f.audio)}B @ {f.sample_rate}Hz)"
                    )
                return
            if t in {
                "UserSpeakingFrame", "OutputTransportMessageUrgentFrame",
                "InputAudioRawFrame", "BotSpeakingFrame", "HeartbeatFrame",
                "MetricsFrame", "ServiceUpdateSettingsFrame",
            }:
                return
            extra = f" text={f.text!r}" if getattr(f, "text", None) else ""
            logger.info(f"[frame] {t} from {src}{extra}")

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            # No echo cancellation on the WS path → can't distinguish "user
            # spoke" from "bot's own TTS bled into mic". Disable interruptions
            # to prevent feedback. Re-enable when moving to WebRTC (browser AEC).
            allow_interruptions=False,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[DebugObserver()],
    )

    @transport.event_handler("on_client_connected")
    async def _on_connect(_t, _c):
        logger.info("WS client connected — kicking off greeting")
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnect(_t, _c):
        logger.info("WS client disconnected")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)


# --- FastAPI -----------------------------------------------------------------


def build_app(
    *, llm_base_url: str, llm_model: str, tts_model_id: str
) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        # Pre-load TTS + run one dummy synthesis so torch.compile + CUDA-graph
        # capture happen at startup, not on the first user turn. Warmup is
        # typically ~75s but can take several minutes on cold cache as
        # cudagraph_trees records every distinct input shape it sees.
        logger.info("pre-warming Qwen3-TTS at startup…")
        svc = _get_tts(tts_model_id)
        logger.info("warming CUDA-graph compile…")
        try:
            async for _ in svc.run_tts("Warming up."):
                pass
            logger.info("CUDA graphs warm; subsequent turns RTF ~0.45")
        except Exception as e:  # noqa: BLE001 — warmup failure is non-fatal
            logger.warning(f"warmup synth failed: {e}")
        logger.info("TTS ready; accepting WS connections")
        yield

    app = FastAPI(title="megakernel-tts demo (WS)", lifespan=_lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/connect")
    async def bot_connect(request: Request) -> dict:
        """Tell the client where to open its WebSocket.

        Echoes the host the request arrived on so the URL works through
        cloudflared tunnels (which terminate TLS and set x-forwarded-proto).
        """
        host = request.headers.get("host", request.url.netloc)
        proto = request.headers.get("x-forwarded-proto", request.url.scheme)
        ws_scheme = "wss" if proto == "https" else "ws"
        return {"ws_url": f"{ws_scheme}://{host}/ws"}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        logger.info("WS accept")
        try:
            await run_bot(
                websocket,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
                tts_model_id=tts_model_id,
            )
        except Exception as e:  # noqa: BLE001
            logger.exception(f"run_bot failed: {e}")

    return app


# --- Entrypoint --------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--llm-base-url",
        default=os.getenv("LLM_BASE_URL", "http://localhost:8001/v1"),
    )
    parser.add_argument(
        "--llm-model",
        default=os.getenv("LLM_MODEL", "qwen3-0.6b-megakernel"),
    )
    parser.add_argument(
        "--tts-model",
        default=os.getenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
    )
    parser.add_argument("--verbose", "-v", action="count", default=0)
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="TRACE" if args.verbose else "INFO")

    app = build_app(
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        tts_model_id=args.tts_model,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
