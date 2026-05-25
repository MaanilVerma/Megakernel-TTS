"""OpenAI-compatible HTTP wrapper around AlpinDale's megakernel.

Exposes:
    POST /v1/chat/completions  — SSE streaming, OpenAI shape
    GET  /v1/models            — lists "qwen3-0.6b-megakernel"
    GET  /health

Why an HTTP boundary instead of an in-process Pipecat plugin:

  * Pipecat already ships OpenAILLMService with streaming + context +
    interruption handling. Treating the megakernel as "yet another OpenAI
    endpoint" reuses all of it for free.
  * Same operational shape as Ollama / vLLM / llama.cpp server — easy for
    a reviewer to mentally model.
  * Decouples the GPU process from the asyncio voice loop, so either can
    be restarted independently.

Concurrency:
  One BaseDecoder per process. The kernel's KV cache is stateful and not
  thread-safe; concurrent requests would corrupt each other. We serialize
  on an asyncio.Lock. A real deployment would run a worker pool of decoders.

Sampling:
  The kernel's LM head computes argmax-per-block then a final argmax. The
  per-block top-1 buffers are exposed in `BaseDecoder.step_sample`, which
  applies temperature + top-k + repetition penalty in Python without
  modifying any CUDA. This is what unlocks coherent multi-turn chat;
  pure argmax on Qwen3-0.6B falls into "I am here for you. I am here for
  you. ..." loops within ~10 tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

MODEL_ID = "qwen3-0.6b-megakernel"
SERVED_FROM = "Qwen/Qwen3-0.6B"


# --- Request schema ----------------------------------------------------------


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    stream: bool = False
    # Greedy argmax loops past ~40 tokens; sampling tolerates more. Hard
    # cap both regardless of client request to bound per-turn latency.
    max_tokens: int = Field(default=60, ge=1, le=120)
    # Sampling params — temperature>0 routes through BaseDecoder.step_sample
    # (host-side top-k + repetition penalty over per-block top-1 candidates).
    temperature: float = 0.7
    top_k: int = 40
    repetition_penalty: float = 1.3
    stop: Optional[list[str]] = None


# --- Engine ------------------------------------------------------------------


class MegakernelEngine:
    """One loaded BaseDecoder + an asyncio.Lock that serializes access."""

    def __init__(
        self, model_name: str = SERVED_FROM, use_cuda_graph: bool = False
    ):
        from megakernel.decoder import BaseDecoder

        log.info("loading %s via megakernel…", model_name)
        self.decoder = BaseDecoder(model_name=model_name, verbose=True)
        self._lock = asyncio.Lock()
        self._graph_runner = None

        if use_cuda_graph:
            # Bonus path: captures the per-token decode in a CUDA graph to
            # eliminate host launch overhead. Experimental — see cuda_graph.py.
            from src.cuda_graph import MegakernelCUDAGraphRunner

            log.info("capturing CUDA graph…")
            self._graph_runner = MegakernelCUDAGraphRunner(self.decoder)

    def _step(self, token_id: int) -> int:
        if self._graph_runner is not None:
            return self._graph_runner.step(token_id)
        return self.decoder.step(token_id)

    def _step_sample(
        self,
        token_id: int,
        temperature: float,
        top_k: int,
        repetition_penalty: float,
        recent_tokens: list[int],
    ) -> int:
        return self.decoder.step_sample(
            token_id,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            recent_tokens=recent_tokens,
        )

    async def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_token_ids: set[int],
        temperature: float = 0.0,
        top_k: int = 40,
        repetition_penalty: float = 1.0,
    ) -> AsyncGenerator[int, None]:
        """Yield token ids one at a time. Holds the engine lock for the
        full request; concurrent callers wait."""
        async with self._lock:
            loop = asyncio.get_running_loop()
            self.decoder.reset()

            # Prefill: sequential per-token, ~1ms each.
            tok = await loop.run_in_executor(
                None, self.decoder.prefill, prompt_ids
            )
            if tok in stop_token_ids:
                return
            yield tok

            history: list[int] = [tok]
            tokenizer = self.decoder.tokenizer
            sentence_end = (".", "!", "?")
            use_sampling = temperature > 0.01

            for _ in range(max_tokens - 1):
                if use_sampling:
                    tok = await loop.run_in_executor(
                        None,
                        self._step_sample,
                        tok,
                        temperature,
                        top_k,
                        repetition_penalty,
                        history,
                    )
                else:
                    tok = await loop.run_in_executor(None, self._step, tok)

                if tok in stop_token_ids:
                    return
                history.append(tok)
                yield tok

                # Early-stop heuristics: end on sentence boundary, and (for
                # greedy only) trip on detected 12-char tail repetition.
                if len(history) >= 5:
                    text = tokenizer.decode(history, skip_special_tokens=True)
                    if any(text.rstrip().endswith(c) for c in sentence_end):
                        return
                    if not use_sampling and len(text) >= 30:
                        tail = text[-12:]
                        if tail in text[:-12]:
                            return


# --- Chat template -----------------------------------------------------------


def _apply_qwen_chat_template(
    tokenizer, messages: list[ChatMessage]
) -> list[int]:
    """Render OpenAI-shape messages into Qwen3 input ids.

    `enable_thinking=False` suppresses the `<think>…</think>` reasoning
    block that Qwen3 otherwise emits before the user-visible reply.
    """
    serialized = [{"role": m.role, "content": m.content} for m in messages]
    text = tokenizer.apply_chat_template(
        serialized,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


# --- SSE / non-streaming responses -------------------------------------------


def _sse_chunk(content: str, finish_reason: Optional[str] = None) -> str:
    payload = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload)}\n\n"


async def _stream_response(
    engine: MegakernelEngine,
    prompt_ids: list[int],
    max_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int = 40,
    repetition_penalty: float = 1.0,
) -> AsyncGenerator[str, None]:
    tokenizer = engine.decoder.tokenizer
    stop_ids = _stop_token_ids(tokenizer)

    yield _sse_chunk("", finish_reason=None)  # initial role frame

    buf: list[int] = []
    last_emitted = 0
    async for tok in engine.generate(
        prompt_ids,
        max_tokens,
        stop_ids,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
    ):
        buf.append(tok)
        # Decode the whole buffer each step and emit the delta. This avoids
        # partial UTF-8 surfacing when Qwen's BPE splits a multi-byte char
        # across token boundaries.
        full = tokenizer.decode(buf, skip_special_tokens=True)
        if len(full) > last_emitted:
            delta = full[last_emitted:]
            last_emitted = len(full)
            yield _sse_chunk(delta)

    yield _sse_chunk("", finish_reason="stop")
    yield "data: [DONE]\n\n"


async def _non_streaming_response(
    engine: MegakernelEngine,
    prompt_ids: list[int],
    max_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int = 40,
    repetition_penalty: float = 1.0,
) -> dict:
    tokenizer = engine.decoder.tokenizer
    stop_ids = _stop_token_ids(tokenizer)

    out: list[int] = []
    async for tok in engine.generate(
        prompt_ids,
        max_tokens,
        stop_ids,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
    ):
        out.append(tok)
    text = tokenizer.decode(out, skip_special_tokens=True)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(out),
            "total_tokens": len(prompt_ids) + len(out),
        },
    }


def _stop_token_ids(tokenizer) -> set[int]:
    """EOS + Qwen3's `<|im_end|>` chat-turn delimiter."""
    stops = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        stops.add(im_end)
    return stops


# --- FastAPI -----------------------------------------------------------------


def build_app(engine: MegakernelEngine) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        log.info("megakernel server ready")
        yield

    app = FastAPI(title="megakernel-llm", lifespan=_lifespan)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "model": MODEL_ID}

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [
                {"id": MODEL_ID, "object": "model", "owned_by": "alpindale"}
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        tokenizer = engine.decoder.tokenizer
        prompt_ids = _apply_qwen_chat_template(tokenizer, req.messages)

        max_ctx = engine.decoder.config.max_seq_len
        if len(prompt_ids) + req.max_tokens > max_ctx:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"prompt+max_tokens ({len(prompt_ids)}+{req.max_tokens}) "
                    f"exceeds context {max_ctx}"
                ),
            )

        kwargs = dict(
            temperature=req.temperature,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
        )
        if req.stream:
            return StreamingResponse(
                _stream_response(engine, prompt_ids, req.max_tokens, **kwargs),
                media_type="text/event-stream",
            )
        return await _non_streaming_response(
            engine, prompt_ids, req.max_tokens, **kwargs
        )

    return app


# --- Entrypoint --------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", default=SERVED_FROM)
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Wrap decode step in a captured CUDA graph (experimental).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    import uvicorn

    engine = MegakernelEngine(
        model_name=args.model, use_cuda_graph=args.cuda_graph
    )
    app = build_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
