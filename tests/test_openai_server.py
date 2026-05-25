"""OpenAI server contract tests, runnable on CPU.

We stub MegakernelEngine so no CUDA is required, then drive the FastAPI
app via httpx.AsyncClient and assert:

  1. /v1/models returns the expected model id
  2. /health works
  3. /v1/chat/completions streaming returns valid SSE chunks in order:
       role-only frame → content delta(s) → finish_reason=stop → [DONE]
  4. Non-streaming completion returns OpenAI-shaped JSON
  5. Prompt that exceeds context returns 400

If these contracts break, Pipecat's OpenAILLMService stops being able to
talk to our server. Keep them green.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

# Skip if FastAPI isn't installed in dev env (keeps the test suite portable).
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from httpx import ASGITransport, AsyncClient  # noqa: E402

from src.megakernel_server import build_app  # noqa: E402


class _StubDecoder:
    """Pretend BaseDecoder. Tokenizer is a tiny in-memory map."""

    class _Cfg:
        max_seq_len = 256

    def __init__(self):
        self.config = self._Cfg()
        # 0=EOS, 1..n=chars
        self._vocab = {chr(i): i + 32 for i in range(32, 96)}
        self.tokenizer = self._make_tokenizer()
        self._next_outputs: list[int] = []

    def _make_tokenizer(self):
        ns = SimpleNamespace()
        ns.eos_token_id = 0
        ns.apply_chat_template = lambda msgs, tokenize, add_generation_prompt: (
            "USER:" + "|".join(m["content"] for m in msgs) + "ASSISTANT:"
        )
        ns.encode = lambda s, add_special_tokens: [ord(c) % 100 for c in s]
        ns.decode = lambda ids, skip_special_tokens: "".join(chr(t % 95 + 32) for t in ids if t > 0)
        ns.convert_tokens_to_ids = lambda tok: -1  # no <|im_end|> in stub
        return ns


class _StubEngine:
    def __init__(self, out_tokens: list[int]):
        self.decoder = _StubDecoder()
        self._out = out_tokens
        self._lock = asyncio.Lock()

    async def generate(self, prompt_ids, max_tokens, stop_token_ids):
        async with self._lock:
            for tok in self._out[:max_tokens]:
                if tok in stop_token_ids:
                    return
                yield tok


@pytest.mark.asyncio
async def test_health_and_models_endpoints() -> None:
    engine = _StubEngine([65, 66, 67])
    app = build_app(engine)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        m = await client.get("/v1/models")
        assert m.status_code == 200
        assert m.json()["data"][0]["id"] == "qwen3-0.6b-megakernel"


@pytest.mark.asyncio
async def test_chat_completions_non_streaming() -> None:
    engine = _StubEngine([65, 66, 67])  # "ABC"
    app = build_app(engine)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-0.6b-megakernel",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "max_tokens": 10,
            },
        )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert len(body["choices"][0]["message"]["content"]) > 0
    assert body["usage"]["completion_tokens"] == 3


@pytest.mark.asyncio
async def test_chat_completions_streaming_sse_shape() -> None:
    engine = _StubEngine([65, 66, 67])  # short reply
    app = build_app(engine)
    chunks: list[dict] = []
    saw_done = False
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "qwen3-0.6b-megakernel",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "max_tokens": 10,
            },
        ) as r:
            assert r.status_code == 200
            assert "text/event-stream" in r.headers["content-type"]
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    saw_done = True
                    break
                chunks.append(json.loads(payload))

    assert saw_done, "missing [DONE] terminator"
    assert chunks, "no SSE chunks emitted"
    # Last non-[DONE] chunk must report finish_reason
    last = chunks[-1]
    assert last["choices"][0]["finish_reason"] == "stop"
    # At least one chunk should have content
    deltas = [c["choices"][0]["delta"].get("content", "") for c in chunks]
    assert any(d for d in deltas)


@pytest.mark.asyncio
async def test_prompt_over_context_returns_400() -> None:
    engine = _StubEngine([])
    engine.decoder.config = SimpleNamespace(max_seq_len=8)
    app = build_app(engine)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-0.6b-megakernel",
                "messages": [{"role": "user", "content": "x" * 50}],
                "stream": False,
                "max_tokens": 100,
            },
        )
    assert r.status_code == 400
    assert "exceeds context" in r.json()["detail"]
