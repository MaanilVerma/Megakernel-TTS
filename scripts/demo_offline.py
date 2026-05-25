"""Offline end-to-end demo: input WAV → STT → megakernel LLM → TTS → output WAV.

This bypasses WebRTC entirely. Use when you can't get a browser through your
NAT to the GPU box (TURN-less environments). Produces a self-contained
artifact set you can record / play back.

Run:
    python scripts/demo_offline.py path/to/input.wav

Writes alongside the input:
    demo_transcript.txt   — Whisper STT output
    demo_response.txt     — megakernel LLM response
    demo_response.wav     — Qwen3-TTS audio of the response

For a quick "synthetic user" run with no input mic, pass --synthetic and a
text prompt; we skip STT and just drive the LLM + TTS.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
import wave
from pathlib import Path

import httpx
import numpy as np

log = logging.getLogger(__name__)
LLM_URL = "http://localhost:8001/v1/chat/completions"


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        frames = w.readframes(n)
        ch = w.getnchannels()
        sw = w.getsampwidth()
    if sw == 2:
        a = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        raise ValueError(f"unsupported sample width {sw}; use 16-bit PCM WAV")
    if ch == 2:
        a = a.reshape(-1, 2).mean(axis=1)
    return a, sr


def _write_wav_int16(path: Path, samples: np.ndarray, sr: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())


def transcribe(audio: np.ndarray, sr: int) -> str:
    """Run faster-whisper on CPU (tiny.en + int8 — fast enough for short clips)."""
    from faster_whisper import WhisperModel

    if sr != 16000:
        # Naive linear resample to 16k (Whisper expects 16k mono)
        target_n = int(len(audio) * 16000 / sr)
        audio = np.interp(np.linspace(0, len(audio) - 1, target_n), np.arange(len(audio)), audio)
    log.info("loading whisper (tiny.en, cpu, int8)…")
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    t0 = time.perf_counter()
    segments, info = model.transcribe(audio.astype(np.float32), language="en")
    text = " ".join(seg.text for seg in segments).strip()
    log.info("STT: %.2fs, %.1f%% prob, %r", time.perf_counter() - t0, info.language_probability * 100, text)
    return text


async def chat(user_text: str) -> tuple[str, dict]:
    """Call the megakernel HTTP server. Returns (assistant_text, timing_dict)."""
    system = (
        "You are a friendly voice assistant running entirely on a single RTX 5090. "
        "Reply in one or two short sentences. Never use markdown or special characters."
    )
    payload = {
        "model": "qwen3-0.6b-megakernel",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
        "max_tokens": 100,
    }
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(LLM_URL, json=payload)
        r.raise_for_status()
        body = r.json()
    wall = time.perf_counter() - t0
    text = body["choices"][0]["message"]["content"]
    timing = {"wall_s": wall, "tokens": body["usage"]["completion_tokens"]}
    log.info("LLM: %.2fs, %d tok, %r", wall, timing["tokens"], text)
    return text, timing


def synthesize(text: str) -> tuple[np.ndarray, int, dict]:
    """Stream Qwen3-TTS, collect all chunks, return concat'd float32 audio."""
    import torch
    from qwen_tts import Qwen3TTSModel

    log.info("loading Qwen3-TTS (this takes ~10s)…")
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    if hasattr(model, "enable_streaming_optimizations"):
        model.enable_streaming_optimizations(decode_window_frames=80)

    prompt = model.create_voice_clone_prompt(
        ref_audio="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone_2.wav",
        ref_text="Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you.",
        x_vector_only_mode=False,
    )

    chunks: list[np.ndarray] = []
    sr = 24000
    t0 = time.perf_counter()
    first_chunk_t: float | None = None
    for pcm, chunk_sr in model.stream_generate_voice_clone(
        text=text, language="English", voice_clone_prompt=prompt,
        emit_every_frames=8, decode_window_frames=80,
    ):
        if first_chunk_t is None:
            first_chunk_t = time.perf_counter() - t0
        chunks.append(pcm)
        sr = chunk_sr
    wall = time.perf_counter() - t0

    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    audio_s = len(audio) / sr
    timing = {
        "wall_s": wall,
        "ttfc_ms": (first_chunk_t or 0) * 1000,
        "audio_s": audio_s,
        "rtf": wall / max(audio_s, 1e-9),
    }
    log.info("TTS: TTFC=%.0fms, wall=%.2fs, audio=%.2fs, RTF=%.3f",
             timing["ttfc_ms"], timing["wall_s"], timing["audio_s"], timing["rtf"])
    return audio, sr, timing


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", help="Input WAV file (16-bit PCM mono).")
    parser.add_argument("--synthetic", help="Skip STT; use this text as user prompt.")
    parser.add_argument("--out-dir", default=".", help="Where to write demo_* artifacts.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Step 1: get user text (STT or synthetic)
    if args.synthetic:
        user_text = args.synthetic
        log.info("USER (synthetic): %r", user_text)
    else:
        if not args.input:
            parser.error("provide input WAV path or --synthetic")
        audio, sr = _read_wav(Path(args.input))
        user_text = transcribe(audio, sr)
        (out / "demo_transcript.txt").write_text(user_text)

    # Step 2: LLM
    response_text, llm_timing = await chat(user_text)
    (out / "demo_response.txt").write_text(response_text)

    # Step 3: TTS
    audio, sr, tts_timing = synthesize(response_text)
    pcm_i16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    _write_wav_int16(out / "demo_response.wav", pcm_i16, sr)

    # Summary
    print()
    print("=" * 60)
    print(f"USER:      {user_text!r}")
    print(f"ASSISTANT: {response_text!r}")
    print(f"LLM:       {llm_timing['wall_s']*1000:.0f} ms,  {llm_timing['tokens']} tok")
    print(f"TTS:       TTFC {tts_timing['ttfc_ms']:.0f} ms, RTF {tts_timing['rtf']:.3f}, "
          f"audio {tts_timing['audio_s']:.1f}s")
    print(f"Audio:     {out / 'demo_response.wav'}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
