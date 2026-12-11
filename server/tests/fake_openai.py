"""Fake OpenAI-compatible server: chat (streaming SSE), audio transcriptions and speech (PCM).

Stands in for a vLLM endpoint plus the speech server in tests, and records every request.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse


class FakeOpenAI:
    def __init__(self) -> None:
        self.reply = "Hello there! How are you today?"
        self.transcript = "hi there"
        self.reject_images = False  # answer 400 to image input, like a text-only model on vLLM
        self.reject_tools = False   # answer 400 to tools, like vLLM without --enable-auto-tool-choice
        # Scripted streamed replies, used one per chat request before falling back to `reply`:
        # {"content": "Let me check.", "tool_calls": [{"name": "web_search", "arguments": {"query": "x"}}]}
        self.script: list[dict] = []
        self.summary = "We chatted about her day."  # answer to non-streamed requests (end-of-call summary)
        self.summary_requests: list[dict] = []
        self.reasoning = ""  # sent first as delta.reasoning_content, like vLLM's --reasoning-parser
        self.first_token_delay = 0.0
        self.tts_seconds_per_word = 0.08
        self.tts_chunk_delay = 0.0
        self.chat_requests: list[dict] = []
        self.stt_requests: list[dict] = []
        self.tts_requests: list[dict] = []
        self.app = self._build()
        self.server: uvicorn.Server | None = None
        self.base = ""

    def _build(self) -> FastAPI:
        app = FastAPI()

        @app.get("/v1/models")
        async def models():
            return {"object": "list", "data": [{"id": "fake-llm", "object": "model"}]}

        @app.post("/v1/chat/completions")
        async def chat(request: Request):
            body = await request.json()
            if not body.get("stream"):
                self.summary_requests.append(body)
                return {"choices": [{"index": 0, "message": {"role": "assistant", "content": self.summary}}]}
            self.chat_requests.append(body)
            if self.reject_images and any(isinstance(m["content"], list) for m in body["messages"]):
                return JSONResponse({"error": {"message": "this model does not support image input"}}, status_code=400)
            if self.reject_tools and body.get("tools"):
                return JSONResponse({"error": {"message": '"auto" tool choice requires --enable-auto-tool-choice'}},
                                    status_code=400)
            step = self.script.pop(0) if self.script else {"content": self.reply}

            async def stream():
                await asyncio.sleep(self.first_token_delay)
                for word in self.reasoning.split():
                    piece = {"choices": [{"index": 0, "delta": {"reasoning_content": word + " "}}]}
                    yield f"data: {json.dumps(piece)}\n\n"
                for word in (step.get("content") or "").split():
                    piece = {"choices": [{"index": 0, "delta": {"content": word + " "}}]}
                    yield f"data: {json.dumps(piece)}\n\n"
                    await asyncio.sleep(0.005)
                for i, call in enumerate(step.get("tool_calls") or []):
                    args = json.dumps(call.get("arguments", {}))
                    head = {"index": i, "id": f"chatcmpl-tool-{i}", "type": "function",
                            "function": {"name": call["name"], "arguments": ""}}
                    for part in ({"tool_calls": [head]},  # arguments arrive in pieces, as from vLLM
                                 {"tool_calls": [{"index": i, "function": {"arguments": args[: len(args) // 2]}}]},
                                 {"tool_calls": [{"index": i, "function": {"arguments": args[len(args) // 2:]}}]}):
                        yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': part}]})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")

        @app.post("/v1/audio/transcriptions")
        async def transcriptions(file: UploadFile = File(...), model: str = Form(""), language: str = Form("")):
            data = await file.read()
            self.stt_requests.append({"bytes": len(data), "model": model, "language": language, "wav": data})
            return JSONResponse({"text": self.transcript})

        @app.post("/v1/audio/speech")
        async def speech(request: Request):
            body = await request.json()
            self.tts_requests.append(body)
            n = int(24000 * self.tts_seconds_per_word * max(1, len(body["input"].split())))
            t = np.arange(n) / 24000
            pcm = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2").tobytes()

            async def stream():
                for i in range(0, len(pcm), 4801):  # odd sizes on purpose: samples split across chunks
                    yield pcm[i:i + 4801]
                    await asyncio.sleep(self.tts_chunk_delay)

            return StreamingResponse(stream(), media_type="audio/pcm")

        return app

    def start(self) -> str:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=self.server.run, daemon=True).start()
        for _ in range(200):
            if self.server.started:
                break
            time.sleep(0.02)
        self.base = f"http://127.0.0.1:{port}/v1"
        return self.base

    def stop(self) -> None:
        if self.server:
            self.server.should_exit = True
