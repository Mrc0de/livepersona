"""OpenAI-compatible speech endpoints for the pipeline brain.

  GET  /v1/models                  -> the two engines (also used as a reachability check)
  POST /v1/audio/transcriptions    multipart `file` (WAV) [+ model, language]  -> {"text": ...}   (faster-whisper)
  POST /v1/audio/speech            {"input", "voice", "speed", "response_format": "pcm"}
                                   -> streamed 24 kHz 16-bit mono PCM, sentence by sentence     (Kokoro)

Runs in its own virtual environment on the pod (pod/setup.sh), like MiniCPM-o, so its dependencies never
mix with the face's. Engines are created lazily and can be replaced (tests use stand-ins).
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import wave
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Protocol

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

log = logging.getLogger("speech_server")
SAMPLE_RATE_OUT = 24000


class SttEngine(Protocol):
    name: str

    def transcribe(self, audio_16k: np.ndarray, language: str | None) -> str: ...


class TtsEngine(Protocol):
    name: str

    def synthesize(self, text: str, voice: str, speed: float) -> Iterator[np.ndarray]:
        """Yields float32 mono chunks at 24 kHz."""


class FasterWhisperStt:
    def __init__(self, model: str, device: str, compute_type: str) -> None:
        from faster_whisper import WhisperModel  # type: ignore

        self.name = f"faster-whisper/{model}"
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio_16k: np.ndarray, language: str | None) -> str:
        segments, _info = self.model.transcribe(audio_16k, language=language or None, beam_size=1,
                                                vad_filter=False, condition_on_previous_text=False)
        return "".join(seg.text for seg in segments).strip()


class KokoroTts:
    def __init__(self, lang_code: str) -> None:
        from kokoro import KPipeline  # type: ignore

        self.name = "kokoro"
        self.pipeline = KPipeline(lang_code=lang_code)

    def synthesize(self, text: str, voice: str, speed: float) -> Iterator[np.ndarray]:
        for _graphemes, _phonemes, audio in self.pipeline(text, voice=voice, speed=speed):
            if audio is None:
                continue
            yield np.asarray(audio.cpu().numpy() if hasattr(audio, "cpu") else audio, dtype=np.float32)


def read_wav_16k(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as w:
        ch, rate, width = w.getnchannels(), w.getframerate(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise HTTPException(400, f"expected 16-bit PCM WAV, got {8 * width}-bit")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if rate != 16000:
        n = int(round(audio.size * 16000 / rate))
        audio = np.interp(np.linspace(0, audio.size, n, endpoint=False), np.arange(audio.size), audio).astype(np.float32)
    return audio


class SpeechRequest(BaseModel):
    input: str
    voice: str = "af_heart"
    model: str = "kokoro"
    speed: float = 1.0
    response_format: str = "pcm"


def create_app(stt: SttEngine | None = None, tts: TtsEngine | None = None) -> FastAPI:
    engines: dict = {"stt": stt, "tts": tts}
    gpu = asyncio.Lock()  # one model call at a time: they share the GPU with the face

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if os.environ.get("SPEECH_PRELOAD", "1") == "1":  # load both models before reporting healthy
            await asyncio.to_thread(get, "stt")
            await asyncio.to_thread(get, "tts")
        yield

    app = FastAPI(title="LivePersona speech server", lifespan=lifespan)

    def get(kind: str):
        if engines[kind] is None:
            if kind == "stt":
                engines["stt"] = FasterWhisperStt(
                    os.environ.get("SPEECH_STT_MODEL", "large-v3-turbo"),
                    os.environ.get("SPEECH_DEVICE", "cuda"),
                    os.environ.get("SPEECH_COMPUTE_TYPE", "float16"),
                )
            else:
                engines["tts"] = KokoroTts(os.environ.get("SPEECH_TTS_LANG", "a"))
            log.info("loaded %s", engines[kind].name)
        return engines[kind]

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True, "stt": getattr(engines["stt"], "name", None), "tts": getattr(engines["tts"], "name", None)}

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [
            {"id": os.environ.get("SPEECH_STT_MODEL", "large-v3-turbo"), "object": "model"},
            {"id": "kokoro", "object": "model"},
        ]}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(file: UploadFile = File(...), model: str = Form(""), language: str = Form("en"),
                             response_format: str = Form("json")):
        audio = read_wav_16k(await file.read())
        async with gpu:
            text = (await asyncio.to_thread(get("stt").transcribe, audio, language)).strip()
        if response_format == "text":
            return text
        return JSONResponse({"text": text})

    @app.post("/v1/audio/speech")
    async def speech(req: SpeechRequest):
        if req.response_format != "pcm":
            raise HTTPException(400, "only response_format=pcm (24 kHz 16-bit mono) is supported")
        text = req.input.strip()
        if not text:
            raise HTTPException(400, "empty input")
        engine = await asyncio.to_thread(get, "tts")

        async def body():
            it = engine.synthesize(text, req.voice, req.speed)
            while True:
                async with gpu:
                    chunk = await asyncio.to_thread(next, it, None)
                if chunk is None:
                    return
                yield (np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes()

        return StreamingResponse(body(), media_type="audio/pcm")

    return app
