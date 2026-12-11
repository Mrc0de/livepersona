"""Speech server API shapes (OpenAI audio API), with stand-in engines instead of Whisper/Kokoro."""

import io
import wave

import numpy as np
from fastapi.testclient import TestClient

from speech_server.app import create_app


class StubStt:
    name = "stub-stt"

    def __init__(self):
        self.seen = None

    def transcribe(self, audio_16k, language):
        self.seen = (audio_16k.size, language)
        return " hello world "


class StubTts:
    name = "stub-tts"

    def synthesize(self, text, voice, speed):
        for _ in range(3):
            yield np.full(2400, 0.5, np.float32)  # 3 x 100 ms at 24 kHz


def _wav(seconds: float, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.zeros(int(seconds * rate), "<i2").tobytes())
    return buf.getvalue()


def test_speech_server_endpoints(monkeypatch):
    monkeypatch.setenv("SPEECH_PRELOAD", "0")
    stt = StubStt()
    client = TestClient(create_app(stt=stt, tts=StubTts()))
    assert {m["id"] for m in client.get("/v1/models").json()["data"]} >= {"kokoro"}

    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", _wav(1.0, 48000), "audio/wav")},
                    data={"model": "large-v3-turbo", "language": "en"})
    assert r.json() == {"text": "hello world"}
    assert stt.seen == (16000, "en")  # resampled to 16 kHz for Whisper

    r = client.post("/v1/audio/speech", json={"input": "Hi there.", "voice": "af_heart", "response_format": "pcm"})
    assert r.status_code == 200 and len(r.content) == 3 * 2400 * 2  # 16-bit samples
    assert np.frombuffer(r.content, "<i2")[0] == int(0.5 * 32767)

    assert client.post("/v1/audio/speech", json={"input": "x", "response_format": "mp3"}).status_code == 400
