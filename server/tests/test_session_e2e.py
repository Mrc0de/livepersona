"""End-to-end: real Conductor (uvicorn) with mock brain + mock face, driven by a protocol-level client."""

import asyncio
import json
import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
import websockets

from conductor.app import create_app
from conductor.config import Settings
from conductor.protocol import AV_CHUNK, CAMERA_JPEG, MIC_AUDIO, pack_client_binary, parse_av

TOKEN = "test-token"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server_url():
    port = _free_port()
    settings = Settings(token=TOKEN, port=port, brain="mock", face="mock", web_dir=None)
    app = create_app(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", ws_ping_interval=5)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    time.sleep(0.3)  # face load task
    yield f"ws://127.0.0.1:{port}/session"
    server.should_exit = True
    thread.join(timeout=5)


def _mic_frame(t_ms: int, loud: bool) -> bytes:
    if loud:
        t = (np.arange(320) + t_ms * 16) / 16000
        pcm = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2").tobytes()
    else:
        pcm = bytes(640)
    return pack_client_binary(MIC_AUDIO, t_ms, pcm)


async def _recv_json(ws, typ, timeout=10.0):
    deadline = time.monotonic() + timeout
    while True:
        msg = await asyncio.wait_for(ws.recv(), max(0.01, deadline - time.monotonic()))
        if isinstance(msg, str):
            data = json.loads(msg)
            if data["type"] == typ:
                return data


def test_bad_token_rejected(server_url):
    async def main():
        async with websockets.connect(server_url + "?token=nope") as ws:
            data = json.loads(await ws.recv())
            assert data["type"] == "error" and data["code"] == "unauthorized" and data["fatal"]

    asyncio.run(main())


def test_full_session(server_url):
    async def main():
        async with websockets.connect(f"{server_url}?token={TOKEN}", max_size=None) as ws:
            await ws.send(json.dumps({"type": "hello", "client_version": "test", "camera_fps": 2, "audio_in_rate": 16000}))
            ready = await _recv_json(ws, "ready")
            assert ready["persona_name"] and ready["audio_out_rate"] == 24000
            assert ready["video"] == {"width": 512, "height": 512, "fps": 25}

            # A second client is turned away while this session is live.
            async with websockets.connect(f"{server_url}?token={TOKEN}") as ws2:
                assert json.loads(await ws2.recv())["type"] == "busy"

            await ws.send(json.dumps({"type": "ping", "id": 7}))
            await ws.send(pack_client_binary(CAMERA_JPEG, 0, b"\xff\xd8\xff\xe0fake"))

            chunks, captions, flushes, pong = [], [], [], None
            t_ms = 0
            start = time.monotonic()
            # Real-time mic stream: silence (the mock greets us), then talk over it to barge in.
            while time.monotonic() - start < 4.0:
                loud = 1.6 < (time.monotonic() - start) < 2.6
                await ws.send(_mic_frame(t_ms, loud))
                t_ms += 20
                try:
                    while True:
                        msg = await asyncio.wait_for(ws.recv(), 0.001)
                        if isinstance(msg, bytes):
                            assert msg[0] == AV_CHUNK
                            chunks.append(parse_av(msg))
                        else:
                            data = json.loads(msg)
                            if data["type"] == "caption":
                                captions.append(data)
                            elif data["type"] == "flush":
                                flushes.append(data)
                            elif data["type"] == "pong":
                                pong = data
                except asyncio.TimeoutError:
                    pass
                await asyncio.sleep(max(0, start + t_ms / 1000 - time.monotonic()))
            await ws.send(json.dumps({"type": "bye"}))

        assert pong and pong["id"] == 7
        # ~5 chunks/s, 200 ms apart, each with 5 JPEG frames and 200 ms of 24 kHz int16 audio.
        assert len(chunks) >= 15, len(chunks)
        ts = [c[0] for c in chunks]
        assert ts == sorted(ts) and all(b - a == 200 for a, b in zip(ts, ts[1:]))
        assert all(len(c[1]) == 9600 for c in chunks)
        assert all(len(c[2]) == 5 and c[2][0][:2] == b"\xff\xd8" for c in chunks)
        speech = [np.abs(np.frombuffer(c[1], "<i2")).max() for c in chunks]
        assert max(speech) > 1000, "the mock greeting should be audible"
        assert any(c["text"] for c in captions)
        assert flushes, "talking over the persona should trigger a flush (barge-in)"

    asyncio.run(main())


def test_reconnect_after_disconnect(server_url):
    async def main():
        for _ in range(2):
            async with websockets.connect(f"{server_url}?token={TOKEN}") as ws:
                await ws.send(json.dumps({"type": "hello", "client_version": "t", "camera_fps": 2, "audio_in_rate": 16000}))
                await _recv_json(ws, "ready")
            await asyncio.sleep(0.5)  # abrupt close: server must release the session lock

    asyncio.run(main())
