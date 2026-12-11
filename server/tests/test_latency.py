"""Face look-ahead modes: "fast" must get the persona's speech out ~200 ms sooner than "full"."""

import asyncio
import json
import socket
import threading
import time

import numpy as np
import uvicorn
import websockets

from conductor.app import create_app
from conductor.audio import SpeechBuffer
from conductor.config import Settings
from conductor.protocol import parse_av


def test_speech_buffer_peek_does_not_consume():
    sb = SpeechBuffer()
    sb.append(np.arange(1, 4, dtype=np.float32))
    sb.append(np.arange(4, 7, dtype=np.float32))
    assert sb.peek(4).tolist() == [1, 2, 3, 4]
    assert sb.peek(8).tolist() == [1, 2, 3, 4, 5, 6, 0, 0]
    assert sb.size == 6
    out, _ = sb.pull(2)
    assert out.tolist() == [1, 2] and sb.peek(2).tolist() == [3, 4]


def _serve(settings: Settings):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    settings.port = port
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    time.sleep(0.3)
    return server, thread, f"ws://127.0.0.1:{port}/session?token=t"


async def _first_speech_ms(url: str) -> tuple[float, int]:
    """Wall-clock ms from `ready` until the first av chunk carrying audible speech, and its t_ms."""
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "client_version": "t", "camera_fps": 2, "audio_in_rate": 16000}))
        t_ready = None
        while True:
            msg = await asyncio.wait_for(ws.recv(), 10)
            if isinstance(msg, str):
                if json.loads(msg)["type"] == "ready":
                    t_ready = time.monotonic()
                continue
            t_ms, audio, frames = parse_av(msg)
            assert len(frames) == 5
            if np.abs(np.frombuffer(audio, "<i2")).max() > 1000:
                return (time.monotonic() - t_ready) * 1000, t_ms


def test_fast_lookahead_sends_speech_about_200ms_sooner():
    results = {}
    for mode in ("full", "fast"):
        server, thread, url = _serve(Settings(token="t", brain="mock", face="mock", face_lookahead=mode))
        try:
            results[mode] = asyncio.run(_first_speech_ms(url))
        finally:
            server.should_exit = True
            thread.join(timeout=5)
    # Compare how late each chunk arrives relative to its own session timestamp (arrival - t_ms).
    # That is the pipeline delay, independent of which 200 ms tick the mock's greeting happens to
    # land in (raw "time to first speech" jitters by a whole tick when the machine is busy).
    lag = {mode: elapsed - t_ms for mode, (elapsed, t_ms) in results.items()}
    gain = lag["full"] - lag["fast"]
    print(f"pipeline lag: full={lag['full']:.0f} ms, fast={lag['fast']:.0f} ms, gain={gain:.0f} ms ({results})")
    assert 150 <= gain <= 260, results
