"""persona.yaml `face:` → AVTR-1 motion settings, applied per call."""

import asyncio
import json
import socket
import threading
import time
from dataclasses import dataclass

import uvicorn
import websockets

from conductor.app import create_app
from conductor.config import Settings, load_persona, validate_face_settings
from conductor.face.avtr1 import Avtr1Face


def test_validate_keeps_known_clamps_and_reports():
    out, problems = validate_face_settings(
        {"cfg_other_audio": 2.8, "cfg_kp": "2.5", "noise_trunc_z": 99, "wiggle": 1, "noise_alpha": "lots"}
    )
    assert out == {"cfg_other_audio": 2.8, "cfg_kp": 2.5, "noise_trunc_z": 4.0}
    assert len(problems) == 3  # unknown key, non-number, clamped
    assert validate_face_settings(None) == ({}, [])


def test_persona_yaml_face_section(tmp_path):
    p = tmp_path / "persona.yaml"
    p.write_text("name: T\nface:\n  cfg_other_audio: 3.0\n  cfg_kp: 2.0\n", encoding="utf-8")
    assert load_persona(p).face == {"cfg_other_audio": 3.0, "cfg_kp": 2.0}


def test_avtr1_builds_render_options_with_motion():
    @dataclass(frozen=True)
    class FakeRenderOptions:  # same fields as avtr1_renderer.types.RenderOptions
        pixel_format: str = "yuv_i420"
        bg_id: str | None = None
        cfg_self_audio: float = 2.0
        cfg_other_audio: float = 2.0
        cfg_kp: float = 3.0
        noise_alpha: float = 2.0
        noise_trunc_z: float = 1.2
        stream_frames: bool = True

    face = Avtr1Face(avatar="elena", background=None, out_size=(720, 1280))
    face.configure({"cfg_other_audio": 3.0})  # before load: stored, applied at load
    face._options_cls, face._bg_id = FakeRenderOptions, "plain_white"
    face._options = face._build_options()
    assert face._options.cfg_other_audio == 3.0 and face._options.bg_id == "plain_white"
    face.configure({"cfg_kp": 2.0})  # next call: replaces, others back to defaults
    assert face._options.cfg_kp == 2.0 and face._options.cfg_other_audio == 2.0


def test_session_applies_face_settings_each_call(tmp_path):
    persona_path = tmp_path / "persona.yaml"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = create_app(Settings(token="t", port=port, brain="mock", face="mock", persona_path=persona_path))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    time.sleep(0.3)

    async def call() -> dict:
        async with websockets.connect(f"ws://127.0.0.1:{port}/session?token=t", max_size=None) as ws:
            await ws.send(json.dumps({"type": "hello", "client_version": "t", "camera_fps": 2, "audio_in_rate": 16000}))
            while True:
                msg = await asyncio.wait_for(ws.recv(), 10)
                if isinstance(msg, str) and json.loads(msg)["type"] == "ready":
                    return dict(app.state.face.engine.motion)

    try:
        persona_path.write_text("name: T\nface:\n  cfg_other_audio: 3.0\n", encoding="utf-8")
        assert asyncio.run(call()) == {"cfg_other_audio": 3.0}
        time.sleep(0.5)
        persona_path.write_text("name: T\n", encoding="utf-8")  # edited between calls, no restart
        assert asyncio.run(call()) == {}
    finally:
        server.should_exit = True
        thread.join(timeout=5)
