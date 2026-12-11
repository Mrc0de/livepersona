"""FastAPI app: /session WebSocket, /health, and the browser debug client at /debug/."""

from __future__ import annotations

import asyncio
import os
import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Persona, Settings, load_persona
from .face import FaceDriver, create_face_engine
from .session import Session

log = logging.getLogger(__name__)


class AppState:
    def __init__(self) -> None:
        self.active: Session | None = None
        self.last_stats: dict | None = None
        self.sessions_total = 0


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    startup_persona = load_persona(settings.persona_path)
    engine = create_face_engine(
        settings.face,
        avatar=startup_persona.avatar,
        background=startup_persona.background,
        height=settings.face_height,
        width=settings.face_width,
        flatten_portrait=settings.flatten_portrait,
    )
    face = FaceDriver(engine, settings.jpeg_quality)
    state = AppState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        log.info(
            "LivePersona Conductor %s: brain=%s (%s) face=%s persona=%s",
            __version__, settings.brain, settings.brain_url if settings.brain == "minicpm" else "-",
            settings.face, settings.persona_path,
        )
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            log.info("face GPU: CUDA_VISIBLE_DEVICES=%s", os.environ["CUDA_VISIBLE_DEVICES"])
        load_task = asyncio.create_task(face.load())  # /health answers while the face loads
        try:
            yield
        finally:
            load_task.cancel()
            face.shutdown()

    app = FastAPI(title="LivePersona Conductor", version=__version__, lifespan=lifespan)
    app.state.lp = state
    app.state.face = face
    app.state.settings = settings

    @app.get("/health")
    async def health() -> JSONResponse:
        body = {
            "ok": face.loaded,
            "version": __version__,
            "face": {
                "engine": engine.name,
                "loaded": face.loaded,
                "error": face.load_error,
                "width": engine.width,
                "height": engine.height,
            },
            "brain": settings.brain,
            "persona": load_persona_safe(settings).name,
            "busy": state.active is not None,
            "sessions_total": state.sessions_total,
            "last_session": state.last_stats,
        }
        return JSONResponse(body, status_code=200 if face.loaded else 503)

    if settings.web_dir is not None:
        app.mount("/debug", StaticFiles(directory=settings.web_dir, html=True), name="debug")

    @app.get("/")
    async def root():
        if settings.web_dir is not None:
            return RedirectResponse("/debug/")
        return {"service": "LivePersona Conductor", "session": "/session?token=…", "health": "/health"}

    @app.websocket("/session")
    async def session_ws(ws: WebSocket) -> None:
        token = ws.query_params.get("token", "")
        await ws.accept()
        if not hmac.compare_digest(token.encode(), settings.token.encode()):
            log.warning("rejected session: bad token from %s", ws.client)
            await ws.send_json({"type": "error", "code": "unauthorized", "message": "Invalid token", "fatal": True})
            await ws.close(code=4401)
            return
        if state.active is not None:
            await ws.send_json({"type": "busy"})
            await ws.close(code=4409)
            return
        if not face.loaded:
            detail = face.load_error or "The face engine is still loading. Try again in a minute."
            await ws.send_json({"type": "error", "code": "not_ready", "message": detail, "fatal": True})
            await ws.close(code=4503)
            return

        persona = load_persona_safe(settings)  # prompt/voice/name re-read per session
        if persona.avatar != startup_persona.avatar:
            log.warning("persona avatar changed to %r; restart the Conductor to load it", persona.avatar)
        session = Session(ws, settings, persona, face)
        state.active = session
        state.sessions_total += 1
        log.info("session %d started from %s", state.sessions_total, ws.client)
        try:
            state.last_stats = await session.run()
        finally:
            state.active = None

    return app


def load_persona_safe(settings: Settings) -> Persona:
    try:
        return load_persona(settings.persona_path)
    except Exception:  # noqa: BLE001
        log.exception("persona.yaml is invalid; using defaults")
        return Persona()
