"""MiniCPM-o 4.5 omni full-duplex client.

Protocol verified against OpenBMB/MiniCPM-o-Demo (docs/video-duplex-protocol.md,
worker.py, gateway.py, examples/realtime/video_probe.py):

* Worker endpoint ``ws://127.0.0.1:22400/v1/worker/duplex`` (default here): first message is
  ``session.init``; the worker answers ``session.created``. No queue and **no session time cap**.
* Gateway endpoint ``wss://host:8006/v1/realtime?mode=video``: the gateway first sends
  ``session.queue_done`` and closes video sessions after 300 s (``session.closed`` reason=timeout).
* ``input.append`` = 1 s unit of 16 kHz mono float32 PCM (base64) + optional base64 JPEG frames.
* Output ``response.output.delta`` with ``kind`` = ``listen`` | ``text`` | ``audio`` (24 kHz float32, base64).
* No explicit "interrupted" event: a speaking -> ``listen`` transition is the only boundary.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import ssl
import time
from collections import deque
from urllib.parse import urlparse

import numpy as np
import websockets

from ..audio import IN_RATE
from ..config import DEFAULT_BRAIN_CONFIG, Persona, Settings
from .base import Brain, BrainEvent, BrainUnavailable

log = logging.getLogger(__name__)

# Backpressure. The worker/backend link has no flow control of its own: if the brain computes
# slower than real time, input piles up in socket buffers, replies refer to ever-older speech, and
# eventually the link's keepalive times out and the session drops (seen on the 5090 pod). So at most
# MAX_IN_FLIGHT units may be sent but not yet answered (tracked by the input_id echoed on every
# output delta), plus MAX_PENDING_UNITS waiting here; older unsent audio is dropped instead.
MAX_IN_FLIGHT = 2
MAX_PENDING_UNITS = 1
SLOW_STEP_MS = 980  # recent median step time above this → send camera frames only every other unit




class MiniCPMBrain(Brain):
    def __init__(self, settings: Settings, persona: Persona) -> None:
        super().__init__()
        self.persona = persona
        self.url = settings.brain_url
        self.gateway_mode = "/v1/realtime" in self.url
        self.unit_samples = IN_RATE * settings.brain_unit_ms // 1000
        self.frames_per_unit = max(0, settings.brain_frames_per_unit)
        self.frame_every = max(1, settings.brain_frame_every)
        self.gen_config = {**DEFAULT_BRAIN_CONFIG, **(persona.brain or {})}
        if settings.brain_length_penalty is not None:
            self.gen_config["length_penalty"] = settings.brain_length_penalty
        self.max_session_s = settings.brain_max_session_s or (295.0 if self.gateway_mode else 0.0)
        self.max_kv = settings.brain_max_kv

        self._unit: list[np.ndarray] = []
        self._unit_len = 0
        self._frames: deque[tuple[float, bytes]] = deque(maxlen=8)
        self._frames_taken = 0  # total frames handed to the brain (index into arrival order)
        self._frames_seen = 0
        self._send_q: deque[dict] = deque()
        self._send_wakeup = asyncio.Event()
        self._ws: websockets.ClientConnection | None = None  # type: ignore[name-defined]
        self._ws_ready = asyncio.Event()
        self._generation = 0
        self._session_started = 0.0
        self._closing = False
        self._tasks: list[asyncio.Task] = []
        self._rollover_lock = asyncio.Lock()
        self._speaking = False
        self._turns: deque[str] = deque(maxlen=12)
        self._cur_turn: list[str] = []
        self.dropped_units = 0
        self.units_sent = 0
        self._force_listen_units = 0
        self.kv_len = 0  # brain's conversation memory (tokens), from metrics.kv_cache_length
        self.max_kv_seen = 0
        self.kv_rollovers = 0
        self.forced_listens = 0
        self.units_answered = 0
        self._last_sent_id = 0
        self._last_answered_id = 0
        self._answered = asyncio.Event()
        self._unit_index = 0
        self._thin_frames = False
        self._echo_seen = False  # the backend echoes our input_id (verified in py_backend/server.py)
        self.step_ms: deque[float] = deque(maxlen=2000)  # backend compute time per 1 s input unit
        self._last_step_ms = None
        self.rollovers = 0

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self.emit(BrainEvent("status", state="connecting_brain", text=f"connecting to {self.url}"))
        await self._open_session(self.persona.system_prompt)
        self._tasks = [
            asyncio.create_task(self._sender(), name="brain-sender"),
            asyncio.create_task(self._supervisor(), name="brain-supervisor"),
        ]

    async def close(self) -> None:
        self._closing = True
        for task in self._tasks:
            task.cancel()
        ws, self._ws = self._ws, None
        if ws is not None:
            await self._close_ws(ws, "user_stop")

    # ------------------------------------------------------------------ input
    def feed_audio(self, chunk: np.ndarray) -> None:
        self._unit.append(chunk)
        self._unit_len += chunk.size
        if self._unit_len < self.unit_samples:
            return
        audio = np.concatenate(self._unit)
        unit, rest = audio[: self.unit_samples], audio[self.unit_samples:]
        self._unit = [rest] if rest.size else []
        self._unit_len = rest.size

        forced = self._force_listen_units > 0
        if forced:
            self._force_listen_units -= 1
        payload: dict = {
            "audio": base64.b64encode(unit.astype("<f4").tobytes()).decode("ascii"),
            "force_listen": forced,
            "max_slice_nums": 1,
        }
        self._unit_index += 1
        frames = self._take_frames()
        # Each frame adds ~64 tokens to the brain's conversation memory (≈ 90 % of its growth at one
        # frame per second), so frames go out every `frame_every` units; twice as sparse while the
        # brain is behind real time (vision is the first thing to give up, per the design priority).
        every = self.frame_every * (2 if self._thin_frames else 1)
        if frames and self._unit_index % every:
            frames = []
        if frames:
            payload["video_frames"] = frames
        self._send_q.append({"type": "input.append", "input": payload})
        while len(self._send_q) > MAX_PENDING_UNITS:
            self._send_q.popleft()
            self.dropped_units += 1
            if self.dropped_units in (1, 10) or self.dropped_units % 100 == 0:
                log.warning("brain is behind real time; dropped %d input units so far", self.dropped_units)
        self._send_wakeup.set()

    def force_listen(self, units: int = 2) -> None:
        """Override the brain's own speak/listen decision (``force_listen`` in input.append,
        the same switch as the demo UI's Force Listen button). Applied to the unit already
        waiting to be sent and the next ``units`` ones."""
        self._force_listen_units = max(self._force_listen_units, units)
        for msg in self._send_q:
            msg["input"]["force_listen"] = True
        self.forced_listens += 1

    def set_camera_frame(self, jpeg: bytes) -> None:
        self._frames.append((time.monotonic(), jpeg))
        self._frames_seen += 1

    def _take_frames(self) -> list[str]:
        new = self._frames_seen - self._frames_taken
        self._frames_taken = self._frames_seen
        if not self.camera_enabled or self.frames_per_unit == 0 or new <= 0:
            return []
        now = time.monotonic()
        fresh = [jpeg for (t, jpeg) in list(self._frames)[-min(new, len(self._frames)):] if now - t < 3.0]
        return [base64.b64encode(j).decode("ascii") for j in fresh[-self.frames_per_unit:]]

    # ------------------------------------------------------------------ session handling
    def _ssl_context(self) -> ssl.SSLContext | None:
        parsed = urlparse(self.url)
        if parsed.scheme != "wss":
            return None
        if parsed.hostname in ("127.0.0.1", "localhost", "::1"):
            return ssl._create_unverified_context()  # the demo gateway ships a self-signed cert
        return ssl.create_default_context()

    async def _open_session(self, system_prompt: str) -> None:
        try:
            ws = await websockets.connect(
                self.url,
                max_size=128 * 1024 * 1024,
                open_timeout=20,
                ping_interval=20,
                ping_timeout=60,
                ssl=self._ssl_context(),
            )
        except Exception as exc:  # noqa: BLE001
            raise BrainUnavailable(f"cannot reach MiniCPM-o at {self.url}: {exc}") from exc

        try:
            if self.gateway_mode:
                await self._wait_queue(ws)
            # Note: the backend rebuilds its whole DuplexConfig from these keys; anything not
            # listed falls back to MiniCPM-o's defaults (temperature 0.7, top_p 0.8, …).
            payload: dict = {"system_prompt": system_prompt, "config": dict(self.gen_config)}
            if self.persona.voice_ref:
                if os.path.isfile(self.persona.voice_ref):
                    payload["voice"] = {"ref_audio_path": self.persona.voice_ref}
                else:
                    log.warning("voice_ref %s not found; using MiniCPM-o's default voice", self.persona.voice_ref)
            await ws.send(json.dumps({"type": "session.init", "payload": payload}))
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=180))
                typ = msg.get("type")
                if typ == "session.created":
                    break
                if typ in ("error", "session.closed"):
                    if "backend_error" in str(msg):
                        raise BrainUnavailable(
                            "the brain's backend is refusing new sessions (a previous one is probably stuck); "
                            "restart it on the pod with: bash /workspace/livepersona/pod/start.sh"
                        )
                    raise BrainUnavailable(f"brain refused session.init: {msg}")
                log.debug("brain pre-init message: %s", typ)
        except BaseException:
            with contextlib.suppress(Exception):
                await ws.close()
            raise

        self._generation += 1
        gen = self._generation
        self._last_answered_id = self._last_sent_id  # nothing in flight on a fresh session
        self.kv_len = 0
        self._answered.set()
        self._ws = ws
        self._session_started = time.monotonic()
        self._ws_ready.set()
        self._tasks.append(asyncio.create_task(self._reader(ws, gen), name=f"brain-reader-{gen}"))
        log.info("brain session %d started (%s) config=%s voice=%s", gen, msg.get("session_id", "?"), self.gen_config, self.persona.voice_ref or "default")

    async def _wait_queue(self, ws) -> None:
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=900))
            typ = msg.get("type")
            if typ in ("session.queue_done", "queue_done"):
                return
            if typ in ("session.queued", "session.queue_update"):
                self.emit(BrainEvent("status", state="connecting_brain", text=f"queued, position {msg.get('position')}"))
            elif typ == "error":
                raise BrainUnavailable(f"gateway error: {msg}")

    async def _close_ws(self, ws, reason: str) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.send(json.dumps({"type": "session.close", "reason": reason})), 2)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.close(), 3)

    async def _reader(self, ws, gen: int) -> None:
        reason = "connection lost"
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                typ = msg.get("type")
                if typ == "response.output.delta":
                    self._on_delta(msg)
                elif typ == "session.closed":
                    reason = f"session.closed ({msg.get('reason', '?')})"
                    break
                elif typ == "error":
                    log.error("brain error: %s", msg)
                    reason = f"error: {msg.get('error', msg)}"
                    break
        except websockets.ConnectionClosed:
            pass
        except Exception:  # noqa: BLE001
            log.exception("brain reader crashed")
        if not self._closing and gen == self._generation:
            log.warning("brain session %d ended: %s; rolling over", gen, reason)
            asyncio.create_task(self._rollover(reason))

    def _on_delta(self, msg: dict) -> None:
        kind = msg.get("kind")
        input_id = msg.get("input_id")
        if isinstance(input_id, str) and input_id.startswith("lp"):
            try:
                n = int(input_id[2:])
            except ValueError:
                n = 0
            self._echo_seen = True
            if n > self._last_answered_id:
                self.units_answered += n - self._last_answered_id
                self._last_answered_id = n
                self._answered.set()
        # Every delta of a unit carries that unit's metrics; record each unit once.
        metrics = msg.get("metrics") or {}
        kv = metrics.get("kv_cache_length")
        if isinstance(kv, (int, float)) and kv > 0:
            self.kv_len = int(kv)
            self.max_kv_seen = max(self.max_kv_seen, self.kv_len)
        step = metrics.get("wall_clock_ms")
        if isinstance(step, (int, float)) and step != self._last_step_ms:
            self._last_step_ms = step
            self.step_ms.append(float(step))
            recent = sorted(list(self.step_ms)[-6:])
            slow = len(recent) == 6 and recent[3] > SLOW_STEP_MS
            if slow != self._thin_frames:
                self._thin_frames = slow
                log.warning("brain steps ~%.0f ms: camera frames %s", recent[3],
                            "half as often to keep up" if slow else "back to the normal rate")
            if step > 900:
                # Where a slow step went (the backend reports these per unit): thinking (LLM),
                # speech tokens (TTS), the vocoder turning them into audio (token2wav), input prefill.
                parts = {k: metrics.get(k) for k in ("prefill_ms", "cost_llm_ms", "cost_tts_ms", "cost_token2wav_ms", "vision_tokens")}
                log.info("slow brain step %.0f ms (%s): %s", step, kind,
                         ", ".join(f"{k}={v:.0f}" if isinstance(v, (int, float)) else f"{k}=?" for k, v in parts.items()))
            if step > 1000 and len(self.step_ms) % 10 == 1:
                log.warning("brain step took %.0f ms (> 1 s unit): it can't keep up in real time; "
                            "try MINICPM_COMPILE=1, or a pod with 2 GPUs", step)
        if kind == "audio" and msg.get("audio"):
            audio = np.frombuffer(base64.b64decode(msg["audio"]), dtype="<f4").astype(np.float32)
            self._speaking = True
            self.emit(BrainEvent("audio", audio=audio))
        elif kind == "text":
            text = msg.get("text") or ""
            if text:
                self._cur_turn.append(text)
                self.emit(BrainEvent("text", text=text))
        elif kind == "listen":
            self._finish_turn()
            self.emit(BrainEvent("listen"))

    def _finish_turn(self) -> None:
        self._speaking = False
        if self._cur_turn:
            self._turns.append("".join(self._cur_turn).strip())
            self._cur_turn = []

    async def _sender(self) -> None:
        while True:
            await self._send_wakeup.wait()
            self._send_wakeup.clear()
            while self._send_q:
                await self._ws_ready.wait()
                ws = self._ws
                if ws is None:
                    continue
                if self._echo_seen and self._last_sent_id - self._last_answered_id >= MAX_IN_FLIGHT:
                    # Brain still busy with earlier units: wait for an answer (or a rollover).
                    self._answered.clear()
                    try:
                        await asyncio.wait_for(self._answered.wait(), 2.0)
                    except asyncio.TimeoutError:
                        pass
                    continue
                msg = self._send_q.popleft()
                self._last_sent_id += 1
                msg["input"]["input_id"] = f"lp{self._last_sent_id}"
                try:
                    await ws.send(json.dumps(msg))
                    self.units_sent += 1
                except websockets.ConnectionClosed:
                    pass  # the reader notices and rolls over
                except Exception:  # noqa: BLE001
                    log.exception("brain send failed")

    async def _supervisor(self) -> None:
        """Scheduled rollover before a session cap (gateway: 300 s) — during a quiet moment if possible."""
        while not self._closing:
            await asyncio.sleep(0.5)
            if not self._ws_ready.is_set():
                continue
            quiet = (
                not self._speaking
                and not self.user_speaking
                and time.monotonic() - self.last_user_voice_end > 0.8
            )
            # Conversation memory: MiniCPM-o's KV cache grows for the whole session and nothing in
            # duplex mode bounds it (the official demo client stops the session at 8192 tokens).
            # On a shared 32 GB GPU it ran out of memory and crashed the session. Renew before that:
            # at a quiet moment from 85 % of the limit, unconditionally at the limit.
            if self.max_kv > 0 and (self.kv_len >= self.max_kv or (self.kv_len >= 0.85 * self.max_kv and quiet)):
                self.kv_rollovers += 1
                await self._rollover(f"conversation memory {self.kv_len}/{self.max_kv} tokens")
                continue
            if self.max_session_s <= 0:
                continue
            age = time.monotonic() - self._session_started
            if age >= self.max_session_s - 4 or (age >= self.max_session_s - 25 and quiet):
                await self._rollover("scheduled")

    def _rollover_prompt(self) -> str:
        # Deliberately NO transcript of earlier replies: tested on the pod, MiniCPM-o's duplex mode
        # treats quoted lines in the system prompt as a script and reads them back aloud. The new
        # session only learns that the call is ongoing (the persona forgets earlier details).
        base = self.persona.system_prompt.rstrip()
        return base + (
            # No "keep listening": a duplex model can take that literally and stay silent.
            "\n\nThis video call is already in progress. Do not greet the user again and "
            "do not mention any interruption. Carry on the conversation naturally."
        )

    async def _rollover(self, reason: str) -> None:
        if self._closing:
            return
        async with self._rollover_lock:
            if self._closing:
                return
            t0 = time.monotonic()
            self.rollovers += 1
            log.info("rolling over brain session (%s); conversation memory was %d tokens", reason, self.kv_len)
            self._ws_ready.clear()
            self._generation += 1  # silence the old reader
            old, self._ws = self._ws, None
            self.emit(BrainEvent("status", state="rollover", text=reason))
            if self._speaking or self._cur_turn:
                self._finish_turn()
                self.emit(BrainEvent("listen"))
            if old is not None:
                await self._close_ws(old, "rollover")
            prompt = self._rollover_prompt()
            delay = 1.0  # the backend needs ~1 s to release the old session (else "already has an active session")
            for attempt in range(8):
                await asyncio.sleep(delay)  # the single-session worker needs a moment to go idle
                if self._closing:
                    return
                try:
                    await self._open_session(prompt)
                    break
                except Exception as exc:  # noqa: BLE001
                    log.warning("rollover attempt %d failed: %s", attempt + 1, exc)
                    delay = min(delay * 2, 8)
            else:
                self.emit(BrainEvent("error", state="brain_unavailable", text="could not restart the brain session; restart it on the pod with: bash /workspace/livepersona/pod/start.sh", fatal=True))
                return
            log.info("rollover #%d done in %.0f ms (%s)", self.rollovers, (time.monotonic() - t0) * 1000, reason)
            self.emit(BrainEvent("status", state="live", text="brain session renewed"))
