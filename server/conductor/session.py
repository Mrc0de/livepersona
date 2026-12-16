"""One live call: ClientSession + AVSync from the architecture doc.

Timing model (all on a fixed 200 ms cadence driven by the monotonic clock):

  tick n:  pull 200 ms of mic audio (jitter-buffered, silence while muted)
           → brain (accumulates 1 s input units) and → listening track
           pull 200 ms of persona speech (24 kHz; silence if none buffered)
           → client audio, and resampled to 16 kHz → speaking track
           queue a face job for chunk n-1, whose look-ahead is chunk n
  face:    render job → 5 JPEG frames → one ``av`` message (audio + frames, t_ms=(n-1)*200)

The face needs 200 ms of future audio (AVTR-1 look-ahead), so video and the
audio it is synced with leave the server one chunk after they were captured.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from starlette.websockets import WebSocket, WebSocketDisconnect

from . import __version__
from .audio import (
    FACE_STEP,
    IN_RATE,
    OUT_RATE,
    OUT_STEP,
    VAD_FRAME,
    EnergyVad,
    Fifo,
    MicBuffer,
    SpeechBuffer,
    StreamResampler,
    f32_to_i16_bytes,
    i16_to_f32,
)
from .brain import Brain, BrainEvent, create_brain
from .brain.base import BrainUnavailable
from .config import Persona, Settings, validate_face_settings
from .face import FaceDriver
from .protocol import CAMERA_JPEG, MIC_AUDIO, ProtocolError, pack_av, parse_client_binary

log = logging.getLogger(__name__)

TICK_S = 0.2
MAX_AV_BACKLOG = 10  # 2 s of queued output; older chunks are dropped if the downlink can't keep up
STALE_JOB_S = 0.45  # skip rendering (send audio only) when the face falls this far behind


class ClientGone(Exception):
    pass


class FatalBrainError(Exception):
    pass


@dataclass
class _Job:
    t_ms: int
    audio24: np.ndarray
    speech: np.ndarray
    listen: np.ndarray
    epoch: int
    had_speech: bool
    created: float = field(default_factory=time.monotonic)


class Outbox:
    """Single-writer send queue. Drops the oldest av chunks when the client falls behind."""

    def __init__(self, max_av: int = MAX_AV_BACKLOG) -> None:
        self._q: deque[Any] = deque()
        self._ev = asyncio.Event()
        self._n_av = 0
        self.max_av = max_av
        self.dropped_av = 0

    def put_json(self, obj: dict) -> None:
        self._q.append(obj)
        self._ev.set()

    def put_av(self, data: bytes) -> None:
        self._q.append(data)
        self._n_av += 1
        while self._n_av > self.max_av:
            for i, item in enumerate(self._q):
                if isinstance(item, bytes):
                    del self._q[i]
                    self._n_av -= 1
                    self.dropped_av += 1
                    break
        self._ev.set()

    async def get(self) -> Any:
        while not self._q:
            self._ev.clear()
            await self._ev.wait()
        item = self._q.popleft()
        if isinstance(item, bytes):
            self._n_av -= 1
        return item

    def empty(self) -> bool:
        return not self._q


class Session:
    def __init__(self, ws: WebSocket, settings: Settings, persona: Persona, face: FaceDriver) -> None:
        self.ws = ws
        self.settings = settings
        self.persona = persona
        self.face = face
        self.out = Outbox()
        self.brain: Brain | None = None
        self.face_state: Any = None
        self.jobs: asyncio.Queue[_Job] = asyncio.Queue()

        self.mic = MicBuffer()
        self.speech = SpeechBuffer()
        self.speech16 = Fifo()
        self.resampler = StreamResampler(OUT_RATE, IN_RATE)
        self.vad = EnergyVad(settings.mic_threshold, voicing=settings.mic_voicing)

        self.muted = False
        self.camera_enabled = True
        self.camera_fps = 2.0
        self.t0 = 0.0
        self.persona_speaking = False
        self.caption_open = False
        self.flush_epoch = 0
        self.last_sent_t = 0
        self.last_voice_end = 0.0
        self.last_voice_active = 0.0
        self.awaiting_reply = False
        self._reply_mark: float | None = None

        # stats
        self.started_wall = time.time()
        self.av_sent = 0
        self.frames_sent = 0
        self.face_skipped = 0
        self.face_ms: deque[float] = deque(maxlen=500)
        self.reply_brain_ms: list[float] = []
        self.reply_out_ms: list[float] = []
        self.barge_ins = 0
        self.speech_playing = False
        self.speech_hold_until: float | None = None
        self.speech_hold_ms = float(settings.speech_hold_ms)
        self.speech_underruns = 0
        self.forced_stops = 0
        self.ignore_brain_audio_until = 0.0
        self.turn_text = ""
        self.turn_had_underrun = False
        self.camera_frames = 0

    # ------------------------------------------------------------------ entry
    async def run(self) -> dict:
        sender = asyncio.create_task(self._send_loop(), name="send")
        try:
            hello = await self._wait_hello()
            await self._start(hello)
            await self._live()
        except ClientGone:
            log.info("client disconnected")
        except BrainUnavailable as exc:
            log.error("brain unavailable: %s", exc)
            await self._fatal("brain_unavailable", str(exc))
        except FatalBrainError as exc:
            await self._fatal("brain_failed", str(exc))
        except asyncio.TimeoutError:
            await self._fatal("timeout", "timed out during session setup")
        except Exception as exc:  # noqa: BLE001
            log.exception("session crashed")
            await self._fatal("internal", f"{type(exc).__name__}: {exc}")
        finally:
            if self.brain is not None:
                try:
                    await asyncio.wait_for(self.brain.close(), 5)
                except Exception:  # noqa: BLE001
                    log.exception("brain close failed")
            # Give queued control messages (e.g. a fatal error) a moment to go out.
            for _ in range(20):
                if self.out.empty():
                    break
                await asyncio.sleep(0.05)
            sender.cancel()
            try:
                await self.ws.close()
            except Exception:  # noqa: BLE001
                pass
        stats = self.stats()
        log.info("session ended: %s", json.dumps(stats))
        return stats

    def stats(self) -> dict:
        def med(xs: list[float] | deque[float]) -> float | None:
            return round(statistics.median(xs), 1) if xs else None

        def p95(xs: list[float] | deque[float]) -> float | None:
            if not xs:
                return None
            s = sorted(xs)
            return round(s[min(len(s) - 1, int(0.95 * len(s)))], 1)

        brain = self.brain
        return {
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started_wall)),
            "duration_s": round(time.monotonic() - self.t0, 1) if self.t0 else 0,
            "av_chunks_sent": self.av_sent,
            "frames_sent": self.frames_sent,
            "av_dropped_slow_client": self.out.dropped_av,
            "face_skipped_late": self.face_skipped,
            "face_ms_median": med(self.face_ms),
            "face_ms_p95": p95(self.face_ms),
            "reply_latency_brain_ms_median": med(self.reply_brain_ms),
            "reply_latency_out_ms_median": med(self.reply_out_ms),
            "reply_count": len(self.reply_brain_ms),
            "barge_ins": self.barge_ins,
            "speech_dropouts": self.speech_underruns,
            "mic_speech_s": round(self.vad.speech_frames_total * 0.02, 1),
            "mic_ignored_noise_s": round(self.vad.ignored_frames_total * 0.02, 1),  # loud but not voiced
            "forced_stops": self.forced_stops,
            "speech_hold_ms_end": round(self.speech_hold_ms),
            "brain_step_ms_median": med(getattr(brain, "step_ms", [])),
            "brain_step_ms_p95": p95(getattr(brain, "step_ms", [])),
            # sent - answered growing over a call = input piling up ahead of a too-slow brain
            "brain_units_sent": getattr(brain, "units_sent", 0),
            "brain_units_answered": getattr(brain, "units_answered", 0),
            "camera_frames": self.camera_frames,
            "mic_padded_ms": self.mic.padded_samples * 1000 // IN_RATE,
            "mic_dropped_ms": self.mic.dropped_samples * 1000 // IN_RATE,
            "brain_dropped_units": getattr(brain, "dropped_units", 0),
            "brain_rollovers": getattr(brain, "rollovers", 0),
            "brain_memory_rollovers": getattr(brain, "kv_rollovers", 0),
            "brain_max_memory_tokens": getattr(brain, "max_kv_seen", 0),
        }

    # ------------------------------------------------------------------ helpers
    def now_ms(self) -> int:
        return int((time.monotonic() - self.t0) * 1000) if self.t0 else 0

    def send_json(self, obj: dict) -> None:
        self.out.put_json(obj)

    def status(self, state: str, detail: str = "") -> None:
        self.send_json({"type": "status", "state": state, "detail": detail})

    async def _fatal(self, code: str, message: str) -> None:
        self.send_json({"type": "status", "state": "error", "detail": message})
        self.send_json({"type": "error", "code": code, "message": message, "fatal": True})

    async def _send_loop(self) -> None:
        try:
            while True:
                item = await self.out.get()
                if isinstance(item, bytes):
                    await self.ws.send_bytes(item)
                else:
                    await self.ws.send_text(json.dumps(item))
        except (WebSocketDisconnect, RuntimeError, ConnectionError):
            pass

    async def _receive(self) -> dict:
        msg = await self.ws.receive()
        if msg["type"] == "websocket.disconnect":
            raise ClientGone()
        return msg

    async def _wait_hello(self) -> dict:
        deadline = time.monotonic() + 15
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError()
            msg = await asyncio.wait_for(self._receive(), remaining)
            text = msg.get("text")
            if text is None:
                continue
            data = json.loads(text)
            if data.get("type") == "hello":
                return data
            if data.get("type") == "bye":
                raise ClientGone()

    # ------------------------------------------------------------------ startup
    async def _start(self, hello: dict) -> None:
        log.info("hello from client %s (camera_fps=%s)", hello.get("client_version"), hello.get("camera_fps"))
        if hello.get("audio_in_rate", IN_RATE) != IN_RATE:
            raise ProtocolError(f"audio_in_rate must be {IN_RATE}")
        self.camera_fps = float(hello.get("camera_fps") or 2)

        self.status("connecting_brain", f"{self.settings.brain} brain")
        self.brain = create_brain(self.settings, self.persona)
        # Keep reading the socket while the brain starts so we notice a client that gives up.
        start = asyncio.create_task(self.brain.start())
        watch = asyncio.create_task(self._drain_until_ready())
        done, _ = await asyncio.wait({start, watch}, timeout=300, return_when=asyncio.FIRST_COMPLETED)
        if start not in done:
            start.cancel()
            watch.cancel()
            if watch in done and watch.exception():
                raise watch.exception()  # type: ignore[misc]
            raise asyncio.TimeoutError()
        watch.cancel()
        start.result()
        # Status events emitted while connecting are stale now.
        pending = []
        while not self.brain.events.empty():
            ev = self.brain.events.get_nowait()
            if ev.kind != "status":
                pending.append(ev)
        for ev in pending:
            self.brain.events.put_nowait(ev)

        self.status("loading_face", self.face.engine.name)
        motion, problems = validate_face_settings(self.persona.face)
        for problem in problems:
            log.warning("persona.yaml: %s", problem)
        self.face.engine.configure(motion)
        log.info("face motion settings: %s", motion or "engine defaults")
        self.face_state = await self.face.new_state()
        self.t0 = time.monotonic()
        eng = self.face.engine
        self.send_json({
            "type": "ready",
            "persona_name": self.persona.name,
            "video": {"width": eng.width, "height": eng.height, "fps": eng.fps},
            "audio_out_rate": OUT_RATE,
            "server_version": __version__,
        })
        self.status("live", f"brain={self.settings.brain} face={eng.name}")

    async def _drain_until_ready(self) -> None:
        while True:
            msg = await self._receive()
            if msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "bye":
                    raise ClientGone()
                if data.get("type") == "ping":
                    self.send_json({"type": "pong", "id": data.get("id"), "server_ms": 0})

    # ------------------------------------------------------------------ live
    async def _live(self) -> None:
        tasks = [
            asyncio.create_task(self._recv_loop(), name="recv"),
            asyncio.create_task(self._tick_loop(), name="tick"),
            asyncio.create_task(self._face_loop(), name="face"),
            asyncio.create_task(self._brain_loop(), name="brain-events"),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                exc = task.exception()
                if exc is not None:
                    raise exc
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _recv_loop(self) -> None:
        while True:
            msg = await self._receive()
            data = msg.get("bytes")
            if data is not None:
                self._on_binary(data)
                continue
            text = msg.get("text")
            if text is not None and self._on_json(json.loads(text)) == "bye":
                log.info("client said bye")
                return

    def _on_binary(self, data: bytes) -> None:
        try:
            kind, _t, payload = parse_client_binary(data)
        except ProtocolError as exc:
            log.warning("bad binary frame: %s", exc)
            return
        if kind == MIC_AUDIO:
            if not self.muted and len(payload) % 2 == 0:
                self.mic.push(i16_to_f32(payload))
        elif kind == CAMERA_JPEG:
            if self.camera_enabled and payload[:2] == b"\xff\xd8" and len(payload) < 4_000_000:
                self.camera_frames += 1
                assert self.brain is not None
                self.brain.set_camera_frame(bytes(payload))
        else:
            log.debug("ignoring binary frame type 0x%02x", kind)

    def _on_json(self, data: dict) -> str | None:
        typ = data.get("type")
        if typ == "ping":
            self.send_json({"type": "pong", "id": data.get("id"), "server_ms": self.now_ms()})
        elif typ == "mic_muted":
            self.muted = bool(data.get("muted"))
            self.mic.clear()
            log.info("mic %s", "muted" if self.muted else "unmuted")
        elif typ == "camera":
            self.camera_enabled = bool(data.get("enabled"))
            if self.brain:
                self.brain.set_camera_enabled(self.camera_enabled)
            log.info("camera %s", "on" if self.camera_enabled else "off")
        elif typ == "bye":
            return "bye"
        elif typ != "hello":
            log.debug("unknown message type %r", typ)
        return None

    def _update_vad(self, mic: np.ndarray) -> np.ndarray:
        """Runs the VAD over a chunk; returns a 0/1 mask of the samples that belong to your speech."""
        now = time.monotonic()
        keep = np.zeros(-(-mic.size // VAD_FRAME), np.float32)
        for j, i in enumerate(range(0, mic.size, VAD_FRAME)):
            started, ended = self.vad.update(mic[i:i + VAD_FRAME])
            if self.vad.active:
                keep[j] = 1.0
                if started:  # the frames that made up the onset are speech too
                    keep[max(0, j - self.vad.onset_frames + 1):j] = 1.0
                self.last_voice_active = now
            if ended:
                # The VAD's hangover means speech actually ended ~hangover earlier.
                self.last_voice_end = now - self.vad.hangover_frames * 0.02
                self.awaiting_reply = True
            if started:
                self.awaiting_reply = False
        assert self.brain is not None
        self.brain.user_speaking = self.vad.active
        self.brain.last_user_voice_end = self.last_voice_end
        # Talking over her and she isn't stopping (MiniCPM-o decides that itself, and a looping
        # model never does): override it after a sustained stretch of the user's voice.
        if (
            self.vad.active
            and self.vad.voiced_ms >= self.settings.force_listen_ms
            and (self.persona_speaking or self.speech.size)
            and not self._ignoring_brain_audio()
        ):
            self._force_stop(f"you talked over her for {self.vad.voiced_ms} ms")
        return np.repeat(keep, VAD_FRAME)[:mic.size]

    def _ignoring_brain_audio(self) -> bool:
        return time.monotonic() < self.ignore_brain_audio_until

    def _force_stop(self, reason: str) -> None:
        """Make her stop now: force the brain to listen, drop what's queued, and ignore leftover
        audio from units the brain is already processing until it confirms it is listening."""
        assert self.brain is not None
        log.info("forcing the brain to listen: %s", reason)
        self.brain.force_listen(2)
        self.forced_stops += 1
        self.ignore_brain_audio_until = time.monotonic() + 3.0  # cleared early by the brain's listen
        self.turn_text = ""
        self.persona_speaking = False
        if self.caption_open:
            self.caption_open = False
            self.send_json({"type": "caption", "text": "", "final": True})
        self._barge_in()

    async def _tick_loop(self) -> None:
        assert self.brain is not None
        engine = self.face.engine
        if engine.step_samples != FACE_STEP:
            raise RuntimeError(f"face step is {engine.step_samples} samples; the protocol requires {FACE_STEP}")
        window = engine.window_samples
        next_t = self.t0 + TICK_S
        prev: tuple[np.ndarray, np.ndarray, np.ndarray, bool] | None = None
        prev_epoch = self.flush_epoch
        n = 0
        while True:
            delay = next_t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -1.0:
                log.warning("tick loop stalled for %.0f ms; resynchronising", -delay * 1000)
                next_t = time.monotonic()
            next_t += TICK_S

            mic = self.mic.pull(FACE_STEP)
            if self.muted:
                mic[:] = 0.0
            speech_mask = self._update_vad(mic)
            if self.settings.mic_gate:
                # The brain and the face's listening track hear only your speech: breathing, rustling and
                # room noise between your words become silence, so they don't count as you still talking.
                mic = mic * speech_mask
            self.brain.muted = self.muted
            self.brain.unplayed_s = self.speech.size / OUT_RATE
            self.brain.feed_audio(mic)

            sp24, had_speech = self._next_speech()
            self.speech16.push(self.resampler.process(sp24))
            sp16 = self.speech16.pull(FACE_STEP)

            if self.settings.face_lookahead == "fast":
                # Render THIS chunk now instead of waiting a tick for its look-ahead (-200 ms):
                #  * speaking track: the next ~205 ms of her voice is usually already buffered
                #    (the brain delivers ~1 s at a time), so peek at it — lip-sync keeps real look-ahead;
                #  * listening track: the user's future audio doesn't exist yet; repeat the current
                #    chunk as a stand-in (only nuances of her listening reactions depend on it).
                fut_n = window - FACE_STEP
                fut24 = self.speech.peek(int(np.ceil(fut_n * OUT_RATE / IN_RATE)))
                both16 = StreamResampler(OUT_RATE, IN_RATE).process(np.concatenate([sp24, fut24]))
                speech = _fit(np.concatenate([sp16, both16[FACE_STEP:]]), window)
                listen = _fit(np.concatenate([mic, np.resize(mic, fut_n)]), window)
                self.jobs.put_nowait(_Job(n * 200, sp24, speech, listen, self.flush_epoch, had_speech))
                n += 1
                continue

            if prev is not None and prev_epoch != self.flush_epoch:
                prev = (np.zeros_like(prev[0]), np.zeros_like(prev[1]), prev[2], False)  # barge-in
            prev_epoch = self.flush_epoch

            if prev is not None:
                speech = _fit(np.concatenate([prev[1], sp16]), window)
                listen = _fit(np.concatenate([prev[2], mic]), window)
                self.jobs.put_nowait(_Job((n - 1) * 200, prev[0], speech, listen, self.flush_epoch, prev[3]))
            prev = (sp24, sp16, mic, had_speech)
            n += 1

    async def _face_loop(self) -> None:
        while True:
            job = await self.jobs.get()
            if job.epoch != self.flush_epoch:  # created before a barge-in: silence it
                job.audio24 = np.zeros_like(job.audio24)
                job.speech = np.zeros_like(job.speech)
                job.had_speech = False
            frames: list[bytes] = []
            if time.monotonic() - job.created > STALE_JOB_S and not self.jobs.empty():
                self.face_skipped += 1
                if self.face_skipped in (1, 10) or self.face_skipped % 100 == 0:
                    log.warning("face is behind real time; skipped %d chunks so far", self.face_skipped)
            else:
                t = time.perf_counter()
                self.face_state, frames = await self.face.step(self.face_state, job.speech, job.listen)
                self.face_ms.append((time.perf_counter() - t) * 1000)
            self.out.put_av(pack_av(job.t_ms, f32_to_i16_bytes(job.audio24), frames))
            self.av_sent += 1
            self.frames_sent += len(frames)
            self.last_sent_t = job.t_ms
            if job.had_speech and self._reply_mark is not None:
                ms = (time.monotonic() - self._reply_mark) * 1000
                self.reply_out_ms.append(ms)
                log.info("reply latency: user stopped → first persona A/V sent: %.0f ms", ms)
                self._reply_mark = None

    async def _brain_loop(self) -> None:
        assert self.brain is not None
        while True:
            self._on_brain_event(await self.brain.events.get())

    def _on_brain_event(self, ev: BrainEvent) -> None:
        if ev.kind in ("audio", "text") and self._ignoring_brain_audio():
            return  # leftovers from units processed before a forced stop
        if ev.kind == "audio" and ev.audio is not None:
            if not self.persona_speaking:
                self.persona_speaking = True
                self.turn_text = ""
                if self.awaiting_reply and not self.vad.active and self.last_voice_end and not self.brain.own_turn:
                    ms = (time.monotonic() - self.last_voice_end) * 1000
                    self.reply_brain_ms.append(ms)
                    self._reply_mark = self.last_voice_end
                    log.info("reply latency: user stopped → first brain audio: %.0f ms", ms)
                self.awaiting_reply = False
            self.speech.append(ev.audio)
        elif ev.kind == "text":
            self.caption_open = True
            self.send_json({"type": "caption", "text": ev.text, "final": False})
            self.turn_text += ev.text
            if _is_looping(self.turn_text, self.settings.loop_repeats):
                self._force_stop(f"repetition loop ({self.turn_text[-60:]!r})")
        elif ev.kind == "listen":
            self.ignore_brain_audio_until = 0.0  # the brain confirmed it is listening
            self.turn_text = ""
            self._on_brain_listen()
        elif ev.kind == "interrupt":
            if self.persona_speaking or self.caption_open or self.speech.size or self.speech_playing:
                self.persona_speaking = False
                self.turn_text = ""
                if self.caption_open:
                    self.caption_open = False
                    self.send_json({"type": "caption", "text": "", "final": True})
                self._barge_in()
        elif ev.kind == "status":
            if ev.state == "rollover":
                # A fresh brain session is fast again (short memory): drop any extra hold built up
                # while the old one was slow, instead of adding it to every following reply.
                self.speech_hold_ms = float(self.settings.speech_hold_ms)
            self.status(ev.state, ev.text)
        elif ev.kind == "error":
            self.send_json({"type": "error", "code": ev.state, "message": ev.text, "fatal": ev.fatal})
            if ev.fatal:
                raise FatalBrainError(ev.text)

    def _next_speech(self) -> tuple[np.ndarray, bool]:
        """200 ms of persona speech for this tick, smoothing over the brain's bursty delivery.

        MiniCPM-o emits speech in ~1 s bursts, one per input unit, each taking ~0.5–1 s of compute.
        Playing a burst the instant it lands leaves no slack: if the next one is a little late the
        voice cuts out mid-word. So each reply (and any resumption after a dropout) is held for
        ``speech_hold_ms`` first. The hold grows when dropouts happen and shrinks on smooth turns.
        """
        silence = np.zeros(OUT_STEP, dtype=np.float32)
        avail = self.speech.size
        now = time.monotonic()
        turn_open = self.persona_speaking  # brain is still producing this reply
        if not self.speech_playing:
            if avail == 0 or (avail < OUT_STEP and turn_open):
                return silence, False
            if self.speech_hold_until is None:
                self.speech_hold_until = now + self.speech_hold_ms / 1000
            # Start once the hold has elapsed, the reply is complete, or plenty is buffered.
            if turn_open and now < self.speech_hold_until and avail < OUT_RATE * 1.5:
                return silence, False
            self.speech_playing = True
            self.speech_hold_until = None
        if avail < OUT_STEP and turn_open:
            # Ran dry mid-reply: the brain is late. Keep the remainder so the word isn't cut,
            # pause, and re-hold (longer next time) when more arrives.
            self.speech_playing = False
            self.speech_underruns += 1
            self.turn_had_underrun = True
            self.speech_hold_ms = min(1000, self.speech_hold_ms + 150)
            log.info("speech dropout: brain audio late (%d ms left); hold now %d ms",
                     avail * 1000 // OUT_RATE, self.speech_hold_ms)
            return silence, False
        out, had = self.speech.pull(OUT_STEP)
        if self.speech.size == 0 and not turn_open:
            self.speech_playing = False
        return out, had

    def _on_brain_listen(self) -> None:
        """The brain went (back) to listening. End of her turn, or she was interrupted?

        MiniCPM-o sends no explicit "interrupted" signal, and it now runs ahead of real time, so
        up to ~1 s of her sentence is often still queued when a turn ends naturally. Only treat it
        as an interruption if the user has actually been talking for a while (sustained voice),
        not on a breath, an "mm" or a click — those used to cut off the end of her sentences.
        """
        if not (self.persona_speaking or self.caption_open):
            return
        self.persona_speaking = False
        if not self.turn_had_underrun:  # smooth turn: creep the hold back down
            # Shrink back quickly: a hold left at 1 s after one slow stretch delayed every later reply.
            self.speech_hold_ms = max(self.settings.speech_hold_ms, self.speech_hold_ms - 100)
        self.turn_had_underrun = False
        if self.caption_open:
            self.caption_open = False
            self.send_json({"type": "caption", "text": "", "final": True})
        voiced = self.vad.voiced_ms if self.vad.active else 0
        if voiced >= self.settings.barge_in_ms:
            self._barge_in()
        elif self.vad.active and self.speech.size:
            log.info("end of turn during %d ms of user sound (< %d ms): letting her finish (%d ms queued)",
                     voiced, self.settings.barge_in_ms, self.speech.size * 1000 // OUT_RATE)

    def _barge_in(self) -> None:
        dropped = self.speech.clear()
        self.speech16.clear()
        self.speech_playing = False
        self.speech_hold_until = None
        self.flush_epoch += 1
        self.barge_ins += 1
        self._reply_mark = None
        after = max(0, self.last_sent_t - 1000)
        self.send_json({"type": "flush", "after_t_ms": after})
        log.info("barge-in: dropped %d ms of queued speech, flush after_t_ms=%d", dropped * 1000 // OUT_RATE, after)


_SENTENCE = re.compile(r"[^.!?。！？]+[.!?。！？]+")


def _is_looping(text: str, repeats: int) -> bool:
    """True if the reply ends in the same short sentence `repeats` times ("Goodbye. Goodbye. ...")
    or the same word repeated 2x as often without punctuation."""
    if repeats <= 1:
        return False
    tail = text[-600:].lower()
    sentences = [re.sub(r"[^a-z0-9一-鿿]", "", m) for m in _SENTENCE.findall(tail)]
    sentences = [s for s in sentences if s]
    if len(sentences) >= repeats and len(set(sentences[-repeats:])) == 1 and len(sentences[-1]) <= 80:
        return True
    words = re.findall(r"[a-z0-9']+", tail)
    n = repeats * 2
    return len(words) >= n and len(set(words[-n:])) == 1


def _fit(audio: np.ndarray, n: int) -> np.ndarray:
    if audio.size == n:
        return audio
    if audio.size > n:
        return audio[:n]
    return np.concatenate([audio, np.zeros(n - audio.size, dtype=np.float32)])
