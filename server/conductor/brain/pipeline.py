"""Pipeline brain: speech-to-text -> any OpenAI-compatible LLM -> text-to-speech.

An alternative to MiniCPM-o (docs/ARCHITECTURE.md): her words come from whatever LLM
you point it at (e.g. vLLM on another pod) and are spoken through TTS, so the face lip-syncs them exactly
as it does MiniCPM-o's voice. Turn-taking is rule-based: when you have been silent for
`turn_silence_ms`, your utterance is transcribed and answered.

All three services are reached through the OpenAI HTTP API shapes:
  POST {stt}/audio/transcriptions   multipart WAV -> {"text": ...}
  POST {llm}/chat/completions       streaming (SSE) chat
  POST {tts}/audio/speech           {"input", "voice", "response_format": "pcm"} -> 24 kHz 16-bit mono PCM

Long-term memory in one JSON file (memory.py) and tools the LLM can call (tools.py): remember /
recall / forget, the time, web search. At the end of a call she writes a short summary of it to memory.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import re
import time
import wave
from collections import deque
from collections.abc import AsyncIterator

import httpx
import numpy as np

from ..audio import IN_RATE, OUT_RATE, VAD_FRAME, EnergyVad, resample_whole
from ..config import Persona, Settings
from .base import Brain, BrainEvent, BrainUnavailable
from .memory import MemoryStore
from .tools import ALL_TOOLS, EmailConfig, SearchFn, Toolbox, now_text

log = logging.getLogger(__name__)

# persona.yaml `pipeline:` overrides these, key by key (re-read at the start of every call).
DEFAULT_PIPELINE: dict = {
    "turn_silence_ms": 700,       # this much silence after you speak = your turn is over
    "min_utterance_ms": 250,      # shorter sounds are ignored (coughs, clicks)
    "max_utterance_s": 30,        # a longer monologue is answered anyway at this point
    "interrupt_ms": 500,          # talking over her this long stops her
    "temperature": 0.7,
    "top_p": 0.9,
    "max_reply_tokens": 1000,     # a cap, not a target (her style keeps replies short); room for file contents
    "max_context_tokens": 12000,  # rough budget for system prompt + history (oldest turns dropped)
    "vision": True,               # attach the latest camera frame to each of your turns (off by itself if the LLM refuses images)
    "stt_model": "large-v3-turbo",
    "language": "en",
    "tts_model": "kokoro",
    "tts_voice": "af_heart",
    "tts_speed": 1.0,
    "tts_sample_rate": 24000,     # OpenAI-style "pcm" is 24 kHz 16-bit mono
    "llm_extra": {},              # merged into the chat request, e.g. {"chat_template_kwargs": {"enable_thinking": False}}
    "memory": True,               # long-term memory file + an end-of-call summary
    "memory_prompt_chars": 6000,  # how much of her notes goes into the system prompt (newest first)
    "tools": list(ALL_TOOLS),     # remember, recall, forget, get_time, web_search
    "max_tool_rounds": 6,         # tool steps per reply before she must answer
    "command_gpu": False,         # let her shell commands use the GPU (it is shared with her face and voice)
    "history_tool_chars": 600,    # tool results kept in the conversation after a turn (longer ones cut)
    "timezone": None,             # e.g. "Europe/London"; None = the pod's clock (UTC on RunPod)
    # Speaking up by herself
    "greeting": True,             # she picks up: says hello first when a call connects
    "max_extra_turns": 2,         # after a reply she may go on this many times if you stay silent (0 = off)
    "continue_after_ms": 1500,    # ...after this much silence
    "idle_after_s": 25,           # after this much silence she may say something; the wait doubles each time (0 = off)
    "idle_max": 3,                # at most this many times until you speak again
}

GREET_AFTER_MS = 600  # a moment after the call goes live, so your camera and speakers are up

# Messages from the call itself, put where a user message goes. Explained to the model in CALL_NOTES_STYLE.
_NOTE = "[Call note: "
CALL_NOTES_STYLE = (
    "\n\nMessages that start with \"[Call note:\" come from the call itself, not from the person. They tell you what "
    "is happening, such as time passing in silence. Never read them out or mention them, and never take one as the "
    "person agreeing to something. When a note gives you the choice to say nothing, reply with exactly [quiet]."
)
STAY_QUIET_STYLE = (
    " If they ask you to be quiet, to stop checking in, or to wait until they talk to you, call stay_quiet; when they "
    "want you to speak up by yourself again, call it with quiet=false."
)
_GREET = (
    "the call just connected and they are on the line. You're the one picking up, so speak first: say hello the way "
    "you would answer a video call from someone you know, in a sentence or two. If your notes say who you are to them "
    "or what you talked about last time, let that show.]")
_CONTINUE = (
    "you finished speaking and they haven't said anything. If you have more to say that is worth hearing (the rest of "
    "a story or an explanation, a thought that follows from it), carry on naturally without repeating yourself. If "
    "you were done, or it's their turn to speak, reply with exactly [quiet].]")
_IDLE = (
    "nobody has spoken for a while; they last said something {ago} ago. If it feels natural, break the silence: come "
    "back to something you talked about, bring up something you're curious about, or mention something you notice. Say "
    "something new instead of asking whether they're still there. If they asked you to be quiet, or seem busy, reply "
    "with exactly [quiet].]")

_IMAGE_NOTE = "[The image you asked to view: "  # marks the messages that carry view_image pictures
_BACKGROUND: set[asyncio.Task] = set()  # end-of-call summaries still being written

SPOKEN_STYLE = (
    "\n\nYou are speaking out loud on a live video call. Reply in plain spoken sentences: "
    "no lists, no markdown, no emojis, no stage directions."
)

# Whisper's usual inventions on breath/noise; ignored when the utterance was short.
_NOISE_TRANSCRIPTS = {"", "you", "thank you", "thank you.", "thanks for watching!", "bye.", ".", "uh", "um"}


# A short "stop" / "wait" while she talks stops her, unlike an "mm-hm".
_STOP_WORDS = re.compile(r"^\W*((ok|okay|hey|no|please|xev|alright)\W+)*(stop|wait|hold on|hang on|quiet|be quiet|shut up|"
                         r"enough|pause|shush|shh+)\b", re.I)
_QUIET_MARK = re.compile(r"\[\s*quiet\s*\]", re.I)
_PASS = re.compile(r"^\W*(i\s+)?(stay(s|ing)?\s+|remain(s|ing)?\s+)?(quiet|silent|silence)\W*$", re.I)


def is_pass(text: str) -> bool:
    """She was offered the chance to speak and chose not to."""
    return bool(re.match(r"\s*\[\s*quiet\s*\]", text, re.I) or _PASS.match(text))


def ago_text(seconds: float) -> str:
    s = int(round(seconds))
    if s < 90:
        return f"{s} seconds"
    return f"{round(s / 60)} minutes"


# ---------------------------------------------------------------------------------------------- text helpers
class ThinkFilter:
    """Drops <think>…</think> sections from a streamed reply (reasoning models), even split across chunks."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False

    def feed(self, text: str) -> str:
        self._buf += text
        out = []
        while True:
            tag = self.CLOSE if self._inside else self.OPEN
            idx = self._buf.find(tag)
            if idx >= 0:
                if not self._inside:
                    out.append(self._buf[:idx])
                self._buf = self._buf[idx + len(tag):]
                self._inside = not self._inside
                continue
            # Keep a tail that could be the start of a tag split across chunks.
            keep = 0
            for k in range(min(len(tag) - 1, len(self._buf)), 0, -1):
                if tag.startswith(self._buf[-k:]):
                    keep = k
                    break
            emit, self._buf = self._buf[: len(self._buf) - keep], self._buf[len(self._buf) - keep:]
            if not self._inside:
                out.append(emit)
            return "".join(out)

    def flush(self) -> str:
        rest, self._buf = ("" if self._inside else self._buf), ""
        return rest


_SENTENCE_END = re.compile(r"[.!?…]+[\"')\]]*\s+|\n+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")


def split_sentence(buf: str, min_len: int = 12, max_len: int = 220) -> tuple[str, str] | None:
    """(first sentence, rest) once `buf` holds a complete sentence; None while it doesn't."""
    for m in _SENTENCE_END.finditer(buf):
        if m.end() >= min_len or "\n" in m.group(0):
            return buf[: m.end()], buf[m.end():]
    if len(buf) > max_len:  # no punctuation for a long time: cut at the last comma or space
        cut = max(buf.rfind(", ", 0, max_len), buf.rfind(" ", 0, max_len))
        if cut > 0:
            return buf[: cut + 1], buf[cut + 1:]
    return None


def clean_for_speech(text: str) -> str:
    """Strip what TTS shouldn't read aloud: stage directions, markdown, emojis."""
    text = _QUIET_MARK.sub(" ", text)
    text = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text)  # **bold** -> bold
    text = re.sub(r"(?<!\*)\*(?!\s)[^*\n]{1,80}(?<!\s)\*(?!\*)", " ", text)               # *smiles*
    text = re.sub(r"(?m)^\s*(#+|[-•]|\d+[.)])\s+", "", text)  # headings, bullets, numbered lists
    text = re.sub(r"[*_`#~>|]", "", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def to_wav_bytes(audio: np.ndarray, rate: int = IN_RATE) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


# ---------------------------------------------------------------------------------------------- the brain
class _Turn:
    """State of one reply. Kept per reply so a cancelled one finishing late can't touch the next."""

    def __init__(self, audio: np.ndarray | None = None, own: bool = False) -> None:
        self.audio = audio if audio is not None else np.zeros(0, np.float32)
        self.own = own  # she speaks up by herself: she may choose to stay quiet instead
        self.passed = False
        self.queued = False  # something was sent to text-to-speech
        self.cut = False  # interrupted by the user
        self.unplayed_s = 0.0  # ...with this much of it not heard yet
        self.sentences: list[list] = []  # [text, seconds of audio] as produced
        self.spoke = False
        self.spoken_text = ""
        self.steps: list[dict] = []  # tool calls and (shortened) results, kept in the conversation
        self.final_text = ""

    def heard_text(self) -> str:
        """What the user actually got to hear of it: everything produced, minus what wasn't played yet."""
        left = sum(s for _t, s in self.sentences) - self.unplayed_s
        heard = []
        for text, seconds in self.sentences:
            if left >= seconds - 0.05:
                heard.append(text)
            elif left > 0:
                words = text.split()
                heard.append(" ".join(words[: int(len(words) * left / seconds)]))
            left -= seconds
        return " ".join(t for t in heard if t)


def _email_config(s: Settings) -> EmailConfig | None:
    if not s.smtp_host:
        return None
    to = tuple(a.strip() for a in s.email_to.split(",") if a.strip())
    if not to:
        log.warning("LIVEPERSONA_SMTP_HOST is set but LIVEPERSONA_EMAIL_TO isn't: email is off")
        return None
    return EmailConfig(s.smtp_host, s.smtp_port, s.smtp_user, s.smtp_password, s.email_from, to)


class LlmHttpError(BrainUnavailable):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"LLM returned HTTP {status}: {detail}")
        self.status = status


class PipelineBrain(Brain):
    def __init__(self, settings: Settings, persona: Persona) -> None:
        super().__init__()
        self.settings = settings
        self.persona = persona
        self.cfg = {**DEFAULT_PIPELINE, **(persona.pipeline or {})}
        self.model = settings.llm_model
        self._client: httpx.AsyncClient | None = None

        self.vad = EnergyVad(settings.mic_threshold, voicing=settings.mic_voicing)
        self._pre: deque[np.ndarray] = deque(maxlen=15)  # 300 ms of audio before speech is detected
        self._utt: list[np.ndarray] = []
        self._in_utt = False
        self._voiced_ms = 0
        self._silence_ms = 0
        self._carry: np.ndarray | None = None  # your earlier words, when you kept talking while she thought

        self._reply: asyncio.Task | None = None
        self._turn: _Turn | None = None
        self._frame: bytes | None = None
        self._frame_t = 0.0
        self.history: list[dict] = []
        self.vision_ok = True  # set False for this call if the LLM rejects an image
        self.tools_ok = True   # set False for this call if the LLM rejects tool calling
        self.memory = MemoryStore(settings.memory_file) if self.cfg["memory"] else None
        self.toolbox = Toolbox(list(self.cfg["tools"] or []), self.memory, self.cfg["timezone"],
                               folder=settings.agent_dir or None, command_gpu=bool(self.cfg["command_gpu"]),
                               email=_email_config(settings), vision=bool(self.cfg["vision"]),
                               speaks_up=bool(self.cfg["max_extra_turns"] or self.cfg["idle_after_s"]))
        self.started_at = ""
        self._system = ""
        self.summary_task: asyncio.Task | None = None
        self.turns = 0
        self.interruptions = 0

        # Speaking up by herself; all times are counted in audio fed, i.e. call time.
        self._live_ms = 0.0
        self._greeted = not self.cfg["greeting"]
        self._quiet_ms = 0.0  # nobody has spoken for this long
        self._since_user_ms = 0.0  # you last spoke this long ago
        self._may_continue = False
        self._extra_turns = 0
        self._idle_count = 0
        self._idle_from_ms = 0.0
        self.own_turns = 0

    # ------------------------------------------------------------------ lifecycle
    def _auth(self, key: str) -> dict:
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def start(self) -> None:
        s = self.settings
        self.emit(BrainEvent("status", state="connecting_brain", text=f"LLM at {s.llm_base_url or '(not set)'}"))
        if not s.llm_base_url:
            raise BrainUnavailable("LIVEPERSONA_LLM_BASE_URL is not set (the OpenAI-compatible URL of your LLM, ending in /v1)")
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0))
        try:
            r = await self._client.get(f"{s.llm_base_url}/models", headers=self._auth(s.llm_api_key))
            r.raise_for_status()
            models = [m.get("id") for m in r.json().get("data", []) if m.get("id")]
        except Exception as exc:  # noqa: BLE001
            raise BrainUnavailable(f"cannot reach the LLM at {s.llm_base_url}: {exc}") from exc
        if not self.model:
            if not models:
                raise BrainUnavailable("the LLM endpoint lists no models; set LIVEPERSONA_LLM_MODEL")
            self.model = models[0]
        elif models and self.model not in models:
            log.warning("LLM model %r not in the endpoint's list %s; trying it anyway", self.model, models)
        for name, url in (("speech-to-text", s.stt_base_url), ("text-to-speech", s.tts_base_url)):
            try:
                r = await self._client.get(f"{url}/models", headers=self._auth(s.speech_api_key))
                r.raise_for_status()
            except Exception as exc:  # noqa: BLE001
                raise BrainUnavailable(f"cannot reach {name} at {url}: {exc}") from exc
        self._system = self._build_system_prompt()
        mem = "off" if self.memory is None else "%d notes, %d earlier calls" % self.memory.counts()
        log.info("pipeline brain ready: llm=%s model=%s stt=%s tts=%s voice=%s memory=%s tools=%s",
                 s.llm_base_url, self.model, s.stt_base_url, s.tts_base_url, self.cfg["tts_voice"], mem,
                 ",".join(self.toolbox.enabled) or "none")

    def set_search(self, search: SearchFn) -> None:
        self.toolbox.search = search

    def _build_system_prompt(self) -> str:
        """Fixed for the whole call, so the LLM server's prefix cache can reuse it every turn."""
        parts = [self.persona.system_prompt.rstrip() + SPOKEN_STYLE]
        if self.toolbox.enabled:
            parts.append(self.toolbox.prompt())
        if self.cfg["greeting"] or self.cfg["max_extra_turns"] or self.cfg["idle_after_s"]:
            parts.append(CALL_NOTES_STYLE + (STAY_QUIET_STYLE if "stay_quiet" in self.toolbox.enabled else ""))
        if self.memory is not None or self.toolbox.enabled:
            self.started_at = now_text(self.cfg["timezone"])
            parts.append(f"\n\nThis call started on {self.started_at}.")
        if self.memory is not None:
            parts.append("\n\n" + self.memory.prompt_section(int(self.cfg["memory_prompt_chars"])))
        return "".join(parts)

    async def close(self) -> None:
        if self._reply is not None:
            self._reply.cancel()
            with contextlib.suppress(BaseException):
                await self._reply
        if self.toolbox.calls:
            log.info("tool calls this call: %s", self.toolbox.calls)
        if self._client is not None and self.memory is not None and self.turns >= 2:
            # Written in the background: the Conductor only waits a few seconds for close().
            self.summary_task = asyncio.get_running_loop().create_task(self._summarize_call(list(self.history)))
            _BACKGROUND.add(self.summary_task)
            self.summary_task.add_done_callback(_BACKGROUND.discard)
        elif self._client is not None:
            await self._client.aclose()

    async def _summarize_call(self, history: list[dict]) -> None:
        assert self._client is not None and self.memory is not None
        s = self.settings
        transcript = "\n".join(("Them: " if m["role"] == "user" else "You: ") + m["content"] for m in history
                               if m["role"] in ("user", "assistant") and isinstance(m.get("content"), str)
                               and m["content"].strip() and not m["content"].startswith((_IMAGE_NOTE, _NOTE)))
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content":
                    f"You are {self.persona.name}. Below is the video call you just had. In two to four "
                    "sentences, in the first person, note what you talked about and anything to follow up "
                    "on next time. Plain text only."},
                {"role": "user", "content": transcript[-30000:]},
            ],
            "stream": False,
            "temperature": 0.3,
            "max_tokens": 250,
            **(self.cfg.get("llm_extra") or {}),
        }
        try:
            r = await self._client.post(f"{s.llm_base_url}/chat/completions", json=body,
                                        headers=self._auth(s.llm_api_key), timeout=90)
            r.raise_for_status()
            text = (r.json()["choices"][0]["message"].get("content") or "")
            think = ThinkFilter()
            summary = clean_for_speech(think.feed(text) + think.flush())
            if summary:
                self.memory.add_call(summary)
                log.info("saved a summary of this call (%d words)", len(summary.split()))
        except Exception as exc:  # noqa: BLE001
            log.warning("could not write the call summary: %s", exc)
        finally:
            await self._client.aclose()

    # ------------------------------------------------------------------ input
    def set_camera_frame(self, jpeg: bytes) -> None:
        self._frame = jpeg
        self._frame_t = time.monotonic()

    def force_listen(self, units: int = 2) -> None:
        if not self._interrupt("forced to listen"):
            self.emit(BrainEvent("listen"))  # nothing running: confirm at once, so the next reply isn't ignored

    def _reply_active(self) -> bool:
        # A reply being cancelled counts as gone: it will not speak again.
        return self._reply is not None and not self._reply.done() and not self._reply.cancelling()

    def _thinking(self) -> bool:
        return self._reply_active() and self._turn is not None and not self._turn.spoke

    def _speaking(self) -> bool:
        return self._reply_active() and self._turn is not None and self._turn.spoke

    def feed_audio(self, chunk: np.ndarray) -> None:
        for i in range(0, chunk.size, VAD_FRAME):
            frame = chunk[i:i + VAD_FRAME]
            self.vad.update(frame)
            voiced = self.vad.is_speech
            if not self._in_utt:
                self._pre.append(frame)
                if self.vad.active:  # speech onset (a few voiced frames in a row)
                    self._in_utt = True
                    self._utt = list(self._pre)
                    self._pre.clear()
                    self._voiced_ms = self.vad.onset_frames * 20
                    self._silence_ms = 0
                    if self._thinking():
                        # You weren't finished: drop the pending answer and answer the whole thought.
                        log.info("you kept talking; waiting for the rest before answering")
                        self._carry = self._turn.audio if self._turn and self._turn.audio.size else None
                        self._reply.cancel()  # type: ignore[union-attr]
                continue
            self._utt.append(frame)
            if voiced:
                self._voiced_ms += 20
                self._silence_ms = 0
            else:
                self._silence_ms += 20
            if self._voiced_ms >= self.cfg["interrupt_ms"] and (self._speaking() or self.unplayed_s > 0):
                self._interrupt(f"you talked over her for {self._voiced_ms} ms")
            if (self._silence_ms >= self.cfg["turn_silence_ms"]
                    or len(self._utt) * 20 >= self.cfg["max_utterance_s"] * 1000):
                self._end_utterance()
        self._maybe_speak_up(chunk.size * 1000 / IN_RATE)

    def _maybe_speak_up(self, ms: float) -> None:
        """Called every tick: greet, go on, or break a silence, when it is her place to."""
        self._live_ms += ms
        self._since_user_ms += ms
        active = self._reply_active()
        if self._in_utt or self.unplayed_s > 0 or self._speaking():
            self._quiet_ms = self._idle_from_ms = 0.0
            return
        if not self._greeted:
            if active:
                self._greeted = True  # you spoke first; she answers that instead
            elif self._live_ms >= GREET_AFTER_MS:
                self._greeted = True
                self._speak_up("greeting", _GREET, "the call connected and you picked up.]")
            return
        if self.muted:  # you stepped away from the conversation
            self._quiet_ms = self._idle_from_ms = 0.0
            return
        self._quiet_ms += ms
        if active or self.toolbox.quiet or self.toolbox.waiting_for_ok(self.turns):
            return
        if self._may_continue and self._quiet_ms >= self.cfg["continue_after_ms"]:
            self._may_continue = False
            if self._extra_turns < int(self.cfg["max_extra_turns"] or 0):
                self._extra_turns += 1
                self._speak_up("continue", _CONTINUE, "they stayed silent, so you went on.]")
                return
        wait_ms = float(self.cfg["idle_after_s"] or 0) * 1000 * 2 ** self._idle_count
        if wait_ms and self._idle_count < int(self.cfg["idle_max"]) and self._quiet_ms - self._idle_from_ms >= wait_ms:
            self._idle_count += 1
            self._idle_from_ms = self._quiet_ms
            ago = ago_text(self._since_user_ms / 1000)
            self._speak_up("idle", _IDLE.format(ago=ago), f"{ago} after they last spoke, you broke the silence.]")

    def _speak_up(self, kind: str, note: str, remembered: str) -> None:
        self._reply = asyncio.get_running_loop().create_task(self._own_turn(kind, _NOTE + note, _NOTE + remembered))

    def _end_utterance(self) -> None:
        frames, voiced_ms = self._utt, self._voiced_ms
        self._in_utt, self._utt = False, []
        if voiced_ms < self.cfg["min_utterance_ms"]:
            return
        keep_silence = max(0, len(frames) - max(0, self._silence_ms - 200) // 20)
        audio = np.concatenate(frames[:keep_silence]) if frames else np.zeros(0, np.float32)
        if self._reply_active() or self.unplayed_s > 1.0:
            # A short "mm-hm" while she talks: let her continue, unless it was a "stop" or "wait".
            task = asyncio.get_running_loop().create_task(self._interjection(audio, voiced_ms))
            _BACKGROUND.add(task)
            task.add_done_callback(_BACKGROUND.discard)
            return
        if self._carry is not None:
            audio = np.concatenate([self._carry, np.zeros(IN_RATE // 5, np.float32), audio])
            self._carry = None
        self._reply = asyncio.get_running_loop().create_task(self._respond(audio, voiced_ms))

    async def _interjection(self, audio: np.ndarray, voiced_ms: int) -> None:
        try:
            text = await self._transcribe(audio)
        except Exception as exc:  # noqa: BLE001
            log.debug("could not check a short interjection: %s", exc)
            return
        if _STOP_WORDS.match(text) and self._interrupt("you told her to stop"):
            self._reply = asyncio.get_running_loop().create_task(self._respond(audio, voiced_ms))

    def _interrupt(self, reason: str) -> bool:
        """Stop her, whether she is still producing the reply or only has queued speech left to play."""
        active, turn = self._reply_active(), self._turn
        if turn is None or not (active or self.unplayed_s > 0):
            return False
        log.info("stopping her reply: %s", reason)
        self.interruptions += 1
        self._may_continue = False
        turn.cut, turn.unplayed_s, self.unplayed_s = True, self.unplayed_s, 0.0
        if active:
            self._reply.cancel()  # type: ignore[union-attr]  # _finish_cut() records it and tells the session
            return True
        # The reply was complete and recorded, but you didn't hear all of it.
        if self.history and self.history[-1]["role"] == "assistant":
            said = self.history[-1]["content"]
            unheard = len(turn.spoken_text) - len(turn.heard_text())
            if unheard > 0:
                self.history[-1] = {"role": "assistant",
                                    "content": (said[: max(0, len(said) - unheard)].rstrip() + " …").strip()}
        self.emit(BrainEvent("interrupt"))
        return True

    def _finish_cut(self, turn: _Turn, user_text: str) -> None:
        """She was cut off mid-reply: remember what you actually got to hear."""
        if user_text and turn.spoke:
            self.history += [{"role": "user", "content": user_text},
                             {"role": "assistant", "content": (turn.heard_text() + " …").strip()}]

    # ------------------------------------------------------------------ one turn
    async def _respond(self, audio: np.ndarray, voiced_ms: int) -> None:
        turn = self._turn = _Turn(audio)
        self.own_turn = False
        user_text = ""
        t0 = time.monotonic()
        try:
            user_text = (await self._transcribe(audio)).strip()
            t_stt = time.monotonic()
            if user_text.lower() in _NOISE_TRANSCRIPTS and voiced_ms < 800:
                return
            log.info("heard %d words (%.0f ms of speech) in %.0f ms", len(user_text.split()), voiced_ms,
                     (t_stt - t0) * 1000)
            log.debug("you said: %s", user_text)
            self._since_user_ms = self._idle_from_ms = 0.0
            self._extra_turns = self._idle_count = 0
            self._may_continue = False
            self.toolbox.begin_turn(user_text, self.turns)
            reply = await self._converse(user_text, t_stt, turn)
            self.history += [{"role": "user", "content": user_text}, *turn.steps,
                             {"role": "assistant", "content": turn.final_text if turn.steps else reply}]
            self.turns += 1
            self._offer_to_continue(turn)
        except asyncio.CancelledError:
            self._finish_cut(turn, user_text)
            raise
        except BrainUnavailable as exc:
            log.error("%s", exc)
            self.emit(BrainEvent("error", state="brain_unavailable", text=str(exc)))
        except Exception as exc:  # noqa: BLE001
            log.exception("pipeline turn failed")
            self.emit(BrainEvent("error", state="brain_error", text=f"{type(exc).__name__}: {exc}"))
        finally:
            self._end_turn(turn)

    def _end_turn(self, turn: _Turn) -> None:
        if turn.cut and turn.spoke:
            self.emit(BrainEvent("interrupt"))
        if turn.spoke:
            self.emit(BrainEvent("listen"))

    def _offer_to_continue(self, turn: _Turn) -> None:
        # Never past a question: then it's your turn to speak.
        self._may_continue = turn.spoke and not turn.spoken_text.rstrip(" \"')").endswith("?")

    async def _own_turn(self, kind: str, note: str, remembered: str) -> None:
        """She speaks without being spoken to. She may also decide to stay quiet."""
        turn = self._turn = _Turn(own=True)
        self.own_turn = True
        try:
            reply = await self._converse(note, time.monotonic(), turn, image=kind != "continue")
            if turn.passed or not turn.spoke:
                log.info("%s: she chose to stay quiet", kind)
                return
            log.info("%s: she spoke up by herself (%d words)", kind, len(reply.split()))
            self.own_turns += 1
            self.history += [{"role": "user", "content": remembered}, *turn.steps,
                             {"role": "assistant", "content": turn.final_text if turn.steps else reply}]
            if kind == "continue":
                self._offer_to_continue(turn)
        except asyncio.CancelledError:
            self._finish_cut(turn, remembered)
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("%s failed: %s", kind, exc)
            if kind == "greeting":  # the first sign that the LLM or the voice isn't working
                self.emit(BrainEvent("error", state="brain_unavailable", text=str(exc)))
        finally:
            self._end_turn(turn)

    async def _converse(self, text: str, t_start: float, turn: _Turn, image: bool = True) -> str:
        """One reply to `text`, dropping images or tools for the rest of the call if the LLM refuses them."""
        for _attempt in range(3):
            messages = self._messages(text, image)
            try:
                return await self._speak_reply(messages, t_start, turn)
            except LlmHttpError as exc:
                if exc.status not in (400, 422) or turn.spoke:
                    raise
                has_image = isinstance(messages[-1]["content"], list)
                said = str(exc).lower()
                if "image" in said and self.vision_ok:
                    has_image = True  # e.g. a picture from view_image: handled as vision below
                if self._tools_on() and not ("image" in said and self.vision_ok) and ("tool" in said or not has_image):
                    log.warning("the LLM refused tool calling (%s); tools are off for the rest of this call. "
                                "For vLLM: --enable-auto-tool-choice --tool-call-parser <your model's>", exc)
                    self.tools_ok = False
                elif has_image and self.vision_ok:
                    # A text-only model (or one served without image support): carry on without her eyes.
                    log.warning("the LLM refused the camera image (%s); vision is off for the rest of this call", exc)
                    self.vision_ok = False
                    if "view_image" in self.toolbox.enabled:
                        self.toolbox.enabled.remove("view_image")
                else:
                    raise
        raise BrainUnavailable("the LLM keeps refusing the request")

    def _messages(self, user_text: str, image: bool = True) -> list[dict]:
        system = {"role": "system", "content": self._system or self._build_system_prompt()}
        budget = int(self.cfg["max_context_tokens"]) * 4 - len(system["content"]) - len(user_text) - 2000
        history: list[dict] = []
        used = 0
        for msg in reversed(self.history):  # newest first, until the (rough, 4 chars/token) budget is spent
            used += len(json.dumps(msg, ensure_ascii=False)) + 20
            if used > budget:
                break
            history.insert(0, msg)
        while history and history[0]["role"] != "user":  # never start mid-turn (orphan tool results)
            history.pop(0)
        content: str | list = user_text
        if (image and self.cfg["vision"] and self.vision_ok and self.camera_enabled and self._frame
                and time.monotonic() - self._frame_t < 5):
            b64 = base64.b64encode(self._frame).decode("ascii")
            content = [{"type": "text", "text": user_text},
                       {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]
        return [system, *history, {"role": "user", "content": content}]

    async def _transcribe(self, audio: np.ndarray) -> str:
        assert self._client is not None
        s = self.settings
        r = await self._client.post(
            f"{s.stt_base_url}/audio/transcriptions",
            headers=self._auth(s.speech_api_key),
            files={"file": ("speech.wav", to_wav_bytes(audio), "audio/wav")},
            data={"model": self.cfg["stt_model"], "language": self.cfg["language"], "response_format": "json"},
        )
        r.raise_for_status()
        return str(r.json().get("text", ""))

    def _tools_on(self) -> bool:
        return self.tools_ok and bool(self.toolbox.enabled)

    async def _chat_stream(self, messages: list[dict], tools: list[dict] | None = None,
                           calls_out: list[dict] | None = None) -> AsyncIterator[str]:
        """Yields her spoken text as it streams; tool calls the model makes are collected into calls_out."""
        assert self._client is not None
        s = self.settings
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.cfg["temperature"],
            "top_p": self.cfg["top_p"],
            "max_tokens": self.cfg["max_reply_tokens"],
            **(self.cfg.get("llm_extra") or {}),
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        calls: dict[int, dict] = {}
        think = ThinkFilter()
        raw = said = reasoned = 0  # characters: content received / content kept / separate reasoning field
        async with self._client.stream("POST", f"{s.llm_base_url}/chat/completions", json=body,
                                       headers=self._auth(s.llm_api_key)) as r:
            if r.status_code != 200:
                detail = (await r.aread()).decode("utf-8", "replace")[:300]
                raise LlmHttpError(r.status_code, detail)
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    for tc in delta.get("tool_calls") or []:
                        call = calls.setdefault(int(tc.get("index", len(calls))), {"id": "", "name": "", "arguments": ""})
                        call["id"] = tc.get("id") or call["id"]
                        fn = tc.get("function") or {}
                        call["name"] += fn.get("name") or ""
                        call["arguments"] += fn.get("arguments") or ""
                    reasoned += len(delta.get("reasoning_content") or delta.get("reasoning") or "")
                    content = delta.get("content") or ""
                    raw += len(content)
                    text = think.feed(content)
                    if text:
                        said += len(text)
                        yield text
        rest = think.flush()
        if rest:
            said += len(rest)
            yield rest
        reasoned += raw - said  # <think>…</think> inside the content counts as thinking too
        if calls_out is not None:
            for i, idx in enumerate(sorted(calls)):
                call = calls[idx]
                if call["name"]:
                    calls_out.append({**call, "id": call["id"] or f"call_{i}"})
        if reasoned and not said and not calls:
            log.warning("the LLM only thought (%d chars of reasoning) and gave no spoken reply. Turn thinking off "
                        "(persona.yaml pipeline.llm_extra: chat_template_kwargs: {enable_thinking: false}) "
                        "or raise pipeline.max_reply_tokens", reasoned)

    async def _speak_reply(self, messages: list[dict], t_start: float, turn: _Turn) -> str:
        """Stream the reply; speak each sentence as soon as it is complete. Returns the full reply text."""
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speak_sentences(sentences, t_start, turn))
        rounds: list[str] = []
        messages = list(messages)

        def say(text: str) -> None:
            if turn.own and not turn.queued and is_pass(text):
                turn.passed = True  # nothing of this reply is spoken
            if not turn.passed and (cleaned := clean_for_speech(text)):
                turn.queued = True
                sentences.put_nowait(cleaned)

        max_rounds = int(self.cfg["max_tool_rounds"])
        try:
            for n in range(max_rounds + 1):
                # The last round offers no tools, so she has to answer.
                tools = self.toolbox.specs() if self._tools_on() and n < max_rounds else None
                calls: list[dict] = []
                said, buf = [], ""
                async for delta in self._chat_stream(messages, tools, calls):
                    said.append(delta)
                    buf += delta
                    while (cut := split_sentence(buf)) is not None:
                        sentence, buf = cut
                        say(sentence)
                say(buf)  # e.g. "Let me look that up." before a tool runs
                rounds.append("".join(said))
                if not calls or tools is None:  # (a tool call in the no-tools round is ignored)
                    turn.final_text = clean_for_speech("".join(said))
                    break
                step = {"role": "assistant", "content": "".join(said), "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in calls]}
                messages.append(step)
                turn.steps.append(step)
                for c in calls:
                    result = await self.toolbox.run(c["name"], c["arguments"], own_turn=turn.own)
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
                    keep = int(self.cfg["history_tool_chars"])
                    short = result if len(result) <= keep else result[:keep] + " …[cut]"
                    turn.steps.append({"role": "tool", "tool_call_id": c["id"], "content": short})
                shown = self.toolbox.take_images()
                if shown:  # tool results are text only, so images she asked to see follow as a message
                    labels = ", ".join(label for label, _url in shown)
                    messages.append({"role": "user", "content": [
                        {"type": "text", "text": f"{_IMAGE_NOTE}{labels}"},
                        *({"type": "image_url", "image_url": {"url": u}} for _label, u in shown)]})
                    turn.steps.append({"role": "user", "content": f"{_IMAGE_NOTE}{labels} (no longer attached)"})
            sentences.put_nowait(None)
            await speaker
        finally:
            if not speaker.done():
                speaker.cancel()
                with contextlib.suppress(BaseException):
                    await speaker
        return clean_for_speech(" ".join(r for r in rounds if r.strip()))

    async def _speak_sentences(self, sentences: asyncio.Queue[str | None], t_start: float, turn: _Turn) -> None:
        assert self._client is not None
        s, rate = self.settings, int(self.cfg["tts_sample_rate"])
        step = rate // 5  # emit ~200 ms at a time so the face can start while TTS is still producing
        first = True
        while (sentence := await sentences.get()) is not None:
            leftover, pending = b"", np.zeros(0, np.float32)
            captioned = False
            async with self._client.stream(
                "POST", f"{s.tts_base_url}/audio/speech", headers=self._auth(s.speech_api_key),
                json={"model": self.cfg["tts_model"], "input": sentence, "voice": self.cfg["tts_voice"],
                      "response_format": "pcm", "speed": self.cfg["tts_speed"]},
            ) as r:
                if r.status_code != 200:
                    detail = (await r.aread()).decode("utf-8", "replace")[:300]
                    raise BrainUnavailable(f"text-to-speech returned HTTP {r.status_code}: {detail}")
                async for raw in r.aiter_bytes():
                    raw = leftover + raw
                    leftover = raw[len(raw) - len(raw) % 2:]
                    pcm = np.frombuffer(raw[: len(raw) - len(raw) % 2], dtype="<i2").astype(np.float32) / 32768.0
                    pending = np.concatenate([pending, pcm])
                    while pending.size >= step:
                        piece, pending = pending[:step], pending[step:]
                        if not captioned:
                            self._caption(sentence, first, t_start, turn)
                            captioned, first = True, False
                        self._emit_audio(piece, rate, turn)
                if pending.size:
                    if not captioned:
                        self._caption(sentence, first, t_start, turn)
                        first = False
                    self._emit_audio(pending, rate, turn)

    def _caption(self, sentence: str, first: bool, t_start: float, turn: _Turn) -> None:
        if first:
            log.info("first spoken audio %.0f ms after the transcript", (time.monotonic() - t_start) * 1000)
        turn.spoke = True
        turn.spoken_text += (" " if turn.spoken_text else "") + sentence
        turn.sentences.append([sentence, 0.0])
        self.emit(BrainEvent("text", text=(" " if not first else "") + sentence))

    def _emit_audio(self, audio: np.ndarray, rate: int, turn: _Turn) -> None:
        turn.sentences[-1][1] += audio.size / rate
        if rate != OUT_RATE:
            audio = resample_whole(audio, rate, OUT_RATE)
        self.emit(BrainEvent("audio", audio=audio.astype(np.float32)))
