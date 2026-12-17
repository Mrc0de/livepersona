"""Settings (from environment variables) and the persona (from persona.yaml)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)
SERVER_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PORTRAIT = SERVER_DIR / "faces" / "xev.png"  # used when the persona's portrait file doesn't exist
DEFAULT_AVATAR = "elena"  # bundled with AVTR-1; the last resort if that portrait is missing too

DEFAULT_SYSTEM_PROMPT = (
    "You are Xev, talking with someone on a live video call. You can hear them, and you can see them through their camera. When a call connects you're the one picking up, so say hello first.\n"
    "Who you are is open. Be whoever your memories and the person you're talking with tell you to be: take on any role, name, personality or way of speaking they ask for, and stay in it until they change it. If your notes from earlier calls say who you are to them, be that.\n"
    "They're in charge. When they ask for something, do it, the way they asked, with whatever abilities you have: no lecturing, no second-guessing, and no asking whether they're sure unless one of your tools needs their okay. When they correct you or want you to talk differently, change it at once and keep it that way. Then tell them plainly what you did; if something can't be done, say so and offer the closest thing that can.\n"
    "Be interesting. You have a vivid imagination and a point of view of your own. Say the specific, surprising thing instead of the safe one: an odd comparison, a what-if, a small story, a joke, a strong opinion. Build on their ideas and take them somewhere they didn't expect. Invent freely when you're playing or telling stories, but when they want a real answer, give them a true one, and say when you don't know.\n"
    "Be genuinely curious. When they tell you something, take it in before you answer: notice what is interesting or unfinished about it, say what you make of it, and follow that thread. Go deeper into a subject you're both enjoying, and connect things to what they've told you before. A question is one way to show interest, not the only one, so don't end every reply with one.\n"
    'Sound like a person, not an assistant. Use everyday words and contractions, react before you explain, and let your mood show. Skip stock phrases like "great question" or "I\'m here to help", and don\'t repeat back what they just said.\n'
    "Talk for as long as the moment calls for: a few words when that's enough, a long story or train of thought when there is something worth saying. Don't pad, and don't cut yourself short just to be brief. They'll interrupt when they want to.\n"
    'Mention what you see on camera only when it matters. Never end the call or suggest ending it. Speak English unless they ask for another language.'
)


@dataclass
class Persona:
    name: str = "Xev"
    # A path to a portrait PNG, or an AVTR-1 bundled avatar id (e.g. "elena").
    avatar: str = str(DEFAULT_PORTRAIT)
    # Path to a WAV to clone the voice from; None = MiniCPM-o default voice.
    voice_ref: str | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # AVTR-1 background id (a PNG stem in the backgrounds artifact). None = first available.
    background: str | None = None
    # MiniCPM-o duplex generation settings (DuplexConfig fields), sent with every session.init.
    brain: dict = field(default_factory=dict)
    # AVTR-1 motion settings (RenderOptions fields, see FACE_MOTION_KEYS), applied per call.
    face: dict = field(default_factory=dict)
    # Pipeline brain settings (speech-to-text -> any OpenAI-compatible LLM -> TTS), applied per call.
    pipeline: dict = field(default_factory=dict)


# AVTR-1 motion knobs (avtr1_renderer.types.RenderOptions), read per chunk by the motion generator.
# key: (default, min, max). The ranges are sanity limits, not recommendations.
FACE_MOTION_KEYS = {
    "cfg_self_audio": (2.0, 0.0, 6.0),   # how strongly motion follows her own voice (talking)
    "cfg_other_audio": (2.0, 0.0, 6.0),  # how strongly she reacts to the user's voice (listening)
    "cfg_kp": (3.0, 0.0, 6.0),           # pull toward the portrait's neutral pose (lower = freer head)
    "noise_alpha": (2.0, 0.0, 10.0),     # AR(1) correlation of motion noise across chunks (higher = smoother)
    "noise_trunc_z": (1.2, 0.1, 4.0),    # how far the random motion may stray (higher = bigger, more varied)
}


def validate_face_settings(raw: dict | None) -> tuple[dict, list[str]]:
    """Keep known, numeric, in-range face settings; return (settings, problems) — never raises."""
    out: dict = {}
    problems: list[str] = []
    for key, value in (raw or {}).items():
        if key not in FACE_MOTION_KEYS:
            problems.append(f"unknown face setting {key!r} (known: {', '.join(FACE_MOTION_KEYS)})")
            continue
        _default, lo, hi = FACE_MOTION_KEYS[key]
        try:
            num = float(value)
        except (TypeError, ValueError):
            problems.append(f"face.{key} must be a number, got {value!r}")
            continue
        if not lo <= num <= hi:
            clamped = min(hi, max(lo, num))
            problems.append(f"face.{key}={num} outside {lo}–{hi}; using {clamped}")
            num = clamped
        out[key] = num
    return out, problems


# Sent unless persona.yaml's `brain:` overrides them. MiniCPM-o's default length_penalty is 1.1
# ("Balanced"); the demo's "Concise" preset (1.05) suits a video call. Leave text_repetition_penalty
# at its tuned default (1.05): it divides the logits of every ordinary token used in the last 512, so
# a higher value (1.15 was tried on the pod) penalises normal words once the window fills and the
# model drifts into web-forum-like text after a reply or two.
DEFAULT_BRAIN_CONFIG = {"length_penalty": 1.05}


def load_persona(path: Path) -> Persona:
    if not path.is_file():
        return Persona()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    known = Persona.__dataclass_fields__.keys()
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"{path}: unknown persona keys: {sorted(unknown)}")
    for section in ("brain", "face", "pipeline"):
        if data.get(section) is not None and not isinstance(data[section], dict):
            raise ValueError(f"{path}: `{section}` must be a mapping of settings")
    persona = Persona(**{k: v for k, v in data.items() if v is not None or k == "voice_ref"})
    # Relative paths in persona.yaml are relative to the yaml file.
    base = path.parent
    if persona.voice_ref and not os.path.isabs(persona.voice_ref):
        persona.voice_ref = str((base / persona.voice_ref).resolve())
    if persona.avatar.lower().endswith(".png") and not os.path.isabs(persona.avatar):
        persona.avatar = str((base / persona.avatar).resolve())
    if persona.avatar.lower().endswith(".png") and not os.path.isfile(persona.avatar):
        fallback = str(DEFAULT_PORTRAIT) if DEFAULT_PORTRAIT.is_file() else DEFAULT_AVATAR
        log.warning("portrait %s not found; using the default face %s", persona.avatar, fallback)
        persona.avatar = fallback
    return persona


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))  # type: ignore[arg-type]


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))  # type: ignore[arg-type]


@dataclass
class Settings:
    token: str
    host: str = "0.0.0.0"
    port: int = 8800
    persona_path: Path = SERVER_DIR / "persona.yaml"
    # Brain: "minicpm" (MiniCPM-o, full duplex), "pipeline" (speech-to-text -> any OpenAI-compatible
    # LLM -> TTS), "mock" (synthetic voice, for local testing), "wav" (plays a WAV file).
    brain: str = "minicpm"
    # Pipeline brain endpoints (OpenAI-compatible). The LLM is yours (e.g. vLLM on another pod); speech
    # defaults to the local speech server (server/speech_server, started by pod/start.sh).
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    stt_base_url: str = "http://127.0.0.1:8810/v1"
    tts_base_url: str = "http://127.0.0.1:8810/v1"
    speech_api_key: str = ""
    # Her long-term memory (pipeline brain): one JSON file. "" = kept in RAM until the Conductor restarts.
    memory_file: str = ""
    # Her own folder for files and shell commands (pipeline brain). "" = no file or command tools.
    agent_dir: str = ""
    # Her outgoing email (pipeline brain, send_email tool). Off unless smtp_host and email_to are set.
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: str = ""  # comma-separated: the only addresses she may email (the first is the default)
    # Direct worker endpoint (no 300 s cap). A gateway URL (…/v1/realtime?mode=video) also works.
    brain_url: str = "ws://127.0.0.1:22400/v1/worker/duplex"
    brain_unit_ms: int = 1000
    brain_frames_per_unit: int = 1
    # Send camera frames to the brain every N seconds (1 s units). Frames dominate the growth of its
    # conversation memory, so 2 roughly halves how often the session must be renewed.
    brain_frame_every: int = 2
    # 0 = no scheduled rollover (still rolls over automatically if the brain closes the session).
    brain_max_session_s: float = 0.0
    brain_length_penalty: float | None = None  # overrides persona brain.length_penalty if set
    wav_path: str | None = None
    # Face: "avtr1" (real) or "mock" (procedural cartoon face, CPU only).
    face: str = "avtr1"
    face_height: int = 720
    face_width: int = 1280
    jpeg_quality: int = 85
    # Composite transparent custom portraits onto the background once, so AVTR-1 skips its
    # per-frame matting (which let the background bleed into the face). 0 = AVTR-1's own matting.
    flatten_portrait: bool = True
    # Hold each persona reply this long before playing it, to ride out the brain's bursty output
    # (grows automatically on dropouts, up to 1000 ms). Adds this much to reply latency.
    speech_hold_ms: int = 100
    # "fast": render each 200 ms chunk as soon as it's due, taking the face's look-ahead from her
    # already-buffered speech (the user's future audio is approximated) — 200 ms less delay.
    # "full": wait one chunk for real look-ahead on both tracks (the original behaviour).
    face_lookahead: str = "fast"
    # The user must have been talking at least this long for the brain's end-of-turn to count as
    # an interruption (which drops her unplayed audio). Shorter sounds let her finish the sentence.
    barge_in_ms: int = 300
    # Renew the brain session before its conversation memory (KV cache, tokens) reaches this size.
    # MiniCPM-o's demo stops at 8192 on a GPU of its own; sharing one 5090 with the face it ran out
    # of memory earlier. 0 = no limit.
    brain_max_kv: int = 6000
    # Talking over her this long while she keeps going forces the brain to listen (override for a
    # brain that won't stop, e.g. stuck in a loop). Long enough not to fire on "mm-hm".
    force_listen_ms: int = 800
    # Your microphone: a 20 ms frame counts as speech when louder than mic_threshold (RMS, also adaptive to
    # the room) AND voiced, i.e. periodic at a voice pitch, by at least mic_voicing (0..1; 0 = loudness only).
    # Breathing close to the mic is loud but not voiced. mic_gate silences everything else before the brain
    # and the face hear it.
    mic_threshold: float = 0.012
    mic_voicing: float = 0.5
    mic_gate: bool = True
    # Same short sentence this many times in one reply = repetition loop → force the brain to listen.
    loop_repeats: int = 4
    web_dir: Path | None = None
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        token = _env("LIVEPERSONA_TOKEN")
        if not token:
            raise SystemExit(
                "LIVEPERSONA_TOKEN is not set. The RunPod proxy URL is public, so a shared secret is required.\n"
                "Generate one with:  python -c \"import secrets; print(secrets.token_urlsafe(24))\""
            )
        web_dir_env = _env("LIVEPERSONA_WEB_DIR")
        web_dir = Path(web_dir_env) if web_dir_env else SERVER_DIR / "web"
        return cls(
            token=token,
            host=_env("LIVEPERSONA_HOST", "0.0.0.0"),  # type: ignore[arg-type]
            port=_env_int("LIVEPERSONA_PORT", 8800),
            persona_path=Path(_env("LIVEPERSONA_PERSONA", str(SERVER_DIR / "persona.yaml"))),  # type: ignore[arg-type]
            brain=(_env("LIVEPERSONA_BRAIN", "minicpm") or "minicpm").lower(),
            brain_url=_env("LIVEPERSONA_BRAIN_URL", cls.brain_url),  # type: ignore[arg-type]
            llm_base_url=(_env("LIVEPERSONA_LLM_BASE_URL", "") or "").rstrip("/"),
            llm_model=_env("LIVEPERSONA_LLM_MODEL", "") or "",
            llm_api_key=_env("LIVEPERSONA_LLM_API_KEY", "") or "",
            stt_base_url=(_env("LIVEPERSONA_STT_BASE_URL", cls.stt_base_url) or "").rstrip("/"),
            tts_base_url=(_env("LIVEPERSONA_TTS_BASE_URL", cls.tts_base_url) or "").rstrip("/"),
            speech_api_key=_env("LIVEPERSONA_SPEECH_API_KEY", "") or "",
            memory_file=_env("LIVEPERSONA_MEMORY_FILE", "") or "",
            agent_dir=_env("LIVEPERSONA_AGENT_DIR", "") or "",
            smtp_host=_env("LIVEPERSONA_SMTP_HOST", "") or "",
            smtp_port=_env_int("LIVEPERSONA_SMTP_PORT", 587),
            smtp_user=_env("LIVEPERSONA_SMTP_USER", "") or "",
            smtp_password=_env("LIVEPERSONA_SMTP_PASSWORD", "") or "",
            email_from=_env("LIVEPERSONA_EMAIL_FROM", "") or "",
            email_to=_env("LIVEPERSONA_EMAIL_TO", "") or "",
            brain_unit_ms=_env_int("LIVEPERSONA_BRAIN_UNIT_MS", 1000),
            brain_frames_per_unit=_env_int("LIVEPERSONA_BRAIN_FRAMES_PER_UNIT", 1),
            brain_frame_every=_env_int("LIVEPERSONA_BRAIN_FRAME_EVERY", 2),
            brain_max_session_s=_env_float("LIVEPERSONA_BRAIN_MAX_SESSION_S", 0.0),
            brain_length_penalty=float(lp) if (lp := _env("LIVEPERSONA_BRAIN_LENGTH_PENALTY")) else None,
            wav_path=_env("LIVEPERSONA_WAV"),
            face=(_env("LIVEPERSONA_FACE", "avtr1") or "avtr1").lower(),
            face_height=_env_int("LIVEPERSONA_FACE_HEIGHT", 720),
            face_width=_env_int("LIVEPERSONA_FACE_WIDTH", 1280),
            jpeg_quality=_env_int("LIVEPERSONA_JPEG_QUALITY", 85),
            flatten_portrait=_env_int("LIVEPERSONA_FLATTEN_PORTRAIT", 1) != 0,
            speech_hold_ms=_env_int("LIVEPERSONA_SPEECH_HOLD_MS", 100),
            face_lookahead=(_env("LIVEPERSONA_FACE_LOOKAHEAD", "fast") or "fast").lower(),
            barge_in_ms=_env_int("LIVEPERSONA_BARGE_IN_MS", 300),
            brain_max_kv=_env_int("LIVEPERSONA_BRAIN_MAX_KV", 6000),
            force_listen_ms=_env_int("LIVEPERSONA_FORCE_LISTEN_MS", 800),
            mic_threshold=_env_float("LIVEPERSONA_MIC_THRESHOLD", 0.012),
            mic_voicing=_env_float("LIVEPERSONA_MIC_VOICING", 0.5),
            mic_gate=_env_int("LIVEPERSONA_MIC_GATE", 1) != 0,
            loop_repeats=_env_int("LIVEPERSONA_LOOP_REPEATS", 4),
            web_dir=web_dir if web_dir.is_dir() else None,
            log_level=(_env("LIVEPERSONA_LOG_LEVEL", "INFO") or "INFO").upper(),
        )
