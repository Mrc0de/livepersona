"""Brain interface. A brain consumes mic audio + camera frames and emits speech/text/listen events."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from ..config import Persona, Settings


class BrainUnavailable(RuntimeError):
    """The brain (or a service it needs) can't be reached; the call can't start."""


@dataclass
class BrainEvent:
    # "interrupt": the user talked over speech that is already queued; drop what hasn't been played.
    kind: Literal["audio", "text", "listen", "interrupt", "status", "error"]
    audio: np.ndarray | None = None  # 24 kHz mono float32 (kind == "audio")
    text: str = ""  # caption delta (text) / detail (status, error)
    state: str = ""  # status state, or error code
    fatal: bool = False


class Brain(ABC):
    """Lifecycle: ``await start()`` → feed/consume → ``await close()``."""

    def __init__(self) -> None:
        self.events: asyncio.Queue[BrainEvent] = asyncio.Queue()
        self.camera_enabled = True
        self.user_speaking = False  # set by the session from its VAD
        self.last_user_voice_end: float = 0.0
        self.unplayed_s: float = 0.0  # set by the session: speech queued but not played yet
        self.muted = False  # set by the session: the user muted their mic
        self.own_turn = False  # the current speech wasn't prompted by the user (greeting, filling a silence)

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    def feed_audio(self, chunk: np.ndarray) -> None:
        """200 ms of 16 kHz float32 mic audio (silence while muted), called every tick."""

    @abstractmethod
    def set_camera_frame(self, jpeg: bytes) -> None: ...

    def set_camera_enabled(self, enabled: bool) -> None:
        self.camera_enabled = enabled

    def force_listen(self, units: int = 2) -> None:
        """Make the brain stop talking and listen for the next `units` input units (override)."""

    def emit(self, event: BrainEvent) -> None:
        self.events.put_nowait(event)


def create_brain(settings: "Settings", persona: "Persona") -> Brain:
    kind = settings.brain
    if kind == "minicpm":
        from .minicpm import MiniCPMBrain

        return MiniCPMBrain(settings, persona)
    if kind == "pipeline":
        from .pipeline import PipelineBrain

        return PipelineBrain(settings, persona)
    if kind in ("mock", "wav"):
        from .mock import MockBrain

        return MockBrain(persona, wav_path=settings.wav_path if kind == "wav" else None)
    raise SystemExit(f"Unknown LIVEPERSONA_BRAIN={kind!r} (expected 'minicpm', 'pipeline', 'mock' or 'wav')")
