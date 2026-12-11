"""Stand-in brains for local testing without a GPU.

* ``mock``: greets you, waits for you to finish a sentence (energy VAD), then
  answers with a synthetic "voice" and a caption. Talking over it stops it
  (barge-in), exactly like the real full-duplex brain would.
* ``wav``: plays a WAV file as the persona's speech on a loop (Phase 1 dev mode),
  while the mic drives the face's listening track.
"""

from __future__ import annotations

import asyncio
import logging
import time
import wave
from pathlib import Path

import numpy as np

from ..audio import OUT_RATE, OUT_STEP, VAD_FRAME, EnergyVad, resample_whole
from ..config import Persona
from .base import Brain, BrainEvent

log = logging.getLogger(__name__)


def synth_voice(duration_s: float, rng: np.random.Generator, sr: int = OUT_RATE) -> np.ndarray:
    """Speech-like babble: harmonic tone with a syllable envelope and drifting pitch."""
    n = int(duration_s * sr)
    env = np.zeros(n, dtype=np.float32)
    pos = int(0.05 * sr)
    while pos < n:
        syl = int(rng.uniform(0.11, 0.26) * sr)
        end = min(n, pos + syl)
        env[pos:end] = np.hanning(syl)[: end - pos] * rng.uniform(0.6, 1.0)
        gap = rng.uniform(0.25, 0.45) if rng.random() < 0.12 else rng.uniform(0.02, 0.09)
        pos = end + int(gap * sr)
    t = np.arange(n) / sr
    f0 = 175 + 22 * np.sin(2 * np.pi * 0.45 * t) + 12 * np.sin(2 * np.pi * 2.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = sum(np.sin(k * phase) / k**1.4 for k in range(1, 12))
    # Soften the buzz with a short moving-average low-pass.
    out = np.convolve(sig, np.ones(6) / 6, mode="same").astype(np.float32)
    out *= env
    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak * 0.3).astype(np.float32)


def load_wav_24k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        ch, sr, width = wf.getnchannels(), wf.getframerate(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return resample_whole(data, sr, OUT_RATE)


class MockBrain(Brain):
    def __init__(self, persona: Persona, wav_path: str | None = None) -> None:
        super().__init__()
        self.persona = persona
        self.wav_path = wav_path
        self._wav: np.ndarray | None = None
        self._rng = np.random.default_rng()
        self._vad = EnergyVad()
        self._task: asyncio.Task | None = None
        self._utterance: np.ndarray | None = None
        self._utt_pos = 0
        self._utt_words: list[str] = []
        self._words_sent = 0
        self._user_ms = 0  # length of the user's current/last utterance
        self._silence_ms = 0
        self._pending_reply = False
        self._overlap_ms = 0
        self._frames = 0
        self._turn = 0

    async def start(self) -> None:
        if self.wav_path:
            if not Path(self.wav_path).is_file():
                raise FileNotFoundError(f"LIVEPERSONA_WAV not found: {self.wav_path}")
            self._wav = load_wav_24k(self.wav_path)
            log.info("wav brain: %s (%.1fs)", self.wav_path, self._wav.size / OUT_RATE)
        await asyncio.sleep(0.3)  # pretend to connect
        self._task = asyncio.create_task(self._run(), name="mock-brain")

    async def close(self) -> None:
        if self._task:
            self._task.cancel()

    def set_camera_frame(self, jpeg: bytes) -> None:
        self._frames += 1

    def force_listen(self, units: int = 2) -> None:
        if self._utterance is not None:
            self._utterance = None
            self._pending_reply = False
            self.emit(BrainEvent("listen"))

    def feed_audio(self, chunk: np.ndarray) -> None:
        for i in range(0, chunk.size, VAD_FRAME):
            self._vad.update(chunk[i:i + VAD_FRAME])
            if self._vad.active:
                self._user_ms += 20
                self._silence_ms = 0
                if self._utterance is not None:
                    self._overlap_ms += 20
            else:
                self._silence_ms += 20
                self._overlap_ms = 0
                if self._user_ms >= 400 and self._silence_ms >= 300 and self._utterance is None:
                    self._pending_reply = True
                if self._silence_ms > 300 and not self._pending_reply:
                    self._user_ms = 0

    # ------------------------------------------------------------------
    def _say(self, text: str, audio: np.ndarray | None = None) -> None:
        self._utt_words = text.split()
        self._words_sent = 0
        if audio is None:
            audio = synth_voice(max(1.2, 0.28 * len(self._utt_words)), self._rng)
        self._utterance = audio
        self._utt_pos = 0

    def _reply_text(self) -> str:
        self._turn += 1
        heard = self._user_ms / 1000
        options = [
            f"Mock brain here. You spoke for about {heard:.1f} seconds.",
            f"Got it. I have received {self._frames} camera frames so far.",
            "This is a stand-in voice. Connect the real MiniCPM-o brain on the pod to have an actual conversation.",
            "Try talking over me to test barge-in. I should stop within half a second.",
        ]
        return options[(self._turn - 1) % len(options)]

    async def _run(self) -> None:
        step = OUT_STEP / OUT_RATE  # 200 ms
        next_t = time.monotonic()
        if self._wav is None:
            self._say(f"Hi, I'm {self.persona.name}. I'm running on the mock brain. Say something and pause.")
        idle_ticks = 0
        while True:
            next_t += step
            await asyncio.sleep(max(0.0, next_t - time.monotonic()))

            if self._wav is not None:  # WAV loop mode: speak, pause 2 s, repeat
                if self._utterance is None:
                    idle_ticks += 1
                    if idle_ticks >= 10:
                        idle_ticks = 0
                        self._utterance, self._utt_pos, self._utt_words = self._wav, 0, []
                    continue
            else:
                if self._utterance is not None and self._overlap_ms >= 300:  # barge-in
                    log.info("mock brain: interrupted by the user")
                    self._utterance = None
                    self.emit(BrainEvent("listen"))
                    continue
                if self._utterance is None and self._pending_reply:
                    self._pending_reply = False
                    text = self._reply_text()
                    self._user_ms = 0
                    await asyncio.sleep(0.4)  # think time, like the real brain's decision unit
                    next_t = time.monotonic()
                    self._say(text)

            if self._utterance is None:
                idle_ticks += 1
                if idle_ticks % 5 == 0:
                    self.emit(BrainEvent("listen"))  # the real brain emits one per 1 s unit
                continue

            chunk = self._utterance[self._utt_pos:self._utt_pos + OUT_STEP]
            self._utt_pos += OUT_STEP
            self.emit(BrainEvent("audio", audio=chunk))
            if self._utt_words:
                progress = min(1.0, self._utt_pos / self._utterance.size)
                upto = int(round(progress * len(self._utt_words)))
                if upto > self._words_sent:
                    words = self._utt_words[self._words_sent:upto]
                    self.emit(BrainEvent("text", text=("" if self._words_sent == 0 else " ") + " ".join(words)))
                    self._words_sent = upto
            if self._utt_pos >= self._utterance.size:
                self._utterance = None
                self.emit(BrainEvent("listen"))
