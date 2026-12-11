"""Forcing the brain to stop: talking over her, and breaking repetition loops ("Goodbye. Goodbye. …")."""

import numpy as np

from conductor.audio import OUT_RATE, VAD_FRAME
from conductor.brain.base import BrainEvent
from conductor.brain.minicpm import MiniCPMBrain
from conductor.config import Persona, Settings
from conductor.session import Session, _is_looping

LOUD = (0.2 * np.sin(2 * np.pi * 220 * np.arange(3200) / 16000)).astype(np.float32)  # 200 ms
QUIET = np.zeros(3200, np.float32)

SCREENSHOT = ("...e. Goodbye. Goodbye. Goodbye. Goodbye. Goodbye. Goodbye. Goodbye. Goodbye. Goodbye. Goodbye. "
              "Goodbye. Goodbye. Goodbye. Good bye. Goodbye. Goodbye. Goodbye.")


def test_loop_detector():
    assert _is_looping(SCREENSHOT, 4)
    assert _is_looping("Okay. Good bye. Goodbye. Goodbye. Goodbye.", 4)  # spacing variants count
    assert _is_looping("goodbye goodbye goodbye goodbye goodbye goodbye goodbye goodbye", 4)  # no punctuation
    assert not _is_looping("Yeah, I can see you. How are you? I'm good. Thanks!", 4)
    assert not _is_looping("Ha. Ha. Ha.", 4)  # only three
    assert not _is_looping("No. No. No. No.", 1)  # disabled


class FakeBrain:
    def __init__(self):
        self.forced = 0
        self.user_speaking = False
        self.last_user_voice_end = 0.0

    def force_listen(self, units=2):
        self.forced += 1


def _session() -> tuple[Session, FakeBrain]:
    s = Session(ws=None, settings=Settings(token="t"), persona=Persona(), face=None)  # type: ignore[arg-type]
    s.brain = FakeBrain()  # type: ignore[assignment]
    s._update_vad(QUIET)
    return s, s.brain  # type: ignore[return-value]


def _sent(s: Session) -> list[str]:
    return [m["type"] for m in s.out._q if isinstance(m, dict)]


def _speak(s: Session, seconds: float = 2.0) -> None:
    s._on_brain_event(BrainEvent("audio", audio=np.full(int(seconds * OUT_RATE), 0.1, np.float32)))
    s._on_brain_event(BrainEvent("text", text="I really think that "))


def test_talking_over_her_forces_a_stop():
    s, brain = _session()
    _speak(s)
    for _ in range(3):  # 600 ms: not yet
        s._update_vad(LOUD)
    assert brain.forced == 0 and s.speech.size > 0
    s._update_vad(LOUD)  # 800 ms of sustained voice
    assert brain.forced == 1 and s.speech.size == 0 and "flush" in _sent(s)
    assert s.forced_stops == 1
    # Leftover audio from units the brain was already processing is ignored...
    s._on_brain_event(BrainEvent("audio", audio=np.full(OUT_RATE, 0.1, np.float32)))
    assert s.speech.size == 0
    # ...until the brain confirms it is listening; then she can speak again normally.
    s._on_brain_event(BrainEvent("listen"))
    s._on_brain_event(BrainEvent("audio", audio=np.full(OUT_RATE, 0.1, np.float32)))
    assert s.speech.size == OUT_RATE
    for _ in range(6):  # the user keeps talking over this new reply too
        s._update_vad(LOUD)
    assert brain.forced == 2  # so it gets stopped as well


def test_short_backchannel_does_not_stop_her():
    s, brain = _session()
    _speak(s)
    s._update_vad(LOUD)
    s._update_vad(LOUD)  # "mm-hm" (~400 ms)
    for _ in range(3):
        s._update_vad(QUIET)
    assert brain.forced == 0 and s.speech.size > 0


def test_repetition_loop_is_broken():
    s, brain = _session()
    s._on_brain_event(BrainEvent("audio", audio=np.full(OUT_RATE, 0.1, np.float32)))
    for _ in range(3):
        s._on_brain_event(BrainEvent("text", text="Goodbye. "))
    assert brain.forced == 0
    s._on_brain_event(BrainEvent("text", text="Goodbye. "))
    assert brain.forced == 1 and s.speech.size == 0
    s._on_brain_event(BrainEvent("text", text="Goodbye. "))  # leftovers ignored, no double trigger
    assert brain.forced == 1


def test_bridge_sets_force_listen_on_next_units():
    brain = MiniCPMBrain(Settings(token="t", brain_url="ws://127.0.0.1:1/x"), Persona())
    for _ in range(5):
        brain.feed_audio(QUIET)
    assert brain._send_q[-1]["input"]["force_listen"] is False
    brain.force_listen(2)
    assert brain._send_q[-1]["input"]["force_listen"] is True  # the unit already waiting
    flags = []
    for _ in range(3):
        for _ in range(5):
            brain.feed_audio(QUIET)
        flags.append(brain._send_q[-1]["input"]["force_listen"])
    assert flags == [True, True, False]
