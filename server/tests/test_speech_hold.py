"""The persona-speech hold buffer: smooths MiniCPM-o's ~1 s bursts so the voice doesn't cut out."""

import numpy as np

import conductor.session as session_mod
from conductor.audio import OUT_RATE, OUT_STEP
from conductor.config import Persona, Settings
from conductor.session import Session


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _session(monkeypatch) -> tuple[Session, Clock]:
    clock = Clock()
    monkeypatch.setattr(session_mod.time, "monotonic", clock)
    s = Session(ws=None, settings=Settings(token="t", speech_hold_ms=300), persona=Persona(), face=None)  # type: ignore[arg-type]
    return s, clock


def _ramp(seconds: float, start: float) -> np.ndarray:
    # Distinct, non-zero samples so we can check continuity.
    n = int(seconds * OUT_RATE)
    return (start + np.arange(n, dtype=np.float32)) / 1e7 + 0.01


def _tick(s: Session, clock: Clock) -> tuple[np.ndarray, bool]:
    out = s._next_speech()
    clock.t += 0.2
    return out


def test_hold_then_smooth_playback_and_dropout_recovery(monkeypatch):
    s, clock = _session(monkeypatch)
    s.persona_speaking = True
    burst1 = _ramp(0.5, 0)
    s.speech.append(burst1)

    # Held for ~300 ms before the first sample plays.
    assert _tick(s, clock)[1] is False
    assert _tick(s, clock)[1] is False
    played = []
    out, had = _tick(s, clock)
    assert had
    played.append(out)
    out, had = _tick(s, clock)
    assert had
    played.append(out)

    # 100 ms left but the reply isn't finished and the brain is late: pause instead of cutting the word.
    out, had = _tick(s, clock)
    assert not had and s.speech_underruns == 1 and s.speech_hold_ms == 450
    assert s.speech.size == int(0.1 * OUT_RATE)  # remainder kept

    # Next burst lands: held again (now 450 ms), then the remainder + new burst play back to back.
    burst2 = _ramp(1.0, 0.5 * OUT_RATE)
    s.speech.append(burst2)
    held = 0
    while True:
        out, had = _tick(s, clock)
        if had:
            played.append(out)
            break
        held += 1
    assert held == 3  # 450 ms hold → three 200 ms ticks
    s.persona_speaking = False  # brain says listen: reply complete
    while s.speech.size:
        out, had = _tick(s, clock)
        played.append(out)
    audio = np.concatenate(played)
    voiced = audio[audio != 0]
    expected = np.concatenate([burst1, burst2])
    assert np.array_equal(voiced, expected), "every sample played once, in order, nothing cut"
    assert not s.speech_playing


def test_short_complete_reply_plays_without_waiting_for_hold(monkeypatch):
    s, clock = _session(monkeypatch)
    s.persona_speaking = False  # e.g. "Yes." arrived and the brain already went back to listening
    s.speech.append(_ramp(0.15, 0))
    out, had = _tick(s, clock)
    assert had and np.count_nonzero(out) == int(0.15 * OUT_RATE)
    assert OUT_STEP == out.size



def test_hold_resets_on_brain_renewal_and_shrinks_fast(monkeypatch):
    from conductor.brain.base import BrainEvent

    s, clock = _session(monkeypatch)  # base hold 300 ms in this helper
    s.speech_hold_ms = 1000  # built up during a slow stretch
    s._on_brain_event(BrainEvent("status", state="rollover", text="conversation memory"))
    assert s.speech_hold_ms == 300  # fresh brain session: back to normal at once
    s.speech_hold_ms = 700
    for _ in range(2):  # two smooth replies
        s.persona_speaking = True
        s.turn_had_underrun = False
        s._on_brain_listen()
    assert s.speech_hold_ms == 500  # -100 ms per smooth reply (was -25)
