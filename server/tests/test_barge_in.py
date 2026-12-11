"""End of turn vs. interruption: short user sounds must not cut off the end of her sentence."""

import numpy as np

from conductor.audio import OUT_RATE, VAD_FRAME, EnergyVad
from conductor.config import Persona, Settings
from conductor.session import Session

LOUD = (0.2 * np.sin(2 * np.pi * 220 * np.arange(VAD_FRAME) / 16000)).astype(np.float32)
QUIET = np.zeros(VAD_FRAME, np.float32)


def _feed(vad: EnergyVad, loud_ms: int, quiet_ms: int = 0) -> None:
    for _ in range(loud_ms // 20):
        vad.update(LOUD)
    for _ in range(quiet_ms // 20):
        vad.update(QUIET)


def test_vad_counts_only_voiced_time_not_hangover():
    vad = EnergyVad()
    _feed(vad, 0, 200)
    _feed(vad, 80, 200)  # an 80 ms click, then 200 ms quiet (still inside the 400 ms hangover)
    assert vad.active and vad.voiced_ms == 80
    _feed(vad, 0, 400)
    assert not vad.active and vad.voiced_ms == 0
    _feed(vad, 600)
    assert vad.voiced_ms == 600


def _speaking_session() -> Session:
    s = Session(ws=None, settings=Settings(token="t"), persona=Persona(), face=None)  # type: ignore[arg-type]
    s.persona_speaking = True
    s.caption_open = True
    s.speech.append(np.full(OUT_RATE, 0.1, np.float32))  # 1 s of her sentence still queued
    _feed(s.vad, 0, 200)
    return s


def _sent_types(s: Session) -> list[str]:
    return [m["type"] for m in s.out._q if isinstance(m, dict)]


def test_short_sound_at_end_of_turn_lets_her_finish():
    s = _speaking_session()
    _feed(s.vad, 100, 60)  # a breath / "mm" / click right as her turn ends
    s._on_brain_listen()
    assert s.speech.size == OUT_RATE, "her queued audio must be kept"
    assert "flush" not in _sent_types(s)
    assert s.barge_ins == 0 and not s.persona_speaking


def test_sustained_speech_is_an_interruption():
    s = _speaking_session()
    _feed(s.vad, 500)  # the user really is talking over her
    s._on_brain_listen()
    assert s.speech.size == 0
    assert "flush" in _sent_types(s) and s.barge_ins == 1


def test_threshold_is_configurable():
    s = _speaking_session()
    s.settings.barge_in_ms = 100
    _feed(s.vad, 140, 60)
    s._on_brain_listen()
    assert s.barge_ins == 1
