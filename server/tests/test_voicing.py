"""The voice detector must tell talking from breathing into the mic."""

import numpy as np

from conductor.audio import VAD_FRAME, EnergyVad, periodicity

R = 16000
rng = np.random.default_rng(7)


def _resonator(x: np.ndarray, f: float, bw: float) -> np.ndarray:
    r, th = np.exp(-np.pi * bw / R), 2 * np.pi * f / R
    y = np.zeros_like(x)
    for i in range(len(x)):
        y[i] = x[i] + 2 * r * np.cos(th) * (y[i - 1] if i else 0.0) - r * r * (y[i - 2] if i > 1 else 0.0)
    return y


def vowel(seconds: float, f0: float = 120.0, level: float = 0.2) -> np.ndarray:
    """A crude voiced sound: a glottal pulse train with slight jitter through two formants."""
    n = int(seconds * R)
    src, pos = np.zeros(n), 0.0
    while pos < n:
        src[int(pos)] = 1.0
        pos += R / f0 * (1 + rng.normal(0, 0.01))
    y = _resonator(_resonator(src, 700, 130), 1200, 70)
    return (y / np.abs(y).max() * level).astype(np.float32)


def breath(seconds: float, level: float = 0.15) -> np.ndarray:
    """Breathing close to a mic: loud, low-frequency-heavy noise with some hiss."""
    n = int(seconds * R)
    noise = rng.normal(0, 1, n)
    low = np.zeros(n)
    for i in range(1, n):
        low[i] = 0.93 * low[i - 1] + 0.07 * noise[i]
    y = low / np.abs(low).max() + 0.1 * rng.normal(0, 1, n)
    return (y / np.abs(y).max() * level).astype(np.float32)


def _run(vad: EnergyVad, audio: np.ndarray) -> tuple[bool, int]:
    ever = False
    for i in range(0, audio.size - VAD_FRAME + 1, VAD_FRAME):
        vad.update(audio[i:i + VAD_FRAME])
        ever |= vad.active
    return ever, vad.voiced_ms


def test_periodicity_separates_voice_from_noise():
    assert min(periodicity(vowel(0.06, f0)) for f0 in (90, 120, 200, 300) for _ in range(5)) > 0.6
    breaths = [periodicity(breath(0.06)) for _ in range(200)]
    assert np.mean(np.array(breaths) >= 0.5) < 0.02 and max(breaths) < 0.65  # an odd frame at most
    assert max(periodicity(rng.normal(0, 0.1, 960)) for _ in range(50)) < 0.5


def test_loud_breathing_is_not_talking_but_speech_is():
    quiet = np.zeros(int(0.5 * R), np.float32)
    vad = EnergyVad()
    active, _ = _run(vad, np.concatenate([quiet, breath(2.0), quiet]))
    assert not active  # loud breathing for 2 s: never "talking"

    active, voiced = _run(EnergyVad(), np.concatenate([quiet, vowel(0.6), quiet[:1000]]))
    assert active and voiced >= 400

    # Breathing right before speaking doesn't stop the speech from being detected
    active, _ = _run(EnergyVad(), np.concatenate([quiet, breath(1.0), vowel(0.5)]))
    assert active

    # voicing=0 is the old loudness-only behaviour, where breath counts as talking
    active, _ = _run(EnergyVad(voicing=0), np.concatenate([quiet, breath(2.0)]))
    assert active
