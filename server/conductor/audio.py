"""Audio buffers, format conversion, resampling and a small voice-activity detector."""

from __future__ import annotations

from collections import deque

import numpy as np

IN_RATE = 16_000  # mic audio, brain input, face input
OUT_RATE = 24_000  # persona speech (MiniCPM-o output) and client playback
CHUNK_MS = 200  # one face step = 5 frames at 25 fps
FACE_STEP = IN_RATE * CHUNK_MS // 1000  # 3200 samples @16 kHz
OUT_STEP = OUT_RATE * CHUNK_MS // 1000  # 4800 samples @24 kHz
VAD_FRAME = 320  # 20 ms @16 kHz
VOICING_WINDOW = 960  # 60 ms of audio for the periodicity (voicing) check


def i16_to_f32(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def f32_to_i16_bytes(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


class MicBuffer:
    """Jitter buffer for incoming 16 kHz mic audio, drained at a fixed cadence.

    Network jitter means frames arrive in bursts; the session pulls exactly
    one 200 ms chunk per tick and pads with silence if the client is behind.
    The backlog is capped so a stall never turns into permanent lag.
    """

    def __init__(self, max_backlog_ms: int = 400) -> None:
        self._chunks: deque[np.ndarray] = deque()
        self._size = 0
        self._max = IN_RATE * max_backlog_ms // 1000
        self.dropped_samples = 0
        self.padded_samples = 0

    def push(self, audio: np.ndarray) -> None:
        self._chunks.append(audio)
        self._size += audio.size
        while self._size > self._max and self._chunks:
            old = self._chunks.popleft()
            self._size -= old.size
            self.dropped_samples += old.size

    def pull(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        while filled < n and self._chunks:
            head = self._chunks[0]
            take = min(n - filled, head.size)
            out[filled:filled + take] = head[:take]
            filled += take
            if take == head.size:
                self._chunks.popleft()
            else:
                self._chunks[0] = head[take:]
            self._size -= take
        self.padded_samples += n - filled
        return out

    def clear(self) -> None:
        self._chunks.clear()
        self._size = 0

    @property
    def size(self) -> int:
        return self._size


class SpeechBuffer:
    """Persona speech (24 kHz float32) waiting to be voiced by the face."""

    def __init__(self) -> None:
        self._chunks: deque[np.ndarray] = deque()
        self._size = 0

    def append(self, audio: np.ndarray) -> None:
        if audio.size:
            self._chunks.append(audio.astype(np.float32, copy=False))
            self._size += audio.size

    def pull(self, n: int) -> tuple[np.ndarray, bool]:
        """Return n samples (silence-padded) and whether any were real speech."""
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        while filled < n and self._chunks:
            head = self._chunks[0]
            take = min(n - filled, head.size)
            out[filled:filled + take] = head[:take]
            filled += take
            if take == head.size:
                self._chunks.popleft()
            else:
                self._chunks[0] = head[take:]
            self._size -= take
        return out, filled > 0

    def peek(self, n: int) -> np.ndarray:
        """The next n samples without consuming them (zero-padded if fewer are buffered)."""
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        for chunk in self._chunks:
            take = min(n - filled, chunk.size)
            out[filled:filled + take] = chunk[:take]
            filled += take
            if filled >= n:
                break
        return out

    def clear(self) -> int:
        dropped = self._size
        self._chunks.clear()
        self._size = 0
        return dropped

    @property
    def size(self) -> int:
        return self._size


class Fifo:
    """Fixed-size pulls from a variable-size stream (pads with zeros when short)."""

    def __init__(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)

    def push(self, audio: np.ndarray) -> None:
        self._buf = np.concatenate([self._buf, audio.astype(np.float32, copy=False)])

    def pull(self, n: int) -> np.ndarray:
        if self._buf.size >= n:
            out, self._buf = self._buf[:n], self._buf[n:]
            return out
        out = np.zeros(n, dtype=np.float32)
        out[: self._buf.size] = self._buf
        self._buf = np.zeros(0, dtype=np.float32)
        return out

    def clear(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)


class StreamResampler:
    """Low-latency streaming resampler: anti-alias FIR (33 taps, <1 ms delay) + linear interpolation.

    soxr's HQ stream withholds ~30 ms of output, which would make the avatar's
    mouth lag its voice; this keeps the speaking track aligned with the audio
    the client plays.
    """

    def __init__(self, in_rate: int, out_rate: int, taps: int = 33) -> None:
        self.in_rate = in_rate
        self.out_rate = out_rate
        self._step = in_rate / out_rate
        self._pos = 0.0
        self._prev = np.zeros(0, dtype=np.float32)
        self._h: np.ndarray | None = None
        if out_rate < in_rate:
            fc = 0.45 * out_rate / in_rate  # cycles/sample, a little under the new Nyquist
            k = np.arange(taps) - (taps - 1) / 2
            h = 2 * fc * np.sinc(2 * fc * k) * np.blackman(taps)
            self._h = (h / h.sum()).astype(np.float32)
            self._hist = np.zeros(taps - 1, dtype=np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        audio = audio.astype(np.float32, copy=False)
        if self.in_rate == self.out_rate:
            return audio
        if self._h is not None:
            padded = np.concatenate([self._hist, audio])
            self._hist = padded[-(self._h.size - 1):]
            audio = np.convolve(padded, self._h, mode="valid").astype(np.float32)
        buf = np.concatenate([self._prev, audio])
        last = buf.size - 1
        if last < self._pos:
            self._prev = buf
            return np.zeros(0, dtype=np.float32)
        n_out = int(np.floor((last - self._pos) / self._step)) + 1
        idx = self._pos + np.arange(n_out) * self._step
        out = np.interp(idx, np.arange(buf.size), buf).astype(np.float32)
        next_pos = self._pos + n_out * self._step
        keep_from = int(np.floor(next_pos))
        self._prev = buf[keep_from:]
        self._pos = next_pos - keep_from
        return out


def resample_whole(audio: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    if in_rate == out_rate:
        return audio.astype(np.float32)
    try:
        import soxr  # type: ignore

        return soxr.resample(audio.astype(np.float32), in_rate, out_rate, quality="HQ").astype(np.float32)
    except Exception:  # noqa: BLE001
        n_out = int(round(audio.size * out_rate / in_rate))
        x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


def periodicity(x: np.ndarray, rate: int = IN_RATE, fmin: float = 60.0, fmax: float = 500.0) -> float:
    """How strongly `x` repeats at a voice pitch (0..1). Voiced speech (vowels) scores high, typically 0.7-1.0;
    breathing, hiss, wind and rumble are noise and score low (mostly under 0.45; a speech onset also needs
    several voiced frames in a row, so the odd noisy frame above the threshold doesn't matter). Measured on 80-1500 Hz, where
    voice harmonics are strong, so breath rumble and hiss don't count."""
    x = x.astype(np.float64) - float(np.mean(x))
    n = x.size
    lo, hi = int(rate // fmax), min(int(rate // fmin), n // 2)
    if hi <= lo:
        return 0.0
    spec = np.abs(np.fft.rfft(x, 2 * n)) ** 2
    freqs = np.fft.rfftfreq(2 * n, 1.0 / rate)
    spec[(freqs < 80.0) | (freqs > 1500.0)] = 0.0
    ac = np.fft.irfft(spec)[:n]
    if ac[0] <= 1e-12:
        return 0.0
    lags = np.arange(lo, hi)
    return float(np.clip(ac[lo:hi] / ac[0] * (n / (n - lags)), -1.0, 1.0).max())


class EnergyVad:
    """Voice-activity detector over 20 ms frames: a frame is speech when it is loud enough (adaptive threshold)
    AND voiced (periodic at a voice pitch). The voicing check keeps breathing close to the mic, blowing, rustling
    and keyboard noise from counting as talking. voicing=0 turns it off (loudness only)."""

    def __init__(self, min_threshold: float = 0.012, onset_frames: int = 3, hangover_frames: int = 20,
                 voicing: float = 0.5) -> None:
        self.min_threshold = min_threshold
        self.onset_frames = onset_frames
        self.hangover_frames = hangover_frames
        self.voicing = voicing
        self._hist = np.zeros(VOICING_WINDOW, np.float32)
        self.is_speech = False  # the last frame's decision
        self.speech_frames_total = 0  # for the end-of-call stats
        self.ignored_frames_total = 0  # loud but not voiced (breathing, rustling, ...)
        self.noise_floor = 0.003
        self.active = False
        self._above = 0
        self._below = 0
        self.speech_frames = 0  # consecutive active frames (incl. hangover)
        self.voiced_frames = 0  # frames actually above threshold in the current active segment
        self.level = 0.0

    @property
    def threshold(self) -> float:
        return max(self.min_threshold, self.noise_floor * 3.0)

    def update(self, frame: np.ndarray) -> tuple[bool, bool]:
        """Feed one 20 ms frame. Returns (started, ended) transitions."""
        level = rms(frame)
        self.level = level
        started = ended = False
        loud = level > self.threshold
        if self.voicing > 0:
            self._hist = np.concatenate([self._hist[frame.size:], frame.astype(np.float32)])
        self.is_speech = loud and (self.voicing <= 0 or periodicity(self._hist) >= self.voicing)
        self.speech_frames_total += self.is_speech
        self.ignored_frames_total += loud and not self.is_speech
        if self.is_speech:
            self._above += 1
            self._below = 0
            if not self.active and self._above >= self.onset_frames:
                self.active = True
                started = True
                self.voiced_frames = self._above  # the onset frames were voiced too
            elif self.active:
                self.voiced_frames += 1
        else:
            self._above = 0
            self._below += 1
            if not loud:  # track the noise floor only while quiet (not during loud breathing)
                self.noise_floor = 0.995 * self.noise_floor + 0.005 * level
            if self.active and self._below >= self.hangover_frames:
                self.active = False
                ended = True
        self.speech_frames = self.speech_frames + 1 if self.active else 0
        if not self.active:
            self.voiced_frames = 0
        return started, ended

    @property
    def voiced_ms(self) -> int:
        """Milliseconds actually above the threshold in the current active segment (hangover excluded)."""
        return self.voiced_frames * 20
