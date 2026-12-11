import numpy as np
import pytest

from conductor.audio import (
    EnergyVad,
    MicBuffer,
    SpeechBuffer,
    StreamResampler,
    f32_to_i16_bytes,
    i16_to_f32,
)
from conductor.face.base import encode_jpeg
from conductor.face.mock import MockFace
from conductor.protocol import (
    AV_CHUNK,
    MIC_AUDIO,
    ProtocolError,
    pack_av,
    pack_client_binary,
    parse_av,
    parse_client_binary,
)


def test_av_roundtrip():
    audio = b"\x01\x02" * 4800
    frames = [b"\xff\xd8abc", b"\xff\xd8defg"]
    data = pack_av(123456789, audio, frames)
    assert data[0] == AV_CHUNK
    t, a, f = parse_av(data)
    assert (t, a, f) == (123456789, audio, frames)


def test_client_binary_roundtrip():
    payload = bytes(640)
    kind, t, p = parse_client_binary(pack_client_binary(MIC_AUDIO, 40, payload))
    assert (kind, t, p) == (MIC_AUDIO, 40, payload)
    with pytest.raises(ProtocolError):
        parse_client_binary(b"\x01\x00")


def test_i16_roundtrip():
    x = np.linspace(-0.9, 0.9, 320, dtype=np.float32)
    y = i16_to_f32(f32_to_i16_bytes(x))
    assert np.max(np.abs(x - y)) < 1e-4


def test_mic_buffer_pads_and_caps():
    mb = MicBuffer(max_backlog_ms=100)  # 1600 samples
    mb.push(np.ones(320, np.float32))
    out = mb.pull(640)
    assert out[:320].sum() == 320 and out[320:].sum() == 0
    for _ in range(20):
        mb.push(np.ones(320, np.float32))
    assert mb.size <= 1600
    assert mb.dropped_samples > 0


def test_speech_buffer():
    sb = SpeechBuffer()
    sb.append(np.ones(1000, np.float32))
    out, had = sb.pull(4800)
    assert had and out[:1000].sum() == 1000 and out[1000:].sum() == 0
    out, had = sb.pull(4800)
    assert not had
    sb.append(np.ones(10, np.float32))
    assert sb.clear() == 10


def test_stream_resampler_is_low_latency():
    rs = StreamResampler(24000, 16000)
    sizes = [rs.process(np.random.randn(4800).astype(np.float32) * 0.1).size for _ in range(50)]
    assert all(abs(s - 3200) <= 1 for s in sizes)  # no withheld output → no lip-sync lag
    # A 1 kHz tone survives; a 10 kHz tone (would alias to 6 kHz) is strongly attenuated.
    t = np.arange(24000) / 24000
    for freq, lo, hi in ((1000, 0.6, 0.8), (10000, 0.0, 0.05)):
        rs = StreamResampler(24000, 16000)
        out = np.concatenate([rs.process(c) for c in np.split((np.sin(2 * np.pi * freq * t) * 1.0).astype(np.float32), 5)])
        level = float(np.sqrt(np.mean(out[2000:] ** 2)))
        assert lo <= level <= hi, (freq, level)


def test_vad_detects_speech_and_silence():
    vad = EnergyVad()
    t = np.arange(320) / 16000
    loud = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    quiet = np.zeros(320, np.float32)
    starts = ends = 0
    for _ in range(10):
        s, e = vad.update(quiet)
    for _ in range(20):
        s, e = vad.update(loud)
        starts += s
    assert vad.active and starts == 1
    for _ in range(30):
        s, e = vad.update(quiet)
        ends += e
    assert not vad.active and ends == 1


def test_mock_face_renders_jpegs():
    face = MockFace()
    face.load()
    st = face.new_state()
    speech = (0.3 * np.random.randn(face.window_samples)).astype(np.float32)
    listen = np.zeros(face.window_samples, np.float32)
    st, frames = face.render(st, speech, listen)
    jpegs = [encode_jpeg(f, 85) for f in frames]
    assert len(jpegs) == 5
    assert all(j[:2] == b"\xff\xd8" for j in jpegs)
