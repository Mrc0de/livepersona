"""Binary framing for the client <-> Conductor WebSocket (see docs/PROTOCOL.md)."""

from __future__ import annotations

import struct

MIC_AUDIO = 0x01
CAMERA_JPEG = 0x02
AV_CHUNK = 0x10

HEADER = struct.Struct("<BQ")  # type, t_ms
_U32 = struct.Struct("<I")
_U8 = struct.Struct("<B")

MIC_FRAME_BYTES = 640  # 20 ms of 16 kHz int16 mono


class ProtocolError(ValueError):
    pass


def parse_client_binary(data: bytes) -> tuple[int, int, bytes]:
    if len(data) < HEADER.size:
        raise ProtocolError(f"binary frame too short ({len(data)} bytes)")
    kind, t_ms = HEADER.unpack_from(data, 0)
    return kind, t_ms, data[HEADER.size:]


def pack_client_binary(kind: int, t_ms: int, payload: bytes) -> bytes:
    return HEADER.pack(kind, t_ms) + payload


def pack_av(t_ms: int, audio: bytes, jpegs: list[bytes]) -> bytes:
    if len(jpegs) > 255:
        raise ProtocolError("too many frames in one chunk")
    parts = [HEADER.pack(AV_CHUNK, t_ms), _U32.pack(len(audio)), audio, _U8.pack(len(jpegs))]
    for jpeg in jpegs:
        parts.append(_U32.pack(len(jpeg)))
        parts.append(jpeg)
    return b"".join(parts)


def parse_av(data: bytes) -> tuple[int, bytes, list[bytes]]:
    kind, t_ms = HEADER.unpack_from(data, 0)
    if kind != AV_CHUNK:
        raise ProtocolError(f"not an av chunk: type=0x{kind:02x}")
    off = HEADER.size
    (audio_len,) = _U32.unpack_from(data, off)
    off += 4
    audio = data[off:off + audio_len]
    off += audio_len
    (n_frames,) = _U8.unpack_from(data, off)
    off += 1
    frames = []
    for _ in range(n_frames):
        (jlen,) = _U32.unpack_from(data, off)
        off += 4
        frames.append(data[off:off + jlen])
        off += jlen
    if off != len(data):
        raise ProtocolError("trailing bytes in av chunk")
    return t_ms, audio, frames
