# Client ↔ Conductor protocol

One WebSocket per call: `wss://<host>/session?token=<LIVEPERSONA_TOKEN>`. The server accepts one call at a time.
Text frames carry JSON control messages; binary frames carry media.

## Binary frames

Every binary frame starts with a 9-byte little-endian header:

| Field | Type | |
|---|---|---|
| `type` | u8 | frame type |
| `t_ms` | u64 | sender's media timestamp in milliseconds |

**Client → server**

| Type | Payload |
|---|---|
| `0x01` mic audio | 20 ms of 16 kHz mono signed 16-bit PCM (640 bytes) |
| `0x02` camera | one JPEG (the client sends ~2 fps) |

**Server → client**

| Type | Payload |
|---|---|
| `0x10` A/V chunk | `u32` audio length, the assistant's audio (signed 16-bit PCM at `audio_out_rate`, 200 ms), `u8` frame count, then per frame a `u32` length and a JPEG |

Each A/V chunk holds 200 ms of the assistant's audio and the face frames for exactly that audio (5 frames at 25 fps).
The client schedules the frames against its audio playback clock, so lips stay in sync even when the
network is uneven.

## JSON messages

**Client → server**

| Message | |
|---|---|
| `{"type": "hello", "client_version", "camera_fps", "audio_in_rate"}` | first message |
| `{"type": "ping", "id"}` | keep-alive and round-trip measurement (answered with `pong`) |
| `{"type": "mic_muted", "muted": bool}` | the user muted or unmuted |
| `{"type": "camera", "enabled": bool}` | camera on or off |
| `{"type": "bye"}` | hang up |

**Server → client**

| Message | |
|---|---|
| `{"type": "status", "state", "detail"}` | progress while connecting (`connecting_brain`, `loading_face`, `live`, …) |
| `{"type": "ready", "persona_name", "video": {"width", "height", "fps"}, "audio_out_rate", "server_version"}` | the call is live |
| `{"type": "caption", "text", "final"}` | the assistant's words as they are spoken |
| `{"type": "flush"}` | drop buffered audio and video (the assistant was interrupted) |
| `{"type": "pong", "id", "server_ms"}` | answer to `ping` |
| `{"type": "error", "code", "message", "fatal"}` | a problem; fatal ones end the call |
| `{"type": "busy"}` | another call is in progress (then close code 4409) |

## Close codes

| Code | |
|---|---|
| `4401` | wrong token |
| `4409` | busy: another call is in progress |
| `4503` | the face engine isn't loaded yet; retry in a moment |

## HTTP

- `GET /health`: component state, whether a call is active, and the last call's statistics
- `GET /debug/`: the browser client
