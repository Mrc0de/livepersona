# Architecture

```
client (desktop app or browser)                     GPU server
┌───────────────────────────────┐     WebSocket     ┌───────────────────────────────────────────────────────────┐
│ mic 16 kHz (20 ms frames) ───────────────────────▶│ Conductor (FastAPI, one call at a time)                   │
│ camera JPEG (~2 fps)      ───────────────────────▶│   brain ── the assistant's speech (audio + text), turns   │
│                                                   │   face  ── 25 fps frames for its audio + your audio       │
│ A/V chunks (200 ms audio + 5 frames) ◀────────────│   tick loop: every 200 ms, one A/V chunk to the client   │
│ playback: frames timed by the audio clock         │                                                           │
└───────────────────────────────┘                   └───────────────────────────────────────────────────────────┘
```

## The client

`client/` (Electron, TypeScript) and `server/web/` (the same code built for the browser, served at `/debug/`).
It captures the mic through an AudioWorklet (resampled to 16 kHz, 20 ms frames), sends camera JPEGs, and plays
the assistant's audio through a jitter-buffered AudioWorklet. Video frames are shown according to the **audio playback
clock**, not their arrival time, so lip-sync holds even when the network is bursty. On an interruption the
server sends `flush` and the client drops what it has buffered.

## The Conductor

`server/conductor/` is one asyncio process:

- **Session** (`session.py`) owns a call: it receives mic audio and camera frames, feeds the brain, collects the
  assistant's speech, and every 200 ms (the tick) produces one chunk of its audio plus the matching face frames.
- **Speech buffering.** The assistant's speech is held briefly (`LIVEPERSONA_SPEECH_HOLD_MS`) so a late model step doesn't
  open a gap in its voice; the hold grows automatically after a dropout.
- **Interruptions.** If you keep talking over it (`LIVEPERSONA_BARGE_IN_MS`), its unplayed speech is dropped and
  the client is told to flush.
- **Face** (`face/`): AVTR-1 renders each 200 ms chunk from two audio tracks, its voice (lip-sync) and yours
  (listening reactions), with a short look-ahead into its buffered speech. A mock face exists for testing.

## Brains

A brain turns your audio (and camera) into the assistant's speech. All brains implement `brain/base.py`: they receive
audio and frames, and emit events (`audio`, `text`, `listen`, `status`, `error`).

### MiniCPM-o (`brain/minicpm.py`)

MiniCPM-o 4.5 runs full duplex in its own server on the pod. The Conductor streams one-second units (audio plus
an occasional camera frame) to its worker over a WebSocket and gets back audio and text. The model decides
by itself when to speak and when to listen. The model's context grows during a call, so the Conductor renews
the session before it gets too large (`LIVEPERSONA_BRAIN_MAX_KV`), telling the model the call is already
in progress so it carries on instead of greeting you again.

### Pipeline (`brain/pipeline.py`)

```
your voice ─▶ energy VAD ─▶ end of turn (a pause) ─▶ speech-to-text ─▶ LLM (streamed) ─▶ sentences ─▶ text-to-speech ─▶ face
                                                                        ▲      │
                                                       tools (memory, web, files, commands, email)
```

- **Turn-taking:** a voice-activity detector; a pause of `turn_silence_ms` ends your turn. If you keep talking
  while it's still thinking, it waits and answers the whole thing. If you talk over it, it stops.
- **Speaking up:** the assistant also starts turns by itself: a greeting when the call goes live, going on after a
  reply when you stay silent, and breaking a long silence. The Conductor keeps the time and sends the LLM a
  `[Call note: …]` in place of your words; except for the greeting, the LLM can decline by answering `[quiet]`.
  It never goes on past its own question or an open permission request, and stays silent while you're muted. The
  `stay_quiet` tool switches this off for the call. In these turns, tools that change anything are refused, even
  with a standing permission.
- **Interruptions while playing:** a reply is generated faster than it is spoken. Talking over it stops what is
  still queued, and the conversation records only the part you heard. A short "mm-hm" doesn't stop it; a short
  "stop" or "wait" does.
- **Speech:** the speech server (`server/speech_server/`, faster-whisper and Kokoro in its own environment)
  exposes OpenAI-compatible `/v1/audio/transcriptions` and `/v1/audio/speech`. Any compatible service works.
- **LLM:** any OpenAI-compatible `/v1/chat/completions` endpoint, streamed. Each sentence is spoken as soon as
  it's complete, so it starts talking before the reply is finished. Reasoning (`<think>` or a separate
  reasoning field) is never spoken.
- **Vision:** your current camera frame goes with each turn; older turns keep only the text.
- **System prompt** = persona + spoken style + tool instructions + call start time + memory notes. It stays
  fixed for the whole call, so the LLM server's prefix cache can reuse it.

### Memory and tools (`brain/memory.py`, `brain/tools.py`)

- Memory is one JSON file: `memories` (notes), `calls` (summaries) and `permissions`. Every change
  re-reads the file and replaces it atomically. An unreadable file is set aside instead of breaking a call.
- At the end of a call with at least two exchanges, the summary is written in the background.
- Tools use OpenAI function calling. Up to `max_tool_rounds` steps per reply; the last step offers no tools,
  so it has to answer. Tool steps stay in the conversation (long results shortened).
- **Permission gate:** sensitive calls (changing or deleting files, commands, email, saving a standing
  permission) first return "needs permission". The action runs only if the identical call comes in the next
  completed turn and the user's transcribed words agree. A standing permission (optionally limited to commands
  with a given prefix) skips the question.
- **Harness guard:** commands that would stop the server's own processes, shut the machine down, or modify
  the install are refused regardless of permissions. Commands get an environment without secrets or the
  server's Python environments and, by default, no GPU.
- **Fallbacks:** if the LLM refuses images or tool calls, that feature is switched off for the rest of the call
  and the conversation continues.

## The pod scripts

`pod/setup.sh` installs everything bare-metal (no Docker), idempotently:

- MiniCPM-o in its own `uv` virtual environment (torch 2.8, CUDA 12.8);
- AVTR-1 in its `pixi` environment, which also hosts the Conductor;
- the speech server in its own environment;
- the models, and TensorRT engines built for the GPU.

`pod/start.sh` starts the parts in order with health checks, and places the brain and face on separate GPUs
when there are two. `pod/env.sh` sizes CPU thread pools to the container's real CPU quota, since containers often
see far more CPUs than they may use.

## Tests

`server/tests/` runs without a GPU:

- a fake MiniCPM-o worker that speaks the real protocol;
- a fake OpenAI-compatible server (chat with streamed tool calls, transcription, speech);
- the mock face;
- end-to-end calls through the real Conductor.
