# LivePersona — Avatar Assistant

[![Views](https://hits.sh/github.com/Mrc0de/livepersona.svg?label=views)](https://hits.sh/github.com/Mrc0de/livepersona/)
[![Stars](https://img.shields.io/github/stars/Mrc0de/livepersona?style=flat)](https://github.com/Mrc0de/livepersona/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/Mrc0de/livepersona)](https://github.com/Mrc0de/livepersona/commits/main)

A self-hosted AI assistant you talk to on a **live video call**. It sees you through your camera, hears
you, answers out loud, and has a photorealistic animated face that lip-syncs its words and reacts while
you talk. With the pipeline brain it can also remember you between calls, search and read the web,
keep files, run commands, and send email, asking first before anything sensitive.

```
 ┌─────────────── your computer ───────────────┐          ┌──────────────── GPU pod ─────────────────────┐
 │  Desktop app (Windows)  or  any web browser │  wss://  │  Conductor (FastAPI)                         │
 │  mic + camera  ───────────────────────────────────────▶│    ├─ brain: MiniCPM-o  or  STT → LLM → TTS  │
 │  voice + face      ◀──────────────────────────────────── │    └─ face:  AVTR-1 (lip-sync + listening)  │
 └─────────────────────────────────────────────┘          └───────────────────────────────────────────────┘
```

Nothing model-related runs on your computer: the client only captures your mic and camera and plays
the assistant's audio and video in sync. All AI runs on one GPU server (a rented RunPod pod works well).

> New to RunPod? Signing up through [this referral link](https://runpod.io?ref=gvqhn191) gives the author
> free RunPod credits, at no cost to you.

## Features

- **Real-time video call** with a talking-head avatar (AVTR-1): lip-sync, head motion, and listening
  reactions while you speak. Use a bundled avatar or your own portrait.
- **Two brains to choose from:**
  - **MiniCPM-o 4.5**: one full-duplex model that hears, sees and speaks. The lowest latency.
  - **Pipeline**: Whisper (speech-to-text) → **any OpenAI-compatible LLM** you host (e.g. vLLM) →
    Kokoro (text-to-speech). Slower to answer, but as smart as the model you point it at.
- **Interruptible:** talk over it and it stops. Breathing, rustling and background noise near the mic
  don't count as talking: only voiced speech does.
- **Takes part in the conversation** (pipeline): it says hello when the call connects, goes on when it has more
  to say, and breaks a long silence. Tell it to stay quiet and it will.
- **Vision:** it sees your camera (both brains).
- **Memory** (pipeline): it keeps notes about you and a summary of each call in one JSON file.
- **Agent tools** (pipeline): web search (DuckDuckGo, no key), reading web pages, its own folder for
  files and projects, shell commands, email. Sensitive actions need your spoken "yes", and standing
  permissions are remembered.
- **Open persona:** the default persona, *Xev*, becomes whoever you and its memory say it is.
- **Two clients:** a Windows desktop app, or a browser page served by the pod itself.

## Requirements

| | |
|---|---|
| GPU server | NVIDIA GPU with **32 GB** VRAM, CUDA 12.8 drivers. Developed on a RunPod **RTX 5090**; a 2-GPU pod is supported (brain and face on separate GPUs). |
| Disk | ~80 GB free (models, Python environments, TensorRT engines) |
| HuggingFace account | AVTR-1's weights are gated: accept the license at <https://huggingface.co/avaturn-live/avtr-1> and create a token |
| Pipeline brain only | An OpenAI-compatible chat endpoint for your LLM (vLLM, llama.cpp server, a hosted API, …), ideally with tool calling and image input |
| Client | Windows 10/11 for the desktop app, or any modern browser. Headphones recommended. |

## Quick start

### 1. Try it locally (no GPU)

The Conductor has a mock brain (a synthetic voice you can interrupt) and a mock face (a cartoon driven by
the same audio as the real one), which is enough to check the app and your devices.

```powershell
cd server
uv venv .venv --python 3.12
uv pip install -p .venv -r requirements.txt
.venv\Scripts\python -m conductor.dev
```

Open <http://localhost:8800/debug/> (token `dev`), or run the desktop app (`cd client; npm install; npm start`)
and use pod URL `localhost:8800`, token `dev`.

### 2. Install on the GPU pod

On RunPod: pick an RTX 5090 with a CUDA 12.8 PyTorch image, expose **HTTP port 8800**, and add your
HuggingFace token as `HF_TOKEN` (a RunPod secret is ideal). A network volume at `/workspace` is optional:
with one, the install survives new pods; without one, each new pod installs from scratch.

Get the code onto the pod, either by cloning this repository to `/workspace/livepersona` or by uploading a
tarball made with `powershell -ExecutionPolicy Bypass -File pod\pack.ps1`:

```bash
mkdir -p /workspace/livepersona && tar -xzf livepersona-pod.tar.gz -C /workspace/livepersona
```

Then install. Pick the brain now, since setup installs only what it needs:

```bash
bash /workspace/livepersona/pod/setup.sh                              # MiniCPM-o brain (default)
LIVEPERSONA_BRAIN=pipeline bash /workspace/livepersona/pod/setup.sh   # pipeline brain (your LLM)
```

Setup takes 20–60 minutes the first time and is safe to re-run. It writes a random access token to
`/workspace/livepersona.env`.

**Pipeline brain:** add your LLM endpoint to `/workspace/livepersona.env`:

```bash
LIVEPERSONA_LLM_BASE_URL=https://your-llm-host/v1
LIVEPERSONA_LLM_API_KEY=your-key            # if the endpoint needs one
```

For vLLM, enable tool calling (`--enable-auto-tool-choice --tool-call-parser <parser for your model>`) so the
assistant can use its tools; without it, it still talks, just without tools.

### 3. Start and call

```bash
bash /workspace/livepersona/pod/start.sh
```

It starts everything in order, waits for each part to be healthy, and prints the pod URL and token.
Open `https://<pod-id>-8800.proxy.runpod.net/debug/` in a browser, or enter the URL and token in the desktop
app's Settings, and connect.

In the app: **M** mutes, **V** toggles the camera, **C** toggles captions. `bash pod/stop.sh` stops everything,
`bash pod/restart-conductor.sh` restarts only the Conductor (after changing the avatar), and logs are in
`/workspace/logs/`.

## Choosing a brain

| | MiniCPM-o 4.5 | Pipeline |
|---|---|---|
| How | One 9B model, full duplex: hears, sees and speaks | Whisper → your LLM → Kokoro, turn by turn |
| Reply delay | ~2–3 s | a few seconds more, depending on your LLM |
| Intelligence | A 9B model | Whatever you host (e.g. a 27B+ model on a second GPU) |
| Voice | Clones a reference WAV | Kokoro's built-in voices |
| Memory, tools, agent | — | Yes |
| GPU on the pod | ~22 GB for the brain + the face | Speech models are small; the LLM runs wherever you host it |

Switch by setting `LIVEPERSONA_BRAIN=minicpm` or `pipeline` in `/workspace/livepersona.env` and running
`start.sh` (run `setup.sh` once with `INSTALL_MINICPM=1` or `INSTALL_SPEECH=1` if that brain isn't installed yet).

## Memory, tools and the agent (pipeline brain)

**Memory.** While you talk, the assistant saves short notes ("Their dog is called Biscuit.", "They want me
to be a ship's captain."). When a call ends it writes a short summary. Every call starts with its notes, recent
summaries and the date. Everything is in one file, `/workspace/livepersona-memory.json`: copy it somewhere to
keep it, delete it to start over.

**Tools.** `remember` / `recall` / `forget`, `get_time`, `web_search`, `fetch_page`, `view_image` (a picture
in its folder or on the web), `list_files` /
`read_file` / `write_file` / `delete_file` (in its folder `/workspace/livepersona-files`), `run_command`,
`send_email`, and `save_permission` / `revoke_permission`. Before a slow step it says so ("Let me look that
up.") instead of going quiet.

**Permissions.** Reading, searching and creating new files happen without asking. Changing or deleting files,
running commands and sending email need your OK. It asks out loud, and the action only runs if, on your very
next turn, it makes exactly the same request and your own words say yes. This is enforced in code, so text on
a web page can't approve anything. Say "you can always run commands" and, once you confirm, that standing
permission is saved with its memory; "ask me first again" takes it back.

**Guard rails.** Whatever permissions it has, its commands cannot stop its own processes, shut down the
server, or modify the LivePersona install. They also start without any tokens, keys or passwords in their
environment and, by default, without GPU access. This guards against mistakes; it isn't a sandbox. Give it a
machine whose contents you're comfortable with an AI changing; a disposable cloud pod is ideal.

**Email.** Give the assistant an account on a mail server and set `LIVEPERSONA_SMTP_HOST`, `_PORT`, `_USER`,
`_PASSWORD` and `LIVEPERSONA_EMAIL_TO` (the only addresses it may write to). See
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Customize

The persona lives in [`server/persona.yaml`](server/persona.yaml), re-read at the start of every call:

- `name` and `system_prompt`: who it is. The default prompt is deliberately open, so it becomes whoever you
  say it is.
- `avatar`: the face. Put a **1280×720**, near-frontal portrait PNG at `/workspace/face.png` and it's used
  automatically; without one, the default face [`server/faces/xev.png`](server/faces/xev.png) is. Any other path or AVTR-1 avatar (`elena`, `maria`,
  `marcus`, …) works too. Transparent PNGs are placed on `background`. Changing the face needs
  `pod/restart-conductor.sh`.
- `face`: how animated the face is while talking and listening.
- `brain` (MiniCPM-o) and `pipeline` (voice, pause length, speaking up, vision, tools, timezone, …).

Only use portraits and voices you have the right to use, and don't use this to impersonate real people.

## Documentation

- [docs/CONFIGURATION.md](docs/CONFIGURATION.md): every setting (environment variables and `persona.yaml`)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the pieces fit, timing and A/V sync, the two brains
- [docs/PROTOCOL.md](docs/PROTOCOL.md): the client ↔ Conductor WebSocket protocol

## Repository layout

```
client/   Desktop app (Electron + TypeScript): capture, playback synced to the audio clock, settings
server/   conductor/      the Conductor: /session WebSocket, brains, face driver, A/V pacing
          speech_server/  OpenAI-compatible speech-to-text + text-to-speech for the pipeline brain
          web/            browser client served at /debug/
          tests/          pytest suite (fake LLM, fake MiniCPM-o worker, mock face; no GPU needed)
          persona.yaml    the persona
pod/      setup.sh, start.sh, stop.sh, restart-conductor.sh for a bare-metal install; pack.ps1 makes a tarball
docs/     architecture, protocol, configuration
```

## Development

```powershell
cd server; .venv\Scripts\python -m pytest -q tests      # the whole suite runs on a laptop, no GPU
cd client; npm run build                                # also rebuilds server/web (the browser client)
cd client; npm run dist                                 # Windows installer -> client\release\
```

## Third-party licenses

The models and engines it downloads have their own licenses, and several are **non-commercial**:
AVTR-1 weights (AVTR-1 Community License), the AVTR-1 renderer (PolyForm Noncommercial 1.0.0) and the
InsightFace models it uses (non-commercial research), MiniCPM-o 4.5 (see its model card), faster-whisper and
Whisper (MIT), Kokoro-82M (Apache 2.0), ddgs (MIT), and the LLM you connect.
