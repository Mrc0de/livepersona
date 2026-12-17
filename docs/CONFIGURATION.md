# Configuration

Two places:

- **Environment variables**, normally in `/workspace/livepersona.env` on the pod (created by `pod/setup.sh`,
  read by `pod/start.sh`). Changing them needs `start.sh` (or `restart-conductor.sh` for Conductor-only settings).
- **`server/persona.yaml`**: the persona and how it behaves, re-read at the start of every call.

## Environment variables

### General

| Variable | Default | |
|---|---|---|
| `LIVEPERSONA_TOKEN` | (required) | Shared secret the client must present. The pod's proxy URL is public, so keep it secret |
| `LIVEPERSONA_BRAIN` | `minicpm` | `minicpm`, `pipeline`, `mock` (synthetic voice, for testing) or `wav` (plays `LIVEPERSONA_WAV` on a loop) |
| `LIVEPERSONA_FACE` | `avtr1` | `avtr1` or `mock` (cartoon face, CPU only) |
| `LIVEPERSONA_PERSONA` | `server/persona.yaml` | Persona file |
| `LIVEPERSONA_PORT` | `8800` | Conductor port |
| `LIVEPERSONA_GPU_SPLIT` | `auto` | With 2+ GPUs, `auto` puts the brain on GPU 0 and the face on GPU 1; `off` keeps everything on GPU 0; `on` splits or warns |
| `LIVEPERSONA_LOG_LEVEL` | `INFO` | `DEBUG` also logs transcripts, notes and commands (off by default for privacy) |

### Pipeline brain

| Variable | Default | |
|---|---|---|
| `LIVEPERSONA_LLM_BASE_URL` | (required) | OpenAI-compatible endpoint, ending in `/v1` |
| `LIVEPERSONA_LLM_MODEL` | first model listed | Model name to request |
| `LIVEPERSONA_LLM_API_KEY` | (none) | Sent as `Authorization: Bearer …` |
| `LIVEPERSONA_STT_BASE_URL` / `LIVEPERSONA_TTS_BASE_URL` | `http://127.0.0.1:8810/v1` | Speech-to-text / text-to-speech (the pod's speech server; any OpenAI-compatible audio API works) |
| `LIVEPERSONA_SPEECH_API_KEY` | (none) | Key for those, if hosted elsewhere |
| `LIVEPERSONA_MEMORY_FILE` | `/workspace/livepersona-memory.json` on the pod | The assistant's memory. Unset (local development): kept in RAM until the Conductor restarts |
| `LIVEPERSONA_AGENT_DIR` | `/workspace/livepersona-files` on the pod | The assistant's folder for files and commands. Unset: no file or command tools |
| `LIVEPERSONA_SMTP_HOST` | (none) | Mail server for `send_email`. Email is off unless this and `LIVEPERSONA_EMAIL_TO` are set |
| `LIVEPERSONA_SMTP_PORT` | `587` | `587` = STARTTLS, `465` = TLS. Always encrypted, certificate checked |
| `LIVEPERSONA_SMTP_USER` / `LIVEPERSONA_SMTP_PASSWORD` | (none) | The assistant's mail account. Never visible to its commands |
| `LIVEPERSONA_EMAIL_FROM` | the SMTP user | From address |
| `LIVEPERSONA_EMAIL_TO` | (none) | The only addresses it may email, comma-separated; the first is the default |

### MiniCPM-o brain

| Variable | Default | |
|---|---|---|
| `LIVEPERSONA_BRAIN_URL` | `ws://127.0.0.1:22400/v1/worker/duplex` | MiniCPM-o worker endpoint |
| `LIVEPERSONA_BRAIN_FRAME_EVERY` | `2` | Send a camera frame every N seconds. Frames are most of the model's context growth |
| `LIVEPERSONA_BRAIN_FRAMES_PER_UNIT` | `1` | Frames per 1 s unit when one is sent (`0` = no vision) |
| `LIVEPERSONA_BRAIN_MAX_KV` | `8192` with its own GPU, `6000` when sharing | Renew the session before its context reaches this many tokens (it grows all call; renewing avoids running out of GPU memory) |
| `LIVEPERSONA_BRAIN_MAX_SESSION_S` | `0` | Also renew every N seconds (0 = off) |
| `LIVEPERSONA_FORCE_LISTEN_MS` | `800` | Talking over the assistant this long forces the model to stop and listen |
| `LIVEPERSONA_LOOP_REPEATS` | `4` | The same short sentence this many times in one reply counts as a stuck loop and is stopped (`0` = off) |
| `MINICPM_COMPILE` | `0` | `1` = torch.compile the model: faster replies, ~15 min compile on the first start (cached) |

### Face, audio and video

| Variable | Default | |
|---|---|---|
| `LIVEPERSONA_FACE_HEIGHT` / `LIVEPERSONA_FACE_WIDTH` | `720` / `1280` | Render size |
| `LIVEPERSONA_FACE_LOOKAHEAD` | `fast` | `fast` renders each 200 ms chunk as soon as it's due (~200 ms less delay); `full` waits one chunk for real look-ahead on both audio tracks |
| `LIVEPERSONA_FLATTEN_PORTRAIT` | `1` | Composite transparent custom portraits onto the background once at startup, so no per-frame matting is needed |
| `LIVEPERSONA_JPEG_QUALITY` | `85` | Video quality (~12–18 Mbps at 720p/85) |
| `LIVEPERSONA_SPEECH_HOLD_MS` | `100` | Buffer the assistant's speech this long before playing, so a late model step doesn't chop its voice (grows automatically on dropouts) |
| `LIVEPERSONA_BARGE_IN_MS` | `300` | How long you must talk over the assistant before its unplayed audio is dropped |

### Microphone (what counts as you talking)

A 20 ms slice of your audio counts as speech only if it is loud enough **and** voiced (it repeats at a voice
pitch, as vowels do). Breathing close to the mic, blowing, rustling and keyboard noise are loud but not voiced,
so they're ignored. Whispering is unvoiced too, so it isn't detected. The end-of-call stats (`GET /health`
and the Conductor log) show `mic_speech_s` and `mic_ignored_noise_s`, to help tune these.

| Variable | Default | |
|---|---|---|
| `LIVEPERSONA_MIC_VOICING` | `0.5` | How voiced a sound must be, 0–1. Lower it (0.4) if soft or breathy speech is missed; raise it (0.6) if noise still gets through; `0` = loudness only |
| `LIVEPERSONA_MIC_THRESHOLD` | `0.012` | Minimum loudness (RMS, 0–1), on top of an automatic threshold that follows your room's noise level |
| `LIVEPERSONA_MIC_GATE` | `1` | The brain and the face hear silence instead of whatever isn't your speech. `0` = they hear everything |

## persona.yaml

```yaml
name: Xev                 # the persona's name (shown in the app)
avatar: /workspace/face.png  # a 1280x720 portrait PNG (if missing: server/faces/xev.png), or an AVTR-1 avatar id
background: null          # AVTR-1 background id; null = plain white
voice_ref: /path/to.wav   # MiniCPM-o: a clean 10-20 s WAV of the voice to clone
system_prompt: |
  Who the persona is.

face:                     # AVTR-1 motion (defaults in brackets)
  cfg_self_audio: 3.5     # [2.0] how animated the face is while talking
  cfg_other_audio: 3.0    # [2.0] how much it reacts while you talk
  cfg_kp: 1.0             # [3.0] pull toward the portrait's pose; lower = freer head
  noise_alpha: 2.0        # [2.0] idle motion smoothness
  noise_trunc_z: 2.0      # [1.2] range of idle motion

brain:                    # MiniCPM-o generation settings (DuplexConfig fields)
  length_penalty: 1.05
  temperature: 0.6

pipeline:                 # pipeline brain
  turn_silence_ms: 700    # your pause that ends your turn
  interrupt_ms: 500       # talking over it this long stops it
  vision: true            # send your camera frame with each turn (turned off automatically if the model refuses images)
  temperature: 0.7
  max_reply_tokens: 1000
  max_context_tokens: 12000
  tts_voice: af_heart     # Kokoro voice
  tts_speed: 1.0
  language: en
  memory: true
  tools: [remember, recall, forget, get_time, web_search, fetch_page, view_image, list_files, read_file,
          write_file, delete_file, run_command, send_email, save_permission, revoke_permission, stay_quiet]
  max_tool_rounds: 6      # tool steps per reply before it must answer
  greeting: true          # says hello first when a call connects
  max_extra_turns: 2      # after a reply, may go on this many times if you stay silent (0 = never)
  continue_after_ms: 1500 # ...after this much silence
  idle_after_s: 25        # after this much silence, may say something; the wait doubles each time (0 = never)
  idle_max: 3             # at most this many times until you speak again
  command_gpu: false      # let its commands use the GPU (shared with the face and voice)
  timezone: Europe/London # for the date and time it knows (default: the server's clock)
  llm_extra:              # merged into every chat request, e.g. to turn off a model's thinking mode:
    chat_template_kwargs: {enable_thinking: false}
```

The `persona.yaml` in this repository documents every option in its comments.
