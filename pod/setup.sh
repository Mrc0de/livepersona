#!/usr/bin/env bash
# One-time (idempotent) bare-metal install of everything on a RunPod pod. No Docker.
#
#   export HF_TOKEN=hf_xxx          # a HuggingFace token whose account accepted the AVTR-1 license
#   bash /workspace/livepersona/pod/setup.sh
#
# Brain: MiniCPM-o by default. With LIVEPERSONA_BRAIN=pipeline (exported, or already in
# /workspace/livepersona.env) it installs the small speech server for the pipeline brain instead and
# skips MiniCPM-o (~19 GB and ~20 min less). INSTALL_MINICPM=1 / INSTALL_SPEECH=1 force either one
# (set both to be able to switch between brains on the same pod).
#
# Re-running is safe: finished steps are skipped. Takes ~30–60 min the first time
# (downloads ~25 GB, builds TensorRT engines for this GPU).
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

step() { echo -e "\n\033[1;36m[setup] $*\033[0m"; }
warn() { echo -e "\033[1;33m[setup] $*\033[0m"; }
die() { echo -e "\033[1;31m[setup] $*\033[0m" >&2; exit 1; }

# ---------------------------------------------------------------- 0. checks
step "Checking the pod"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this must run on a GPU pod"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -d "$WS" ] || die "$WS is not mounted (attach a network volume at /workspace)"
[ -f "$LP_DIR/server/conductor/__init__.py" ] || die "Put this repo at $LP_DIR first (see README.md)"
if [ -z "${HF_TOKEN:-}" ] && [ ! -f "$HF_HOME/token" ]; then
  die "Set HF_TOKEN (AVTR-1 weights are gated: log in at huggingface.co/avaturn-live/avtr-1 and accept the license first)"
fi
[ -n "${HF_TOKEN:-}" ] && { mkdir -p "$HF_HOME"; printf %s "$HF_TOKEN" > "$HF_HOME/token"; chmod 600 "$HF_HOME/token"; }

BRAIN="${LIVEPERSONA_BRAIN:-$(grep -s '^LIVEPERSONA_BRAIN=' "$LP_ENV_FILE" | tail -1 | cut -d= -f2 || true)}"
BRAIN="${BRAIN:-minicpm}"
if [ "$BRAIN" = "pipeline" ]; then _m=0; _s=1; else _m=1; _s=0; fi
INSTALL_MINICPM="${INSTALL_MINICPM:-$_m}"
INSTALL_SPEECH="${INSTALL_SPEECH:-$_s}"
echo "brain: $BRAIN  (install MiniCPM-o: $INSTALL_MINICPM, speech server: $INSTALL_SPEECH)"

# ---------------------------------------------------------------- 1. system packages
step "System packages"
bash "$LP_DIR/pod/sysdeps.sh"

# ---------------------------------------------------------------- 2. uv + pixi on the volume
step "uv and pixi"
if [ ! -x "$LP_TOOLS/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$LP_TOOLS" UV_NO_MODIFY_PATH=1 sh
fi
if [ ! -x "$PIXI_HOME/bin/pixi" ]; then
  curl -fsSL https://pixi.sh/install.sh | env PIXI_HOME="$PIXI_HOME" PIXI_NO_PATH_UPDATE=1 bash
fi
uv --version
pixi --version

# ---------------------------------------------------------------- 3. MiniCPM-o (brain)
if [ "$INSTALL_MINICPM" = "1" ]; then
step "MiniCPM-o demo server (bare metal)"
[ -d "$MINICPM_DIR/.git" ] || git clone --depth 1 https://github.com/OpenBMB/MiniCPM-o-Demo.git "$MINICPM_DIR"
cd "$MINICPM_DIR"
if [ ! -x .venv/bin/python ]; then
  uv venv .venv --python 3.12
fi
if [ ! -f .venv/.livepersona-deps-ok ]; then
  # Mirrors docker/Dockerfile.worker-backend: torch 2.8.0 (CUDA 12.8 wheels, needed for Blackwell/5090).
  # minicpmo-utils 1.0.7 expects new Step-Audio2 files (config.yaml, hift_original.pt) that the
  # MiniCPM-o-4_5 repo doesn't ship; 1.0.6 loads the files it has (flow.yaml, flow.pt, hift.pt).
  printf 'torch==2.8.0\ntorchaudio==2.8.0\nminicpmo-utils==1.0.6\n' > "$WS/cache/minicpm-constraints.txt"
  uv pip install -p .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0
  uv pip install -p .venv/bin/python -c "$WS/cache/minicpm-constraints.txt" "minicpmo-utils[all]==1.0.6" "huggingface_hub[cli]" hf_transfer
  grep -vE '^[[:space:]]*minicpmo-utils(\[all\])?>=' requirements.txt > "$WS/cache/minicpm-req.txt"
  uv pip install -p .venv/bin/python -c "$WS/cache/minicpm-constraints.txt" -r "$WS/cache/minicpm-req.txt"
  # flash-attn has no prebuilt wheel for torch 2.8 here and compiling it needs a CUDA 12.8 toolkit
  # (RunPod images often ship a newer nvcc). MiniCPM-o falls back to SDPA without it. Opt in with FLASH_ATTN=1.
  if [ "${FLASH_ATTN:-0}" = "1" ]; then
    uv pip install -p .venv/bin/python -c "$WS/cache/minicpm-constraints.txt" --no-build-isolation "flash-attn>=2.7.1,<=2.8.2" \
      || warn "flash-attn install failed; MiniCPM-o falls back to SDPA (works, a bit slower)"
  fi
  touch .venv/.livepersona-deps-ok
fi
# RunPod images set HF_HUB_ENABLE_HF_TRANSFER=1; make sure the venv actually has it.
.venv/bin/python -c "import hf_transfer" 2>/dev/null || uv pip install -p .venv/bin/python hf_transfer
.venv/bin/python "$LP_DIR/pod/patches/patch_minicpm_backend.py" py_backend/server.py || true
[ -f config.json ] || cp config.example.json config.json
.venv/bin/python - <<'EOF'
import json, os
p = "config.json"
cfg = json.load(open(p))
cfg.setdefault("model", {})["model_path"] = os.environ["MINICPM_MODEL"]
json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
print("config.json model_path ->", cfg["model"]["model_path"])
EOF

step "MiniCPM-o 4.5 weights"
if [ ! -f "$MINICPM_MODEL/config.json" ]; then
  HF_HUB_ENABLE_HF_TRANSFER=1 .venv/bin/hf download openbmb/MiniCPM-o-4_5 --local-dir "$MINICPM_MODEL"
fi
du -sh "$MINICPM_MODEL" | cat
fi

# ---------------------------------------------------------------- 3b. speech server (pipeline brain)
if [ "$INSTALL_SPEECH" = "1" ]; then
step "Speech server: faster-whisper (speech-to-text) + Kokoro (text-to-speech)"
mkdir -p "$SPEECH_DIR" "$WS/cache"
[ -x "$SPEECH_DIR/.venv/bin/python" ] || uv venv "$SPEECH_DIR/.venv" --python 3.12
if [ ! -f "$SPEECH_DIR/.venv/.livepersona-deps-ok" ]; then
  printf 'torch==2.8.0\ntorchaudio==2.8.0\n' > "$WS/cache/speech-constraints.txt"
  uv pip install -p "$SPEECH_DIR/.venv/bin/python" --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0
  # pip: Kokoro's text front end fetches a small spaCy model with `python -m pip` on first use.
  uv pip install -p "$SPEECH_DIR/.venv/bin/python" -c "$WS/cache/speech-constraints.txt" pip \
    -r "$LP_DIR/server/speech_server/requirements.txt"
  touch "$SPEECH_DIR/.venv/.livepersona-deps-ok"
fi
step "Speech models (downloaded once into $HF_HOME)"
HF_HUB_ENABLE_HF_TRANSFER=0 "$SPEECH_DIR/.venv/bin/python" - <<'PY'
from faster_whisper.utils import download_model
download_model("large-v3-turbo")
from kokoro import KPipeline
list(KPipeline(lang_code="a", device="cpu")("Hello there.", voice="af_heart"))  # model, voice, spaCy data
print("speech models ready")
PY
fi

# ---------------------------------------------------------------- 4. AVTR-1 (face) + Conductor env
step "AVTR-1 (pixi environment)"
[ -d "$AVTR_DIR/.git" ] || git clone --depth 1 https://github.com/avaturn-live/avtr-1.git "$AVTR_DIR"
cd "$AVTR_DIR"
pixi install
# The Conductor runs inside this environment; it needs packages AVTR-1 doesn't ship
# (pipeline brain: httpx for the LLM, ddgs for her web search, tzdata for the clock).
if ! pixi run python -c "import websockets, yaml, httpx, ddgs, tzdata" 2>/dev/null; then
  pixi add --pypi "websockets>=13" "pyyaml>=6" "httpx>=0.27" "ddgs>=9" "tzdata"
fi

step "AVTR-1 weights (gated; uses HF_TOKEN)"
mkdir -p "$AVTR1_LOCAL_STORAGE"
# hf_transfer isn't in the pixi env; don't let the image's HF_HUB_ENABLE_HF_TRANSFER=1 break the download.
HF_HUB_ENABLE_HF_TRANSFER=0 pixi run python scripts/download_artifacts.py

step "TensorRT engines for this GPU (one-time, a few minutes)"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
STAMP="$AVTR1_LOCAL_STORAGE/.engines-built-for"
if [ "$(cat "$STAMP" 2>/dev/null)" != "$GPU_NAME" ]; then
  pixi run build-trt-engines
  echo "$GPU_NAME" > "$STAMP"
else
  echo "engines already built for $GPU_NAME"
fi

step "Conductor import check"
cd "$AVTR_DIR"
PYTHONPATH="$LP_DIR/server" pixi run python -c "import conductor.app, avtr1_renderer.pipeline; print('ok')"

# ---------------------------------------------------------------- 5. shared secret
step "Shared secret"
if [ ! -f "$LP_ENV_FILE" ]; then
  TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
  cat > "$LP_ENV_FILE" <<EOF
# LivePersona Conductor settings (sourced by pod/start.sh). See server/conductor/config.py for all options.
LIVEPERSONA_TOKEN=$TOKEN
LIVEPERSONA_BRAIN=$BRAIN
LIVEPERSONA_FACE=avtr1
# MINICPM_COMPILE=1   # torch.compile: ~0.9 s -> ~0.5 s per unit; first start compiles for ~15 min
# Pipeline brain (LIVEPERSONA_BRAIN=pipeline): your OpenAI-compatible LLM endpoint, e.g. vLLM
# LIVEPERSONA_LLM_BASE_URL=https://<your-llm-host>/v1
# LIVEPERSONA_LLM_MODEL=<served model name>   # optional: the first model the endpoint lists is used
# LIVEPERSONA_LLM_API_KEY=<key>               # if the endpoint needs one (vLLM --api-key)
# Her email (pipeline brain): SMTP for sending; she may only write to the EMAIL_TO addresses
# LIVEPERSONA_SMTP_HOST=mail.example.com
# LIVEPERSONA_SMTP_PORT=587                   # 587 = STARTTLS, 465 = TLS
# LIVEPERSONA_SMTP_USER=her-address@example.com
# LIVEPERSONA_SMTP_PASSWORD=<password>
# LIVEPERSONA_EMAIL_TO=you@example.com        # comma-separated; the first is the default
EOF
  chmod 600 "$LP_ENV_FILE"
elif ! grep -q '^LIVEPERSONA_TOKEN=.' "$LP_ENV_FILE"; then
  # The file can exist without a token (e.g. settings appended before setup ever ran).
  echo "LIVEPERSONA_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" >> "$LP_ENV_FILE"
  chmod 600 "$LP_ENV_FILE"
  echo "added a missing LIVEPERSONA_TOKEN"
fi
echo "Token is in $LP_ENV_FILE"

step "Done. Start everything with:  bash $LP_DIR/pod/start.sh"
