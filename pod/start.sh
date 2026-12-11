#!/usr/bin/env bash
# Starts the whole stack in order, with health checks, and prints the client URL.
#
#   bash /workspace/livepersona/pod/start.sh             # normal
#   START_GATEWAY=1 bash …/start.sh                      # also run the MiniCPM-o demo web UI on :8006 (Phase 0 testing)
#   MINICPM_COMPILE=1 bash …/start.sh                    # torch.compile the brain (slow first start, faster replies)
#
# Order: MiniCPM-o backend (loads the model) → MiniCPM-o worker → Conductor (loads AVTR-1).
# With LIVEPERSONA_BRAIN=pipeline: speech server (Whisper + Kokoro) → Conductor; the LLM is your URL.
# Processes run in the background with logs in /workspace/logs; stop them with pod/stop.sh.
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
source "$HERE/env.sh"
if [ -f "$LP_ENV_FILE" ]; then set -a; source "$LP_ENV_FILE"; set +a; fi
[ -n "${LIVEPERSONA_TOKEN:-}" ] || { echo "No LIVEPERSONA_TOKEN: run pod/setup.sh first"; exit 1; }
BRAIN="${LIVEPERSONA_BRAIN:-minicpm}"

say() { echo -e "\033[1;36m[start] $*\033[0m"; }
die() { echo -e "\033[1;31m[start] $*\033[0m" >&2; exit 1; }

wait_http() { # url name pid timeout_s
  local url=$1 name=$2 pid=$3 timeout=$4 t=0
  until curl -sf "$url" >/dev/null 2>&1; do
    kill -0 "$pid" 2>/dev/null || die "$name exited during startup; see $LOG_DIR/$name.log"
    if [ "$name" = "conductor" ]; then
      local err; err="$(lp_conductor_face_error)"
      [ -n "$err" ] && die "the face failed to load: $err  (fix it, e.g. the avatar: path in persona.yaml, then run pod/restart-conductor.sh)"
    fi
    sleep 2; t=$((t + 2))
    [ "$t" -ge "$timeout" ] && die "$name not healthy after ${timeout}s; see $LOG_DIR/$name.log"
    [ $((t % 30)) -eq 0 ] && say "  …still waiting for $name (${t}s)"
  done
  say "$name is up (${t}s)"
}

bash "$HERE/sysdeps.sh"
bash "$HERE/stop.sh" >/dev/null 2>&1 || true
for f in minicpm-backend minicpm-worker minicpm-gateway speech-server conductor; do rotate_log "$LOG_DIR/$f.log"; done
say "CPUs: $LP_CPUS usable (smaller of the cgroup quota and $(nproc) assigned CPUs) → $LP_THREADS threads per process"
lp_select_gpus
if [ "$LP_BRAIN_GPU" = "$LP_FACE_GPU" ]; then
  say "GPUs: $LP_GPU_COUNT_DETECTED found → brain and face share GPU $LP_BRAIN_GPU (LIVEPERSONA_GPU_SPLIT=${LIVEPERSONA_GPU_SPLIT:-auto})"
else
  say "GPUs: $LP_GPU_COUNT_DETECTED found → brain on GPU $LP_BRAIN_GPU, face on GPU $LP_FACE_GPU (LIVEPERSONA_GPU_SPLIT=${LIVEPERSONA_GPU_SPLIT:-auto})"
fi
say "brain: $BRAIN"
if [ "$BRAIN" = "minicpm" ]; then say "brain conversation memory limit: $LIVEPERSONA_BRAIN_MAX_KV tokens"; fi

# ---------------------------------------------------------------- brain
if [ "$BRAIN" = "pipeline" ]; then
  # Pipeline brain: your LLM runs elsewhere (any OpenAI-compatible URL); only speech runs here.
  [ -n "${LIVEPERSONA_LLM_BASE_URL:-}" ] || die "LIVEPERSONA_BRAIN=pipeline needs LIVEPERSONA_LLM_BASE_URL in $LP_ENV_FILE (e.g. https://<your-llm-host>/v1)"
  [ -x "$SPEECH_DIR/.venv/bin/python" ] || die "the speech server isn't installed: run  LIVEPERSONA_BRAIN=pipeline bash $LP_DIR/pod/setup.sh"
  say "checking your LLM endpoint"
  AUTH=(); [ -n "${LIVEPERSONA_LLM_API_KEY:-}" ] && AUTH=(-H "Authorization: Bearer $LIVEPERSONA_LLM_API_KEY")
  if MODELS="$(curl -sf -m 15 "${AUTH[@]}" "${LIVEPERSONA_LLM_BASE_URL%/}/models")"; then
    say "LLM endpoint is up, serving: $(printf %s "$MODELS" | python3 -c 'import json,sys
try: print(", ".join(m["id"] for m in json.load(sys.stdin)["data"]))
except Exception: print("?")' 2>/dev/null || echo "?")"
  else
    say "WARNING: no answer from ${LIVEPERSONA_LLM_BASE_URL%/}/models yet (wrong URL/key, or still loading). Calls fail until it answers."
  fi
  # faster-whisper (CTranslate2) loads cuBLAS/cuDNN from the pip packages that came with torch.
  LIBS=""; for d in "$SPEECH_DIR"/.venv/lib/python3*/site-packages/nvidia/*/lib; do [ -d "$d" ] && LIBS="$LIBS:$d"; done
  say "starting the speech server (Whisper + Kokoro, ~30 s)"
  cd "$LP_DIR/server"
  CUDA_VISIBLE_DEVICES="$LP_BRAIN_GPU"   LD_LIBRARY_PATH="${LIBS#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"   SPEECH_HOST=127.0.0.1   nohup "$SPEECH_DIR/.venv/bin/python" -m speech_server > "$LOG_DIR/speech-server.log" 2>&1 &
  echo $! > "$RUN_DIR/speech-server.pid"
  wait_http "http://127.0.0.1:$SPEECH_PORT/health" speech-server "$(cat "$RUN_DIR/speech-server.pid")" 600
  if [ -f "$LIVEPERSONA_MEMORY_FILE" ]; then say "her memory: $LIVEPERSONA_MEMORY_FILE (delete it to start over)"
  else say "her memory: none yet (will be $LIVEPERSONA_MEMORY_FILE)"; fi
  say "her folder: $LIVEPERSONA_AGENT_DIR"
  export LIVEPERSONA_STT_BASE_URL="${LIVEPERSONA_STT_BASE_URL:-http://127.0.0.1:$SPEECH_PORT/v1}"
  export LIVEPERSONA_TTS_BASE_URL="${LIVEPERSONA_TTS_BASE_URL:-http://127.0.0.1:$SPEECH_PORT/v1}"
else
cd "$MINICPM_DIR"
# Upstream bug fix: a failed session close must not leave the backend refusing all new sessions.
.venv/bin/python "$LP_DIR/pod/patches/patch_minicpm_backend.py" py_backend/server.py || true
COMPILE=false; [ "${MINICPM_COMPILE:-0}" = "1" ] && COMPILE=true
.venv/bin/python - "$COMPILE" <<'EOF'
import json, sys
cfg = json.load(open("config.json"))
cfg.pop("compile", None)  # an earlier version of this script wrote it here by mistake
cfg.setdefault("service", {})["compile"] = sys.argv[1] == "true"  # MiniCPM-o reads service.compile
json.dump(cfg, open("config.json", "w"), indent=2, ensure_ascii=False)
print("[start] torch.compile:", "ON (first start compiles ~15 min, then cached)" if cfg["service"]["compile"] else "off")
EOF
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

say "starting MiniCPM-o backend (model load ~20 s; with torch.compile up to ~15 min the first time)"
# Each process sees only its GPU, so inside it that GPU is always device 0 (--gpu-id 0).
CUDA_VISIBLE_DEVICES="$LP_BRAIN_GPU" \
nohup .venv/bin/python -m py_backend.server --host 127.0.0.1 --port "$MINICPM_BACKEND_PORT" \
  --gpu-id 0 --model-path "$MINICPM_MODEL" > "$LOG_DIR/minicpm-backend.log" 2>&1 &
echo $! > "$RUN_DIR/minicpm-backend.pid"
wait_http "http://127.0.0.1:$MINICPM_BACKEND_PORT/health" minicpm-backend "$(cat "$RUN_DIR/minicpm-backend.pid")" 2400

say "starting MiniCPM-o worker"
CUDA_VISIBLE_DEVICES="$LP_BRAIN_GPU" \
nohup .venv/bin/python worker.py --host 127.0.0.1 --port "$MINICPM_WORKER_PORT" --gpu-id 0 \
  --backend-server-url "http://127.0.0.1:$MINICPM_BACKEND_PORT" > "$LOG_DIR/minicpm-worker.log" 2>&1 &
echo $! > "$RUN_DIR/minicpm-worker.pid"
wait_http "http://127.0.0.1:$MINICPM_WORKER_PORT/health" minicpm-worker "$(cat "$RUN_DIR/minicpm-worker.pid")" 120

if [ "${START_GATEWAY:-0}" = "1" ]; then
  # Demo web UI for Phase 0 checks. NOTE: the worker serves one session at a time, so while the
  # demo UI is in a call the Conductor can't start one (and vice versa).
  say "starting MiniCPM-o gateway (demo UI) on :$MINICPM_GATEWAY_PORT"
  nohup .venv/bin/python gateway.py --host 0.0.0.0 --port "$MINICPM_GATEWAY_PORT" --internal-port 8007 --http \
    > "$LOG_DIR/minicpm-gateway.log" 2>&1 &
  echo $! > "$RUN_DIR/minicpm-gateway.pid"
  wait_http "http://127.0.0.1:$MINICPM_GATEWAY_PORT/" minicpm-gateway "$(cat "$RUN_DIR/minicpm-gateway.pid")" 60
  curl -sf -X PUT -H 'content-type: application/json' \
    --data "{\"endpoint\":\"127.0.0.1:$MINICPM_WORKER_PORT\",\"gpu_group\":\"\"}" \
    "http://127.0.0.1:8007/internal/workers/worker0" >/dev/null && say "worker registered with the gateway"
fi
fi  # brain

# ---------------------------------------------------------------- conductor (+ face)
say "starting the Conductor (loads AVTR-1 and warms up TensorRT, ~1 min)"
cd "$AVTR_DIR"
CUDA_VISIBLE_DEVICES="$LP_FACE_GPU" \
PYTHONPATH="$LP_DIR/server" \
LIVEPERSONA_PERSONA="${LIVEPERSONA_PERSONA:-$LP_DIR/server/persona.yaml}" \
LIVEPERSONA_BRAIN_URL="${LIVEPERSONA_BRAIN_URL:-ws://127.0.0.1:$MINICPM_WORKER_PORT/v1/worker/duplex}" \
  nohup pixi run python -m conductor > "$LOG_DIR/conductor.log" 2>&1 &
echo $! > "$RUN_DIR/conductor.pid"
wait_http "http://127.0.0.1:$LIVEPERSONA_PORT/health" conductor "$(cat "$RUN_DIR/conductor.pid")" 900

# ---------------------------------------------------------------- report
POD="${RUNPOD_POD_ID:-<pod-id>}"
echo
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | sed 's/^/[start] GPU /'
echo
say "READY"
echo "  Desktop app → Settings:"
echo "    Pod URL : https://$POD-$LIVEPERSONA_PORT.proxy.runpod.net      (or just: $POD)"
echo "    Token   : $LIVEPERSONA_TOKEN"
echo "  WebSocket : wss://$POD-$LIVEPERSONA_PORT.proxy.runpod.net/session"
echo "  Browser debug client: https://$POD-$LIVEPERSONA_PORT.proxy.runpod.net/debug/"
[ "${START_GATEWAY:-0}" = "1" ] && echo "  MiniCPM-o demo UI : https://$POD-$MINICPM_GATEWAY_PORT.proxy.runpod.net/  (expose port $MINICPM_GATEWAY_PORT)"
echo "  Logs: $LOG_DIR   Stop: bash $LP_DIR/pod/stop.sh"
