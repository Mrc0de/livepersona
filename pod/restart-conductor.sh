#!/usr/bin/env bash
# Restarts only the Conductor (and with it the AVTR-1 face), leaving the brain (MiniCPM-o or the speech server) running.
# Use after changing persona avatar/background or updating server code. ~75 s.
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
source "$HERE/env.sh"
if [ -f "$LP_ENV_FILE" ]; then set -a; source "$LP_ENV_FILE"; set +a; fi

if [ -f "$RUN_DIR/conductor.pid" ]; then
  pid="$(cat "$RUN_DIR/conductor.pid")"
  pkill -TERM -P "$pid" 2>/dev/null || true
  kill -TERM "$pid" 2>/dev/null || true
fi
pkill -f "python -m conductor" 2>/dev/null || true
sleep 2

curl -sf "http://127.0.0.1:$MINICPM_WORKER_PORT/health" >/dev/null \
  || echo "[restart] warning: the MiniCPM-o worker isn't answering; run pod/start.sh to start everything"

rotate_log "$LOG_DIR/conductor.log"
lp_select_gpus  # same placement rule as start.sh (changing LIVEPERSONA_GPU_SPLIT needs a full start.sh)
echo "[restart] face on GPU $LP_FACE_GPU ($LP_GPU_COUNT_DETECTED GPU(s) found)"
cd "$AVTR_DIR"
CUDA_VISIBLE_DEVICES="$LP_FACE_GPU" \
PYTHONPATH="$LP_DIR/server" \
LIVEPERSONA_PERSONA="${LIVEPERSONA_PERSONA:-$LP_DIR/server/persona.yaml}" \
LIVEPERSONA_BRAIN_URL="${LIVEPERSONA_BRAIN_URL:-ws://127.0.0.1:$MINICPM_WORKER_PORT/v1/worker/duplex}" \
  nohup pixi run python -m conductor > "$LOG_DIR/conductor.log" 2>&1 &
pid=$!
echo "$pid" > "$RUN_DIR/conductor.pid"

echo "[restart] waiting for the Conductor (loads AVTR-1, ~75 s)…"
for i in $(seq 1 300); do
  if curl -sf "http://127.0.0.1:$LIVEPERSONA_PORT/health" >/dev/null 2>&1; then
    echo "[restart] Conductor is up (${i}x2 s). Reconnect in the app."
    exit 0
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "[restart] the Conductor exited; last log lines:"; tail -20 "$LOG_DIR/conductor.log"; exit 1
  fi
  err="$(lp_conductor_face_error)"
  if [ -n "$err" ]; then
    echo "[restart] the face failed to load: $err"
    echo "[restart] fix it (e.g. the avatar: path in persona.yaml) and run this script again."
    exit 1
  fi
  sleep 2
done
echo "[restart] not healthy after 10 min; see $LOG_DIR/conductor.log"; exit 1
