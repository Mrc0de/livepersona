#!/usr/bin/env bash
# Stops everything start.sh launched.
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"
for name in conductor speech-server minicpm-gateway minicpm-worker minicpm-backend; do
  pidfile="$RUN_DIR/$name.pid"
  [ -f "$pidfile" ] || continue
  pid="$(cat "$pidfile")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "[stop] $name ($pid)"
    pkill -TERM -P "$pid" 2>/dev/null   # pixi run → python child
    kill -TERM "$pid" 2>/dev/null
  fi
  rm -f "$pidfile"
done
sleep 2
# Anything left over (e.g. after a crash of this script).
pkill -f "python -m conductor" 2>/dev/null
pkill -f "python -m speech_server" 2>/dev/null
pkill -f "py_backend.server" 2>/dev/null
pkill -f "worker.py --host 127.0.0.1" 2>/dev/null
pkill -f "gateway.py --host 0.0.0.0" 2>/dev/null
echo "[stop] done"
