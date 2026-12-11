#!/usr/bin/env bash
# System packages live in the container (not the volume), so start.sh re-checks them on every new pod.
set -euo pipefail
need=()
for pkg in ffmpeg curl git; do command -v "$pkg" >/dev/null || need+=("$pkg"); done
ldconfig -p 2>/dev/null | grep -q libsndfile || need+=("libsndfile1")
command -v espeak-ng >/dev/null || need+=("espeak-ng")  # Kokoro voice (pipeline brain): unusual words
if [ ${#need[@]} -gt 0 ]; then
  echo "[sysdeps] installing: ${need[*]}"
  SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  $SUDO apt-get update -qq
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends "${need[@]}" ca-certificates >/dev/null
fi
echo "[sysdeps] ok"
