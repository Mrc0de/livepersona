# Shared paths for setup.sh / start.sh / stop.sh. Everything lives on the network volume
# (/workspace) so a brand-new pod on the same volume starts without reinstalling.

export WS="${WS:-/workspace}"
export LP_DIR="${LP_DIR:-$WS/livepersona}"           # this repo (server/, pod/, …)
export LP_ENV_FILE="$WS/livepersona.env"             # LIVEPERSONA_TOKEN etc. (created by setup.sh)
# Her long-term memory (pipeline brain). Delete it to start over; copy it somewhere to keep it.
export LIVEPERSONA_MEMORY_FILE="${LIVEPERSONA_MEMORY_FILE:-$WS/livepersona-memory.json}"
# Her own folder for files, projects and shell commands (pipeline brain).
export LIVEPERSONA_AGENT_DIR="${LIVEPERSONA_AGENT_DIR:-$WS/livepersona-files}"
export MINICPM_DIR="$WS/minicpm-o-demo"
export MINICPM_MODEL="$WS/models/MiniCPM-o-4_5"
export AVTR_DIR="$WS/avtr-1"
export AVTR1_LOCAL_STORAGE="$WS/avtr1_storage"
export SPEECH_DIR="$WS/speech"                       # speech server venv (pipeline brain only)
export LOG_DIR="$WS/logs"
export RUN_DIR="$WS/run"

# Tools on the volume (not in the container's ephemeral home directory).
export LP_TOOLS="$WS/tools"
export PIXI_HOME="$WS/.pixi"
export PIXI_CACHE_DIR="$WS/cache/pixi"
export UV_CACHE_DIR="$WS/cache/uv"
export UV_PYTHON_INSTALL_DIR="$WS/tools/python"
export HF_HOME="$WS/cache/huggingface"
# The Conductor (pixi env) has no hf_transfer; AVTR-1 may fetch from HF at load time.
export HF_HUB_ENABLE_HF_TRANSFER=0
export TORCHINDUCTOR_CACHE_DIR="$WS/cache/torch_compile"
# The brain's memory grows during a call; with the default allocator it ran out on the 32 GB 5090
# while 2+ GB sat "reserved but unallocated" (fragmentation). PyTorch's recommended fix:
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PATH="$LP_TOOLS:$PIXI_HOME/bin:$PATH"

# Ports (only 8800 needs to be exposed in the RunPod template).
export LIVEPERSONA_PORT="${LIVEPERSONA_PORT:-8800}"
export MINICPM_BACKEND_PORT="${MINICPM_BACKEND_PORT:-22500}"
export MINICPM_WORKER_PORT="${MINICPM_WORKER_PORT:-22400}"
export MINICPM_GATEWAY_PORT="${MINICPM_GATEWAY_PORT:-8006}"
export SPEECH_PORT="${SPEECH_PORT:-8810}"           # pipeline brain: speech-to-text + text-to-speech

# CPU threads. A RunPod container sees every host CPU (nproc said 120) but only gets a quota of
# them. PyTorch/OpenMP/MKL/OpenCV size their thread pools from the visible count, so three processes
# × ~120 threads oversubscribe the quota, the kernel throttles the container in bursts, and both the
# brain and the face stall. Size the pools from the cgroup quota instead.
_lp_cpus() {
  local q="" p=""
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r q p < /sys/fs/cgroup/cpu.max
  elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)"; p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
  fi
  # The usable CPUs are the smaller of the cgroup quota and the CPUs this container may run on
  # (nproc honours CPU affinity): one pod had a 26-core quota but only 6 usable CPUs.
  local n; n="$(nproc)"
  if [ -n "$q" ] && [ "$q" != "max" ] && [ "$q" -gt 0 ] 2>/dev/null; then
    q=$(( (q + p - 1) / p ))
    [ "$q" -lt "$n" ] && n="$q"
  fi
  echo "$n"
}
export LP_CPUS="${LP_CPUS:-$(_lp_cpus)}"
_lp_t=$(( LP_CPUS / 4 )); [ "$_lp_t" -lt 2 ] && _lp_t=2; [ "$_lp_t" -gt 8 ] && _lp_t=8
export LP_THREADS="${LP_THREADS:-$_lp_t}"          # per process (brain, worker, Conductor)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$LP_THREADS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$LP_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$LP_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$LP_THREADS}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-$(( LP_CPUS < 32 ? LP_CPUS : 32 ))}"

# GPU placement — optional split across two GPUs. Set in /workspace/livepersona.env:
#   LIVEPERSONA_GPU_SPLIT=auto  (default) 2+ GPUs → brain on GPU 0, face on GPU 1; 1 GPU → both on GPU 0
#   LIVEPERSONA_GPU_SPLIT=off   always one GPU (GPU 0), even on a multi-GPU pod
#   LIVEPERSONA_GPU_SPLIT=on    split; falls back to one GPU (with a warning) if only one exists
#   LP_BRAIN_GPU / LP_FACE_GPU  explicit indices (nvidia-smi numbering) override all of the above
# Call after sourcing livepersona.env, since that's where the setting lives.
lp_select_gpus() {
  local n mode="${LIVEPERSONA_GPU_SPLIT:-auto}" face=0
  n="${LP_GPU_COUNT:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)}"
  [ "$n" -ge 1 ] 2>/dev/null || n=1
  case "$mode" in
    auto) [ "$n" -ge 2 ] && face=1 ;;
    on)   if [ "$n" -ge 2 ]; then face=1; else echo "[gpu] LIVEPERSONA_GPU_SPLIT=on but only $n GPU; using one GPU" >&2; fi ;;
    off)  ;;
    *)    echo "[gpu] unknown LIVEPERSONA_GPU_SPLIT='$mode' (use auto|on|off); using auto" >&2
          [ "$n" -ge 2 ] && face=1 ;;
  esac
  export LP_GPU_COUNT_DETECTED="$n"
  export LP_BRAIN_GPU="${LP_BRAIN_GPU:-0}"
  export LP_FACE_GPU="${LP_FACE_GPU:-$face}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID  # make CUDA's device numbering match nvidia-smi's
  # Brain conversation memory: with a GPU of its own, MiniCPM-o's demo default (8192 tokens);
  # sharing one with the face, the Conductor's safer default (6000). An explicit
  # LIVEPERSONA_BRAIN_MAX_KV in livepersona.env always wins.
  if [ -z "${LIVEPERSONA_BRAIN_MAX_KV:-}" ]; then
    if [ "$LP_BRAIN_GPU" != "$LP_FACE_GPU" ]; then
      export LIVEPERSONA_BRAIN_MAX_KV=8192
    else
      export LIVEPERSONA_BRAIN_MAX_KV=6000
    fi
  fi
}

# The Conductor stays up (health 503) when the face fails to load, e.g. a missing portrait.
# Prints that error, if any, so the start scripts can stop at once instead of waiting for minutes.
# Must never fail: the start scripts run with `set -euo pipefail`, and curl fails while the
# Conductor's web server is still starting (that silently killed start.sh once).
lp_conductor_face_error() {
  { curl -s "http://127.0.0.1:${LIVEPERSONA_PORT:-8800}/health" 2>/dev/null \
    | python3 -c 'import json,sys
try:
    print((json.load(sys.stdin).get("face") or {}).get("error") or "")
except Exception:
    pass' 2>/dev/null; } || true
  return 0
}

# Keep the previous logs (name.log.1 … .5) instead of overwriting them on every start.
rotate_log() {
  local f="$1" i
  for i in 4 3 2 1; do [ -f "$f.$i" ] && mv -f "$f.$i" "$f.$((i + 1))"; done
  [ -f "$f" ] && mv -f "$f" "$f.1"
  return 0
}

mkdir -p "$LOG_DIR" "$RUN_DIR" "$LP_TOOLS" "$WS/cache"
