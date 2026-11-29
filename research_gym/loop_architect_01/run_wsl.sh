#!/usr/bin/env bash
# Run a trainer stage inside the Linux venv under a cgroup cap (memory 3 GiB, one CPU core).
# Usage: run_wsl.sh <stage> <data_dir> <out_dir> [extra args]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY=/home/tester/.venvs/distill-inky/bin/python
cd "$REPO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
exec systemd-run --user --scope --quiet -p MemoryMax=3G -p CPUQuota=100% \
  nice -n 10 "$PY" -m research_gym.loop_architect_01.trainer "$@"
