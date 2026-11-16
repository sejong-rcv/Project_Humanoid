#!/usr/bin/env bash
# Offline only. CPU validation and precise retry; GPU independent fast paths.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
GPU_PYTHON="${IGRIS_GPU_PYTHON:-/tmp/igris-jax-gpu-20260909.nGRgrI/bin/python}"
if [[ ! -x "$GPU_PYTHON" ]]; then
  echo 'Set IGRIS_GPU_PYTHON to the existing CUDA JAX environment.' >&2
  exit 1
fi
cd "$REPO_ROOT"
exec env -u LD_LIBRARY_PATH PYTHONPATH="$REPO_ROOT/src" PYTHONHASHSEED=0 \
  JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$GPU_PYTHON" experiments/preview_box_lift_retract.py --compact-solver gpu "$@"
