#!/usr/bin/env bash
# Offline saved-state planning only; no live robot command path.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="${IGRIS_GPU_PYTHON:-/tmp/igris-jax-gpu-20260909.nGRgrI/bin/python}"
exec env -u LD_LIBRARY_PATH PYTHONPATH="$REPO_ROOT/src" \
  JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONHASHSEED=0 \
  "$PYTHON_BIN" experiments/benchmark_minimal_collision.py "$@"
