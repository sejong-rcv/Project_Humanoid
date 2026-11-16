#!/usr/bin/env bash
# Offline only. Pass an isolated GPU Python or the existing CPU Python.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ $# -ne 3 ]]; then
  echo "Usage: bash $0 PYTHON_PATH cpu|gpu OUTPUT_JSON" >&2
  exit 2
fi
PYTHON_BIN="$1"
BACKEND="$2"
OUTPUT="$3"
case "$BACKEND" in
  cpu) PLATFORMS=cpu ;;
  gpu) PLATFORMS=cuda,cpu ;;
  *) echo "Backend must be cpu or gpu" >&2; exit 2 ;;
esac
cd "$REPO_ROOT"
exec env -u LD_LIBRARY_PATH PYTHONPATH="$REPO_ROOT/src:$SCRIPT_DIR" \
  JAX_PLATFORMS="$PLATFORMS" XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PYTHON_BIN" experiments/gpu_detour_probe.py \
  --expect-backend "$BACKEND" --output "$OUTPUT"
