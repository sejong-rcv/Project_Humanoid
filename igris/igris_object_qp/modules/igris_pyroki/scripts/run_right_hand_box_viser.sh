#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${IGRIS_PYTHON:-python}"
cd "$REPO_ROOT"
# One latest target, not speculative path batches; measured CPU path ~25 ms.
exec env -u LD_LIBRARY_PATH PYTHONPATH="$REPO_ROOT/src" JAX_PLATFORMS=cpu \
  "$PYTHON_BIN" experiments/preview_box_lift_retract.py --right-hand "$@"
