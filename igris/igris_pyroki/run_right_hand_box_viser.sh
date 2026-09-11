#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${IGRIS_PYTHON:-/home/tjkim/miniforge3/bin/python}"
cd "$SCRIPT_DIR"
# One latest target, not speculative path batches; measured CPU path ~25 ms.
exec env -u LD_LIBRARY_PATH PYTHONPATH="$SCRIPT_DIR/src" JAX_PLATFORMS=cpu \
  "$PYTHON_BIN" experiments/preview_box_lift_retract.py --right-hand "$@"
