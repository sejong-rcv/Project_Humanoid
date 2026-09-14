#!/usr/bin/env bash
# Offline only: no SDK, DDS, or robot publisher.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
export PYTHONHASHSEED=0
exec "${IGRIS_PREVIEW_PYTHON:-/home/tjkim/miniforge3/bin/python}" experiments/preview_box_lift_retract.py "$@"
