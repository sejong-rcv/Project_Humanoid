#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
exec "${IGRIS_REVIEW_PYTHON:-/home/tjkim/miniforge3/bin/python}" experiments/preview_workcell_layout.py "$@"
