#!/usr/bin/env bash
# Frozen offline geometry review. No DDS or real-robot command path.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
exec "${IGRIS_REVIEW_PYTHON:-/home/tjkim/miniforge3/bin/python}" experiments/review_minimal_collision.py "$@"
