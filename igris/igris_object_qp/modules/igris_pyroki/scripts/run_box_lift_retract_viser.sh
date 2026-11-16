#!/usr/bin/env bash
# Offline only: no SDK, DDS, or robot publisher.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
export PYTHONHASHSEED=0
exec "${IGRIS_PREVIEW_PYTHON:-python}" experiments/preview_box_lift_retract.py "$@"
