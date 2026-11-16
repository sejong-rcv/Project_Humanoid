#!/usr/bin/env bash
# Frozen offline geometry review. No DDS or real-robot command path.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
exec "${IGRIS_REVIEW_PYTHON:-python}" experiments/review_minimal_collision.py "$@"
