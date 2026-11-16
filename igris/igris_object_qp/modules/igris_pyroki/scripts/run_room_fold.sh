#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$PWD/src"
export JAX_PLATFORMS=cpu
exec "${IGRIS_REVIEW_PYTHON:-python}" experiments/check_room_fold.py "$@"
