#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/src"
export JAX_PLATFORMS=cpu
exec "${IGRIS_REVIEW_PYTHON:-/home/tjkim/miniforge3/bin/python}" experiments/check_room_fold.py "$@"
