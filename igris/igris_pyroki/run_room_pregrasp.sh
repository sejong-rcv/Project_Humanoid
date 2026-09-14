#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [ "$#" -eq 0 ]; then
  echo "Usage: bash run_room_pregrasp.sh /absolute/path/ik_snapshot.json [--box Pallet_Cap]" >&2
  exit 2
fi
export PYTHONPATH="$PWD/src"
export JAX_PLATFORMS=cpu
exec "${IGRIS_REVIEW_PYTHON:-/home/tjkim/miniforge3/bin/python}" experiments/check_room_ik.py "$@"
