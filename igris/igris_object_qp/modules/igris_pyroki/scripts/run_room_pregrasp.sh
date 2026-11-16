#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
if [ "$#" -eq 0 ]; then
  echo "Usage: bash scripts/run_room_pregrasp.sh /absolute/path/ik_snapshot.json [--box Pallet_Cap]" >&2
  exit 2
fi
export PYTHONPATH="$PWD/src"
export JAX_PLATFORMS=cpu
exec "${IGRIS_REVIEW_PYTHON:-python}" experiments/check_room_ik.py "$@"
