#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 ]]; then
  echo "Usage: bash run.sh <Python script or -m module> [arguments...]" >&2
  exit 2
fi
export PYTHONPATH="$source_dir/lerobot/src:$source_dir${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$source_dir/lerobot"
exec uv run --no-sync python "$@"
