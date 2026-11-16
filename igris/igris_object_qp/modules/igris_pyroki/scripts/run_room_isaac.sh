#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
room_python="${IGRIS_ISAAC_PYTHON:-python}"
room_source="${ROOM_ISAAC_SOURCE:?Set ROOM_ISAAC_SOURCE to the room_real2sim run_isaac.py path}"
room_scene="${ROOM_ISAAC_SCENE:?Set ROOM_ISAAC_SCENE to the room USD path}"
room_output="$(mktemp -d "$PWD/igris_experiments/room_isaac_XXXXXX")"
echo "Room test output: $room_output"
# Do not inherit ROS/PyRoki Python paths into Isaac's bundled runtime.
unset PYTHONPATH
exec "$room_python" experiments/run_room_isaac.py \
  --source "$room_source" --scene "$room_scene" \
  --out "$room_output" --arrangement-only "$@"
