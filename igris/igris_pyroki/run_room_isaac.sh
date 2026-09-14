#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
room_python="${IGRIS_ISAAC_PYTHON:-/home/tjkim/workspaces/RL/IsaacLab/env_isaaclab/bin/python}"
room_output="$(mktemp -d "$PWD/igris_experiments/room_isaac_XXXXXX")"
echo "Room test output: $room_output"
# Do not inherit ROS/PyRoki Python paths into Isaac's bundled runtime.
unset PYTHONPATH
exec "$room_python" experiments/run_room_isaac.py \
  --scene /home/tjkim/Documents/Codex/room_real2sim/room_corner_igris.usd \
  --out "$room_output" --arrangement-only "$@"
