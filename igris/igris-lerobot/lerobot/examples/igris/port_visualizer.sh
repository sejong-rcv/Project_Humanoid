#!/usr/bin/env bash
set -euo pipefail
lerobot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime_lerobot="${IGRIS_RUNTIME_LEROBOT:-$lerobot_dir}"
cd -- "$runtime_lerobot"
exec bash ../ros2/run.sh bash -c '
  export PYTHONPATH="$1/src:$PYTHONPATH"
  exec python "$1/examples/igris/port_visualizer.py" --config "$1/examples/igris/record_robot_local.yaml" "${@:2}"
' bash "$lerobot_dir" "$@"
