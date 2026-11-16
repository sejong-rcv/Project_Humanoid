#!/usr/bin/env bash
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
lerobot_dir="$(cd -- "$(dirname -- "$script_path")/../.." && pwd)"
runtime_lerobot="${IGRIS_RUNTIME_LEROBOT:-$lerobot_dir}"
cd -- "$lerobot_dir"
export IGRIS_DDS_INTERFACE="${IGRIS_DDS_INTERFACE:-enp3s0}"
exec bash "$runtime_lerobot/../ros2/run.sh" bash -c '
  export PYTHONPATH="$1/src:$PYTHONPATH"
  exec python "$1/examples/igris/run_record_web.py" --config_path "$1/examples/igris/record_robot_local.yaml" --open-browser "${@:2}"
' bash "$lerobot_dir" "$@"
