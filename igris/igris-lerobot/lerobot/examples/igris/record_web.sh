#!/usr/bin/env bash
set -euo pipefail
lerobot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime_lerobot="${IGRIS_RUNTIME_LEROBOT:-$lerobot_dir}"
cd -- "$runtime_lerobot"
if [[ -z "${IGRIS_DDS_INTERFACE:-}" ]]; then
  IGRIS_DDS_INTERFACE="$(ip route get 192.168.50.247 | awk '{for(i=1;i<=NF;i++) if($i=="dev") {print $(i+1); exit}}')"
fi
export IGRIS_DDS_INTERFACE
exec bash ../ros2/run.sh bash -c '
  export PYTHONPATH="$1/src:$PYTHONPATH"
  exec python "$1/examples/igris/run_record_web.py" --config_path "$1/examples/igris/record_robot_local.yaml" --open-browser "${@:2}"
' bash "$lerobot_dir" "$@"
