#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$source_dir/../../.." && pwd)
runtime_dir=${ROBOJEV_RUNTIME_DIR:-$project_root/.local/robojev}
unit=robojev
case "${1:-status}" in
  start)
    mkdir -p "$runtime_dir/logs"
    if systemctl --user is-active --quiet "$unit.service"; then
      echo "RoboJev service is already running."
      exit 0
    fi
    systemctl --user reset-failed "$unit.service" 2>/dev/null || true
    systemd-run --user --unit="$unit" --collect \
      --description="RoboJev-27B local success judge" \
      --working-directory="$source_dir" \
      --setenv="ROBOJEV_RUNTIME_DIR=$runtime_dir" \
      --setenv="ROBOJEV_PORT=${ROBOJEV_PORT:-8000}" \
      --setenv="CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
      --property="StandardOutput=append:$runtime_dir/logs/server.log" \
      --property="StandardError=append:$runtime_dir/logs/server.log" \
      /bin/bash "$source_dir/serve.sh"
    ;;
  stop) systemctl --user stop "$unit.service" ;;
  status) systemctl --user status "$unit.service" --no-pager ;;
  logs) tail -n 80 "$runtime_dir/logs/server.log" ;;
  *) echo "Usage: bash service.sh {start|stop|status|logs}" >&2; exit 2 ;;
esac
