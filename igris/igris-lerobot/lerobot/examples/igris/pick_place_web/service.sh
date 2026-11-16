#!/usr/bin/env bash
set -euo pipefail
overlay_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime_dir=${IGRIS_RUNTIME_ROOT:-$HOME/workspace/Project_Humanoid/.local/act_pick_place_web_20261102}
lerobot_dir=$(cd -- "$overlay_dir/../../.." && pwd)
runtime_lerobot=${IGRIS_RUNTIME_LEROBOT:-$lerobot_dir}
web_port=${PICK_PLACE_WEB_PORT:-8128}
unit=igris-pick-place-web

case "${1:-status}" in
  start)
    if systemctl --user is-active --quiet "$unit.service"; then
      echo "Pick/place web is already running on port $web_port."
      exit 0
    fi
    mkdir -p "$runtime_dir/logs" "$runtime_dir/runs"
    nic=${IGRIS_DDS_INTERFACE:-enp3s0}
    test -n "$nic"
    systemctl --user reset-failed "$unit.service" 2>/dev/null || true
    systemd-run --user --unit="$unit" --collect \
      --description="IGRIS policy web with LeRobot recording (main, idle at startup)" \
      --working-directory="$lerobot_dir" \
      --setenv="IGRIS_DDS_INTERFACE=$nic" \
      --setenv="PICK_PLACE_WEB_PORT=$web_port" \
      --setenv="IGRIS_RUNTIME_ROOT=$runtime_dir" --setenv="IGRIS_RUNTIME_LEROBOT=$runtime_lerobot" \
      --setenv="IGRIS_POLICY_CATALOG=${IGRIS_POLICY_CATALOG:-$overlay_dir/main/catalog.yaml}" \
      --setenv="FIVE_SENSOR_MSGS_PREFIX=${FIVE_SENSOR_MSGS_PREFIX:-$HOME/workspace/five_sensor_ws/install_igris6/five_sensor_msgs}" \
      --setenv="IGRIS_ROLLOUT_HUB_OWNER=${IGRIS_ROLLOUT_HUB_OWNER:-kimyg119}" \
      --setenv="OMP_NUM_THREADS=4" --setenv="OPENBLAS_NUM_THREADS=1" \
      --property="Restart=on-failure" --property="RestartSec=5" \
      --property="StandardOutput=append:$runtime_dir/logs/web.log" \
      --property="StandardError=append:$runtime_dir/logs/web.log" \
      bash "$overlay_dir/serve.sh"
    echo "Started web; model preload does not start sensors or robot motion."
    ;;
  stop) systemctl --user stop "$unit.service" ;;
  status) systemctl --user status "$unit.service" --no-pager ;;
  logs) tail -n 100 "$runtime_dir/logs/web.log" ;;
  *) echo "Usage: bash service.sh {start|stop|status|logs}" >&2; exit 2 ;;
esac
