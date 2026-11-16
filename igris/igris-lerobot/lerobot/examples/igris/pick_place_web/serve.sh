#!/usr/bin/env bash
set -euo pipefail
export IGRIS_DDS_INTERFACE="${IGRIS_DDS_INTERFACE:-enp3s0}"
overlay_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime_dir=${IGRIS_RUNTIME_ROOT:-$HOME/workspace/Project_Humanoid/.local/act_pick_place_web_20261102}
lerobot_dir=$(cd -- "$overlay_dir/../../.." && pwd)
runtime_lerobot=${IGRIS_RUNTIME_LEROBOT:-$lerobot_dir}
run_dir="$runtime_dir/runs/$(date +%Y%m%d-%H%M%S-%N)"
catalog=${IGRIS_POLICY_CATALOG:-$overlay_dir/main/catalog.yaml}
[[ "$catalog" = /* ]] || catalog="$lerobot_dir/$catalog"
test -f "$catalog"
mkdir -p "$runtime_dir/runs"
printf '%s\n' "$run_dir" > "$runtime_dir/latest_run.txt"
cd -- "$lerobot_dir"
export FIVE_SENSOR_MSGS_PREFIX="${FIVE_SENSOR_MSGS_PREFIX:-$HOME/workspace/five_sensor_ws/install_igris6/five_sensor_msgs}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec bash "$runtime_lerobot/../ros2/run.sh" python "$overlay_dir/launch.py" \
  --lerobot-root "$lerobot_dir" --catalog "$catalog" \
  --asset-root "$lerobot_dir" \
  --web-port "${PICK_PLACE_WEB_PORT:-8128}" --web-host 0.0.0.0 --no-open-browser \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --rollout-hub-owner "${IGRIS_ROLLOUT_HUB_OWNER:-kimyg119}" \
  --recording-index "$runtime_dir/recording-index" \
  --output-dir "$run_dir"
