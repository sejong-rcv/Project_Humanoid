#!/usr/bin/env bash
set -euo pipefail
overlay_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
lerobot_dir=$(cd -- "$overlay_dir/../../.." && pwd)
runtime_dir=${IGRIS_RUNTIME_ROOT:-$lerobot_dir/../.local/pick_place_web}
runtime_lerobot=${IGRIS_RUNTIME_LEROBOT:-$lerobot_dir}
run_dir="$runtime_dir/runs/$(date +%Y%m%d-%H%M%S-%N)"
catalog="$runtime_dir/configs/catalog.yaml"
if [[ -f "$runtime_dir/active_catalog.txt" ]]; then
  IFS= read -r catalog < "$runtime_dir/active_catalog.txt"
fi
test -f "$catalog"
mkdir -p "$runtime_dir/runs"
printf '%s\n' "$run_dir" > "$runtime_dir/latest_run.txt"
cd -- "$lerobot_dir"
exec bash "$lerobot_dir/../ros2/run.sh" python "$overlay_dir/launch.py" \
  --lerobot-root "$lerobot_dir" --catalog "$catalog" \
  --asset-root "$runtime_lerobot" \
  --web-port "${PICK_PLACE_WEB_PORT:-8128}" --web-host 0.0.0.0 --no-open-browser \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --rollout-hub-owner "${IGRIS_ROLLOUT_HUB_OWNER:-kimyg119}" \
  --recording-index "$runtime_dir/recording-index" \
  --output-dir "$run_dir"
