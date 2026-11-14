#!/usr/bin/env bash
set -euo pipefail
lerobot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$lerobot_dir"
if [[ -z "${IGRIS_DDS_INTERFACE:-}" ]]; then
  IGRIS_DDS_INTERFACE="$(ip route get 192.168.50.247 | awk '{for(i=1;i<=NF;i++) if($i=="dev") {print $(i+1); exit}}')"
fi
export IGRIS_DDS_INTERFACE
exec bash ../ros2/run.sh python examples/igris/run_act_web.py \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --web-host 0.0.0.0 --web-port 8128 --open-browser \
  --output-dir "outputs/rollouts/policy-web-$(date +%Y%m%d-%H%M%S-%N)" "$@"
