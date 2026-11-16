#!/usr/bin/env bash
set -euo pipefail
lerobot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$lerobot_dir"
IGRIS_DDS_INTERFACE="${IGRIS_DDS_INTERFACE:-enp3s0}"
export IGRIS_DDS_INTERFACE
exec bash ../ros2/run.sh python examples/igris/run_act_web.py \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --web-host 0.0.0.0 --web-port 8128 --open-browser \
  --output-dir "outputs/rollouts/policy-web-$(date +%Y%m%d-%H%M%S-%N)" "$@"
