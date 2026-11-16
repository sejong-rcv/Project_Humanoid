#!/usr/bin/env bash
set -euo pipefail
lerobot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$lerobot_dir"
export IGRIS_DDS_INTERFACE="${IGRIS_DDS_INTERFACE:-enp3s0}"
exec bash ../ros2/run.sh python examples/igris/port_visualizer.py --config examples/igris/visualizer_sensors.yaml "$@"
