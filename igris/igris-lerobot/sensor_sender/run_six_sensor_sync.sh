#!/usr/bin/env bash
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$script_dir/ros2_ws/install/setup.bash"
export PYTHONPATH="$script_dir/.sensor-deps:$script_dir/.dds-deps${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 "$script_dir/sensor_sync.py" --config "$script_dir/sensors_six.yaml" "$@"
