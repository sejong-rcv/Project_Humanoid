#!/usr/bin/env bash
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$script_dir/ros2_ws/install/setup.bash" ]]; then
  bash "$script_dir/build_sensor_msgs.sh"
fi
source /opt/ros/jazzy/setup.bash
source "$script_dir/ros2_ws/install/setup.bash"
exec /usr/bin/python3 "$script_dir/sensor_bundle_check.py" "$@"
