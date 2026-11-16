#!/usr/bin/env bash
# One foreground process supervises capture and synchronization.
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$script_dir/ros2_ws/install/setup.bash" ]]; then
  bash "$script_dir/build_sensor_msgs.sh"
fi
source /opt/ros/jazzy/setup.bash
source "$script_dir/ros2_ws/install/setup.bash"
export PYTHONPATH="$script_dir/.sensor-deps${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 "$script_dir/sensor_stack.py" "$@"
