#!/usr/bin/env bash
set -eo pipefail
# Use Ubuntu's Python, matching the installed ROS 2 Jazzy binary modules.
source /opt/ros/jazzy/setup.bash
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$script_dir/.sensor-deps${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 "$script_dir/sensor_dds.py" "$@"
