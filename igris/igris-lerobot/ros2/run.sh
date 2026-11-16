#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo 'Usage: bash ros2/run.sh python <script> [args...] (or ros2 <command>)' >&2
  exit 2
fi
ros2_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(dirname -- "$ros2_dir")"
lerobot_python="$repo_dir/lerobot/.venv/bin/python"
if [[ ! -x "$lerobot_python" ]]; then
  echo 'Create lerobot/.venv with uv first; see README_COMMANDS.md.' >&2
  exit 1
fi
lerobot_packages="$("$lerobot_python" -c 'import sys, sysconfig; assert sys.version_info[:2] == (3, 12); print(sysconfig.get_path("purelib"))')"
pixi_bin="$(command -v pixi || true)"
if [[ -z "$pixi_bin" && -x "$HOME/.pixi/bin/pixi" ]]; then
  pixi_bin="$HOME/.pixi/bin/pixi"
fi
if [[ -z "$pixi_bin" ]]; then
  echo 'Install Pixi first: https://pixi.sh/latest/installation/' >&2
  exit 1
fi
if (( $(sysctl -n net.ipv4.ipfrag_high_thresh) < 134217728 || $(sysctl -n net.ipv4.ipfrag_time) > 3 )); then
  echo 'ROS2 sensor fragment buffers are not configured; run before recording/inference:' >&2
  echo 'sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 net.ipv4.ipfrag_time=3' >&2
  exit 2
fi
# PYTHONPATH does not process rerun_sdk.pth; include its package directory for spawned workers too.
# Use Pixi's Python/ROS/Tk, with the existing LeRobot dependencies ahead of Conda Python packages.
bundle_prefix="${FIVE_SENSOR_MSGS_PREFIX:-$HOME/workspace/five_sensor_ws/install/five_sensor_msgs}"
if [[ -z "${FIVE_SENSOR_MSGS_PREFIX:-}" && -f "$HOME/workspace/five_sensor_ws/install_igris6/five_sensor_msgs/lib/python3.12/site-packages/five_sensor_msgs/msg/_camera_tactile_bundle6.py" ]]; then
  bundle_prefix="$HOME/workspace/five_sensor_ws/install_igris6/five_sensor_msgs"
fi
bundle_environment=()
if [[ -d "$bundle_prefix/lib/python3.12/site-packages/five_sensor_msgs" ]]; then
  export PYTHONPATH="$bundle_prefix/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$bundle_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  # Pixi activation replaces AMENT_PREFIX_PATH; apply the overlay after activation.
  bundle_environment=("AMENT_PREFIX_PATH=$bundle_prefix:$ros2_dir/.pixi/envs/default${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}")
fi
# Expose the installed Rerun viewer; Pixi activation keeps its Python first.
export PATH="$repo_dir/lerobot/.venv/bin:$PATH"
exec "$pixi_bin" run --locked --manifest-path "$ros2_dir/pixi.toml" \
  env -u FASTDDS_DEFAULT_PROFILES_FILE "${bundle_environment[@]}" \
  ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" ROS_LOCALHOST_ONLY=0 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
  RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTRTPS_DEFAULT_PROFILES_FILE="$ros2_dir/fastdds_sensors.xml" \
  PYTHONPATH="$repo_dir/lerobot/src:$repo_dir:$lerobot_packages:$lerobot_packages/rerun_sdk${PYTHONPATH:+:$PYTHONPATH}" "$@"
