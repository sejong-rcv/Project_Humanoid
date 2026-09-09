#!/bin/bash
# No args: launch the vendor MuJoCo sim stack. With args: run them in the same environment.
set -e
. /etc/profile.d/igris_c.sh

# igris_c_mujoco always opens a GLFW window (no headless flag). Without a host DISPLAY,
# hide it on an in-container virtual X server.
if [ -z "${DISPLAY:-}" ]; then
  Xvfb :99 -screen 0 1280x720x24 >/dev/null 2>&1 &
  export DISPLAY=:99
fi

# Same limits the vendor's run_manager.sh sets (effective only with --ulimit rtprio/memlock on docker run).
ulimit -r 90 2>/dev/null || true
ulimit -l unlimited 2>/dev/null || true

if [ $# -gt 0 ]; then exec "$@"; fi
exec ros2 launch igris_c_controller simulation.launch.py config_file:=/robros/robot_docker.yaml
