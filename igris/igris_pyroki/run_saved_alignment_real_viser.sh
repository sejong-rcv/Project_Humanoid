#!/usr/bin/env bash
# Defaults to monitor-only. --enable-lowcmd must be supplied explicitly.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
SDK_ROOT=/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$SDK_ROOT/python/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file://$SDK_ROOT/cyclonedds.xml}"
export JAX_PLATFORMS=cpu
exec "$SDK_ROOT/python/.pixi/envs/default/bin/python" -c \
  'from igris_pyroki.cli import real_robot_viser; real_robot_viser()' \
  --saved-alignment-dir "$SCRIPT_DIR/artifacts/collision_refit_2026-09-10" \
  --port 8097 --no-browser "$@"
