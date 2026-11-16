#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
DEFAULT_SDK_ROOT="$(cd -- "$REPO_ROOT/../../../../.." && pwd)/igris_c_sdk_public"
SDK_ROOT="${IGRIS_SDK_ROOT:-$DEFAULT_SDK_ROOT}"
SDK_PYTHON="${IGRIS_SDK_PYTHON:-$SDK_ROOT/python/.pixi/envs/default/bin/python}"
if [[ ! -x "$SDK_PYTHON" ]]; then
  echo "Set IGRIS_SDK_PYTHON to the existing SDK Python 3.12 interpreter." >&2
  exit 1
fi
export LD_LIBRARY_PATH="$SDK_ROOT/python/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Do not inherit a robot-only discovery configuration from the shell or SDK.
# An explicit observer-specific override is available for another host/network.
export CYCLONEDDS_URI="${IGRIS_TOW3_CYCLONEDDS_URI:-file://$REPO_ROOT/config/tow3_observer_cyclonedds.xml}"
echo "TOW3 observer DDS configuration: $CYCLONEDDS_URI"
exec "$SDK_PYTHON" "$REPO_ROOT/experiments/tow3_right_hand_observer.py" "$@"
