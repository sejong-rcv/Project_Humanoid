#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
# Use the native SDK ABI/environment only when explicitly requested.
ROBOT_SOURCE="offline"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  case "${ARGS[i]}" in
    --robot-source) ROBOT_SOURCE="${ARGS[i+1]:-}" ;;
    --robot-source=*) ROBOT_SOURCE="${ARGS[i]#*=}" ;;
  esac
done
PYTHON_BIN="${IGRIS_PYTHON:-python}"
if [[ "$ROBOT_SOURCE" == "sdk" ]]; then
  DEFAULT_SDK_ROOT="$(cd -- "$REPO_ROOT/../../../../.." && pwd)/igris_c_sdk_public"
  SDK_ROOT="${IGRIS_SDK_ROOT:-$DEFAULT_SDK_ROOT}"
  SDK_ENV="$SDK_ROOT/python/.pixi/envs/default"
  PYTHON_BIN="${IGRIS_PYTHON:-$SDK_ENV/bin/python}"
  if [[ -f "$SDK_ROOT/cyclonedds.xml" ]]; then
    export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file://$SDK_ROOT/cyclonedds.xml}"
  fi
  if [[ -d "$SDK_ENV/lib" ]]; then
    export LD_LIBRARY_PATH="$SDK_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" -c \
  'from igris_pyroki.cli import box_skills_viser; box_skills_viser()' \
  --port 8093 --no-browser "$@"
