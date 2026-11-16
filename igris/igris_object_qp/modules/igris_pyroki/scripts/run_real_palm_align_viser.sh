#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
DEFAULT_SDK_ROOT="$(cd -- "$REPO_ROOT/../../../../.." && pwd)/igris_c_sdk_public"
SDK_ROOT="${IGRIS_SDK_ROOT:-$DEFAULT_SDK_ROOT}"
SDK_PYTHON="$SDK_ROOT/python/.pixi/envs/default/bin/python"

if [[ -n "${IGRIS_PYTHON:-}" ]]; then
  PYTHON_BIN="$IGRIS_PYTHON"
elif [[ -x "$SDK_PYTHON" ]]; then
  PYTHON_BIN="$SDK_PYTHON"
else
  PYTHON_BIN="python"
fi

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f "$SDK_ROOT/cyclonedds.xml" ]]; then
  export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file://$SDK_ROOT/cyclonedds.xml}"
fi
if [[ "${IGRIS_SKIP_SDK_LIBRARY_PATH:-0}" != 1 && -d "$SDK_ROOT/python/.pixi/envs/default/lib" ]]; then
  export LD_LIBRARY_PATH="$SDK_ROOT/python/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$PYTHON_BIN" -c \
  'from igris_pyroki.cli import real_palm_align_viser; real_palm_align_viser()' \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --imu-mount-rpy-deg 0 90 0 \
  --minimum-palm-gap-m 0.10 \
  --approach-precompute-lookahead-percent 20 \
  --approach-planning-deadline-s 2.0 \
  --collision-output "$REPO_ROOT/igris_collision_spheres.json" \
  --port 8091 \
  --no-browser \
  "$@"
