#!/usr/bin/env bash
# Defaults to monitor-only. --enable-lowcmd must be supplied explicitly.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
SDK_ROOT="${IGRIS_SDK_ROOT:?Set IGRIS_SDK_ROOT to the extracted manufacturer SDK}"
SAVED_ALIGNMENT_DIR="${IGRIS_SAVED_ALIGNMENT_DIR:?Set IGRIS_SAVED_ALIGNMENT_DIR to a reviewed alignment artifact}"
PYTHON_BIN="${IGRIS_PYTHON:-$SDK_ROOT/python/.pixi/envs/default/bin/python}"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$SDK_ROOT/python/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file://$SDK_ROOT/cyclonedds.xml}"
export JAX_PLATFORMS=cpu
exec "$PYTHON_BIN" -c \
  'from igris_pyroki.cli import real_robot_viser; real_robot_viser()' \
  --saved-alignment-dir "$SAVED_ALIGNMENT_DIR" \
  --port 8097 --no-browser "$@"
