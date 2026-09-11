#!/bin/sh
set -eu

script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
python_bin="${ROBOT_AGENT_PYTHON:-python3}"

exec "$python_bin" "$script_dir/tools/run_hf_dataset.py" --python "$python_bin" "$@"
