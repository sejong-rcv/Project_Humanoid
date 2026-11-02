#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$source_dir/../../.." && pwd)
runtime_dir=${ROBOJEV_RUNTIME_DIR:-$project_root/.local/robojev}
export UV_CACHE_DIR="$runtime_dir/cache/uv"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}
export HF_XET_CACHE="$runtime_dir/cache/xet"
unset PYTHONHOME PYTHONPATH
mkdir -p "$runtime_dir/logs" "$runtime_dir/cache"
if [[ ! -x "$runtime_dir/venv/bin/python" ]]; then
  uv venv --python "$source_dir/../lerobot/.venv/bin/python" "$runtime_dir/venv"
fi
uv pip sync --python "$runtime_dir/venv/bin/python" "$source_dir/requirements.lock"
uv pip check --python "$runtime_dir/venv/bin/python"
"$runtime_dir/venv/bin/python" "$source_dir/download_model.py" --output "$runtime_dir/model"
