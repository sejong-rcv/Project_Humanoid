#!/usr/bin/env bash
set -euo pipefail

# Build a disposable Python 3.12 environment from the repository contents,
# install the pinned public dependencies plus the vendored SDK wheel, and run
# the full SDK-neutral test suite. This does not contact a robot or DDS peer.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${IGRIS_REPRO_PYTHON:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3.12 || true)"
fi
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
    echo "Python 3.12을 찾지 못했습니다. IGRIS_REPRO_PYTHON으로 경로를 지정하세요." >&2
    exit 1
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/igris-core-repro.XXXXXX")"
KEEP_WORK_DIR="${IGRIS_REPRO_KEEP:-0}"
cleanup() {
    if [[ "$KEEP_WORK_DIR" == "1" ]]; then
        echo "reproducibility environment kept at: $WORK_DIR"
    else
        rm -rf "$WORK_DIR"
    fi
}
trap cleanup EXIT

VENV_DIR="$WORK_DIR/venv"
env -u PYTHONPATH "$PYTHON_BIN" -m venv "$VENV_DIR"
VENV_PYTHON="$VENV_DIR/bin/python"

env -u PYTHONPATH "$VENV_PYTHON" -m pip install --disable-pip-version-check --no-cache-dir \
    -r "$ROOT/requirements/reproducibility-py312.txt"

SDK_WHEEL="${IGRIS_SDK_WHEEL:-$ROOT/vendor/igris_c_sdk-2.1.0.post1-cp312-cp312-linux_x86_64.whl}"
env -u PYTHONPATH IGRIS_PYTHON="$VENV_PYTHON" IGRIS_SDK_WHEEL="$SDK_WHEEL" \
    "$ROOT/scripts/bootstrap.sh"

(
    cd "$ROOT"
    env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
        "$VENV_PYTHON" -m pytest -q tests
)

env -u PYTHONPATH "$VENV_PYTHON" - <<'PY'
import importlib.metadata
import sys

import igris_c_sdk
import igris_core
import numpy
import websockets

assert sys.version_info[:2] == (3, 12), sys.version
print("python", sys.version.split()[0])
print("numpy", numpy.__version__)
print("websockets", websockets.__version__)
print("igris_c_sdk", importlib.metadata.version("igris_c_sdk"))
print("igris_core", importlib.metadata.version("igris-core"))
print("sdk module", igris_c_sdk.__file__)
print("core module", igris_core.__file__)
PY

echo "reproducibility check: PASS"
