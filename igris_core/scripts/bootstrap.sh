#!/usr/bin/env bash
set -euo pipefail

# Install the checked-in SDK wheel and this package into an existing
# Python 3.12 environment. The script intentionally performs no network
# access: the SDK artifact is part of this repository.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_WHEEL="${IGRIS_SDK_WHEEL:-$ROOT/vendor/igris_c_sdk-2.1.0.post1-cp312-cp312-linux_x86_64.whl}"

if [[ -n "${IGRIS_PYTHON:-}" ]]; then
    PYTHON_BIN="$IGRIS_PYTHON"
elif command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.12)"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
else
    echo "Python 3.12을 찾지 못했습니다. IGRIS_PYTHON으로 제조사 환경의 python 경로를 지정하세요." >&2
    exit 1
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "실행할 수 없는 Python 경로입니다: $PYTHON_BIN" >&2
    exit 1
fi
if [[ ! -f "$SDK_WHEEL" ]]; then
    echo "SDK wheel을 찾지 못했습니다: $SDK_WHEEL" >&2
    exit 1
fi

python_version="$($PYTHON_BIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "$python_version" != "3.12" ]]; then
    echo "현재 저장소의 SDK wheel은 Python 3.12 환경이 필요합니다 (현재 $python_version)." >&2
    exit 1
fi

expected_hash="$(awk 'NF {print $1; exit}' "$ROOT/vendor/SHA256SUMS")"
actual_hash="$(sha256sum "$SDK_WHEEL" | awk '{print $1}')"
if [[ -z "$expected_hash" || "$actual_hash" != "$expected_hash" ]]; then
    echo "SDK wheel SHA256 검증 실패: $SDK_WHEEL" >&2
    exit 1
fi

"$PYTHON_BIN" -m pip install --no-index --no-deps --force-reinstall "$SDK_WHEEL"
"$PYTHON_BIN" -m pip install --no-index --no-deps --no-build-isolation -e "$ROOT"

(
cd "$ROOT"
PYTHONPATH="$ROOT/igris_core${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" - <<'PY'
import importlib.metadata
import igris_c_sdk
import igris_core

print("igris_c_sdk", importlib.metadata.version("igris_c_sdk"))
print("igris_core", importlib.metadata.version("igris-core"))
print("sdk module", igris_c_sdk.__file__)
print("core module", igris_core.__file__)
PY
)
