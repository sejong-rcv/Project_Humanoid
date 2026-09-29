#!/usr/bin/env bash
set -euo pipefail
tool_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tool_python="${PORT_VISUALIZER_PYTHON:-$tool_dir/lerobot/.venv/bin/python}"
# Old python-build-standalone embeds Tk/X11 and aborts when rendering even a Label.
# Reuse an installed ABI-compatible interpreter; do not replace the LeRobot venv.
if "$tool_python" -c 'import _tkinter; raise SystemExit(hasattr(_tkinter, "__file__"))'; then
  gui_python="$HOME/miniconda3/envs/lerobot/bin/python"
  if [[ ! -x "$gui_python" ]] || [[ "$("$tool_python" -c 'import sys; print(sys.version_info[:2])')" != \
       "$("$gui_python" -c 'import sys; print(sys.version_info[:2])')" ]]; then
    echo 'This Python bundles broken static Tk. Set PORT_VISUALIZER_PYTHON to a working Python with LeRobot dependencies.' >&2
    exit 1
  fi
  tool_packages="$("$tool_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  export PYTHONPATH="$tool_dir/lerobot/src:$tool_packages${PYTHONPATH:+:$PYTHONPATH}"
  tool_python="$gui_python"
fi
tool_script=port_visualizer.py
if [[ "${1:-}" == --self-test ]]; then
  tool_script=test_port_visualizer.py
  shift
fi
exec "$tool_python" "$tool_dir/lerobot/examples/igris/$tool_script" "$@"
