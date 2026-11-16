#!/usr/bin/env bash
set -euo pipefail
tool_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime_lerobot="${IGRIS_RUNTIME_LEROBOT:-$tool_dir/lerobot}"
tool_script=port_visualizer.py
desktop=false
ros2=true
if [[ "${1:-}" == --self-test ]]; then
  tool_script=test_port_visualizer_web.py
  ros2=false
  shift
elif [[ "${1:-}" == --self-test-desktop ]]; then
  tool_script=test_port_visualizer.py
  desktop=true
  ros2=false
  shift
fi
for argument in "$@"; do
  if [[ "$argument" == --desktop || "$argument" == usb || "$argument" == --transport=usb ]]; then
    desktop=true
  fi
  if [[ "$argument" == --demo || "$argument" == usb || "$argument" == --transport=usb ]]; then
    ros2=false
  fi
done
if "$ros2" && ! "$desktop" && [[ -z "${PORT_VISUALIZER_PYTHON:-}" ]]; then
  exec bash "$tool_dir/lerobot/examples/igris/port_visualizer.sh" "$@"
fi
if "$ros2" && [[ -z "${PORT_VISUALIZER_PYTHON:-}" && -x "$runtime_lerobot/../ros2/.pixi/envs/default/bin/python" ]]; then
  exec bash "$runtime_lerobot/../ros2/run.sh" bash -c '
    export PYTHONPATH="$1/lerobot/src:$PYTHONPATH"
    exec python "$1/lerobot/examples/igris/$2" "${@:3}"
  ' bash "$tool_dir" "$tool_script" "$@"
fi
tool_python="${PORT_VISUALIZER_PYTHON:-$runtime_lerobot/.venv/bin/python}"
export PYTHONPATH="$tool_dir/lerobot/src${PYTHONPATH:+:$PYTHONPATH}"
# Old python-build-standalone embeds Tk/X11 and aborts when rendering even a Label.
# Reuse an installed ABI-compatible interpreter; do not replace the LeRobot venv.
if "$desktop" && "$tool_python" -c 'import _tkinter; raise SystemExit(hasattr(_tkinter, "__file__"))'; then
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
exec "$tool_python" "$tool_dir/lerobot/examples/igris/$tool_script" "$@"
