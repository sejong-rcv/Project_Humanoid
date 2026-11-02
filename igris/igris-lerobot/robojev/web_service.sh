#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$source_dir/../../.." && pwd)
runtime_dir=${ROBOJEV_RUNTIME_DIR:-$project_root/.local/robojev}
web_port=${ROBOJEV_WEB_PORT:-7860}
unit=robojev-web
evaluation_environment=()
if [[ -n "${ROBOJEV_EVALUATION_DIR:-}" ]]; then
  evaluation_environment=("--setenv=ROBOJEV_EVALUATION_DIR=$ROBOJEV_EVALUATION_DIR")
fi

wait_ready() {
  "$runtime_dir/venv/bin/python" - "$web_port" <<'PY'
import sys, time, urllib.error, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/api/status"
deadline = time.monotonic() + 25
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            if response.status == 200:
                print(f"Web UI ready: http://127.0.0.1:{sys.argv[1]}")
                break
    except (urllib.error.URLError, TimeoutError):
        pass
    time.sleep(0.25)
else:
    sys.exit("Web startup did not finish; inspect web_service.sh logs.")
PY
}

case "${1:-status}" in
  start)
    mkdir -p "$runtime_dir/logs" "$runtime_dir/web"
    if systemctl --user is-active --quiet "$unit.service"; then
      echo "RoboJev web service is already running."
      wait_ready
      exit 0
    fi
    systemctl --user reset-failed "$unit.service" 2>/dev/null || true
    systemd-run --user --unit="$unit" --collect \
      --description="RoboJev evaluation web UI" \
      --working-directory="$source_dir" \
      --setenv="ROBOJEV_RUNTIME_DIR=$runtime_dir" \
      --setenv="ROBOJEV_MODEL_ENDPOINT=${ROBOJEV_MODEL_ENDPOINT:-http://127.0.0.1:8000}" \
      --setenv="ROBOJEV_WEB_TAILSCALE=${ROBOJEV_WEB_TAILSCALE:-1}" \
      "${evaluation_environment[@]}" \
      --property="Restart=on-failure" --property="RestartSec=3" \
      --property="StandardOutput=append:$runtime_dir/logs/web.log" \
      --property="StandardError=append:$runtime_dir/logs/web.log" \
      /usr/bin/env -u PYTHONHOME -u PYTHONPATH "$runtime_dir/venv/bin/python" \
      "$source_dir/web_serve.py" --port "$web_port"
    wait_ready
    ;;
  stop) systemctl --user stop "$unit.service" ;;
  status)
    systemctl --user status "$unit.service" --no-pager
    echo "Tailscale address: $(tailscale ip -4)"
    ;;
  logs) tail -n 80 "$runtime_dir/logs/web.log" ;;
  *) echo "Usage: bash web_service.sh {start|status|logs|stop}" >&2; exit 2 ;;
esac
