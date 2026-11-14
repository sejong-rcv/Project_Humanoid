#!/usr/bin/env bash
# Run on the NUC host terminal. Restart only the authorized five-sensor stack,
# then measure ROS reception on the 4090. Remote project files are not modified.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
bash run_sensors.sh --check
ssh -o BatchMode=yes rcv4090 'true'
output_dir="$(mktemp -d "${project_dir}/validation/dds_mtu_live_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
started_ns="$(date +%s%N)"
printf 'Restarting five-sensors.service with the new sender transport...\n'
systemctl --user restart five-sensors.service

# Both reports must belong to this restart, not a cached file from an old process.
/usr/bin/python3 - "$project_dir" "$started_ns" <<'PY'
import json, sys, time
from pathlib import Path
root, started = Path(sys.argv[1]), int(sys.argv[2])
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    try:
        capture = json.loads((root / 'sensor_capture.json').read_text())
        timing = json.loads((root / 'sensor_timing.json').read_text())
        if (min(capture['generated_at_unix_ns'], timing['generated_at_unix_ns']) > started
                and not timing['missing_fresh_sources'] and timing['matching']['bundles'] >= 10):
            print('Fresh five-sensor bundles confirmed on sender.', flush=True)
            break
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(1)
else:
    raise SystemExit('Sender did not become ready in 60 seconds. Check journalctl --user -u five-sensors.service -n 40')
PY

remote_dir="$(ssh -o BatchMode=yes rcv4090 'mktemp -d /tmp/tactile-probe-XXXXXXXX')"
if [[ ! "$remote_dir" =~ ^/tmp/tactile-probe-[a-zA-Z0-9]+$ ]]; then
    printf 'Unexpected remote temporary directory: %s\n' "$remote_dir" >&2
    exit 1
fi
scp -o BatchMode=yes ros2_sensor_probe.py collect_rcv4090_debug.py "rcv4090:${remote_dir}/"
printf 'Measuring all native sensor subscriptions for 60 seconds; logs will stop automatically.\n'
set +e
ssh -o BatchMode=yes rcv4090 bash -s -- "$remote_dir" <<'REMOTE' | tee "${output_dir}/probe.log"
set -euo pipefail
probe_dir="$1"
probe_pid=''
trap 'if [[ -n "$probe_pid" ]]; then kill "$probe_pid" 2>/dev/null || true; wait "$probe_pid" 2>/dev/null || true; fi' EXIT
bash /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/ros2/run.sh python \
    "$probe_dir/ros2_sensor_probe.py" --all-sensors --domain-id 0 --max-age 0.5 \
    --duration 60 --report "$probe_dir/report.json" --jsonl "$probe_dir/windows.jsonl" &
probe_pid=$!
python3 "$probe_dir/collect_rcv4090_debug.py" > "$probe_dir/receiver_debug.json"
wait "$probe_pid"
probe_pid=''
REMOTE
probe_status=${PIPESTATUS[0]}
set -e
# Preserve diagnostic artifacts even when no sensor callbacks were observed.
scp -o BatchMode=yes "rcv4090:${remote_dir}/report.json" \
    "rcv4090:${remote_dir}/windows.jsonl" "rcv4090:${remote_dir}/receiver_debug.json" "$output_dir/"
cp sensor_capture.json sensor_timing.json "$output_dir/"
journalctl --user -u five-sensors.service -n 80 --no-pager > "$output_dir/sender.log"
printf '\nResults: %s\nRemote temporary files: %s\n' "$output_dir" "$remote_dir"
printf 'Probe exit status: %s (0 means every topic had callbacks, not a stability guarantee).\n' "$probe_status"
exit "$probe_status"
