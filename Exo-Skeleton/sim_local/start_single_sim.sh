#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
simctl_bin="${SIMCTL_BIN:-${script_dir}/simctl}"

if [[ "${1:-}" == "--mock-tow3" ]]; then
    shift
    export PYTHONPATH="${script_dir}/tow3_relay/src${PYTHONPATH:+:${PYTHONPATH}}"
    exec python3 -m tow3_relay.mock_stack --config "${script_dir}/relay.yaml" "$@"
fi

if [[ $# -ne 1 || -z "$1" ]]; then
    echo "Usage: $0 <TOW3_IP> | --mock-tow3" >&2
    exit 2
fi

tow3_ip="$1"
relay_pid=""
gui_watch_pid=""

cleanup() {
    status=$?
    trap - EXIT

    if [[ -n "$relay_pid" ]]; then
        kill -TERM -- "-$relay_pid" 2>/dev/null || true
        wait "$relay_pid" 2>/dev/null || true
    fi
    if [[ -n "$gui_watch_pid" ]]; then
        kill -TERM "$gui_watch_pid" 2>/dev/null || true
        wait "$gui_watch_pid" 2>/dev/null || true
    fi
    "$simctl_bin" down target || true
    "$simctl_bin" down validation || true
    exit "$status"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$simctl_bin" up target --tow3-ip "$tow3_ip"
"$simctl_bin" wait target
"$simctl_bin" mode target low-walk

"$simctl_bin" runtime-up --tow3-ip "$tow3_ip"
"$simctl_bin" pyroki-up
"$simctl_bin" wait pyroki

setsid "$simctl_bin" relay relay --tow3-ip "$tow3_ip" &
relay_pid=$!
"$simctl_bin" watch-gui &
gui_watch_pid=$!
wait -n "$relay_pid" "$gui_watch_pid"
