#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
simctl_bin="${SIMCTL_BIN:-${script_dir}/simctl}"

if [[ $# -ne 1 || -z "$1" ]]; then
    echo "Usage: $0 <TOW3_IP>" >&2
    exit 2
fi

tow3_ip="$1"
relay_pid=""
pyroki_pid=""

cleanup() {
    status=$?
    trap - EXIT

    if [[ -n "$relay_pid" ]]; then
        kill -TERM "$relay_pid" 2>/dev/null || true
        wait "$relay_pid" 2>/dev/null || true
    fi
    if [[ -n "$pyroki_pid" ]]; then
        kill -TERM "$pyroki_pid" 2>/dev/null || true
        wait "$pyroki_pid" 2>/dev/null || true
    fi

    "$simctl_bin" down target || true
    "$simctl_bin" down validation || true
    exit "$status"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$simctl_bin" up validation
"$simctl_bin" up target
"$simctl_bin" wait validation
"$simctl_bin" wait target

"$simctl_bin" pyroki-worker &
pyroki_pid=$!
"$simctl_bin" relay dual-sim --tow3-ip "$tow3_ip" &
relay_pid=$!
"$simctl_bin" wait relay
"$simctl_bin" mode target low-walk
wait "$relay_pid"
