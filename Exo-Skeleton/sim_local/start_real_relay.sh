#!/usr/bin/env bash
set -Eeuo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -ne 1 ]]; then
    echo "Usage: bash $0 <TOW3_IP>" >&2
    exit 2
fi
control=("${script_dir}/simctl" --config "${script_dir}/relay-real.yaml")
relay_pid=""
cleanup() {
    status=$?
    trap - EXIT
    if [[ -n "$relay_pid" ]]; then
        kill -TERM -- "-$relay_pid" 2>/dev/null || true
    fi
    "${control[@]}" down validation || true
    if [[ -n "$relay_pid" ]]; then wait "$relay_pid" 2>/dev/null || true; fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "REAL ROBOT: Domain 0 / igris_c_IG17. Relays live LowCmd; robot mode is not changed by this launcher."
"${control[@]}" runtime-up --tow3-ip "$1"
"${control[@]}" pyroki-up
"${control[@]}" wait pyroki
setsid "${control[@]}" relay relay --hardware-target --tow3-ip "$1" &
relay_pid=$!
wait "$relay_pid"
