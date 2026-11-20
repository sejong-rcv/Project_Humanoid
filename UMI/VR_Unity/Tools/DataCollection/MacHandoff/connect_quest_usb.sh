#!/usr/bin/env bash
set -euo pipefail

tool_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HZDB_BIN="${HZDB_BIN:-$tool_dir/.quest-tools/node_modules/.bin/hzdb}"
WINDOWS_HOST="${WINDOWS_HOST:-192.168.0.65}"
QUEST_SERIAL="${QUEST_SERIAL:-2G0YC5ZH2D01TD}"
MAC_TRACKER_PORT="${MAC_TRACKER_PORT:-5555}"
TRACKER_PORT=5555
TRAJECTORY_PORT=5557
ACTIVITY=com.samples.passthroughcamera/com.unity3d.player.UnityPlayerGameActivity

use_wifi=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --wifi) use_wifi=1 ;;
        --help|-h)
            printf '%s\n' \
                "Usage: bash $0 [--wifi]" \
                "--wifi: use Mac Wi-Fi for Windows traffic, even with Ethernet connected." \
                "        Set WINDOWS_HOST to the Windows Wi-Fi IPv4 address on the same network." \
                "Optional environment: WINDOWS_HOST=$WINDOWS_HOST QUEST_SERIAL=$QUEST_SERIAL MAC_TRACKER_PORT=$MAC_TRACKER_PORT" \
                "Relays Windows VIVE data to Quest over USB and forwards Quest trajectories to Mac." \
                "Checks the new Windows address, then replaces the previous matching relay." \
                "Restarts the app in USB mode. Keep this terminal open; Ctrl+C disconnects." \
                "Saved calibration files are preserved; the current in-app session restarts."
            exit 0
            ;;
        *) printf 'Unknown argument: %s. Use --help.\n' "$1" >&2; exit 2 ;;
    esac
    shift
done

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ "$MAC_TRACKER_PORT" =~ ^[0-9]{1,5}$ ]] || fail "MAC_TRACKER_PORT must be a port number."
MAC_TRACKER_PORT="$((10#$MAC_TRACKER_PORT))"
((MAC_TRACKER_PORT >= 1 && MAC_TRACKER_PORT <= 65535)) || fail "MAC_TRACKER_PORT must be between 1 and 65535."

for dependency in socat nc lsof awk pkill ps ifconfig ipconfig route; do
    command -v "$dependency" >/dev/null 2>&1 || fail "Missing command: $dependency"
done
[[ -x "$HZDB_BIN" ]] || fail "Missing hzdb. Run: bash umi_macos.sh setup"

quest() { "$HZDB_BIN" --device "$QUEST_SERIAL" adb "$@"; }

windows_bind_ip=
windows_interface=
connect_options=(-z -v -G 3)
remote="TCP4:$WINDOWS_HOST:$TRACKER_PORT"
route_options=(-n get)
connection_hint="Check the Ethernet subnet, Windows publisher and firewall."
if [[ "$use_wifi" == 1 ]]; then
    command -v networksetup >/dev/null 2>&1 || fail "Missing command: networksetup"
    windows_interface="$(networksetup -listallhardwareports | awk '
        /Hardware Port: (Wi-Fi|AirPort)$/ {wifi=1; next}
        wifi && /Device:/ {print $2; exit}')"
    [[ -n "$windows_interface" ]] || fail "No Mac Wi-Fi interface found. The current relay was not stopped."
    windows_bind_ip="$(ipconfig getifaddr "$windows_interface" 2>/dev/null)" || windows_bind_ip=
    [[ -n "$windows_bind_ip" ]] || fail "Wi-Fi $windows_interface has no IPv4 address. Connect to Wi-Fi first. The current relay was not stopped."
    interface_index="$(ifconfig -v "$windows_interface" | awk '
        NR == 1 {for (i=1; i<NF; i++) if ($i == "index") {print $(i+1); exit}}')"
    [[ "$interface_index" =~ ^[1-9][0-9]*$ ]] || fail "Cannot find the Wi-Fi interface index. The current relay was not stopped."
    connect_options+=(-b "$windows_interface")
    # Darwin IPPROTO_IP=0, IP_BOUND_IF=25; set before bind/connect, using a native int.
    remote+=",setsockopt-socket=0:25:i$interface_index"
    route_options+=(-ifscope "$windows_interface")
    connection_hint="Use the Windows Wi-Fi IPv4 address and connect both computers to the same Wi-Fi. Check the Windows publisher and firewall."
    printf 'Windows transport: Wi-Fi only (Quest remains on USB).\n'
else
    # Preserve directly connected Ethernet access with Wi-Fi preferred for internet.
    for interface in $(ifconfig -l); do
        [[ "$interface" == en* ]] || continue
        candidate_ip="$(ipconfig getifaddr "$interface" 2>/dev/null)" || continue
        if route -n get -ifscope "$interface" "$WINDOWS_HOST" 2>/dev/null |
            awk '/flags:/ && !/GATEWAY/ {direct=1} END {exit !direct}'; then
            windows_bind_ip="$candidate_ip"
            windows_interface="$interface"
            break
        fi
    done
fi
printf 'Checking Windows %s:%s\n' "$WINDOWS_HOST" "$TRACKER_PORT"
if [[ -n "$windows_bind_ip" ]]; then
    printf 'Local network source: %s (%s)\n' "$windows_bind_ip" "$windows_interface"
    ifconfig "$windows_interface" | awk '/media:|status:/'
    connect_options+=(-s "$windows_bind_ip")
    remote+=",bind=$windows_bind_ip"
else
    printf 'No directly connected IPv4 subnet found; using the system route.\n'
fi
route "${route_options[@]}" "$WINDOWS_HOST" 2>/dev/null | awk '/gateway:|interface:/' || true
windows_reachable=0
for attempt in 1 2 3; do
    if nc "${connect_options[@]}" "$WINDOWS_HOST" "$TRACKER_PORT"; then
        windows_reachable=1
        break
    fi
    printf 'Windows TCP check failed (%s/3).\n' "$attempt" >&2
done
if [[ "$windows_reachable" != 1 ]]; then
    fail "Cannot reach Windows $WINDOWS_HOST:$TRACKER_PORT. $connection_hint The current relay was not stopped."
fi
remote+=",connect-timeout=3"
printf 'Checking Quest USB device %s (installed hzdb; no npm downloads)\n' "$QUEST_SERIAL"
[[ "$(quest shell echo device)" == device ]] || fail "Quest $QUEST_SERIAL is not ready. Check USB authorization."

old_listeners="$(lsof -nP -t -iTCP:"$MAC_TRACKER_PORT" -sTCP:LISTEN || true)"
for old_pid in $old_listeners; do
    old_command="$(ps -ww -p "$old_pid" -o command=)" || continue
    read -r old_executable old_arguments <<< "$old_command"
    old_remote="${old_arguments##* }"
    old_destination="${old_remote%%,*}"
    if [[ "${old_executable##*/}" != socat ||
          "$old_arguments" != *"TCP4-LISTEN:$MAC_TRACKER_PORT,bind=127.0.0.1,reuseaddr,fork "* ||
          "$old_destination" != TCP4:*":$TRACKER_PORT" ]]; then
        fail "Mac port $MAC_TRACKER_PORT belongs to another program (PID $old_pid): $old_command"
    fi
    old_parent="$(ps -p "$old_pid" -o ppid= | awk '{print $1}')"
    parent_command="$(ps -ww -p "$old_parent" -o command=)" || parent_command=
    printf 'Replacing previous relay (PID %s): %s\n' "$old_pid" "$old_command"
    case "$parent_command " in
        "bash connect_quest_usb.sh "*|*/bash\ connect_quest_usb.sh\ *|bash\ */connect_quest_usb.sh\ *|*/bash\ */connect_quest_usb.sh\ *)
            # Wait for the old helper's EXIT trap before recreating USB mappings.
            old_owner="$old_parent"
            kill -TERM "$old_owner"
            ;;
        *)
            old_owner="$old_pid"
            pkill -TERM -P "$old_pid" 2>/dev/null || true
            kill -TERM "$old_pid"
            ;;
    esac
    for ((attempt = 0; attempt < 50; attempt++)); do
        kill -0 "$old_owner" 2>/dev/null || break
        sleep 0.1
    done
    if kill -0 "$old_owner" 2>/dev/null; then
        fail "Previous relay did not finish shutting down (PID $old_owner)."
    fi
done
if lsof -nP -iTCP:"$MAC_TRACKER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    fail "Mac port $MAC_TRACKER_PORT is still occupied."
fi

relay_pid=
cleanup() {
    trap - EXIT INT TERM
    if [[ -n "$relay_pid" ]]; then
        pkill -TERM -P "$relay_pid" 2>/dev/null || true
        kill "$relay_pid" 2>/dev/null || true
        wait "$relay_pid" 2>/dev/null || true
    fi
    printf '\nUSB relay stopped. USB port mappings and saved calibrations were preserved.\n'
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf '[1/4] Windows %s:%s -> Mac localhost:%s\n' "$WINDOWS_HOST" "$TRACKER_PORT" "$MAC_TRACKER_PORT"
socat -d -d "TCP4-LISTEN:$MAC_TRACKER_PORT,bind=127.0.0.1,reuseaddr,fork" \
    "$remote" &
relay_pid=$!
ready=0
for ((attempt = 0; attempt < 30; attempt++)); do
    kill -0 "$relay_pid" 2>/dev/null || fail "The relay exited before opening port $MAC_TRACKER_PORT."
    if lsof -nP -a -p "$relay_pid" -iTCP:"$MAC_TRACKER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 0.1
done
[[ "$ready" == 1 ]] || fail "The relay did not open port $MAC_TRACKER_PORT."

printf '[2/4] Quest localhost:5555 -> Mac localhost:%s (USB reverse)\n' "$MAC_TRACKER_PORT"
quest reverse "tcp:$TRACKER_PORT" "tcp:$MAC_TRACKER_PORT"

printf '[3/4] Mac localhost:5557 -> Quest:5557 (trajectory forward)\n'
quest forward "tcp:$TRAJECTORY_PORT" "tcp:$TRAJECTORY_PORT"

printf '[4/4] Restarting the Quest app in USB mode\n'
quest shell -- am start -S -W -n "$ACTIVITY" --ez vive_tracker_usb true
printf '\nConnection setup complete. Open a calibration scene and check VIVE LIVE.\n'
printf 'Trajectory receiver address on Mac: tcp://127.0.0.1:5557\n'
printf 'Keep this terminal open. Press Ctrl+C to stop.\n'
wait "$relay_pid"
fail "The relay stopped unexpectedly."
