#!/usr/bin/env bash
# Real process/port regression checks; never contacts or restarts a Quest.
set -euo pipefail

script="$(cd "$(dirname "$0")" && pwd)/connect_quest_usb.sh"
scratch="$(mktemp -d "${TMPDIR:-/tmp}/quest-usb-test.XXXXXX")"
test_pids=()
cleanup() {
    for pid in "${test_pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    rm -rf "$scratch"
}
trap cleanup EXIT
mkdir "$scratch/bin"
cat > "$scratch/bin/adb" <<'STUB'
#!/usr/bin/env bash
[[ "$*" != *get-state* ]] || printf 'device\n'
exit 0
STUB
cat > "$scratch/bin/npx" <<'STUB'
#!/usr/bin/env bash
[[ "$*" != *'shell echo device'* ]] || printf 'device\n'
exit 0
STUB
cat > "$scratch/bin/nc" <<'STUB'
#!/usr/bin/env bash
exit "${TEST_NC_EXIT:-0}"
STUB
cat > "$scratch/bin/networksetup" <<'STUB'
#!/usr/bin/env bash
printf 'Hardware Port: Wi-Fi\nDevice: lo0\n'
STUB
cat > "$scratch/bin/ipconfig" <<'STUB'
#!/usr/bin/env bash
if [[ "$*" == 'getifaddr lo0' ]]; then
    [[ "${TEST_WIFI_CONNECTED:-1}" == 1 ]] || exit 1
    printf '127.0.0.1\n'
    exit 0
fi
exec /usr/sbin/ipconfig "$@"
STUB
chmod +x "$scratch/bin/adb" "$scratch/bin/npx" "$scratch/bin/nc" \
    "$scratch/bin/networksetup" "$scratch/bin/ipconfig"
export PATH="$scratch/bin:$PATH"

port=$((20000 + RANDOM))
while lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; do
    port=$((20000 + RANDOM))
done
export MAC_TRACKER_PORT="$port"

await_ready() {
    local pid="$1" log="$2" attempt
    for ((attempt = 0; attempt < 100; attempt++)); do
        if grep -q 'Connection setup complete' "$log"; then
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            cat "$log" >&2
            return 1
        fi
        sleep 0.05
    done
    cat "$log" >&2
    return 1
}

WINDOWS_HOST=192.0.2.10 bash "$script" > "$scratch/first.log" 2>&1 &
first=$!
test_pids+=("$first")
await_ready "$first" "$scratch/first.log"

second="$first"
for mode in wifi wifi auto; do
    first="$second"
    arguments=("$script")
    [[ "$mode" != wifi ]] || arguments+=(--wifi)
    WINDOWS_HOST=192.0.2.20 bash "${arguments[@]}" > "$scratch/restart.log" 2>&1 &
    second=$!
    test_pids+=("$second")
    await_ready "$second" "$scratch/restart.log"
    if kill -0 "$first" 2>/dev/null; then
        printf 'FAIL: previous helper is still running after %s restart.\n' "$mode" >&2
        exit 1
    fi
    new_listener="$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN)"
    [[ "$(ps -p "$new_listener" -o ppid= | tr -d ' ')" == "$second" ]]
done
printf 'PASS: auto/Wi-Fi transitions replace the previous helper and own the listening port.\n'

if TEST_NC_EXIT=1 WINDOWS_HOST=192.0.2.30 bash "$script" > "$scratch/failed.log" 2>&1; then
    printf 'FAIL: unreachable new target was accepted.\n' >&2
    exit 1
fi
kill -0 "$second"
[[ "$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN)" == "$new_listener" ]]
printf 'PASS: an unreachable new target leaves the current relay running.\n'
if TEST_WIFI_CONNECTED=0 WINDOWS_HOST=192.0.2.20 bash "$script" --wifi > "$scratch/no-wifi.log" 2>&1; then
    printf 'FAIL: Wi-Fi mode accepted a disconnected Wi-Fi interface.\n' >&2
    exit 1
fi
kill -0 "$second"
[[ "$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN)" == "$new_listener" ]]
printf 'PASS: disconnected Wi-Fi leaves the current relay running.\n'
kill -TERM "$second"
wait "$second" || true

socat "TCP4-LISTEN:$port,bind=127.0.0.1,reuseaddr,fork" - > "$scratch/foreign.log" 2>&1 &
foreign=$!
test_pids+=("$foreign")
for ((attempt = 0; attempt < 100; attempt++)); do
    if lsof -nP -a -p "$foreign" -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
        break
    fi
    sleep 0.05
done
if WINDOWS_HOST=192.0.2.40 bash "$script" > "$scratch/foreign-attempt.log" 2>&1; then
    printf 'FAIL: an unrelated listener was replaced.\n' >&2
    exit 1
fi
kill -0 "$foreign"
[[ "$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN)" == "$foreign" ]]
printf 'PASS: an unrelated listener is preserved.\n'
kill -TERM "$foreign"
wait "$foreign" || true

socat -d -d "TCP4-LISTEN:$port,bind=127.0.0.1,reuseaddr,fork" TCP4:192.0.2.10:5555 > "$scratch/manual.log" 2>&1 &
manual=$!
test_pids+=("$manual")
for ((attempt = 0; attempt < 100; attempt++)); do
    if lsof -nP -a -p "$manual" -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
        break
    fi
    sleep 0.05
done
WINDOWS_HOST=192.0.2.20 bash "$script" > "$scratch/manual-restart.log" 2>&1 &
replacement=$!
test_pids+=("$replacement")
await_ready "$replacement" "$scratch/manual-restart.log"
if kill -0 "$manual" 2>/dev/null; then
    printf 'FAIL: manual relay is still running after replacement.\n' >&2
    exit 1
fi
printf 'PASS: a matching manual relay is replaced.\n'
