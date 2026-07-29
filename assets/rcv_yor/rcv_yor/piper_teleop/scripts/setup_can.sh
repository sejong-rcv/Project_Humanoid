#!/usr/bin/env bash
# Rename + bring up the two Piper CAN buses as can_left / can_right.
# Usage: bash setup_can.sh [LEFT_SRC] [RIGHT_SRC]   (defaults can0 / can1)
#   BITRATE env overrides the bus bitrate (default 1000000).
set -e

LEFT_SRC=${1:-can0}
RIGHT_SRC=${2:-can1}
BITRATE=${BITRATE:-1000000}

echo "[setup] left source  = ${LEFT_SRC}"
echo "[setup] right source = ${RIGHT_SRC}"
echo "[setup] bitrate      = ${BITRATE}"

# Clean old renamed interfaces if they already exist.
if ip link show can_left &>/dev/null; then
    sudo ip link set can_left down || true
    sudo ip link set can_left name "${LEFT_SRC}" || true
fi
if ip link show can_right &>/dev/null; then
    sudo ip link set can_right down || true
    sudo ip link set can_right name "${RIGHT_SRC}" || true
fi

bring_up() {
    local src=$1 name=$2
    if ! ip link show "${src}" &>/dev/null; then
        echo "[error] ${src} does not exist"
        ip -br link | grep -E "can|slcan" || true
        exit 1
    fi
    sudo ip link set "${src}" down || true
    sudo ip link set "${src}" name "${name}"
    sudo ip link set "${name}" type can bitrate "${BITRATE}"
    sudo ip link set "${name}" up
    sudo ip link set "${name}" txqueuelen 1000
}

bring_up "${LEFT_SRC}" can_left
bring_up "${RIGHT_SRC}" can_right

echo "[setup] done"
ip -br link | grep -E "can_left|can_right"
