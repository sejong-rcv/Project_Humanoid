#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
IGRIS=$(dirname -- "$HERE")
CORE=$(dirname -- "$IGRIS")/igris-core/igris_core
PROJECT=$(dirname -- "$IGRIS")
IMAGE=igris-real-client:core-0.3.0
REPLAY_IMAGE=igris-real-client:replay-0.3.0
MODE=${1:-help}
if (($#)); then shift; fi
export ROBOT_NAMESPACE=${ROBOT_NAMESPACE-igris_c_IG17}
export ROBOT_DOMAIN_ID=${ROBOT_DOMAIN_ID-0}
IK_PYTHON=${IK_PYTHON:-/home/rcv/workspace/curobo/.venv/bin/python}
export PYTHONPATH="$PROJECT:$IGRIS/igris_curobo/src:$CORE${PYTHONPATH:+:$PYTHONPATH}"
case "$MODE" in
  build) exec docker build -t "$IMAGE" "$HERE" ;;
  build-replay) exec docker build -f "$HERE/Dockerfile.replay" -t "$REPLAY_IMAGE" "$HERE" ;;
  help)
    cat <<'HELP'
./run.sh build
./run.sh build-replay
ROBOT_NIC=<physical NIC> ./run.sh probe [--seconds 15]
ROBOT_NIC=<physical NIC> ./run.sh bridge
ROBOT_NIC=<physical NIC> ./run.sh sdk [vendor client arguments]
ROBOT_NIC=<physical NIC> ./run.sh gui
./run.sh vr --address <VR publisher PC IP> --port 5557
./run.sh chunk <pose_chunk.npz> [--execute]
./run.sh replay-q <recorded_cmd_q.npz> [--gains-config <gains.toml>] [--approach] [--execute]
./run.sh replay-motion <motion_100hz.npz> [--approach] [--execute]
ROBOT_NIC=<physical NIC> ./run.sh bridge --command-hz 100  # replay-motion transport
Defaults: igris_c_IG17, domain 0, localhost state 5660 / command 5661.
probe only subscribes. bridge waits for fresh WALK_LOW + a valid command.
sdk is the vendor interactive service client; it can change power/modes.
gui opens the vendor native DDS GUI with command publishing initially stopped.
vr defaults to HL-IK arms + HMD waist yaw, with the existing two-grip clutch.
Use --ik-backend curobo for the previous solver. chunk plans only unless --execute is given.
replay-q checks the recorded command file only unless --execute is given.
replay-q uses the isolated CPU image; keep input files inside Project_Humanoid.
Replay output must be inside Project_Humanoid/outputs or REPLAY_LOG_ROOT (default ~/igris_real_logs).
For the local Vuer publisher, use --address 127.0.0.1 (not the headset IP).
Set ROBOT_NAMESPACE / ROBOT_DOMAIN_ID to match the robot, ROBOT_NIC to reach it.
HELP
    exit 0 ;;
  vr)
    for option in "$@"; do
      [[ "$option" != --sim ]] || { echo 'The real client rejects --sim gains/behavior' >&2; exit 2; }
    done
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec "$IK_PYTHON" -c 'from igris_ik.cli import vr_teleop; vr_teleop()' \
      --state tcp://127.0.0.1:5660 --cmd tcp://127.0.0.1:5661 "$@" ;;
  chunk)
    exec "$IK_PYTHON" "$HERE/action_chunk.py" \
      --state tcp://127.0.0.1:5660 --cmd tcp://127.0.0.1:5661 \
      --namespace "$ROBOT_NAMESPACE" "$@" ;;
  replay-q|replay-motion)
    REPLAY_SCRIPT=replay_q.py
    [[ "$MODE" != replay-motion ]] || REPLAY_SCRIPT=replay_motion.py
    REPLAY_LOG_ROOT=${REPLAY_LOG_ROOT:-$HOME/igris_real_logs}
    mkdir -p "$REPLAY_LOG_ROOT" "$PROJECT/outputs"
    REPLAY_LOG_ROOT=$(realpath -- "$REPLAY_LOG_ROOT")
    docker image inspect "$REPLAY_IMAGE" >/dev/null 2>&1 || {
      echo 'Replay image missing. Run ./run.sh build-replay first.' >&2; exit 2;
    }
    exec docker run --rm --init --network host --read-only --tmpfs /tmp \
      --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
      --workdir "$PWD" -e PYTHONDONTWRITEBYTECODE=1 \
      -e PYTHONPATH="$IGRIS/igris_curobo/src:$CORE" \
      -v "$PROJECT:$PROJECT:ro" -v "$PROJECT/outputs:$PROJECT/outputs" \
      -v "$REPLAY_LOG_ROOT:$REPLAY_LOG_ROOT" \
      "$REPLAY_IMAGE" -X faulthandler "$HERE/$REPLAY_SCRIPT" \
      --state tcp://127.0.0.1:5660 --cmd tcp://127.0.0.1:5661 \
      --namespace "$ROBOT_NAMESPACE" \
      --output "$REPLAY_LOG_ROOT/$(date +%Y%m%d_%H%M%S)_${MODE//-/_}" "$@" ;;
  probe|bridge|sdk|gui) ;;
  *) echo "Unknown command: $MODE" >&2; exit 2 ;;
esac
: "${ROBOT_NIC:?Set ROBOT_NIC to the physical interface connected to IG17}"
[[ "$ROBOT_NIC" =~ ^[a-zA-Z0-9_.:-]+$ && -d /sys/class/net/"$ROBOT_NIC" ]] || {
  echo "Invalid or absent NIC: $ROBOT_NIC" >&2; exit 2;
}
[[ "$ROBOT_NAMESPACE" =~ ^igris_c_[a-zA-Z0-9_]+$ && "$ROBOT_DOMAIN_ID" =~ ^[0-9]{1,3}$ ]] || {
  echo 'Expected igris_c_<suffix> and an integer DDS domain' >&2; exit 2;
}
ROBOT_DOMAIN_ID=$((10#$ROBOT_DOMAIN_ID))
((ROBOT_DOMAIN_ID <= 232 && ROBOT_DOMAIN_ID != 1)) || {
  echo 'Body domain must be 0..232, excluding camera domain 1' >&2; exit 2;
}
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"$ROBOT_NIC\" autodetermine=\"false\"/></Interfaces></General></Domain></CycloneDDS>"
COMMON=(--rm --init --network host --read-only --tmpfs /tmp --cap-drop ALL
  --security-opt no-new-privileges -e CYCLONEDDS_URI -e PYTHONDONTWRITEBYTECODE=1
  -e PYTHONPATH=/igris-core -e ROS_DOMAIN_ID="$ROBOT_DOMAIN_ID"
  -v "$CORE:/igris-core:ro" -v "$HERE:/client:ro" -v "$IGRIS/igris_curobo:/ik:ro")
case "$MODE" in
  probe) exec docker run "${COMMON[@]}" "$IMAGE" /client/probe.py \
    --namespace "$ROBOT_NAMESPACE" --domain-id "$ROBOT_DOMAIN_ID" "$@" ;;
  bridge) exec docker run "${COMMON[@]}" --name igris-IG17-sdk-bridge "$IMAGE" \
    /ik/tools/sdk_zmq_bridge.py --namespace "$ROBOT_NAMESPACE" --domain-id "$ROBOT_DOMAIN_ID" \
    --command-waist --bind-host 127.0.0.1 --state-port 5660 --cmd-port 5661 "$@" ;;
  sdk) exec docker run -it "${COMMON[@]}" "$IMAGE" \
    /opt/igris_c_sdk_public/python/client.py --namespace "$ROBOT_NAMESPACE" \
    --domain-id "$ROBOT_DOMAIN_ID" "$@" ;;
  gui)
    : "${DISPLAY:?Run gui from the graphical desktop session}"
    GUI_AUTH=${XAUTHORITY:-$HOME/.Xauthority}
    [[ -r "$GUI_AUTH" ]] || { echo "Cannot read Xauthority: $GUI_AUTH" >&2; exit 2; }
    exec docker run "${COMMON[@]}" --name "igris-${ROBOT_NAMESPACE}-gui" \
      --user "$(id -u):$(id -g)" --hostname "$(hostname)" --workdir /tmp \
      -e DISPLAY -e XAUTHORITY=/tmp/gui.Xauthority -e LIBGL_ALWAYS_SOFTWARE=1 -e XDG_CACHE_HOME=/tmp/cache \
      -v /tmp/.X11-unix:/tmp/.X11-unix:ro -v "$GUI_AUTH:/tmp/gui.Xauthority:ro" \
      --entrypoint /opt/igris_c_sdk_public/cyclonedds/build/cyclonedds_gui_client \
      "$IMAGE" "$ROBOT_DOMAIN_ID" "$ROBOT_NAMESPACE" ;;
esac
