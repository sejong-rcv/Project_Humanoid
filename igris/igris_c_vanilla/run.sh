#!/usr/bin/env bash
# Start the vanilla IGRIS-C sim container in the background.
#   ./run.sh          headless: MuJoCo window hidden on an in-container Xvfb
#   GUI=1 ./run.sh    show the MuJoCo window on this host's X display
#   NET=host ./run.sh  host networking (so SDK clients on this host can discover the sim)
#   default: a private bridge network <NAME>-net, isolated from other containers' DDS traffic
set -euo pipefail
IMG="${IMG:-igris-c-vanilla:2.1.0post1}"
NAME="${NAME:-igris-c-sim}"

docker rm -f "$NAME" >/dev/null 2>&1 || true
ARGS=(-d --name "$NAME" --shm-size=2g --ulimit memlock=-1 --ulimit rtprio=99 --cap-add=SYS_NICE)
# GPU only when the nvidia runtime exists (--gpus fails docker run otherwise); mesa llvmpipe works without it.
if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
  ARGS+=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all)
fi
# Own bridge network by default: DDS discovery is multicast, so two sim containers on the same
# docker bridge (same domain 0 + namespace igris_c_001) answer each other's requests. NET= overrides.
if [ -z "${NET:-}" ]; then
  NET="$NAME-net"; docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null
fi
ARGS+=(--network "$NET")
if [ "${GUI:-0}" = 1 ]; then
  xhost +local:root >/dev/null 2>&1 || true
  ARGS+=(-e DISPLAY="${DISPLAY:-:0}" -v /tmp/.X11-unix:/tmp/.X11-unix)
fi
docker run "${ARGS[@]}" "$IMG" >/dev/null
cat <<MSG
$NAME started (image $IMG).
  sim log   : docker logs -f $NAME
  stand up  : docker exec -it $NAME igris-bringup
  SDK shell : docker exec -it $NAME bash        # /opt/igris_c_sdk_public, examples prebuilt
  stop      : docker rm -f $NAME
MSG
