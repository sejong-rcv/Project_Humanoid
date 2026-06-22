#!/usr/bin/env python3
"""RealTrajectorySend ZMQ에서 left/right pose만 받아 출력한다."""
from __future__ import annotations

import argparse
import json
import sys
import time


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
DEFAULT_RECEIVE_TIMEOUT_MS = 5000
DEFAULT_PRINT_EVERY = 1


def parse_args() -> argparse.Namespace:
    """CLI argument를 읽는다."""
    parser = argparse.ArgumentParser(
        description=(
            "Unity RealTrajectorySend ZMQ를 subscribe하고 JSON pose part만 읽어서 "
            "left/right pose만 출력한다. 기본 endpoint는 tcp://127.0.0.1:5557."
        )
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="ZMQ host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="ZMQ port")
    parser.add_argument("--count", type=int, default=0, help="받을 frame 수. 0이면 계속 수신")
    parser.add_argument(
        "--print-every",
        type=int,
        default=DEFAULT_PRINT_EVERY,
        help="몇 frame마다 출력할지 설정",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=DEFAULT_RECEIVE_TIMEOUT_MS,
        help="수신 timeout(ms)",
    )
    return parser.parse_args()


def format_pose(meta: dict, side: str) -> str:
    """meta dict에서 left/right pose를 사람이 보기 좋은 문자열로 만든다."""
    pose = meta.get(side)
    if not isinstance(pose, dict):
        return f"{side}=missing"
    return f"{side}.pos={pose.get('pos')} {side}.quat={pose.get('quat')}"


def print_pose_frame(received: int, meta: dict, host_time: float, receive_hz: float) -> None:
    """한 frame의 left/right pose를 출력한다."""
    print(
        f"[{received}] seq={meta.get('seq')} "
        f"t_capture={meta.get('t_capture')} "
        f"host_time={host_time:.6f} recv_hz={receive_hz:.1f}"
    )
    print(f"    {format_pose(meta, 'left')}")
    print(f"    {format_pose(meta, 'right')}")


def main() -> int:
    """ZMQ subscribe loop를 실행한다."""
    args = parse_args()
    if args.count < 0:
        print("--count must be >= 0", file=sys.stderr)
        return 2
    if args.print_every <= 0:
        print("--print-every must be > 0", file=sys.stderr)
        return 2
    if args.timeout_ms <= 0:
        print("--timeout-ms must be > 0", file=sys.stderr)
        return 2

    try:
        import zmq
    except ImportError:
        print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
        return 1

    endpoint = f"tcp://{args.host}:{args.port}"
    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 4)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect(endpoint)

    print(f"Connected SUB to {endpoint}")
    print("Waiting for multipart frames. Only the first JSON part is used.")

    received = 0
    timeout_count = 0
    first_receive_time = None
    while args.count <= 0 or received < args.count:
        try:
            parts = socket.recv_multipart()
        except zmq.Again:
            timeout_count += 1
            print(
                f"Still waiting for data from {endpoint} "
                f"({timeout_count} x {args.timeout_ms} ms timeouts)",
                file=sys.stderr,
            )
            continue

        received += 1
        timeout_count = 0
        now = time.time()
        if first_receive_time is None:
            first_receive_time = now
        elapsed = max(1e-6, now - first_receive_time)
        receive_hz = 0.0 if received <= 1 else (received - 1) / elapsed

        if not parts:
            print(f"[{received}] empty multipart frame at host_time={now:.6f}")
            continue

        try:
            meta = json.loads(parts[0].decode("utf-8"))
        except json.JSONDecodeError as exc:
            print(f"[{received}] invalid JSON: {exc}; json_bytes={parts[0][:120]!r}")
            continue

        if received == 1 or received % args.print_every == 0:
            print_pose_frame(received, meta, now, receive_hz)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
