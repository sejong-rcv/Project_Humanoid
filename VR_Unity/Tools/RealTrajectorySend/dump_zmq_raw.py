#!/usr/bin/env python3
"""Print raw RealTrajectorySend ZMQ frames for quick connection testing."""

import argparse
import json
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(
        description="Subscribe to Unity RealTrajectorySend and print JSON plus raw image byte info."
    )
    parser.add_argument("--host", required=True, help="Quest IP address, for example 192.168.0.23")
    parser.add_argument("--port", type=int, default=5557, help="Unity PUB port")
    parser.add_argument("--count", type=int, default=0, help="Number of frames to print, 0 means forever")
    parser.add_argument("--timeout-ms", type=int, default=5000, help="Receive timeout in milliseconds")
    parser.add_argument("--head-bytes", type=int, default=32, help="Number of raw image bytes to hex-print")
    return parser.parse_args()


def format_pose(meta, key):
    pose = meta.get(key, {})
    return f"{key}.pos={pose.get('pos')} {key}.quat={pose.get('quat')}"


def main():
    args = parse_args()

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
    print("Waiting for 2-part messages: [json_bytes, raw_image_bytes]")

    received = 0
    while args.count <= 0 or received < args.count:
        try:
            parts = socket.recv_multipart()
        except zmq.Again:
            print(f"Timed out after {args.timeout_ms} ms waiting for data from {endpoint}", file=sys.stderr)
            return 2

        received += 1
        now = time.time()

        if len(parts) != 2:
            print(f"[{received}] unexpected multipart count={len(parts)} at host_time={now:.6f}")
            continue

        json_bytes, image_bytes = parts
        try:
            meta = json.loads(json_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            print(f"[{received}] invalid JSON: {exc}; json_bytes={json_bytes[:120]!r}")
            continue

        image = meta.get("image", {})
        height = int(image.get("h", 0))
        width = int(image.get("w", 0))
        channels = int(image.get("c", 0))
        expected_bytes = height * width * channels
        raw_head = image_bytes[: args.head_bytes].hex(" ")

        print(
            f"[{received}] seq={meta.get('seq')} t_capture={meta.get('t_capture')} "
            f"host_time={now:.6f}"
        )
        print(
            f"    image={width}x{height}x{channels} order={image.get('order')} "
            f"flip_v={image.get('flip_v')} raw_bytes={len(image_bytes)} expected={expected_bytes}"
        )
        print(f"    {format_pose(meta, 'left')}")
        print(f"    {format_pose(meta, 'right')}")
        print(f"    raw_head[{min(args.head_bytes, len(image_bytes))}]={raw_head}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
