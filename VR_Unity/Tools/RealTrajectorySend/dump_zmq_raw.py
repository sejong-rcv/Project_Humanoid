#!/usr/bin/env python3
"""View and print raw RealTrajectorySend ZMQ frames for quick connection testing."""

import argparse
import json
import subprocess
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Subscribe to Unity RealTrajectorySend and show live image frames. "
            "Defaults to tcp://127.0.0.1:5557 for use with: adb forward tcp:5557 tcp:5557"
        )
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="ZMQ host to connect to. Default: 127.0.0.1 for adb forward",
    )
    parser.add_argument("--port", type=int, default=5557, help="Unity PUB port")
    parser.add_argument(
        "--adb-forward",
        action="store_true",
        help="Forward localhost TCP to the Quest with adb, then connect to 127.0.0.1",
    )
    parser.add_argument("--local-port", type=int, default=5557, help="Local port used with --adb-forward")
    parser.add_argument("--count", type=int, default=0, help="Number of frames to print, 0 means forever")
    parser.add_argument("--timeout-ms", type=int, default=5000, help="Receive timeout in milliseconds")
    parser.add_argument("--exit-on-timeout", action="store_true", help="Exit instead of continuing to wait on timeout")
    parser.add_argument("--head-bytes", type=int, default=32, help="Number of raw image bytes to hex-print")
    parser.add_argument("--print-every", type=int, default=30, help="Print frame metadata every N frames, 0 disables")
    parser.add_argument("--no-show", action="store_true", help="Do not open a live image window")
    parser.add_argument("--no-overlay", action="store_true", help="Do not draw seq/FPS/timestamp overlay on the live image")
    parser.add_argument("--window-name", default="RealTrajectorySend ZMQ", help="OpenCV window title")
    return parser.parse_args()


def format_pose(meta, key):
    pose = meta.get(key, {})
    return f"{key}.pos={pose.get('pos')} {key}.quat={pose.get('quat')}"


def setup_adb_forward(local_port, device_port):
    command = ["adb", "forward", f"tcp:{local_port}", f"tcp:{device_port}"]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError:
        print("adb was not found on PATH.", file=sys.stderr)
        return False
    except subprocess.CalledProcessError as exc:
        print(f"adb forward failed with exit code {exc.returncode}: {' '.join(command)}", file=sys.stderr)
        return False

    print(f"ADB forward active: localhost:{local_port} -> Quest:{device_port}")
    return True


def decode_image(meta, image_bytes, np, cv2):
    image_meta = meta.get("image", {})
    height = int(image_meta.get("h", 0))
    width = int(image_meta.get("w", 0))
    channels = int(image_meta.get("c", 0))
    expected_bytes = height * width * channels
    if expected_bytes <= 0:
        raise ValueError(f"invalid image shape: width={width}, height={height}, channels={channels}")
    if len(image_bytes) != expected_bytes:
        raise ValueError(f"raw byte count mismatch: got={len(image_bytes)}, expected={expected_bytes}")

    frame = np.frombuffer(image_bytes, dtype=np.uint8).reshape(height, width, channels)
    if image_meta.get("flip_v", False):
        frame = np.flipud(frame)

    order = str(image_meta.get("order", "")).upper()
    if order == "RGB":
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    elif order == "RGBA":
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGRA)
    elif order not in ("BGR", "BGRA"):
        raise ValueError(f"unsupported image.order={order!r}")

    return np.ascontiguousarray(frame)


def draw_overlay(frame, meta, receive_hz, cv2):
    image = meta.get("image", {})
    lines = [
        f"seq={meta.get('seq')}  recv={receive_hz:.1f} Hz",
        f"t_capture={meta.get('t_capture')}",
        f"{image.get('w')}x{image.get('h')}x{image.get('c')} {image.get('order')} flip_v={image.get('flip_v')}",
    ]
    x = 12
    y = 18
    line_height = 16
    for index, text in enumerate(lines):
        origin = (x, y + index * line_height)
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 255, 40), 1, cv2.LINE_AA)
    return frame


def print_frame(received, meta, image_bytes, host_time, receive_hz, head_bytes):
    if image_bytes is None:
        print(
            f"[{received}] seq={meta.get('seq')} t_capture={meta.get('t_capture')} "
            f"host_time={host_time:.6f} recv_hz={receive_hz:.1f} image=none"
        )
        print(f"    {format_pose(meta, 'left')}")
        print(f"    {format_pose(meta, 'right')}")
        return

    image = meta.get("image", {})
    height = int(image.get("h", 0))
    width = int(image.get("w", 0))
    channels = int(image.get("c", 0))
    expected_bytes = height * width * channels
    raw_head = image_bytes[:head_bytes].hex(" ")

    print(
        f"[{received}] seq={meta.get('seq')} t_capture={meta.get('t_capture')} "
        f"host_time={host_time:.6f} recv_hz={receive_hz:.1f}"
    )
    print(
        f"    image={width}x{height}x{channels} order={image.get('order')} "
        f"flip_v={image.get('flip_v')} raw_bytes={len(image_bytes)} expected={expected_bytes}"
    )
    print(f"    {format_pose(meta, 'left')}")
    print(f"    {format_pose(meta, 'right')}")
    print(f"    raw_head[{min(head_bytes, len(image_bytes))}]={raw_head}")


def main():
    args = parse_args()
    if args.adb_forward:
        if not setup_adb_forward(args.local_port, args.port):
            return 1
        connect_host = "127.0.0.1"
        connect_port = args.local_port
    else:
        connect_host = args.host
        connect_port = args.port

    try:
        import zmq
    except ImportError:
        print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
        return 1

    if not args.no_show:
        try:
            import cv2
            import numpy as np
        except ImportError:
            print(
                "Live image display needs numpy and opencv-python. "
                "Install them with: python -m pip install numpy opencv-python",
                file=sys.stderr,
            )
            return 1
    else:
        cv2 = None
        np = None

    endpoint = f"tcp://{connect_host}:{connect_port}"
    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 4)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect(endpoint)

    print(f"Connected SUB to {endpoint}")
    print("Waiting for 1-part pose JSON or 2-part messages: [json_bytes, raw_image_bytes]")
    if not args.no_show:
        print("Showing live image. Press q or Esc in the image window to quit.")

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
            if args.exit_on_timeout:
                return 2
            continue

        received += 1
        timeout_count = 0
        now = time.time()
        if first_receive_time is None:
            first_receive_time = now
        elapsed = max(1e-6, now - first_receive_time)
        receive_hz = 0.0 if received <= 1 else (received - 1) / elapsed

        if len(parts) not in (1, 2):
            print(f"[{received}] unexpected multipart count={len(parts)} at host_time={now:.6f}")
            continue

        json_bytes = parts[0]
        image_bytes = parts[1] if len(parts) == 2 else None
        try:
            meta = json.loads(json_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            print(f"[{received}] invalid JSON: {exc}; json_bytes={json_bytes[:120]!r}")
            continue

        if args.print_every > 0 and (received == 1 or received % args.print_every == 0):
            print_frame(received, meta, image_bytes, now, receive_hz, args.head_bytes)

        if not args.no_show and image_bytes is not None:
            try:
                frame = decode_image(meta, image_bytes, np, cv2)
            except ValueError as exc:
                print(f"[{received}] cannot display frame: {exc}", file=sys.stderr)
                continue

            if not args.no_overlay:
                frame = draw_overlay(frame, meta, receive_hz, cv2)
            cv2.imshow(args.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    if not args.no_show:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
