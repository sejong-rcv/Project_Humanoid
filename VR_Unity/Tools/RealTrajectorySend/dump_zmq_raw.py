#!/usr/bin/env python3
"""View and print raw RealTrajectorySend ZMQ frames for quick connection testing."""

import argparse
import json
import math
import os
import sys
import tempfile
import time

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
RECEIVE_TIMEOUT_MS = 5000
PRINT_EVERY = 30
HEAD_BYTES = 32
START_COUNTDOWN_SECONDS = 5
END_TRIM_SECONDS = 5.0
WINDOW_NAME = "RealTrajectorySend ZMQ"
DISTANCE_WINDOW_NAME = "Left/Right Distance"
DISTANCE_HISTORY_SIZE = 300
DISTANCE_PLOT_WIDTH = 720
DISTANCE_PLOT_HEIGHT = 260
DISTANCE_PLOT_DPI = 100
DEFAULT_DISTANCE_PNG = "left_right_distance.png"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Subscribe to Unity RealTrajectorySend and show live image frames. "
            "Defaults to tcp://127.0.0.1:5557 for use with: adb forward tcp:5557 tcp:5557"
        )
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="ZMQ host to connect to. Default: 127.0.0.1 for adb forward",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="ZMQ port")
    parser.add_argument("--count", type=int, default=0, help="Number of frames to receive, 0 means forever")
    parser.add_argument("--no-show", action="store_true", help="Do not open a live image window")
    parser.add_argument(
        "--distance-png",
        default=DEFAULT_DISTANCE_PNG,
        help="Save the final left/right distance graph to this PNG path. Use an empty value to disable.",
    )
    return parser.parse_args()


def wait_for_start_countdown():
    try:
        input(f"Press Enter to start. Recording begins after {START_COUNTDOWN_SECONDS} seconds.\n")
    except EOFError:
        print("stdin closed; starting countdown.")

    for remaining in range(START_COUNTDOWN_SECONDS, 0, -1):
        print(remaining, flush=True)
        time.sleep(1)
    print("Start receiving.")


def format_pose(meta, key):
    pose = meta.get(key, {})
    return f"{key}.pos={pose.get('pos')} {key}.quat={pose.get('quat')}"


def read_pos(meta, key):
    pose = meta.get(key, {})
    pos = pose.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return None

    try:
        return tuple(float(pos[index]) for index in range(3))
    except (TypeError, ValueError):
        return None


def left_right_distance(meta):
    left_pos = read_pos(meta, "left")
    right_pos = read_pos(meta, "right")
    if left_pos is None or right_pos is None:
        return None

    return math.sqrt(sum((left_pos[index] - right_pos[index]) ** 2 for index in range(3)))


def summarize_distances(distances):
    values = list(distances)
    if not values:
        return None

    count = len(values)
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    return {
        "count": count,
        "last": values[-1],
        "mean": mean,
        "std": math.sqrt(variance),
        "min": min(values),
        "max": max(values),
    }


def format_distance_stats(stats):
    if stats is None:
        return "left_right_distance_m unavailable"

    return (
        "left_right_distance_m "
        f"last={stats['last']:.4f} mean={stats['mean']:.4f} std={stats['std']:.4f} "
        f"min={stats['min']:.4f} max={stats['max']:.4f} n={stats['count']}"
    )


def distance_values(samples):
    return [distance for _, distance in samples]


def final_distance_values(samples, end_time):
    cutoff_time = end_time - END_TRIM_SECONDS
    return [distance for sample_time, distance in samples if sample_time <= cutoff_time]


def format_buttons(meta):
    buttons = meta.get("buttons", {})
    left = buttons.get("left", {})
    right = buttons.get("right", {})
    left_thumb = left.get("thumbstick", [0, 0])
    right_thumb = right.get("thumbstick", [0, 0])
    return (
        "buttons "
        f"L[a={left.get('a')} b={left.get('b')} trig={left.get('index_trigger')} grip={left.get('hand_trigger')} "
        f"stick={left_thumb}] "
        f"R[x={right.get('x')} y={right.get('y')} trig={right.get('index_trigger')} grip={right.get('hand_trigger')} "
        f"stick={right_thumb}]"
    )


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
        format_buttons(meta),
    ]
    x = 12
    y = 18
    line_height = 16
    for index, text in enumerate(lines):
        origin = (x, y + index * line_height)
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 255, 40), 1, cv2.LINE_AA)
    return frame


def import_plotting():
    cache_dir = os.path.join(tempfile.gettempdir(), "dump_zmq_raw_matplotlib")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", cache_dir)
    os.environ.setdefault("XDG_CACHE_HOME", cache_dir)

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    return Figure, FigureCanvasAgg


def build_distance_plot(distances, Figure, FigureCanvas):
    values = list(distances)
    stats = summarize_distances(values)
    fig = Figure(
        figsize=(DISTANCE_PLOT_WIDTH / DISTANCE_PLOT_DPI, DISTANCE_PLOT_HEIGHT / DISTANCE_PLOT_DPI),
        dpi=DISTANCE_PLOT_DPI,
    )
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)
    ax.set_title("Left/Right Position Distance")
    ax.set_xlabel("sample")
    ax.set_ylabel("distance (m)")
    ax.grid(True, alpha=0.3)

    if stats is None:
        ax.text(0.5, 0.5, "waiting for left.pos and right.pos", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        fig.tight_layout()
        return fig, canvas

    x_values = list(range(1, len(values) + 1))
    ax.plot(x_values, values, color="#1f77b4", linewidth=1.8, label="distance")
    ax.axhline(stats["mean"], color="#d62728", linestyle="--", linewidth=1.0, label="mean")
    if stats["std"] > 0:
        lower = [stats["mean"] - stats["std"]] * len(values)
        upper = [stats["mean"] + stats["std"]] * len(values)
        ax.fill_between(x_values, lower, upper, color="#d62728", alpha=0.12, label="+/-1 std")

    value_min = stats["min"]
    value_max = stats["max"]
    if math.isclose(value_min, value_max):
        padding = max(0.01, abs(value_min) * 0.05)
    else:
        padding = (value_max - value_min) * 0.1
    ax.set_ylim(value_min - padding, value_max + padding)
    if len(values) == 1:
        ax.set_xlim(0.5, 1.5)
    else:
        ax.set_xlim(1, len(values))

    stats_text = (
        f"last={stats['last']:.4f}\n"
        f"mean={stats['mean']:.4f}\n"
        f"std={stats['std']:.4f}\n"
        f"min={stats['min']:.4f}\n"
        f"max={stats['max']:.4f}\n"
        f"n={stats['count']}"
    )
    ax.text(
        0.99,
        0.98,
        stats_text,
        ha="right",
        va="top",
        transform=ax.transAxes,
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "0.75", "alpha": 0.92},
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig, canvas


def render_distance_plot_rgb(distances, Figure, FigureCanvas, np):
    fig, canvas = build_distance_plot(distances, Figure, FigureCanvas)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def save_distance_png(output_path, distances, Figure, FigureCanvas):
    if not output_path:
        return True

    fig, _ = build_distance_plot(distances, Figure, FigureCanvas)
    fig.savefig(output_path, dpi=DISTANCE_PLOT_DPI)
    print(f"Saved left/right distance plot: {output_path}")
    return True


def print_frame(received, meta, image_bytes, host_time, receive_hz, head_bytes, distance_stats):
    if image_bytes is None:
        print(
            f"[{received}] seq={meta.get('seq')} t_capture={meta.get('t_capture')} "
            f"host_time={host_time:.6f} recv_hz={receive_hz:.1f} image=none"
        )
        print(f"    {format_pose(meta, 'left')}")
        print(f"    {format_pose(meta, 'right')}")
        print(f"    {format_distance_stats(distance_stats)}")
        print(f"    {format_buttons(meta)}")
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
    print(f"    {format_distance_stats(distance_stats)}")
    print(f"    {format_buttons(meta)}")
    print(f"    raw_head[{min(head_bytes, len(image_bytes))}]={raw_head}")


def main():
    args = parse_args()
    connect_host = args.host
    connect_port = args.port

    try:
        import zmq
    except ImportError:
        print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
        return 1

    needs_cv = not args.no_show
    if needs_cv:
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

    needs_plot = not args.no_show or bool(args.distance_png)
    if needs_plot:
        try:
            Figure, FigureCanvas = import_plotting()
        except ImportError:
            print("Distance plot output needs matplotlib. Install it with: python -m pip install matplotlib", file=sys.stderr)
            return 1
    else:
        Figure = None
        FigureCanvas = None

    wait_for_start_countdown()

    endpoint = f"tcp://{connect_host}:{connect_port}"
    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 4)
    socket.setsockopt(zmq.RCVTIMEO, RECEIVE_TIMEOUT_MS)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect(endpoint)

    print(f"Connected SUB to {endpoint}")
    print("Waiting for 1-part pose JSON or 2-part messages: [json_bytes, raw_image_bytes]")
    if not args.no_show:
        print("Showing live image. Press q or Esc in the image window to quit.")

    received = 0
    timeout_count = 0
    first_receive_time = None
    distance_samples = []
    try:
        while args.count <= 0 or received < args.count:
            try:
                parts = socket.recv_multipart()
            except zmq.Again:
                timeout_count += 1
                print(
                    f"Still waiting for data from {endpoint} "
                    f"({timeout_count} x {RECEIVE_TIMEOUT_MS} ms timeouts)",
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

            distance_m = left_right_distance(meta)
            if distance_m is not None:
                distance_samples.append((now, distance_m))
            live_distances = distance_values(distance_samples[-DISTANCE_HISTORY_SIZE:])
            distance_stats = summarize_distances(live_distances)

            if received == 1 or received % PRINT_EVERY == 0:
                print_frame(received, meta, image_bytes, now, receive_hz, HEAD_BYTES, distance_stats)

            if not args.no_show:
                if image_bytes is not None:
                    try:
                        frame = decode_image(meta, image_bytes, np, cv2)
                    except ValueError as exc:
                        print(f"[{received}] cannot display frame: {exc}", file=sys.stderr)
                    else:
                        frame = draw_overlay(frame, meta, receive_hz, cv2)
                        cv2.imshow(WINDOW_NAME, frame)

                plot_rgb = render_distance_plot_rgb(live_distances, Figure, FigureCanvas, np)
                cv2.imshow(DISTANCE_WINDOW_NAME, cv2.cvtColor(plot_rgb, cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    except KeyboardInterrupt:
        print("\nInterrupted; saving final distance graph.")
    finally:
        if args.distance_png:
            final_distances = final_distance_values(distance_samples, time.time())
            dropped = len(distance_samples) - len(final_distances)
            print(f"Excluding final {END_TRIM_SECONDS:.1f} seconds from plot: dropped {dropped} samples.")
            save_distance_png(args.distance_png, final_distances, Figure, FigureCanvas)
        if not args.no_show:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
