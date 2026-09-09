"""Film the marker window to measure screen-to-decoded-GoPro-frame latency."""

import argparse
import csv
import json
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def display(fd: int) -> None:
    """Use system Python's GUI OpenCV; LeRobot's OpenCV is headless."""
    channel = socket.socket(fileno=fd)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    window = "FILM THIS MARKER - camera latency"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 850, 850)
    cv2.moveWindow(window, 0, 0)
    try:
        for index in range(3600):
            marker_id = index % 1000
            canvas = np.full((850, 850, 3), 255, dtype=np.uint8)
            marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 600)
            canvas[100:700, 125:725] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
            cv2.putText(
                canvas,
                "Point cameras here - include white border",
                (35, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 0, 0),
                2,
            )
            cv2.putText(
                canvas,
                f"Latency measurement   ID: {marker_id}   q: stop",
                (45, 780),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
            )
            sent = time.perf_counter()
            cv2.imshow(window, canvas)
            channel.send(json.dumps([marker_id, sent]).encode())
            if cv2.waitKey(50) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()
        channel.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip-address")
    parser.add_argument("--display-fd", type=int)
    args = parser.parse_args()
    if args.display_fd is not None:
        display(args.display_fd)
        return
    if not args.ip_address:
        parser.error("--ip-address is required")
    from lerobot.cameras.gopro import GoProCamera, GoProCameraConfig

    root = Path("outputs") / f"gopro_latency_{datetime.now():%Y%m%d_%H%M%S}"
    root.mkdir(parents=True, exist_ok=False)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    detector = cv2.aruco.ArucoDetector(dictionary)
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    parent.setblocking(False)
    process = None
    issued = {}
    samples = []
    config = GoProCameraConfig(ip_address=args.ip_address, width=640, height=480)
    try:
        with GoProCamera(config) as camera:
            process = subprocess.Popen(
                ["/usr/bin/python3", str(Path(__file__).resolve()), "--display-fd", str(child.fileno())],
                pass_fds=(child.fileno(),),
            )
            child.close()
            start = time.perf_counter()
            last_frame_time = 0.0
            while time.perf_counter() - start < 180 and len(samples) < 300 and process.poll() is None:
                while True:
                    try:
                        marker_id, sent = json.loads(parent.recv(1024))
                        issued[marker_id] = sent
                    except BlockingIOError:
                        break
                with camera.frame_lock:
                    frame = camera.latest_frame
                    received = camera.latest_timestamp
                if frame is not None and received is not None and received != last_frame_time:
                    last_frame_time = received
                    _, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
                    if ids is not None:
                        for decoded in ids.flatten():
                            sent = issued.get(int(decoded))
                            if sent is not None and 0 <= received - sent < 5:
                                samples.append((received - sent) * 1000)
                                if len(samples) % 30 == 0:
                                    print(
                                        f"{len(samples)} samples: median={np.median(samples):.1f} ms",
                                        flush=True,
                                    )
                                break
                time.sleep(0.002)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        parent.close()
        child.close()
    if not samples:
        raise RuntimeError("No marker detected. Point the camera at the complete marker and retry.")
    with (root / "samples.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["display_to_decoded_frame_ms"])
        writer.writerows((value,) for value in samples)
    summary = {
        "samples": len(samples),
        "median_ms": float(np.median(samples)),
        "p05_ms": float(np.percentile(samples, 5)),
        "p95_ms": float(np.percentile(samples, 95)),
        "marker_period_ms_approx": 50,
        "scope": "Screen update submission to decoded RGB frame ready, including source display delay. "
        "Marker age adds approximately 0-50ms; excludes final viewer display scanout.",
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(root.resolve(), flush=True)


if __name__ == "__main__":
    main()
