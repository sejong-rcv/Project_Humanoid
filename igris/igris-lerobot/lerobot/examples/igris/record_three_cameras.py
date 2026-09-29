"""Record and reload a camera-only episode; never connect to the robot.

Run: uv run --no-sync python examples/igris/record_three_cameras.py
USB left/right defaults identify ports, not verified physical mounting sides.
"""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from lerobot.cameras.gopro import GoProCamera, GoProCameraConfig
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip-address", default="172.28.170.51")
    parser.add_argument(
        "--left", type=Path, default=Path("/dev/v4l/by-path/pci-0000:00:14.0-usb-0:7.3:1.0-video-index0")
    )
    parser.add_argument(
        "--right", type=Path, default=Path("/dev/v4l/by-path/pci-0000:00:14.0-usb-0:7.2:1.0-video-index0")
    )
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument(
        "--usb-only", action="store_true", help="Diagnose USB cameras while GoPro is unavailable"
    )
    args = parser.parse_args()
    if args.frames < 2 or args.left.resolve() == args.right.resolve():
        parser.error("Need at least two frames and two distinct USB devices")
    root = Path("outputs") / f"three_cameras_{datetime.now():%Y%m%d_%H%M%S}"
    root.mkdir(parents=True, exist_ok=False)
    cameras = {}
    camera_shapes = {}
    if not args.usb_only:
        cameras["observation.head_cam"] = GoProCamera(
            GoProCameraConfig(ip_address=args.ip_address)
        )
        camera_shapes["observation.head_cam"] = (1080, 1920, 3)
    for side in ("left", "right"):
        key = f"observation.{side}_cam"
        cameras[key] = OpenCVCamera(
            OpenCVCameraConfig(
                index_or_path=getattr(args, side), width=640, height=480, fps=30, fourcc="MJPG"
            )
        )
        camera_shapes[key] = (480, 640, 3)
    sources = {
        "observation.head_cam": args.ip_address,
        "observation.left_cam": str(args.left),
        "observation.right_cam": str(args.right),
    }
    sources = {key: sources[key] for key in cameras}
    features = {
        key: {"dtype": "video", "shape": camera_shapes[key], "names": ["height", "width", "channels"]}
        for key in cameras
    }
    dataset = LeRobotDataset.create(
        repo_id=f"local/{root.name}",
        root=root / "dataset",
        fps=30,
        features=features,
        image_writer_threads=6,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
    )
    hashes = {key: set() for key in cameras}
    read_times = []
    try:
        with ExitStack() as stack:
            for key, camera in cameras.items():
                stack.enter_context(camera)
                print(f"CONNECTED {key}: {sources[key]}", flush=True)
            start = time.perf_counter()
            for index in range(args.frames):
                time.sleep(max(0, start + index / 30 - time.perf_counter()))
                frame = {}
                times = {}
                for key, camera in cameras.items():
                    rgb = camera.async_read(timeout_ms=2000)
                    times[key] = time.perf_counter() - start
                    assert rgb.shape == camera_shapes[key] and rgb.dtype == np.uint8
                    assert rgb.std() > 1, f"Blank image: {key}"
                    hashes[key].add(hashlib.sha256(rgb.tobytes()).hexdigest())
                    frame[key] = rgb
                read_times.append(times)
                if index in (0, args.frames - 1):
                    for key, rgb in frame.items():
                        panel = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        cv2.putText(panel, key, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        name = key.removeprefix("observation.")
                        assert cv2.imwrite(str(root / f"preview_{index:03d}_{name}.jpg"), panel)
                dataset.add_frame({**frame, "task": "Real cameras only; no robot state or actions"})
                if (index + 1) % 30 == 0:
                    print(f"CAPTURED {index + 1}/{args.frames}", flush=True)
            elapsed = time.perf_counter() - start
        dataset.save_episode()
    finally:
        dataset.finalize()
    loaded = LeRobotDataset(repo_id=dataset.repo_id, root=root / "dataset", video_backend="pyav")
    assert len(loaded) == args.frames
    for key in cameras:
        assert hashes[key] and len(hashes[key]) > 1, f"Frozen image: {key}"
        for index in (0, args.frames - 1):
            height, width, channels = camera_shapes[key]
            assert tuple(loaded[index][key].shape) == (channels, height, width)
    report = {
        "sources": sources,
        "frames_per_camera": len(loaded),
        "sizes": {key: [shape[1], shape[0]] for key, shape in camera_shapes.items()},
        "dataset_fps": 30,
        "capture_elapsed_s": elapsed,
        "capture_frames_per_s": args.frames / elapsed,
        "unique_frames": {key: len(value) for key, value in hashes.items()},
        "physical_left_right_verified": False,
        "hardware_synchronized": False,
        "read_completion_times_s": read_times,
        "reload_check": "passed",
    }
    (root / "capture_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
