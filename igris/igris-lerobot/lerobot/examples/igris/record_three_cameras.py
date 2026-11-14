"""Record and reload a camera-only episode; never connect to the robot.

Run: bash ../ros2/run.sh python examples/igris/record_three_cameras.py
ROS2 left/right mapping comes from the same YAML as lerobot-record.
"""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import draccus
import numpy as np
import yaml

from lerobot.cameras import CameraConfig, make_cameras_from_configs
from lerobot.cameras.ros2 import Ros2CameraConfig  # noqa: F401 - registry
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("record_cameras.yaml"))
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("Need at least two frames")
    configs = yaml.safe_load(args.config.read_text())["robot"]["cameras"]
    if not configs or any(c.get("type") != "ros2" for c in configs.values()):
        parser.error("Use a ROS2 cameras YAML")
    root = Path("outputs") / f"three_cameras_{datetime.now():%Y%m%d_%H%M%S}"
    root.mkdir(parents=True, exist_ok=False)
    cameras = make_cameras_from_configs(
        {f"observation.{key}": draccus.decode(CameraConfig, value) for key, value in configs.items()}
    )
    camera_shapes = {key: (c.height, c.width, 3) for key, c in cameras.items()}
    sources = {key: c.config.topic for key, c in cameras.items()}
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
