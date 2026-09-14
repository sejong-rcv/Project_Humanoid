"""Film the same marker with every camera and write a calibrated record config.

Run: uv run --no-sync python examples/igris/measure_camera_alignment.py
"""

import argparse
import json
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import draccus
import numpy as np
import yaml

from lerobot.robots.camera_only import CameraOnlyConfig
from lerobot.robots.config import RobotConfig
from lerobot.robots.utils import make_robot_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("record_cameras.yaml"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    config = draccus.decode(RobotConfig, settings["robot"])
    if not isinstance(config, CameraOnlyConfig) or len(config.cameras) < 2:
        parser.error("Use a camera_only config with at least two cameras")
    config.camera_latency_ms = None
    robot = make_robot_from_config(config)
    root = Path("outputs") / f"camera_alignment_{datetime.now():%Y%m%d_%H%M%S}"
    root.mkdir(parents=True, exist_ok=False)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000))
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    parent.setblocking(False)
    process = None
    issued, seen = {}, {name: {} for name in robot.cameras}
    last = dict.fromkeys(robot.cameras, None)
    try:
        robot.connect()
        process = subprocess.Popen(
            [
                "/usr/bin/python3",
                str(Path(__file__).with_name("measure_gopro_latency.py")),
                "--display-fd",
                str(child.fileno()),
            ],
            pass_fds=(child.fileno(),),
        )
        child.close()
        start = time.perf_counter()
        common = set()
        while time.perf_counter() - start < 120 and len(common) < 120 and process.poll() is None:
            while True:
                try:
                    marker, stamp = json.loads(parent.recv(1024))
                    issued[marker] = stamp
                except BlockingIOError:
                    break
            for name, camera in robot.cameras.items():
                with camera.frame_lock:
                    frame, stamp = camera.latest_frame, camera.latest_timestamp
                if stamp is None or stamp == last[name]:
                    continue
                last[name] = stamp
                _, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
                for marker in () if ids is None else ids.flatten():
                    marker = int(marker)
                    if marker in issued and 0 <= stamp - issued[marker] < 2:
                        seen[name].setdefault((marker, issued[marker]), stamp)
            previous = len(common)
            common = set.intersection(*(set(s) for s in seen.values()))
            if len(common) != previous and len(common) % 20 == 0:
                print(f"Matched marker transitions: {len(common)}/120", flush=True)
            time.sleep(0.002)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        parent.close()
        child.close()
        robot.disconnect()
    if len(common) < 60:
        raise RuntimeError(f"Only {len(common)} shared markers; all cameras must see the complete marker")
    reference = next(iter(seen))
    differences = {
        name: np.array([seen[name][m] - seen[reference][m] for m in sorted(common)]) * 1000 for name in seen
    }
    medians = {name: float(np.median(values)) for name, values in differences.items()}
    fastest = min(medians.values())
    offsets = {name: round(value - fastest, 2) for name, value in medians.items()}
    jitter = {
        name: float(np.percentile(values, 95) - np.percentile(values, 5))
        for name, values in differences.items()
    }
    report = {
        "matched_markers": len(common),
        "camera_latency_ms": offsets,
        "relative_delay_p95_minus_p05_ms": jitter,
        "scope": "Relative first decoded arrival of matching screen markers; not sensor timestamps. "
        "Subject to frame sampling, exposure and transport jitter; verify on a new recording.",
    }
    (root / "measurement.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if max(jitter.values()) > 100:
        raise RuntimeError(f"Delay varies by >100ms; a constant correction is unreliable. See {root}")
    settings["robot"]["camera_latency_ms"] = offsets
    settings["dataset"]["push_to_hub"] = False
    settings["dataset"].pop("root", None)
    output = root / "record_cameras_aligned.yaml"
    output.write_text(yaml.safe_dump(settings, sort_keys=False))
    print(f"Calibrated config: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
