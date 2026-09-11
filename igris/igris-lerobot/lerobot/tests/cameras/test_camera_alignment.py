"""Run: uv run --no-sync python tests/cameras/test_camera_alignment.py"""

from collections import deque
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.robots.camera_only import CameraOnly, CameraOnlyConfig
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features


def main():
    cameras = {
        name: OpenCVCameraConfig(index_or_path=i, width=6, height=4, fps=30)
        for i, name in enumerate(("head_cam", "left_cam"))
    }
    for offsets in ({"head_cam": 150}, {"head_cam": float("nan"), "left_cam": 0}):
        try:
            CameraOnlyConfig(cameras=cameras, camera_latency_ms=offsets)
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete or nonfinite calibration accepted")
    config = CameraOnlyConfig(cameras=cameras, camera_latency_ms={"head_cam": 150, "left_cam": 0})
    hardware = {name: SimpleNamespace(height=4, width=6, frame_lock=Lock()) for name in cameras}
    with patch("lerobot.robots.camera_only.make_cameras_from_configs", return_value=hardware):
        robot = CameraOnly(config)
    robot._clock_origin = 9.0
    same_event = np.full((4, 6, 3), 42, dtype=np.uint8)
    future_event = np.full((4, 6, 3), 99, dtype=np.uint8)
    hardware["head_cam"].frame_history.extend([(9.8, future_event), (10.0, same_event)])
    hardware["left_cam"].frame_history.extend([(9.85, same_event), (10.0, future_event)])
    with patch("lerobot.robots.camera_only.time.perf_counter", return_value=10.01):
        observation = robot.get_observation()
    assert observation["head_cam"] is same_event
    assert observation["left_cam"] is same_event, "Must delay wrist image, not pair newest arrivals"
    np.testing.assert_allclose(observation["head_cam_estimated_capture_time_s"], [0.85])
    np.testing.assert_allclose(observation["left_cam_estimated_capture_time_s"], [0.85])
    features = hw_to_dataset_features(robot.observation_features, "observation")
    frame = build_dataset_frame(features, observation, "observation")
    assert "observation.head_cam_receive_time_s" in frame
    assert "observation.images.left_cam" in frame
    # Exercise the real background-reader history hook with four generated frames.
    camera = OpenCVCamera(cameras["left_cam"])
    camera.frame_history = deque(maxlen=2)
    camera.stop_event = Event()
    count = 0

    def capture():
        nonlocal count
        count += 1
        if count == 4:
            camera.stop_event.set()
        return np.full((4, 6, 3), count, dtype=np.uint8)

    with patch.object(camera, "_read_from_hardware", side_effect=capture):
        camera._read_loop()
    assert [int(image[0, 0, 0]) for _, image in camera.frame_history] == [3, 4]
    with patch.object(camera, "thread", SimpleNamespace(is_alive=lambda: True)):
        image, stamp = camera.async_read_with_timestamp(timeout_ms=0)
        assert image is camera.latest_frame and stamp == camera.latest_timestamp
        assert int(image[0, 0, 0]) == 4 and not camera.new_frame_event.is_set()
    camera._cleanup_resources()
    assert not camera.frame_history
    with patch("lerobot.robots.camera_only.time.perf_counter", return_value=11.0):
        try:
            robot.get_observation()
        except TimeoutError:
            pass
        else:
            raise AssertionError("Stale cameras must fail instead of repeating old aligned frames")
    print("PASS: 150ms delay correction, recorded timing metadata, invalid calibration and stale stream")


if __name__ == "__main__":
    main()
