import copy
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_ros2_bundle import bundle, header
from test_ros2_bundle_integration import configs

from lerobot.cameras.ros2 import Ros2CameraConfig
from lerobot.datasets.igris_schema import project_features, validate_features
from lerobot.robots.igris_c import IgrisC, IgrisCConfig
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot.utils.ros2_bundle import Ros2Bundle
from lerobot.utils.ros2_sensor import Ros2SensorConfig


def six_receiver():
    cfg = configs()
    cfg["ros2_bundle"] = Ros2SensorConfig(
        topic="/sensors/bundle6", bundle_message_type="five_sensor_msgs/msg/CameraTactileBundle6"
    )
    cfg["cameras"]["realsense"] = Ros2CameraConfig(
        topic="/sensors/realsense/image_raw/compressed", width=8, height=6, fps=15
    )
    return Ros2Bundle.for_observation(cfg["ros2_bundle"], cfg["cameras"], cfg["tactile"])


def six_message():
    message = bundle()
    realsense = copy.deepcopy(message.images[0])
    realsense.header = header("realsense", 1_005_000_000)
    message.images.append(realsense)
    message.span_ns = 5_000_000
    return message


def test_six_bundle_is_atomic_and_diagnostics_use_correct_tactile_slots():
    rx = six_receiver()
    data = rx.decode(six_message())
    rx.subscription.get = Mock(return_value=(data, 10.0))
    diagnostics = {}
    images, pressure, stamp = rx.read(diagnostics=diagnostics)
    assert set(images) == {"head_cam", "left_cam", "right_cam", "realsense"}
    assert images["realsense"].shape == (6, 8, 3)
    assert len(pressure) == 2 and stamp == 10.0
    assert diagnostics["sensors"]["realsense"]["source_stamp_ns"] == 1_005_000_000
    assert diagnostics["sensors"]["left_heatmap"]["source_stamp_ns"] == 1_003_000_000
    assert diagnostics["sensors"]["right_heatmap"]["source_stamp_ns"] == 1_004_000_000
    rx.subscription.get.assert_called_once()
    with pytest.raises(ValueError, match="Repeated"):
        rx.decode(six_message())


def test_six_bundle_preserves_warehouse_17d_schema_without_raw_tactile():
    cfg = configs()
    cfg["ros2_bundle"] = Ros2SensorConfig(
        topic="/sensors/bundle6", bundle_message_type="five_sensor_msgs/msg/CameraTactileBundle6"
    )
    cfg["cameras"]["realsense"] = Ros2CameraConfig(
        topic="/sensors/realsense/image_raw/compressed", width=8, height=6, fps=15
    )
    cfg["tactile"] = {f"tactile_{name}": value for name, value in cfg["tactile"].items()}
    robot = IgrisC(IgrisCConfig(**cfg, record_joint_torque=True))
    robot._sensor_bundle.subscription._callback(six_message())
    joints = np.arange(31, dtype=np.float32)
    robot._rx = SimpleNamespace(get=lambda: {
        "joint_pos": joints, "joint_tau_est": joints, "motor_tau_est": -joints,
        "lowstate_receive_monotonic_s": time.monotonic(), "lowstate_source_time_s": 0.0,
    })
    features = project_features(hw_to_dataset_features(robot.observation_features, "observation")
                                | hw_to_dataset_features(robot.action_features, "action"))
    frame = build_dataset_frame(features, robot.get_observation(), "observation")
    validate_features(features)
    assert len([key for key in frame if key.startswith("observation.images.")]) == 6
    assert not any(key.endswith("_raw") for key in frame)
    assert frame["observation.state"].shape == (17,)
    assert frame["observation.joint_tau_est_Nm"].shape == (17,)
    assert frame["observation.motor_tau_est_Nm"].shape == (17,)
    np.testing.assert_allclose(frame["observation.images.realsense"][0, 0], [200, 50, 10], atol=2)


@pytest.mark.parametrize("failure", ["missing", "old", "wrong_order", "wrong_shape"])
def test_six_bundle_rejects_partial_or_unsynchronized_realsense(failure):
    message = six_message()
    if failure == "missing":
        message.images.pop()
    elif failure == "old":
        message.images[-1].header = header("realsense", 900_000_000)
        message.span_ns = 104_000_000
    elif failure == "wrong_order":
        message.images[-1].header.frame_id = "other"
    else:
        message.images[-1].data = b"invalid JPEG"
    with pytest.raises(ValueError):
        six_receiver().decode(message)
