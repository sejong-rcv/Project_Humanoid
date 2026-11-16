"""Offline checks: uv run --no-sync python tests/robots/test_igris_local_sensors.py."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import draccus
import numpy as np

from lerobot.robots.igris_c import IgrisC, IgrisCConfig, IgrisCUmi, IgrisCUmiConfig
from lerobot.robots.igris_c.tactile import SerialTactileConfig
from lerobot.scripts.lerobot_record import RecordConfig
from lerobot.teleoperators.igris_c.igris_c import IgrisCTeleop
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features


def test_yaml_and_mixed_sensor_frame():
    config_path = Path(__file__).resolve().parents[2] / "examples/igris/record_robot_local.yaml"
    cfg = draccus.parse(RecordConfig, config_path=str(config_path), args=[])
    cfg.robot.ros2_bundle = None  # Legacy independent inputs still work when explicitly selected.
    robot = IgrisC(cfg.robot)
    teleop = IgrisCTeleop(cfg.teleop)
    joints = np.arange(31, dtype=np.float32)
    receiver = Mock()
    receiver.get.return_value = {
        "joint_pos": joints, "images": {}, "tactile": {},
        "joint_tau_est": joints / 10, "motor_tau_est": -joints / 10,
        "lowstate_receive_monotonic_s": time.monotonic(), "lowstate_source_time_s": 0.0,
    }
    cameras = {
        name: Mock(height=c.height, width=c.width, is_connected=True)
        for name, c in cfg.robot.cameras.items()
    }
    for camera in cameras.values():
        camera.async_read.return_value = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
    sensors = {name: Mock() for name in cfg.robot.tactile}
    for i, (name, sensor) in enumerate(sensors.items()):
        sensor_cfg = cfg.robot.tactile[name]
        values = np.full((sensor_cfg.rows, sensor_cfg.cols), (i + 1) / 4, dtype=np.float32)
        sensor.get_with_timestamp.return_value = (values, values, 10.0)
    robot._local_cameras, robot._tactile = cameras, sensors
    # Replace only the hardware boundary; exercise real connect/get/disconnect.
    receiver_factory = Mock(return_value=receiver)
    with patch.dict(sys.modules, {"igris_io": SimpleNamespace(IgrisReceiver=receiver_factory)}):
        robot.connect()
    receiver_factory.assert_called_once_with(want_cameras=False, want_tactile=False, want_lowstate=True)
    for sensor in sensors.values():
        sensor.connect.assert_called_once()
    command = SimpleNamespace(motors=[SimpleNamespace(q=float(i + 1)) for i in range(31)])
    teleop._extract_lowcmd(command)
    receiver.get.return_value["lowstate_receive_monotonic_s"] = time.monotonic()
    observation, action = robot.get_observation(), teleop.get_action()
    features = hw_to_dataset_features(robot.observation_features, "observation")
    features.update(hw_to_dataset_features(robot.action_features, "action"))
    frame = build_dataset_frame(features, observation, "observation")
    frame.update(build_dataset_frame(features, action, "action"))
    np.testing.assert_array_equal(frame["observation.state"], joints)
    np.testing.assert_array_equal(frame["action"], joints + 1)
    np.testing.assert_array_equal(frame["observation.joint_tau_est_Nm"], joints / 10)
    np.testing.assert_array_equal(frame["observation.motor_tau_est_Nm"], -joints / 10)
    assert len(robot.cameras) == 5  # Three video inputs plus two tactile heatmaps.
    for name in ("head_cam", "left_cam", "right_cam"):
        assert f"observation.images.{name}" in frame
    for i, name in enumerate(sensors):
        np.testing.assert_array_equal(frame[f"observation.{name}_raw"], np.full(256, (i + 1) / 4))
        assert frame[f"observation.images.{name}_heatmap"].shape == (80, 320, 3)
        assert features[f"observation.{name}_raw"]["shape"] == (256,)
        assert features[f"observation.images.{name}_heatmap"]["shape"] == (80, 320, 3)
        sensors[name].get_with_timestamp.assert_called_once()
    assert robot.send_action(action) == action
    assert robot._lowcmd_pub is None and not cfg.robot.allow_control
    robot.disconnect()
    receiver.stop.assert_called_once()
    for device in (*cameras.values(), *sensors.values()):
        device.disconnect.assert_called_once()


def test_failed_tactile_connect_releases_devices():
    robot = IgrisC(IgrisCConfig(cam_channels=(), tactile_channels=()))
    receiver = Mock()
    receiver.get.return_value = {"images": {}, "tactile": {}}
    camera, left, right = Mock(is_connected=True), Mock(), Mock()
    right.connect.side_effect = TimeoutError("No serial frames")
    robot._local_cameras = {"head_cam": camera}
    robot._tactile = {"left": left, "right": right}
    with patch.dict(sys.modules, {"igris_io": SimpleNamespace(IgrisReceiver=lambda **kw: receiver)}):
        try:
            robot.connect()
        except TimeoutError:
            pass
        else:
            raise AssertionError("Sensor connection failure was ignored")
    assert not robot.is_connected
    for device in (camera, left, right):
        device.disconnect.assert_called_once()
    receiver.stop.assert_called_once()


def test_umi_local_tactile_regression():
    for timing in (False, True):
        cfg = IgrisCUmiConfig(record_vive=False, record_timing=timing,
                             tactile={"tactile_left": SerialTactileConfig(port="/dev/mock_left")})
        robot = IgrisCUmi(cfg)
        sensor = Mock()
        values = np.full((8, 32), 0.5, dtype=np.float32)
        sensor.get_with_timestamp.return_value = (values, values, 10.0)
        robot._tactile = {"tactile_left": sensor}
        with patch.dict(sys.modules, {"igris_io": None}):
            robot.connect()  # UMI with local inputs must not need DDS.
            obs = robot.get_observation()
        assert set(obs) == set(robot.observation_features)
        assert obs["tactile_left_raw"].shape == (256,)
        assert len(robot.cameras) == 1
        sensor.connect.assert_called_once()
        sensor.get_with_timestamp.assert_called_once()
        robot.disconnect()
        sensor.disconnect.assert_called_once()
    for kwargs in (
        {"tactile_channels": ("rcv_tactile_left",), "tactile": {"tactile_left": SerialTactileConfig(port="/dev/a")}},
        {"tactile_channels": (), "tactile": {name: SerialTactileConfig(port="/dev/a") for name in ("left", "right")}},
    ):
        for config_type in (IgrisCConfig, IgrisCUmiConfig):
            try:
                config_type(**kwargs)
            except ValueError:
                pass
            else:
                raise AssertionError("Conflicting tactile configuration accepted")


if __name__ == "__main__":
    test_yaml_and_mixed_sensor_frame()
    test_failed_tactile_connect_releases_devices()
    test_umi_local_tactile_regression()
    print("ROS2 YAML, DDS joint/action + sensor frames, cleanup and legacy UMI regression checks passed")
