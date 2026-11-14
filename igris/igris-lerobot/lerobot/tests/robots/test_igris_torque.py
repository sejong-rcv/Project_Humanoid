"""Offline: uv run --no-sync python tests/robots/test_igris_torque.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from igris_io import IgrisReceiver
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.igris_c import IgrisC, IgrisCConfig, IgrisCUpperConfig, IgrisCUmiConfig
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features


def test_lowstate_snapshot():
    receiver = IgrisReceiver(want_cameras=False, want_tactile=False)

    def message(offset, sec, ns):
        return SimpleNamespace(
            header=SimpleNamespace(seq=offset, sec=sec, nanosec=ns),
            joint_state=[SimpleNamespace(q=i + offset, dq=i / 2, tau_est=i - 15.5) for i in range(31)],
            motor_state=[SimpleNamespace(q=-i, dq=0, tau_est=100 + i) for i in range(31)],
        )

    class Reader:
        samples = []

        def take(self, N):
            receiver._run = False
            return self.samples

    reader = Reader()
    for offset, sec, ns in ((1, 1_800_000_000, 990_000_000), (2, 1_800_000_001, 10_000_000)):
        reader.samples = [message(-1, sec, ns), message(offset, sec, ns)]
        receiver._run = True
        with patch("igris_io.time.monotonic", return_value=100.0 + offset):
            receiver._low_loop(reader)
    obs = receiver.get()
    assert obs["seq"] == 2
    np.testing.assert_array_equal(obs["joint_pos"], np.arange(31) + 2)
    np.testing.assert_array_equal(obs["joint_tau_est"], np.arange(31) - 15.5)
    np.testing.assert_array_equal(obs["motor_tau_est"], np.arange(31) + 100)
    assert obs["lowstate_source_time_s"] == 0.02
    assert obs["lowstate_receive_monotonic_s"] == 102.0
    return obs


def test_schema_roundtrip_and_failures():
    snapshot = test_lowstate_snapshot()
    for config_type, indices in ((IgrisCConfig, list(range(31))), (IgrisCUpperConfig, list(range(15, 29)))):
        config = config_type(cam_channels=(), tactile_channels=(), record_joint_torque=True)
        robot = IgrisC(config)
        robot._telemetry_origin = 100.0
        robot._rx = SimpleNamespace(get=lambda: snapshot)
        with patch("lerobot.robots.igris_c.igris_c.time.monotonic", return_value=102.125):
            obs = robot.get_observation()
        np.testing.assert_array_equal(obs["joint_tau_est_Nm"], (np.arange(31) - 15.5)[indices])
        np.testing.assert_array_equal(obs["motor_tau_est_Nm"], (np.arange(31) + 100)[indices])
        assert obs["lowstate_age_s"].item() == 0.125
        assert obs["lowstate_receive_time_s"].item() == 2.0
        action = {name: float(i) for i, name in enumerate(robot.action_features)}
        features = hw_to_dataset_features(robot.observation_features, "observation", use_video=False)
        features.update(hw_to_dataset_features(robot.action_features, "action"))
        frame = build_dataset_frame(features, obs, "observation")
        frame.update(build_dataset_frame(features, action, "action"))
        assert features["observation.state"]["shape"] == features["action"]["shape"] == (len(indices),)
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            writer = LeRobotDataset.create("local/torque", fps=30, features=features,
                                           root=root, robot_type=config.type, use_videos=False)
            writer.add_frame({**frame, "task": "torque read-only test"})
            writer.save_episode()
            writer.finalize()
            sample = LeRobotDataset("local/torque", root=root)[0]
            for key in ("observation.state", "action", "observation.joint_tau_est_Nm",
                        "observation.motor_tau_est_Nm", "observation.lowstate_source_time_s",
                        "observation.lowstate_receive_time_s", "observation.lowstate_age_s"):
                np.testing.assert_array_equal(sample[key], frame[key])
        # Old samples must not be recorded as current force/torque evidence.
        with patch("lerobot.robots.igris_c.igris_c.time.monotonic", return_value=103.0):
            try:
                robot.get_observation()
            except TimeoutError:
                pass
            else:
                raise AssertionError("Stale LowState accepted")
        for key, invalid in (("joint_tau_est", np.zeros(30)),
                             ("motor_tau_est", np.full(31, np.nan)),
                             ("joint_tau_est", None)):
            original = snapshot[key]
            snapshot[key] = invalid
            try:
                with patch("lerobot.robots.igris_c.igris_c.time.monotonic", return_value=102.1):
                    robot.get_observation()
            except ValueError:
                pass
            else:
                raise AssertionError(f"Invalid {key} accepted")
            finally:
                snapshot[key] = original
    try:
        IgrisCUmiConfig(record_joint_torque=True)
    except ValueError:
        pass
    else:
        raise AssertionError("UMI accepted unsupported robot telemetry")


if __name__ == "__main__":
    test_schema_roundtrip_and_failures()
    print("LowState torque snapshot, full/upper dataset roundtrip, stale/malformed rejection passed")
