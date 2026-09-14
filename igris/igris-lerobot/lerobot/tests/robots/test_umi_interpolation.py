"""uv run --no-sync python tests/robots/test_umi_interpolation.py"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/igris"))
from interpolate_umi_relative import interpolate_repeats, repair
from make_umi_relative import convert
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.rotation import Rotation


def check():
    times = np.array([0, .2, .7, 1.0, 1.8])
    poses = np.array([[0, 0, 0, 0, 0, 0, 1]] * 5, dtype=np.float32)
    poses[3, :3], poses[4, :3] = [1, 2, 3], [1.2, 2.3, 3.4]
    poses[3, 3:] = Rotation.from_rotvec([0, 0, np.pi / 2]).as_quat()
    poses[4, 3:] = Rotation.from_rotvec([0, 0, np.pi * .6]).as_quat()
    filled, mask, runs = interpolate_repeats(poses, times)
    np.testing.assert_array_equal(mask, [False, True, True, False, False])
    np.testing.assert_allclose(filled[1:3, :3], times[1:3, None] * poses[3, :3], atol=1e-7)
    for i in (1, 2):
        np.testing.assert_allclose(Rotation.from_quat(filled[i, 3:]).as_rotvec(),
                                   [0, 0, times[i] * np.pi / 2], atol=1e-6)
    np.testing.assert_array_equal(filled[~mask], poses[~mask])
    assert runs[0]["left_anchor_frame"] == 0 and runs[0]["right_anchor_frame"] == 3
    ramped, ramp_mask, ramp_runs = interpolate_repeats(poses, times, startup_span_s=1.1)
    assert len(ramp_runs) == 1 and ramp_runs[0]["right_anchor_frame"] == 4
    np.testing.assert_array_equal(ramp_mask, [False, True, True, True, False])
    np.testing.assert_allclose(ramped[1:4, :3], times[1:4, None] / times[4] * poses[4, :3], atol=2e-7)
    adjacent = poses[[0, 0, 3, 3, 4]]
    bridged, adjacent_mask, _ = interpolate_repeats(adjacent, times)
    np.testing.assert_array_equal(bridged[2], adjacent[2])
    assert not adjacent_mask[2], "A shared valid endpoint between two gaps must be preserved"
    try:
        interpolate_repeats(poses[:3], times[:3])
    except ValueError as e:
        assert "no right endpoint" in str(e)
    else:
        raise AssertionError("Trailing gap must not be extrapolated")

    features = {f"observation.{role}": {"dtype": "float32", "shape": (7,)} for role in ("left_ee", "right_ee")}
    features.update({"action": {"dtype": "float32", "shape": (14,)},
                     "observation.sensor_bundle_time_s": {"dtype": "float32", "shape": (1,)}})
    with TemporaryDirectory() as temp:
        root, relative, output = [Path(temp) / name for name in ("source", "relative", "interpolated")]
        writer = LeRobotDataset.create("local/interpolation_source", fps=30, root=root, features=features,
                                       robot_type="igris_c_umi", use_videos=False)
        for episode in range(2):
            for i, pose in enumerate(poses):
                writer.add_frame({"observation.left_ee": pose, "observation.right_ee": pose,
                                  "observation.sensor_bundle_time_s": np.array([times[i] + episode * 10], dtype=np.float32),
                                  "action": np.tile(pose, 2), "task": "interpolation"})
            writer.save_episode()
        writer.finalize()
        convert(root, relative, "local/interpolation_source", "local/relative")
        repair(relative, output, "local/interpolated")
        reader = LeRobotDataset("local/interpolated", root=output)
        for i in range(10):
            row = reader[i]
            np.testing.assert_allclose(row["observation.left_ee"], filled[i % 5], atol=2e-6)
            np.testing.assert_array_equal(row["action"], np.tile(row["observation.left_ee"], 2))
        with np.load(output / "relative_targets.npz") as data:
            np.testing.assert_array_equal(data["left_ee_interpolated"], np.tile(mask, 2))
            np.testing.assert_allclose(data["action"].mean(axis=0), reader.meta.stats["action"]["mean"], atol=1e-6)
    print("Host-time Cartesian interpolation, SLERP, preserved endpoints, episode isolation and saved dataset checks passed")


if __name__ == "__main__":
    check()
