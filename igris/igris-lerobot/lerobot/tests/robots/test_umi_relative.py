"""uv run --no-sync python tests/robots/test_umi_relative.py"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/igris"))
from make_umi_relative import convert, matrix_poses, pose_matrices, reanchor_poses
from export_umi_targets import export
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.rotation import Rotation


def check():
    q = [Rotation.from_rotvec([0, 0, angle]).as_quat() for angle in np.deg2rad([70, 190, 290])]
    poses = np.column_stack(([[1, 2, 3], [1.2, 2.3, 2.8], [1.4, 2.5, 3.1]], q))
    absolute = pose_matrices(poses)
    delta = np.linalg.inv(absolute[0]) @ absolute
    relative = matrix_poses(delta)
    np.testing.assert_allclose(absolute[0] @ pose_matrices(relative), absolute, atol=1e-6)
    assert np.all(np.sum(relative[1:, 3:] * relative[:-1, 3:], axis=1) >= 0)
    # Any rigid change of the standing/world frame must cancel out.
    world = pose_matrices(np.array([[2, -1, 4, .5, .5, .5, .5]]))[0]
    np.testing.assert_allclose(np.linalg.inv(world @ absolute[0]) @ world @ absolute, delta, atol=1e-12)
    # Nonzero mounting translation and rotation must be conjugated, not subtracted.
    mount = np.array([.1, .02, -.03, .5, .5, .5, .5])
    robot_start = np.array([.3, .2, .5, 0, 0, 0, 1])
    replay = pose_matrices(reanchor_poses(relative, robot_start, mount))
    x = pose_matrices(mount[None])[0]
    expected = pose_matrices(robot_start[None])[0] @ np.linalg.inv(x) @ delta @ x
    np.testing.assert_allclose(replay, expected, atol=1e-6)

    features = {"observation.left_ee": {"dtype": "float32", "shape": (7,)},
                "observation.right_ee": {"dtype": "float32", "shape": (7,)},
                "observation.sensor_bundle_time_s": {"dtype": "float32", "shape": (1,)},
                "action": {"dtype": "float32", "shape": (14,)}}
    with TemporaryDirectory() as tmp:
        root, output = Path(tmp) / "source", Path(tmp) / "relative"
        writer = LeRobotDataset.create("local/test_source", fps=30, root=root, features=features,
                                       robot_type="igris_c_umi", use_videos=False)
        for offset in (0, 10):
            for i, pose in enumerate(poses):
                p = pose.astype(np.float32).copy()
                p[:3] += offset
                writer.add_frame({"observation.left_ee": p, "observation.right_ee": p,
                                  "observation.sensor_bundle_time_s": np.array([offset + i / 30], dtype=np.float32),
                                  "action": np.concatenate((p, p)), "task": "relative test"})
            writer.save_episode()
        writer.finalize()
        convert(root, output, "local/test_source", "local/test_relative")
        reader = LeRobotDataset("local/test_relative", root=output)
        for i in (0, 3):
            np.testing.assert_array_equal(reader[i]["observation.left_ee"], [0, 0, 0, 0, 0, 0, 1])
        for i in range(6):
            np.testing.assert_allclose(reader[i]["observation.left_ee"], relative[i % 3], atol=1e-6)
            np.testing.assert_array_equal(reader[i]["action"], np.tile(reader[i]["observation.left_ee"], 2))
        actual = np.stack([reader[i]["action"].numpy() for i in range(6)])
        np.testing.assert_allclose(reader.meta.stats["action"]["mean"], actual.mean(axis=0), atol=1e-6)
        robot_anchors = {role: {"robot_start_xyzw": robot_start, "tracker_to_ee_xyzw": mount}
                         for role in ("left_ee", "right_ee")}
        export(output, robot_anchors, Path(tmp) / "ik_targets.npz", episode=1)
        with np.load(Path(tmp) / "ik_targets.npz") as targets:
            xyzw = np.column_stack((targets["left_ee_position_m"], targets["left_ee_quaternion_wxyz"][:, [1, 2, 3, 0]]))
            np.testing.assert_allclose(pose_matrices(xyzw), expected, atol=1e-6)
            np.testing.assert_allclose(targets["host_elapsed_s"], np.arange(3) / 30, atol=1e-6)
            assert not targets["joint_trajectory_validated"]
    print("Relative SE(3), world invariance, mount conjugation, episode reset, loader/stats and IK target export passed")


if __name__ == "__main__":
    check()
