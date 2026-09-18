"""Run with PYTHONPATH=src python tests/test_umi_pelvis_q.py in the cuRobo environment."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from umi_pelvis_q import scaled_poses, torso_targets, transforms


def check():
    # SDK yaw +90 deg rotates the torso -90 deg about pelvis Z. A pelvis +X
    # target is therefore torso +Y, with the torso offset accounted for once.
    pelvis_from_torso = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0.04], [0, 0, 0, 1.0]])
    targets = transforms([[0.4, 0.2, 0.3, 0, 0, 0, 1], [0.4, -0.2, 0.3, 0, 0, 0, 1]])
    goal = torso_targets(targets, pelvis_from_torso)
    np.testing.assert_allclose(goal.left.position, [-0.2, 0.4, 0.26], atol=1e-12)
    np.testing.assert_allclose(goal.right.position, [0.2, 0.4, 0.26], atol=1e-12)
    reconstructed = transforms([np.r_[p.position, p.wxyz[[1, 2, 3, 0]]] for p in (goal.left, goal.right)])
    np.testing.assert_allclose(pelvis_from_torso @ reconstructed, targets, atol=1e-12)
    poses = np.array(
        [
            [[0.4, 0.2, 0.3, 0, 0, 0, 1], [0.4, -0.2, 0.3, 0, 0, 0, 1]],
            [[0.8, 0.6, 0.5, 0, 0, 1, 0], [0.6, -0.6, 0.7, 0, 1, 0, 0]],
        ]
    )
    smaller = scaled_poses(poses, 0.5)
    np.testing.assert_array_equal(smaller[0], poses[0])
    np.testing.assert_array_equal(smaller[..., 3:], poses[..., 3:])
    np.testing.assert_allclose(
        smaller[1, :, :3] - smaller[0, :, :3], 0.5 * (poses[1, :, :3] - poses[0, :, :3])
    )
    assert scaled_poses(poses, 1) is not poses
    print("Waist sign, pelvis-to-torso translation, bilateral orientation and no double yaw passed")


if __name__ == "__main__":
    check()
