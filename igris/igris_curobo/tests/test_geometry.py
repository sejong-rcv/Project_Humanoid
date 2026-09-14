from __future__ import annotations

import unittest

import numpy as np

from igris_ik.geometry import HandPoses, Pose, PoseDelta, UpperBodyPoses


class GeometryTest(unittest.TestCase):
    def test_pose_normalizes_and_owns_quaternion(self) -> None:
        raw = np.array([2.0, 0.0, 0.0, 0.0])
        pose = Pose([1.0, 2.0, 3.0], raw)
        raw[0] = 0.0

        np.testing.assert_array_equal(pose.wxyz, [1.0, 0.0, 0.0, 0.0])
        self.assertFalse(pose.position.flags.writeable)
        self.assertFalse(pose.wxyz.flags.writeable)

    def test_zero_quaternion_and_nonfinite_vectors_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            Pose([np.nan, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])

    def test_translated_preserves_orientation(self) -> None:
        pose = Pose([1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0])
        actual = pose.translated([0.1, -0.2, 0.3])

        np.testing.assert_allclose(actual.position, [1.1, 1.8, 3.3])
        np.testing.assert_array_equal(actual.wxyz, pose.wxyz)

    def test_hand_poses_and_delta(self) -> None:
        left = Pose([0.1, 0.2, 0.3], [1, 0, 0, 0])
        hands = HandPoses(left, Pose([0.1, -0.2, 0.3], [1, 0, 0, 0]))

        moved = PoseDelta([0.02, 0, 0], [1, 0, 0, 0]).apply(hands.left)

        np.testing.assert_allclose(moved.position, [0.12, 0.2, 0.3])
        self.assertEqual(
            PoseDelta.identity().apply(left).position.tolist(), left.position.tolist()
        )
        with self.assertRaises(ValueError):
            HandPoses(left, "no")

    def test_pose_delta_rotates_the_pose_orientation(self) -> None:
        quarter_turn_z = [np.cos(np.pi / 4.0), 0.0, 0.0, np.sin(np.pi / 4.0)]
        pose = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])

        turned = PoseDelta([0.0, 0.0, 0.0], quarter_turn_z).apply(pose)

        np.testing.assert_allclose(turned.wxyz, quarter_turn_z, atol=1.0e-12)
        with self.assertRaises(ValueError):
            PoseDelta.identity().apply("not a pose")

    def test_upper_body_poses_requires_three_poses(self) -> None:
        p = Pose([0, 0, 0], [1, 0, 0, 0])

        self.assertIs(UpperBodyPoses(p, p, p).torso, p)
        with self.assertRaises(ValueError):
            UpperBodyPoses(p, p, None)


if __name__ == "__main__":
    unittest.main()
