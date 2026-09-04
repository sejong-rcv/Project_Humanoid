from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki._rigid import rotate_vector
from igris_pyroki.geometry import HandPoses, Pose


class PalmAlignmentTest(unittest.TestCase):
    def test_hand_root_x_is_ground_normal_and_yz_are_ground_parallel(self) -> None:
        from igris_pyroki.palm_alignment import ground_normal_hand_root_targets

        hands = HandPoses(
            Pose([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.1, -0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
        )

        targets = ground_normal_hand_root_targets(
            hands, pelvis_wxyz=[1.0, 0.0, 0.0, 0.0]
        )

        for source, target in (
            (hands.left, targets.left),
            (hands.right, targets.right),
        ):
            np.testing.assert_allclose(target.position, source.position)
            x_axis = rotate_vector(target.wxyz, [1.0, 0.0, 0.0])
            y_axis = rotate_vector(target.wxyz, [0.0, 1.0, 0.0])
            z_axis = rotate_vector(target.wxyz, [0.0, 0.0, 1.0])
            np.testing.assert_allclose(x_axis, [0.0, 0.0, 1.0], atol=1.0e-12)
            self.assertAlmostEqual(float(y_axis @ [0.0, 0.0, 1.0]), 0.0)
            self.assertAlmostEqual(float(z_axis @ [0.0, 0.0, 1.0]), 0.0)

    def test_preserves_current_ground_heading(self) -> None:
        from igris_pyroki.palm_alignment import ground_normal_hand_root_targets

        half = math.sqrt(0.5)
        hands = HandPoses(
            Pose([0.1, 0.2, 0.3], [half, 0.0, 0.0, half]),
            Pose([0.1, -0.2, 0.3], [half, 0.0, 0.0, -half]),
        )

        targets = ground_normal_hand_root_targets(
            hands, pelvis_wxyz=[1.0, 0.0, 0.0, 0.0]
        )

        for source, target in (
            (hands.left, targets.left),
            (hands.right, targets.right),
        ):
            current_y = rotate_vector(source.wxyz, [0.0, 1.0, 0.0])
            current_y[2] = 0.0
            current_y /= np.linalg.norm(current_y)
            target_y = rotate_vector(target.wxyz, [0.0, 1.0, 0.0])
            np.testing.assert_allclose(target_y, current_y, atol=1.0e-12)

    def test_uses_imu_ground_normal_when_pelvis_is_tilted(self) -> None:
        from igris_pyroki.palm_alignment import ground_normal_hand_root_targets

        half = math.sqrt(0.5)
        pelvis_wxyz = np.array([half, 0.0, half, 0.0])
        hands = HandPoses(
            Pose([0.0, 0.2, 0.0], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.0, -0.2, 0.0], [1.0, 0.0, 0.0, 0.0]),
        )

        targets = ground_normal_hand_root_targets(
            hands, pelvis_wxyz=pelvis_wxyz
        )

        for target in (targets.left, targets.right):
            world_x = rotate_vector(
                pelvis_wxyz, rotate_vector(target.wxyz, [1.0, 0.0, 0.0])
            )
            world_y = rotate_vector(
                pelvis_wxyz, rotate_vector(target.wxyz, [0.0, 1.0, 0.0])
            )
            world_z = rotate_vector(
                pelvis_wxyz, rotate_vector(target.wxyz, [0.0, 0.0, 1.0])
            )
            np.testing.assert_allclose(world_x, [0.0, 0.0, 1.0], atol=1.0e-12)
            self.assertAlmostEqual(float(world_y @ [0.0, 0.0, 1.0]), 0.0)
            self.assertAlmostEqual(float(world_z @ [0.0, 0.0, 1.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
