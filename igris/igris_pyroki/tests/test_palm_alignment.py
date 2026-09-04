from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki._rigid import rotate_vector
from igris_pyroki.geometry import HandPoses, Pose


class PalmAlignmentTest(unittest.TestCase):
    def test_mirrored_hand_y_axes_are_ground_normal(self) -> None:
        from igris_pyroki.palm_alignment import ground_normal_hand_root_targets

        hands = HandPoses(
            Pose([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.1, -0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
        )

        targets = ground_normal_hand_root_targets(
            hands, pelvis_wxyz=[1.0, 0.0, 0.0, 0.0]
        )

        for source, target, y_sign in (
            (hands.left, targets.left, -1.0),
            (hands.right, targets.right, 1.0),
        ):
            np.testing.assert_allclose(target.position, source.position)
            y_axis = rotate_vector(target.wxyz, [0.0, y_sign, 0.0])
            x_axis = rotate_vector(target.wxyz, [1.0, 0.0, 0.0])
            z_axis = rotate_vector(target.wxyz, [0.0, 0.0, 1.0])
            np.testing.assert_allclose(y_axis, [0.0, 0.0, 1.0], atol=1.0e-12)
            self.assertAlmostEqual(float(x_axis @ [0.0, 0.0, 1.0]), 0.0)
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

        for source, target, y_sign in (
            (hands.left, targets.left, -1.0),
            (hands.right, targets.right, 1.0),
        ):
            current_x = rotate_vector(source.wxyz, [1.0, 0.0, 0.0])
            current_x[2] = 0.0
            current_x /= np.linalg.norm(current_x)
            target_x = rotate_vector(target.wxyz, [1.0, 0.0, 0.0])
            np.testing.assert_allclose(target_x, current_x, atol=1.0e-12)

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

        for target, y_sign in (
            (targets.left, -1.0),
            (targets.right, 1.0),
        ):
            world_y = rotate_vector(
                pelvis_wxyz, rotate_vector(target.wxyz, [0.0, y_sign, 0.0])
            )
            world_x = rotate_vector(
                pelvis_wxyz, rotate_vector(target.wxyz, [1.0, 0.0, 0.0])
            )
            world_z = rotate_vector(
                pelvis_wxyz, rotate_vector(target.wxyz, [0.0, 0.0, 1.0])
            )
            np.testing.assert_allclose(world_y, [0.0, 0.0, 1.0], atol=1.0e-12)
            self.assertAlmostEqual(float(world_x @ [0.0, 0.0, 1.0]), 0.0)
            self.assertAlmostEqual(float(world_z @ [0.0, 0.0, 1.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
