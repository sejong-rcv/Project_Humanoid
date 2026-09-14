from __future__ import annotations

import math
import unittest

import numpy as np

from igris_ik._rigid import rotate_vector
from igris_ik.geometry import HandPoses, Pose
from tests.cuda import CUDA_AVAILABLE


class PalmTwistTargetTest(unittest.TestCase):
    def setUp(self) -> None:
        from igris_ik.palm_facing import palm_facing_hand_root_targets

        hands = HandPoses(
            Pose([0.3, 0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.3, -0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
        )
        self.hands = palm_facing_hand_root_targets(
            hands,
            pelvis_wxyz=[1.0, 0.0, 0.0, 0.0],
        )

    def test_mirrored_local_y_rotation_keeps_centers_and_palms_opposed(self) -> None:
        """Catches using the palm-center line instead of mirrored hand Y axes."""

        from igris_ik.palm_facing import palm_center_poses
        from igris_ik.palm_twist import palm_twist_hand_root_targets

        before = palm_center_poses(self.hands)
        targets = palm_twist_hand_root_targets(
            self.hands,
            twist_angle_rad=math.pi / 2.0,
        )
        after = palm_center_poses(targets)

        np.testing.assert_allclose(after.left.position, before.left.position, atol=1e-12)
        np.testing.assert_allclose(
            after.right.position, before.right.position, atol=1e-12
        )
        np.testing.assert_allclose(
            rotate_vector(after.left.wxyz, [1.0, 0.0, 0.0]),
            [1.0, 0.0, 0.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rotate_vector(after.right.wxyz, [1.0, 0.0, 0.0]),
            [-1.0, 0.0, 0.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rotate_vector(after.left.wxyz, [0.0, -1.0, 0.0]),
            [0.0, 0.0, 1.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rotate_vector(after.right.wxyz, [0.0, 1.0, 0.0]),
            [0.0, 0.0, 1.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rotate_vector(after.left.wxyz, [0.0, 0.0, 1.0]),
            [0.0, 1.0, 0.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rotate_vector(after.right.wxyz, [0.0, 0.0, 1.0]),
            [0.0, 1.0, 0.0],
            atol=1e-12,
        )

    def test_zero_angle_is_an_exact_noop(self) -> None:
        """Catches unnecessary pose reconstruction or translation at zero."""

        from igris_ik.palm_twist import palm_twist_hand_root_targets

        targets = palm_twist_hand_root_targets(
            self.hands,
            twist_angle_rad=0.0,
        )

        self.assertIs(targets, self.hands)

    def test_angle_is_validated_and_y_axis_does_not_require_a_palm_gap(self) -> None:
        """Catches accepting a non-finite angle or deriving the axis from position."""

        from igris_ik.palm_facing import palm_center_poses
        from igris_ik.palm_twist import palm_twist_hand_root_targets

        with self.assertRaisesRegex(ValueError, "twist_angle_rad"):
            palm_twist_hand_root_targets(
                self.hands,
                twist_angle_rad=float("nan"),
            )
        coincident = HandPoses(
            Pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0]),
        )
        targets = palm_twist_hand_root_targets(
            coincident,
            twist_angle_rad=0.1,
        )
        before = palm_center_poses(coincident)
        after = palm_center_poses(targets)
        np.testing.assert_allclose(after.left.position, before.left.position)
        np.testing.assert_allclose(after.right.position, before.right.position)


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class PalmTwistSolveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik.hand_ik import (
            BimanualIK,
            WristAxisAlignmentIK,
            WristOrientationIK,
        )

        cls.ground_ik = WristAxisAlignmentIK()
        cls.facing_ik = WristOrientationIK()
        cls.pose_ik = BimanualIK()
        default = cls.ground_ik.default_configuration()
        for ik in (cls.ground_ik, cls.facing_ik, cls.pose_ik):
            ik.warmup(default)

    def test_solve_uses_approach_as_rest_and_preserves_non_arm_joints(self) -> None:
        """Catches seeding from measured/facing q or opening fixed joints."""

        from igris_ik.constants import ARM_SDK_INDICES
        from igris_ik.palm_approach import (
            solve_minimum_motion_palm_approach,
        )
        from igris_ik.palm_facing import (
            palm_center_poses,
            solve_ground_aligned_facing_palms,
        )
        from igris_ik.palm_twist import solve_parallel_palm_twist

        measured = self.ground_ik.default_configuration()
        facing = solve_ground_aligned_facing_palms(
            self.ground_ik,
            self.facing_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )
        approach = solve_minimum_motion_palm_approach(
            self.pose_ik,
            facing,
            approach_ratio=0.25,
            minimum_gap_m=0.1,
        )
        twist = solve_parallel_palm_twist(
            self.pose_ik,
            approach,
            twist_angle_rad=math.radians(15.0),
        )

        fixed = np.setdiff1d(np.arange(31), ARM_SDK_INDICES)
        np.testing.assert_array_equal(
            twist.configuration.q_sdk[fixed], approach.configuration.q_sdk[fixed]
        )
        approach_centers = palm_center_poses(approach.solved_hands)
        target_centers = palm_center_poses(twist.target_hands)
        np.testing.assert_allclose(
            target_centers.left.position, approach_centers.left.position, atol=1e-12
        )
        np.testing.assert_allclose(
            target_centers.right.position, approach_centers.right.position, atol=1e-12
        )
        self.assertAlmostEqual(twist.twist_angle_rad, math.radians(15.0))
        self.assertAlmostEqual(twist.target_gap_m, approach.actual_gap_m)
        self.assertIs(twist.result, twist.ik_result)


if __name__ == "__main__":
    unittest.main()
