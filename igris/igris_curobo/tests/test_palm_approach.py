from __future__ import annotations

import unittest

import numpy as np

from igris_ik.geometry import HandPoses, Pose
from tests.cuda import CUDA_AVAILABLE


class PalmApproachTargetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.hands = HandPoses(
            Pose([0.3, 0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.3, -0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
        )

    def test_ratio_preserves_midpoint_and_reaches_minimum_gap(self) -> None:
        from igris_ik.palm_approach import palm_approach_hand_root_targets
        from igris_ik.palm_facing import palm_center_poses

        halfway = palm_approach_hand_root_targets(
            self.hands,
            approach_ratio=0.5,
            minimum_gap_m=0.1,
        )
        closed = palm_approach_hand_root_targets(
            self.hands,
            approach_ratio=1.0,
            minimum_gap_m=0.1,
        )
        start_centers = palm_center_poses(self.hands)
        halfway_centers = palm_center_poses(halfway)
        closed_centers = palm_center_poses(closed)

        start_midpoint = 0.5 * (
            start_centers.left.position + start_centers.right.position
        )
        halfway_midpoint = 0.5 * (
            halfway_centers.left.position + halfway_centers.right.position
        )
        closed_midpoint = 0.5 * (
            closed_centers.left.position + closed_centers.right.position
        )
        np.testing.assert_allclose(halfway_midpoint, start_midpoint, atol=1.0e-12)
        np.testing.assert_allclose(closed_midpoint, start_midpoint, atol=1.0e-12)
        self.assertAlmostEqual(
            np.linalg.norm(
                halfway_centers.right.position - halfway_centers.left.position
            ),
            0.25,
        )
        self.assertAlmostEqual(
            np.linalg.norm(
                closed_centers.right.position - closed_centers.left.position
            ),
            0.1,
        )
        np.testing.assert_array_equal(halfway.left.wxyz, self.hands.left.wxyz)
        np.testing.assert_array_equal(halfway.right.wxyz, self.hands.right.wxyz)

    def test_target_never_expands_hands_already_inside_minimum_gap(self) -> None:
        from igris_ik.palm_approach import palm_approach_hand_root_targets

        close_hands = HandPoses(
            Pose([0.3, 0.04, 0.4], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.3, -0.04, 0.4], [1.0, 0.0, 0.0, 0.0]),
        )
        targets = palm_approach_hand_root_targets(
            close_hands,
            approach_ratio=1.0,
            minimum_gap_m=0.1,
        )

        np.testing.assert_array_equal(targets.left.position, close_hands.left.position)
        np.testing.assert_array_equal(targets.right.position, close_hands.right.position)

    def test_ratio_and_gap_are_validated(self) -> None:
        from igris_ik.palm_approach import palm_approach_hand_root_targets

        for invalid_ratio in (-0.01, 1.01, float("nan")):
            with self.subTest(approach_ratio=invalid_ratio):
                with self.assertRaisesRegex(ValueError, "approach_ratio"):
                    palm_approach_hand_root_targets(
                        self.hands,
                        approach_ratio=invalid_ratio,
                        minimum_gap_m=0.1,
                    )
        with self.assertRaisesRegex(ValueError, "minimum_gap_m"):
            palm_approach_hand_root_targets(
                self.hands,
                approach_ratio=0.5,
                minimum_gap_m=-0.1,
            )


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class PalmApproachSolveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik.hand_ik import (
            BimanualIK,
            WristAxisAlignmentIK,
            WristOrientationIK,
        )

        cls.ground_ik = WristAxisAlignmentIK()
        cls.facing_ik = WristOrientationIK()
        cls.approach_ik = BimanualIK()
        default = cls.ground_ik.default_configuration()
        for ik in (cls.ground_ik, cls.facing_ik, cls.approach_ik):
            ik.warmup(default)

    def test_full_arm_solve_reduces_gap_and_preserves_fixed_joints(self) -> None:
        from igris_ik.constants import ARM_SDK_INDICES
        from igris_ik.palm_approach import (
            palm_gap_m,
            solve_minimum_motion_palm_approach,
        )
        from igris_ik.palm_facing import (
            solve_ground_aligned_facing_palms,
        )

        measured = self.ground_ik.default_configuration()
        facing = solve_ground_aligned_facing_palms(
            self.ground_ik,
            self.facing_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )
        approach = solve_minimum_motion_palm_approach(
            self.approach_ik,
            facing,
            approach_ratio=0.25,
            minimum_gap_m=0.1,
        )

        fixed = np.setdiff1d(np.arange(31), ARM_SDK_INDICES)
        np.testing.assert_array_equal(
            approach.configuration.q_sdk[fixed], facing.configuration.q_sdk[fixed]
        )
        self.assertLess(
            palm_gap_m(approach.solved_hands),
            palm_gap_m(facing.solved_hands),
        )
        self.assertAlmostEqual(
            approach.target_gap_m,
            approach.initial_gap_m
            - 0.25 * (approach.initial_gap_m - 0.1),
        )
        # Pose renormalizes on construction, so the translated target keeps the facing
        # orientation to within one ulp rather than bit for bit.
        np.testing.assert_allclose(
            approach.target_hands.left.wxyz,
            facing.solved_hands.left.wxyz,
            atol=1.0e-12,
        )
        self.assertIs(approach.result, approach.ik_result)


if __name__ == "__main__":
    unittest.main()
