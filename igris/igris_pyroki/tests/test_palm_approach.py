from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose


class PalmApproachTargetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.hands = HandPoses(
            Pose([0.3, 0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.3, -0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
        )

    def test_ratio_preserves_midpoint_and_reaches_minimum_gap(self) -> None:
        from igris_pyroki.palm_approach import palm_approach_hand_root_targets
        from igris_pyroki.palm_facing import palm_center_poses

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
        from igris_pyroki.palm_approach import palm_approach_hand_root_targets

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
        from igris_pyroki.palm_approach import palm_approach_hand_root_targets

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


class PalmApproachSolveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_pyroki.solver import BimanualIK
        from igris_pyroki.wrist_orientation import (
            WristAxisAlignmentIK,
            WristOrientationIK,
        )

        cls.ground_ik = WristAxisAlignmentIK()
        cls.facing_ik = WristOrientationIK()
        cls.approach_ik = BimanualIK()

    def test_full_arm_solve_reduces_gap_and_preserves_fixed_joints(self) -> None:
        from igris_pyroki.constants import ARM_SDK_INDICES
        from igris_pyroki.palm_approach import (
            palm_gap_m,
            solve_minimum_motion_palm_approach,
        )
        from igris_pyroki.palm_facing import (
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
        np.testing.assert_allclose(
            approach.target_hands.left.wxyz,
            facing.solved_hands.left.wxyz,
            atol=1.0e-12,
        )
        self.assertIs(approach.result, approach.ik_result)

    def test_collision_aware_route_uses_clear_direct_path_without_waypoint(self) -> None:
        """Catches unnecessary elbow detours when the direct path is clear."""

        from igris_pyroki.palm_approach import solve_collision_aware_palm_approach
        from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms

        measured = self.ground_ik.default_configuration()
        facing = solve_ground_aligned_facing_palms(
            self.ground_ik,
            self.facing_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )

        route = solve_collision_aware_palm_approach(
            self.approach_ik,
            facing,
            approach_ratio=0.25,
            minimum_gap_m=0.1,
        )

        self.assertTrue(route.success)
        self.assertEqual(route.mode, "direct")
        self.assertIsNone(route.waypoint_configuration)
        self.assertEqual(route.elbow_outward_offset_m, 0.0)
        self.assertGreaterEqual(route.min_collision_distance_m, 0.005)
        self.assertGreater(route.timing.ik_s, 0.0)
        self.assertGreater(route.timing.collision_s, 0.0)
        self.assertEqual(route.timing.detour_s, 0.0)
        self.assertEqual(route.timing.ik_calls, 1)
        self.assertEqual(route.timing.path_checks, 1)
        self.assertGreaterEqual(route.timing.total_s,
                                route.timing.ik_s + route.timing.collision_s)

    def test_collision_aware_route_selects_smallest_motion_valid_detour(self) -> None:
        """Catches accepting a larger elbow offset when a shorter route exists."""

        from igris_pyroki.configuration import RobotConfiguration
        from igris_pyroki.palm_approach import (
            solve_collision_aware_palm_approach,
            solve_minimum_motion_palm_approach,
        )
        from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
        from igris_pyroki.result import IKResult
        from igris_pyroki.solver import CollisionPathCheck

        measured = self.ground_ik.default_configuration()
        facing = solve_ground_aligned_facing_palms(
            self.ground_ik,
            self.facing_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )
        direct = solve_minimum_motion_palm_approach(
            self.approach_ik,
            facing,
            approach_ratio=0.25,
            minimum_gap_m=0.1,
        )

        class FakeIK:
            def reset(self, _configuration):
                return None

            def elbow_outward_coordinates(self, _configuration):
                return np.zeros(2)

            def solve_with_elbow_outward_targets(
                self, configuration, _left, _right, target_outward
            ):
                offset = float(target_outward[0])
                q = configuration.q_sdk.copy()
                is_waypoint = configuration is facing.configuration
                q[15] = facing.configuration.q_sdk[15] + offset
                if not is_waypoint:
                    q[16] = 0.01
                return IKResult(
                    RobotConfiguration.from_sdk(q),
                    success=True,
                    collision_free=True,
                    diagnostics=direct.result.diagnostics,
                )

            def check_self_collision_path(self, start, end):
                if end is direct.configuration:
                    return CollisionPathCheck(False, -0.001, 2, 0.5, start)
                offset = float(
                    end.q_sdk[15] - facing.configuration.q_sdk[15]
                )
                clear = offset >= 0.03 - 1.0e-12
                return CollisionPathCheck(
                    clear,
                    0.006 if clear else 0.001,
                    2,
                    None if clear else 0.5,
                    end if clear else start,
                )

            def forward(self, _configuration):
                return direct.solved_hands

        with patch(
            "igris_pyroki.palm_approach.solve_minimum_motion_palm_approach",
            return_value=direct,
        ):
            route = solve_collision_aware_palm_approach(
                FakeIK(),
                facing,
                approach_ratio=0.25,
                minimum_gap_m=0.1,
                elbow_outward_offsets_m=(0.01, 0.03, 0.05),
            )

        self.assertTrue(route.success)
        self.assertEqual(route.mode, "detour")
        self.assertAlmostEqual(route.elbow_outward_offset_m, 0.03)
        self.assertIsNotNone(route.waypoint_configuration)
        self.assertGreaterEqual(route.min_collision_distance_m, 0.005)

    def test_collision_aware_route_starts_at_previous_certified_endpoint(self) -> None:
        """Sequential planning must check the adjacent segment, not the anchor."""

        from igris_pyroki.configuration import RobotConfiguration
        from igris_pyroki.palm_approach import (
            solve_collision_aware_palm_approach,
            solve_minimum_motion_palm_approach,
        )
        from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
        from igris_pyroki.solver import CollisionPathCheck

        measured = self.ground_ik.default_configuration()
        facing = solve_ground_aligned_facing_palms(
            self.ground_ik,
            self.facing_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )
        direct = solve_minimum_motion_palm_approach(
            self.approach_ik,
            facing,
            approach_ratio=0.25,
            minimum_gap_m=0.1,
        )
        previous_q = facing.configuration.q_sdk.copy()
        previous_q[15] += 0.02
        previous = RobotConfiguration.from_sdk(previous_q)
        checked_starts: list[RobotConfiguration] = []

        class FakeIK:
            def check_self_collision_path(self, start, end):
                checked_starts.append(start)
                return CollisionPathCheck(True, 0.006, 2, None, end)

        with patch(
            "igris_pyroki.palm_approach.solve_minimum_motion_palm_approach",
            return_value=direct,
        ) as solve:
            route = solve_collision_aware_palm_approach(
                FakeIK(),
                facing,
                approach_ratio=0.25,
                minimum_gap_m=0.1,
                start_configuration=previous,
            )

        self.assertTrue(route.success)
        self.assertIs(checked_starts[0], previous)
        self.assertIs(
            solve.call_args.kwargs["start_configuration"],
            previous,
        )


if __name__ == "__main__":
    unittest.main()
