from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki import Pose
from igris_pyroki.constants import FIXED_SDK_INDICES
from igris_pyroki.solver import BimanualIK


class SolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = BimanualIK()
        cls.q0 = cls.ik.default_configuration()

    def test_default_fk_matches_validated_reference(self) -> None:
        hands = self.ik.forward(self.q0)
        np.testing.assert_allclose(
            hands.left.position,
            [-0.01957256905734539, 0.23334521055221558, -0.17067229747772217],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            hands.left.wxyz,
            [0.07597768714358809, -0.6992075132736404, 0.7105586213205414, -0.021040202115343354],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            hands.right.position,
            [-0.005710345692932606, -0.23402786254882812, -0.17060139775276184],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            hands.right.wxyz,
            [0.09585140009818707, 0.6891539115105856, 0.7171319170296333, 0.04001510872508518],
            atol=1e-6,
        )

    def test_default_collision_model_protects_pelvis_and_outer_hips(self) -> None:
        protected_links = {
            "pelvis",
            "l_hip_frame",
            "l_hip_bracket",
            "r_hip_frame",
            "r_hip_bracket",
        }

        self.assertTrue(protected_links.issubset(self.ik.collision_spheres))
        self.assertGreater(
            self.ik.minimum_self_collision_distance(self.q0),
            self.ik.config.collision_margin_m,
        )

    def test_reachable_left_right_and_bimanual_targets(self) -> None:
        hands = self.ik.forward(self.q0)
        cases = (
            (hands.left.translated([0.03, 0.0, 0.0]), hands.right),
            (hands.left, hands.right.translated([0.03, 0.0, 0.0])),
            (
                hands.left.translated([0.02, 0.0, 0.0]),
                hands.right.translated([0.02, 0.0, 0.0]),
            ),
        )
        for left, right in cases:
            with self.subTest(left=left.position, right=right.position):
                result = self.ik.solve(self.q0, left, right)
                self.assertTrue(result.success, result.reasons)
                np.testing.assert_array_equal(
                    result.q_sdk[FIXED_SDK_INDICES],
                    self.q0.q_sdk[FIXED_SDK_INDICES],
                )
                self.assertIsNotNone(result.diagnostics)

    def test_elbow_outward_target_preserves_hands_and_moves_elbows_outward(self) -> None:
        """Catches ignoring the elbow posture task in redundant arm IK."""

        self.ik.reset(self.q0)
        hands = self.ik.forward(self.q0)
        initial_outward = np.asarray(
            self.ik.elbow_outward_coordinates(self.q0)
        )

        result = self.ik.solve_with_elbow_outward_targets(
            self.q0,
            hands.left,
            hands.right,
            initial_outward + 0.02,
        )
        solved_outward = np.asarray(
            self.ik.elbow_outward_coordinates(result.configuration)
        )

        self.assertTrue(result.success, result.reasons)
        self.assertTrue(np.all(solved_outward > initial_outward + 0.005))
        self.assertLessEqual(
            result.diagnostics.max_position_error_m,
            self.ik.config.max_position_error_m,
        )
        self.assertLessEqual(
            result.diagnostics.max_orientation_error_rad,
            self.ik.config.max_orientation_error_rad,
        )

    def test_unreachable_target_returns_failure_instead_of_raising(self) -> None:
        hands = self.ik.forward(self.q0)
        result = self.ik.solve(
            self.q0,
            Pose([5.0, 0.0, 0.0], hands.left.wxyz),
            hands.right,
        )
        self.assertFalse(result.success)
        self.assertIn("position_residual", result.reasons)

    def test_torso_upper_arm_clearance_distinguishes_home_from_inward_arm(self) -> None:
        """Catches ignoring torso-to-upper-arm collision geometry."""

        home_clearance = self.ik.minimum_self_collision_distance(self.q0)
        self.assertGreater(home_clearance, self.ik.config.collision_margin_m)

        inward_q = self.q0.q_sdk.copy()
        inward_q[[15, 16, 17]] = [
            math.radians(30.0),
            math.radians(-10.0),
            0.0,
        ]
        inward_clearance = self.ik.minimum_self_collision_distance(inward_q)
        self.assertLess(inward_clearance, self.ik.config.collision_margin_m)

    def test_collision_path_stops_before_first_clearance_violation(self) -> None:
        """Catches checking only the final IK residual instead of the path."""

        inward_q = self.q0.q_sdk.copy()
        inward_q[[15, 16, 17]] = [
            math.radians(30.0),
            math.radians(-10.0),
            0.0,
        ]

        check = self.ik.check_self_collision_path(
            self.q0,
            inward_q,
        )

        self.assertFalse(check.collision_free)
        self.assertIsNotNone(check.first_blocked_fraction)
        self.assertLess(check.first_blocked_fraction, 1.01)
        # The expanded pelvis/hip envelope may catch the hand before the
        # torso catches the upper arm. The path contract is to stop at that
        # first violation while retaining the immediately preceding sample.
        self.assertGreater(check.checked_samples, 1)
        self.assertLess(
            check.min_collision_distance_m,
            self.ik.config.collision_margin_m,
        )
        self.assertGreater(
            self.ik.minimum_self_collision_distance(
                check.last_safe_configuration
            ),
            self.ik.config.collision_margin_m,
        )

    def test_replace_collision_spheres_rebuilds_the_active_model(self) -> None:
        original = self.ik.collision_spheres
        replacement = {
            "torso": {"centers": [[0.0, 0.0, 0.18]], "radii": [0.02]},
            "l_upper_arm": {
                "centers": [[0.0, 0.0, -0.12]],
                "radii": [0.02],
            },
        }

        try:
            self.ik.replace_collision_spheres(replacement)

            self.assertEqual(self.ik.collision_spheres, replacement)
            self.assertEqual(self.ik.collision.coll.get_batch_axes(), (2,))
        finally:
            self.ik.replace_collision_spheres(original)

    def test_malformed_configuration_raises_value_error(self) -> None:
        hands = self.ik.forward(self.q0)
        with self.assertRaises(ValueError):
            self.ik.solve(np.zeros(30), hands.left, hands.right)


if __name__ == "__main__":
    unittest.main()
