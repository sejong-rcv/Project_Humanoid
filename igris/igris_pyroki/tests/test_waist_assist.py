from __future__ import annotations

import unittest

import igris_pyroki
import igris_pyroki.waist_assist as waist_assist
import numpy as np

from igris_pyroki import HandPoses, Pose, RobotConfiguration
from igris_pyroki.constants import UPPER_BODY_FIXED_SDK_INDICES
from igris_pyroki.realtime.transforms import rotate_vector


class PalmFacingTargetPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.apply = getattr(waist_assist, "apply_palm_facing", None)
        self.assertIsNotNone(self.apply, "apply_palm_facing must be available")

    @staticmethod
    def targets(separation_m: float = 0.40) -> HandPoses:
        return HandPoses(
            left=Pose([0.0, -separation_m / 2.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
            right=Pose([0.0, separation_m / 2.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
        )

    def test_zero_weight_preserves_both_target_orientations(self) -> None:
        targets = self.targets()

        result = self.apply(targets, weight=0.0, min_separation_m=0.12)

        self.assertEqual(result.applied_weight, 0.0)
        np.testing.assert_array_equal(result.targets.left.wxyz, targets.left.wxyz)
        np.testing.assert_array_equal(result.targets.right.wxyz, targets.right.wxyz)

    def test_full_weight_points_local_positive_x_normals_at_each_other(self) -> None:
        result = self.apply(self.targets(), weight=1.0, min_separation_m=0.12)
        direction = result.targets.right.position - result.targets.left.position
        direction /= np.linalg.norm(direction)

        left_normal = rotate_vector(result.targets.left.wxyz, [1.0, 0.0, 0.0])
        right_normal = rotate_vector(result.targets.right.wxyz, [1.0, 0.0, 0.0])

        self.assertAlmostEqual(float(left_normal @ direction), 1.0, places=12)
        self.assertAlmostEqual(float(right_normal @ -direction), 1.0, places=12)
        self.assertAlmostEqual(result.max_angle_error_rad, 0.0, places=12)

    def test_full_weight_aligns_both_finger_directions_as_one_palm_plane(self) -> None:
        half_angle = np.pi / 4.0
        targets = HandPoses(
            left=Pose([0.0, -0.20, 0.0], [1.0, 0.0, 0.0, 0.0]),
            right=Pose(
                [0.0, 0.20, 0.0],
                [np.cos(half_angle), np.sin(half_angle), 0.0, 0.0],
            ),
        )

        result = self.apply(targets, weight=1.0, min_separation_m=0.12)
        left_fingers = rotate_vector(result.targets.left.wxyz, [0.0, 0.0, 1.0])
        right_fingers = rotate_vector(result.targets.right.wxyz, [0.0, 0.0, 1.0])

        self.assertAlmostEqual(float(left_fingers @ right_fingers), 1.0, places=12)
        self.assertAlmostEqual(result.finger_alignment_error_rad, 0.0, places=12)

    def test_close_hands_disable_constraint_without_changing_orientation(self) -> None:
        targets = self.targets(separation_m=0.05)

        result = self.apply(targets, weight=1.0, min_separation_m=0.12)

        self.assertEqual(result.applied_weight, 0.0)
        self.assertAlmostEqual(result.separation_m, 0.05, places=12)
        np.testing.assert_array_equal(result.targets.left.wxyz, targets.left.wxyz)
        np.testing.assert_array_equal(result.targets.right.wxyz, targets.right.wxyz)


class WaistAssistPolicyTest(unittest.TestCase):
    def test_pitch_assistance_uses_smooth_reach_band(self) -> None:
        config_type = getattr(igris_pyroki, "WaistAssistConfig", None)
        self.assertIsNotNone(config_type, "WaistAssistConfig must be publicly exported")
        config = config_type(enable_waist_pitch=True)

        self.assertEqual(config.pitch_assistance(0.75), 0.0)
        self.assertAlmostEqual(config.pitch_assistance(0.825), 0.5, places=12)
        self.assertEqual(config.pitch_assistance(0.90), 1.0)
        self.assertEqual(config.pitch_assistance(1.20), 1.0)

    def test_pitch_assistance_is_disabled_by_default(self) -> None:
        config = igris_pyroki.WaistAssistConfig()

        self.assertFalse(config.enable_waist_pitch)
        self.assertEqual(config.shoulder_roll_rest_weight, 10.0)
        self.assertEqual(config.pitch_assistance(1.20), 0.0)


class WaistAssistedBimanualIKTest(unittest.TestCase):
    def setUp(self) -> None:
        solver_type = getattr(igris_pyroki, "WaistAssistedBimanualIK", None)
        self.assertIsNotNone(
            solver_type, "WaistAssistedBimanualIK must be publicly exported"
        )
        self.ik = solver_type(
            igris_pyroki.WaistAssistConfig(enable_waist_pitch=True)
        )
        self.q0 = self.ik.default_configuration()

    def test_arm_prior_keeps_warm_start_but_biases_shoulder_roll_to_home(self) -> None:
        config = igris_pyroki.WaistAssistConfig(
            shoulder_roll_rest_weight=0.60,
        )
        ik = igris_pyroki.WaistAssistedBimanualIK(config)
        q_seed = ik.mapping.sdk_to_pyroki(ik.default_configuration().q_sdk)
        last = q_seed.copy()
        shoulder_roll = ik.mapping.sdk_to_pyroki_indices[[16, 23]]
        elbow_pitch = ik.mapping.sdk_to_pyroki_indices[[18, 25]]
        last[shoulder_roll] += [-0.20, 0.20]
        last[elbow_pitch] -= 0.10
        ik._last_q = last

        initial, rest, weights = ik._arm_solve_priors(q_seed)

        np.testing.assert_array_equal(initial[shoulder_roll], last[shoulder_roll])
        np.testing.assert_array_equal(rest[shoulder_roll], q_seed[shoulder_roll])
        np.testing.assert_array_equal(rest[elbow_pitch], last[elbow_pitch])
        np.testing.assert_array_equal(weights[shoulder_roll], [0.60, 0.60])

    def test_disabled_pitch_keeps_seed_pitch_for_long_reach(self) -> None:
        ik = igris_pyroki.WaistAssistedBimanualIK(
            igris_pyroki.WaistAssistConfig(enable_waist_pitch=False)
        )
        q0 = ik.default_configuration()
        hands = ik.forward(q0)
        workspace = ik.workspace

        def at_ratio(side: str, pose: Pose, ratio: float) -> Pose:
            shoulder = workspace.sides[side].shoulder_xyz_m
            direction = pose.position - shoulder
            direction /= np.linalg.norm(direction)
            return Pose(
                shoulder + direction * workspace.sides[side].max_radius_m * ratio,
                pose.wxyz,
            )

        targets = HandPoses(
            left=at_ratio("left", hands.left, 0.90),
            right=at_ratio("right", hands.right, 0.90),
        )

        result = ik.solve(q0, targets)

        self.assertEqual(result.diagnostics.pitch_assistance, 0.0)
        self.assertEqual(result.q_sdk[2], q0.q_sdk[2])

    def test_small_common_turn_recruits_yaw_without_roll(self) -> None:
        q_reference = self.q0.q_sdk.copy()
        q_reference[0] += 0.04
        targets = self.ik.forward(RobotConfiguration.from_sdk(q_reference))

        result = self.ik.solve(self.q0, targets)

        self.assertTrue(result.success, result.reasons)
        self.assertGreater(result.q_sdk[0] - self.q0.q_sdk[0], 0.005)
        self.assertEqual(result.q_sdk[1], self.q0.q_sdk[1])

    def test_pitch_waits_until_arm_reach_band(self) -> None:
        default_hands = self.ik.forward(self.q0)
        workspace = self.ik.workspace

        def at_ratio(side: str, pose: Pose, ratio: float) -> Pose:
            shoulder = workspace.sides[side].shoulder_xyz_m
            direction = pose.position - shoulder
            direction = direction / np.linalg.norm(direction)
            position = shoulder + direction * workspace.sides[side].max_radius_m * ratio
            return Pose(position, pose.wxyz)

        short_targets = HandPoses(
            left=at_ratio("left", default_hands.left, 0.72),
            right=at_ratio("right", default_hands.right, 0.72),
        )
        long_targets = HandPoses(
            left=at_ratio("left", default_hands.left, 0.88),
            right=at_ratio("right", default_hands.right, 0.88),
        )

        self.ik.reset(self.q0)
        short = self.ik.solve(self.q0, short_targets)
        self.ik.reset(self.q0)
        long = self.ik.solve(self.q0, long_targets)

        self.assertEqual(short.diagnostics.pitch_assistance, 0.0)
        self.assertGreater(long.diagnostics.pitch_assistance, 0.8)
        self.assertLess(abs(short.q_sdk[2] - self.q0.q_sdk[2]), 0.005)
        self.assertGreater(
            abs(long.q_sdk[2] - self.q0.q_sdk[2]),
            abs(short.q_sdk[2] - self.q0.q_sdk[2]) + 0.005,
        )

    def test_roll_legs_and_neck_are_preserved_exactly(self) -> None:
        q_seed = self.q0.q_sdk.copy()
        q_seed[1] += 0.03
        q_seed[3:15] += np.linspace(-0.01, 0.01, 12)
        q_seed[29:31] += [0.02, -0.02]
        configuration = RobotConfiguration.from_sdk(q_seed)
        targets = self.ik.forward(configuration)

        result = self.ik.solve(configuration, targets)

        fixed = np.concatenate(([1], UPPER_BODY_FIXED_SDK_INDICES))
        np.testing.assert_array_equal(result.q_sdk[fixed], q_seed[fixed])

    def test_solver_reports_applied_palm_facing_relation(self) -> None:
        targets = self.ik.forward(self.q0)

        result = self.ik.solve(self.q0, targets, palm_facing_weight=1.0)

        self.assertTrue(result.success, result.reasons)
        self.assertEqual(result.diagnostics.palm_facing_weight, 1.0)
        self.assertGreater(result.diagnostics.hand_separation_m, 0.40)
        self.assertLess(result.diagnostics.palm_angle_error_rad, 0.15)
        self.assertLess(result.diagnostics.finger_alignment_error_rad, 0.15)

    def test_translated_hands_are_solved_with_actual_palms_facing(self) -> None:
        hands = self.ik.forward(self.q0)
        targets = HandPoses(
            left=Pose(
                hands.left.position + np.asarray([0.08, -0.03, 0.02]),
                hands.left.wxyz,
            ),
            right=Pose(
                hands.right.position + np.asarray([0.08, 0.03, 0.02]),
                hands.right.wxyz,
            ),
        )

        result = self.ik.solve(self.q0, targets, palm_facing_weight=1.0)

        self.assertTrue(result.success, result.reasons)
        self.assertLess(result.diagnostics.palm_angle_error_rad, 1e-3)
        self.assertLess(result.diagnostics.finger_alignment_error_rad, 1e-3)

    def test_solver_rejects_invalid_palm_facing_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, "palm_facing_weight"):
            self.ik.solve(
                self.q0,
                self.ik.forward(self.q0),
                palm_facing_weight=1.01,
            )


if __name__ == "__main__":
    unittest.main()
