from __future__ import annotations

import unittest

import igris_pyroki
import numpy as np

from igris_pyroki import HandPoses, Pose, RobotConfiguration
from igris_pyroki.constants import UPPER_BODY_FIXED_SDK_INDICES


class WaistAssistPolicyTest(unittest.TestCase):
    def test_pitch_assistance_uses_smooth_reach_band(self) -> None:
        config_type = getattr(igris_pyroki, "WaistAssistConfig", None)
        self.assertIsNotNone(config_type, "WaistAssistConfig must be publicly exported")
        config = config_type()

        self.assertEqual(config.pitch_assistance(0.75), 0.0)
        self.assertAlmostEqual(config.pitch_assistance(0.825), 0.5, places=12)
        self.assertEqual(config.pitch_assistance(0.90), 1.0)
        self.assertEqual(config.pitch_assistance(1.20), 1.0)


class WaistAssistedBimanualIKTest(unittest.TestCase):
    def setUp(self) -> None:
        solver_type = getattr(igris_pyroki, "WaistAssistedBimanualIK", None)
        self.assertIsNotNone(
            solver_type, "WaistAssistedBimanualIK must be publicly exported"
        )
        self.ik = solver_type()
        self.q0 = self.ik.default_configuration()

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


if __name__ == "__main__":
    unittest.main()
