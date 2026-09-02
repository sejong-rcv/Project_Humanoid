from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki import Pose, RealtimeUpperBodyIK, UpperBodyPoses
from igris_pyroki.constants import UPPER_BODY_FIXED_SDK_INDICES


class RealtimeUpperBodySolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = RealtimeUpperBodyIK()
        cls.q0 = cls.ik.default_configuration()
        cls.ik.warmup(cls.q0)

    def setUp(self) -> None:
        self.ik.reset(self.q0)

    def test_staged_solver_tracks_waist_and_hands_without_changing_fixed_joints(self) -> None:
        q_reference = self.q0.q_sdk.copy()
        q_reference[[0, 1, 2]] += [0.04, -0.02, 0.03]
        q_reference[[15, 22]] += [0.03, -0.03]

        result = self.ik.solve(self.q0, self.ik.forward(q_reference))

        self.assertTrue(result.success, result.reasons)
        np.testing.assert_array_equal(
            result.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
            self.q0.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
        )
        self.assertLess(result.diagnostics.torso_position_error_m, 0.008)
        self.assertLess(result.diagnostics.max_hand_position_error_m, 0.008)

    def test_failed_target_returns_last_valid_configuration(self) -> None:
        valid = self.ik.solve(self.q0, self.ik.forward(self.q0))
        self.assertTrue(valid.success, valid.reasons)
        base = self.ik.forward(self.q0)
        unreachable = UpperBodyPoses(
            torso=base.torso,
            left=Pose(base.left.position + [10.0, 0.0, 0.0], base.left.wxyz),
            right=base.right,
        )

        failed = self.ik.solve(self.q0, unreachable)

        self.assertFalse(failed.success)
        np.testing.assert_array_equal(failed.q_sdk, valid.q_sdk)


if __name__ == "__main__":
    unittest.main()
