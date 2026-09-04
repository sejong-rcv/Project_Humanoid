from __future__ import annotations

import unittest

import numpy as np

class WristOrientationIKTest(unittest.TestCase):
    def test_only_wrist_yaw_roll_pitch_can_change(self) -> None:
        from igris_pyroki.constants import WRIST_SDK_INDICES
        from igris_pyroki.wrist_orientation import WristOrientationIK

        ik = WristOrientationIK()

        q0 = ik.default_configuration()
        q_target = q0.q_sdk.copy()
        q_target[WRIST_SDK_INDICES] += [0.03, -0.04, 0.02, -0.03, 0.04, -0.02]
        target = ik.forward(q_target)

        result = ik.solve(q0, target.left, target.right)

        fixed = np.setdiff1d(np.arange(31), WRIST_SDK_INDICES)
        np.testing.assert_array_equal(result.q_sdk[fixed], q0.q_sdk[fixed])
        self.assertTrue(result.success, result.reasons)
        self.assertGreater(
            float(np.max(np.abs(result.q_sdk[WRIST_SDK_INDICES] - q0.q_sdk[WRIST_SDK_INDICES]))),
            1.0e-4,
        )

    def test_new_measured_shoulder_pose_is_used_without_temporal_carryover(self) -> None:
        from igris_pyroki.constants import WRIST_SDK_INDICES
        from igris_pyroki.wrist_orientation import WristOrientationIK

        ik = WristOrientationIK()
        q0 = ik.default_configuration()
        first_target = ik.forward(q0)
        ik.solve(q0, first_target.left, first_target.right)

        measured = q0.q_sdk.copy()
        measured[[15, 16, 17, 18, 22, 23, 24, 25]] += 0.20
        target_q = measured.copy()
        target_q[WRIST_SDK_INDICES] += [0.01, -0.02, 0.01, -0.01, 0.02, -0.01]
        target = ik.forward(target_q)

        result = ik.solve(measured, target.left, target.right)

        non_wrist_arm = np.asarray([15, 16, 17, 18, 22, 23, 24, 25])
        np.testing.assert_array_equal(
            result.q_sdk[non_wrist_arm], measured[non_wrist_arm]
        )
        self.assertTrue(result.success, result.reasons)
        actual = ik.forward(result.configuration)
        self.assertAlmostEqual(
            result.diagnostics.left_position_error_m,
            float(np.linalg.norm(actual.left.position - target.left.position)),
            places=7,
        )


if __name__ == "__main__":
    unittest.main()
