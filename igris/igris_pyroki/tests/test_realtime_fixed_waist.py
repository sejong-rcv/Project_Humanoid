from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki import (
    RealtimeBimanualIK,
    RealtimeBimanualSolverConfig,
    RobotConfiguration,
    UpperBodyIK,
    UpperBodyPoses,
)
from igris_pyroki.constants import FIXED_SDK_INDICES
from igris_pyroki.realtime.fixed_waist import FixedWaistUpperBodyAdapter
from igris_pyroki.realtime.home import SDK_GUI_HOME_Q


class RealtimeFixedWaistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.solver = RealtimeBimanualIK(
            RealtimeBimanualSolverConfig(max_iterations=3)
        )
        cls.upper_body = UpperBodyIK()
        cls.home = RobotConfiguration.from_sdk(SDK_GUI_HOME_Q)

    def setUp(self) -> None:
        self.solver.reset(self.home)

    def test_realtime_solver_preserves_all_non_arm_axes_bitwise(self) -> None:
        targets = self.solver.forward(self.home)

        result = self.solver.solve(
            self.home,
            targets.left.translated([0.002, 0.0, 0.0]),
            targets.right,
        )

        self.assertTrue(result.success, result.reasons)
        np.testing.assert_array_equal(
            result.q_sdk[FIXED_SDK_INDICES],
            self.home.q_sdk[FIXED_SDK_INDICES],
        )

    def test_upper_body_adapter_ignores_torso_command(self) -> None:
        adapter = FixedWaistUpperBodyAdapter(self.solver)
        adapter.reset(self.home)
        targets = adapter.forward(self.home)
        moved_torso = UpperBodyPoses(
            targets.torso.translated([0.1, 0.0, 0.0]),
            targets.left,
            targets.right,
        )

        result = adapter.solve(self.home, moved_torso)

        self.assertTrue(result.success, result.reasons)
        np.testing.assert_array_equal(
            result.q_sdk[FIXED_SDK_INDICES],
            self.home.q_sdk[FIXED_SDK_INDICES],
        )
        self.assertIsNotNone(result.diagnostics)
        self.assertEqual(result.diagnostics.torso_position_error_m, 0.0)
        self.assertEqual(result.diagnostics.torso_orientation_error_rad, 0.0)

    def test_reset_uses_measured_home_as_realtime_session_default(self) -> None:
        adapter = FixedWaistUpperBodyAdapter(self.solver)

        adapter.reset(self.home)

        np.testing.assert_array_equal(
            adapter.default_configuration().q_sdk,
            self.home.q_sdk,
        )

    def test_nonpositive_iteration_budget_is_rejected_before_robot_load(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_iterations"):
            RealtimeBimanualIK(
                RealtimeBimanualSolverConfig(max_iterations=0)
            )

    def test_warmup_accepts_measured_home(self) -> None:
        adapter = FixedWaistUpperBodyAdapter(self.solver)

        adapter.warmup(self.home)
        targets = adapter.forward(self.home)
        result = adapter.solve(self.home, targets)

        self.assertTrue(result.success, result.reasons)
        np.testing.assert_array_equal(
            adapter.default_configuration().q_sdk,
            self.home.q_sdk,
        )

    def test_torso_inclusive_fk_matches_upper_body_fk(self) -> None:
        expected = self.upper_body.forward(self.home)

        actual = self.solver.forward_upper_body(self.home)

        for actual_pose, expected_pose in zip(
            (actual.torso, actual.left, actual.right),
            (expected.torso, expected.left, expected.right),
            strict=True,
        ):
            np.testing.assert_allclose(
                actual_pose.position, expected_pose.position, atol=1.0e-9
            )
            np.testing.assert_allclose(
                actual_pose.wxyz, expected_pose.wxyz, atol=1.0e-9
            )


if __name__ == "__main__":
    unittest.main()
