from __future__ import annotations

import unittest

import numpy as np

from igris_ik import RobotConfiguration, UpperBodyTargets
from igris_ik.constants import FIXED_SDK_INDICES
from igris_ik.hand_ik import BimanualIK
from igris_ik.realtime.fixed_waist import FixedWaistUpperBodyAdapter
from igris_ik.realtime.home import SDK_GUI_HOME_Q
from tests.cuda import CUDA_AVAILABLE


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class RealtimeFixedWaistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.solver = BimanualIK()
        cls.home = RobotConfiguration.from_sdk(SDK_GUI_HOME_Q)
        cls.solver.warmup(cls.home)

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
        moved_torso = UpperBodyTargets(
            left=targets.left,
            right=targets.right,
            torso=targets.torso.translated([0.1, 0.0, 0.0]),
        )

        result = adapter.solve(self.home, moved_torso)

        self.assertTrue(result.success, result.reasons)
        np.testing.assert_array_equal(
            result.q_sdk[FIXED_SDK_INDICES],
            self.home.q_sdk[FIXED_SDK_INDICES],
        )
        self.assertIsNotNone(result.diagnostics)
        self.assertEqual(result.diagnostics.head_orientation_error_rad, 0.0)

    def test_reset_uses_measured_home_as_realtime_session_default(self) -> None:
        adapter = FixedWaistUpperBodyAdapter(self.solver)

        adapter.reset(self.home)

        np.testing.assert_array_equal(
            adapter.default_configuration().q_sdk,
            self.home.q_sdk,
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


if __name__ == "__main__":
    unittest.main()
