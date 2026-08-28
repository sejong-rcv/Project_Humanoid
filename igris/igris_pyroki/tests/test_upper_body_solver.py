from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki import RobotConfiguration, UpperBodyIK
from igris_pyroki.constants import UPPER_BODY_FIXED_SDK_INDICES


class UpperBodySolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = UpperBodyIK()
        cls.q0 = cls.ik.default_configuration()

    def test_forward_includes_torso_and_both_hands(self) -> None:
        targets = self.ik.forward(self.q0)
        np.testing.assert_allclose(targets.torso.position, [-0.05, 0.0, 0.066], atol=0.01)
        np.testing.assert_allclose(targets.left.position, [-0.019572569, 0.233345211, -0.170672297], atol=1e-6)
        np.testing.assert_allclose(targets.right.position, [-0.005710346, -0.234027863, -0.170601398], atol=1e-6)

    def test_solve_reconstructs_small_waist_and_arm_motion(self) -> None:
        q_reference = self.q0.q_sdk.copy()
        q_reference[[0, 1, 2]] += [0.05, -0.025, 0.04]
        q_reference[[15, 22]] += [0.04, -0.04]
        targets = self.ik.forward(q_reference)

        result = self.ik.solve(self.q0, targets)

        self.assertTrue(result.success, result.reasons)
        np.testing.assert_array_equal(
            result.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
            self.q0.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
        )
        self.assertLess(result.diagnostics.torso_position_error_m, 0.008)
        self.assertLess(result.diagnostics.max_hand_position_error_m, 0.008)

    def test_input_frame_legs_and_neck_are_bitwise_preserved(self) -> None:
        q_seed = self.q0.q_sdk.copy()
        q_seed[3:15] += np.linspace(-0.01, 0.01, 12)
        q_seed[29:31] += [0.02, -0.02]
        targets = self.ik.forward(q_seed)
        result = self.ik.solve(RobotConfiguration.from_sdk(q_seed), targets)
        np.testing.assert_array_equal(
            result.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
            q_seed[UPPER_BODY_FIXED_SDK_INDICES],
        )

    def test_deep_motion_uses_warm_start_as_optimizer_initial_value(self) -> None:
        q_reference = np.asarray([
            -0.002856685388009112, 0.020079218699615164, 0.23462454627092064,
            -0.31123155445533357, 0.1741637490833206, 0.10976724596743907,
            5.454892180317694e-19, 0.025356810637243023, -0.0912651098278262,
            -0.3390614272340512, -0.07497331708293542, 0.011985944760731001,
            0.0278598850116489, 0.035321402478599974, 0.14165348748920265,
            -0.387412690625341, 0.5061940251833323, -0.4187612959199162,
            -1.1178339013028742, 0.45201058165405683, 0.27924615170232425,
            -0.16730560241713796, -0.3208447989057178, -0.3966497451377635,
            0.3462257722349783, -1.1924206702811633, -0.4929061342689894,
            -0.3918877177230246, 0.0009086757145093747, 0.007864120396483714,
            0.48823081625152076,
        ])
        self.ik.reset(q_reference)
        result = self.ik.solve(q_reference, self.ik.forward(q_reference))
        self.assertTrue(result.success, result.reasons)
        self.assertLess(result.diagnostics.max_hand_position_error_m, 1e-3)


if __name__ == "__main__":
    unittest.main()
