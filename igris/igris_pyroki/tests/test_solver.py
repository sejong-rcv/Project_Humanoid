from __future__ import annotations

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

    def test_unreachable_target_returns_failure_instead_of_raising(self) -> None:
        hands = self.ik.forward(self.q0)
        result = self.ik.solve(
            self.q0,
            Pose([5.0, 0.0, 0.0], hands.left.wxyz),
            hands.right,
        )
        self.assertFalse(result.success)
        self.assertIn("position_residual", result.reasons)

    def test_malformed_configuration_raises_value_error(self) -> None:
        hands = self.ik.forward(self.q0)
        with self.assertRaises(ValueError):
            self.ik.solve(np.zeros(30), hands.left, hands.right)


if __name__ == "__main__":
    unittest.main()
