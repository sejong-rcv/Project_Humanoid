from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki import PoseDelta
from igris_pyroki.solver import BimanualIK


class DeltaSolverTest(unittest.TestCase):
    def test_default_reference_is_explicit_and_does_not_accumulate(self) -> None:
        ik = BimanualIK()
        q0 = ik.default_configuration()
        baseline = ik.forward(q0)
        delta = PoseDelta([0.02, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])

        first = ik.solve_delta(
            q0, delta, PoseDelta.identity(), reference="default"
        )
        second = ik.solve_delta(
            q0, delta, PoseDelta.identity(), reference="default"
        )
        first_hands = ik.forward(first.configuration)
        second_hands = ik.forward(second.configuration)
        expected_x = baseline.left.position[0] + 0.02

        self.assertTrue(first.success, first.reasons)
        self.assertTrue(second.success, second.reasons)
        self.assertAlmostEqual(first_hands.left.position[0], expected_x, delta=0.008)
        self.assertAlmostEqual(second_hands.left.position[0], expected_x, delta=0.008)
        self.assertLess(
            abs(second_hands.left.position[0] - first_hands.left.position[0]), 0.008
        )

    def test_current_reference_uses_supplied_configuration(self) -> None:
        ik = BimanualIK()
        q0 = ik.default_configuration()
        moved = ik.solve_delta(
            q0,
            PoseDelta([0.02, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
            PoseDelta.identity(),
            reference="default",
        )
        before = ik.forward(moved.configuration)
        result = ik.solve_delta(
            moved.configuration,
            PoseDelta.identity(),
            PoseDelta([0.015, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
            reference="current",
        )
        after = ik.forward(result.configuration)

        self.assertTrue(result.success, result.reasons)
        self.assertAlmostEqual(
            after.right.position[0], before.right.position[0] + 0.015, delta=0.008
        )

    def test_unknown_delta_reference_raises_value_error(self) -> None:
        ik = BimanualIK()
        with self.assertRaises(ValueError):
            ik.solve_delta(
                ik.default_configuration(),
                PoseDelta.identity(),
                PoseDelta.identity(),
                reference="latest",
            )


if __name__ == "__main__":
    unittest.main()
