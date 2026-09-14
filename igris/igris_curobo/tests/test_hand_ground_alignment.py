from __future__ import annotations

import math
import unittest

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


class GroundAlignedWristsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik.hand_ik import WristAxisAlignmentIK

        cls.ik = WristAxisAlignmentIK()
        cls.ik.warmup(cls.ik.default_configuration())

    def test_high_level_function_returns_every_reusable_stage(self) -> None:
        from igris_ik._rigid import rotate_vector
        from igris_ik.hand_ground_alignment import (
            GroundAlignedWristSolution,
            solve_ground_aligned_wrists,
        )

        measured = self.ik.default_configuration()
        solution = solve_ground_aligned_wrists(
            self.ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )

        self.assertIsInstance(solution, GroundAlignedWristSolution)
        np.testing.assert_allclose(
            solution.seed_configuration.q_sdk[[18, 25]],
            [-math.pi / 3.0, -math.pi / 3.0],
            atol=1.0e-12,
        )
        fixed = np.setdiff1d(
            np.arange(31), [18, 19, 20, 21, 25, 26, 27, 28]
        )
        np.testing.assert_array_equal(
            solution.configuration.q_sdk[fixed], measured.q_sdk[fixed]
        )
        for target, local_y_sign in (
            (solution.target_hands.left, -1.0),
            (solution.target_hands.right, 1.0),
        ):
            up = rotate_vector(target.wxyz, [0.0, local_y_sign, 0.0])
            x_axis = rotate_vector(target.wxyz, [1.0, 0.0, 0.0])
            z_axis = rotate_vector(target.wxyz, [0.0, 0.0, 1.0])
            np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1.0e-12)
            self.assertAlmostEqual(float(x_axis[2]), 0.0)
            self.assertAlmostEqual(float(z_axis[2]), 0.0)
        expected_solved = self.ik.forward(solution.configuration)
        np.testing.assert_allclose(
            solution.solved_hands.left.position,
            expected_solved.left.position,
        )
        np.testing.assert_allclose(
            solution.solved_hands.left.wxyz,
            expected_solved.left.wxyz,
        )
        self.assertIs(solution.ik_result, solution.result)
        self.assertEqual(solution.success, solution.ik_result.success)
        self.assertEqual(solution.reasons, solution.ik_result.reasons)

    def test_custom_elbow_seed_is_supported_and_inputs_are_validated(self) -> None:
        from igris_ik.hand_ground_alignment import solve_ground_aligned_wrists

        measured = self.ik.default_configuration()
        solution = solve_ground_aligned_wrists(
            self.ik,
            measured.q_sdk,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            elbow_pitch_rad=[-0.8, -0.9],
        )
        np.testing.assert_allclose(
            solution.seed_configuration.q_sdk[[18, 25]], [-0.8, -0.9]
        )

        with self.assertRaisesRegex(ValueError, "two finite real values"):
            solve_ground_aligned_wrists(
                self.ik,
                measured,
                imu_wxyz=[1.0, 0.0, 0.0, 0.0],
                elbow_pitch_rad=[-0.8],
            )
        with self.assertRaisesRegex(ValueError, "WristAxisAlignmentIK"):
            solve_ground_aligned_wrists(
                object(),
                measured,
                imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            )


if __name__ == "__main__":
    unittest.main()
