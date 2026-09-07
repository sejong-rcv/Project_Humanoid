from __future__ import annotations

import math
import unittest

import numpy as np

from igris_ik._rigid import rotate_vector
from igris_ik.geometry import HandPoses, Pose
from tests.cuda import CUDA_AVAILABLE


class PalmFacingTargetTest(unittest.TestCase):
    def test_fixed_z_offset_centers_face_each_other_along_positive_x(self) -> None:
        from igris_ik.palm_facing import (
            palm_center_poses,
            palm_facing_hand_root_targets,
        )

        hands = HandPoses(
            Pose([0.3, 0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.3, -0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
        )
        targets = palm_facing_hand_root_targets(
            hands,
            pelvis_wxyz=[1.0, 0.0, 0.0, 0.0],
        )
        centers = palm_center_poses(targets)

        left_up = rotate_vector(targets.left.wxyz, [0.0, -1.0, 0.0])
        right_up = rotate_vector(targets.right.wxyz, [0.0, 1.0, 0.0])
        left_palm = rotate_vector(centers.left.wxyz, [1.0, 0.0, 0.0])
        right_palm = rotate_vector(centers.right.wxyz, [1.0, 0.0, 0.0])
        np.testing.assert_allclose(left_up, [0.0, 0.0, 1.0], atol=1.0e-12)
        np.testing.assert_allclose(right_up, [0.0, 0.0, 1.0], atol=1.0e-12)
        np.testing.assert_allclose(left_palm, [0.0, -1.0, 0.0], atol=1.0e-12)
        np.testing.assert_allclose(right_palm, [0.0, 1.0, 0.0], atol=1.0e-12)
        np.testing.assert_allclose(centers.left.position, [0.425, 0.2, 0.4])
        np.testing.assert_allclose(centers.right.position, [0.425, -0.2, 0.4])
        np.testing.assert_allclose(targets.left.position, hands.left.position)
        np.testing.assert_allclose(targets.right.position, hands.right.position)


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class PalmFacingSolveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik.hand_ik import WristAxisAlignmentIK, WristOrientationIK

        cls.ground_ik = WristAxisAlignmentIK()
        cls.facing_ik = WristOrientationIK()
        cls.ground_ik.warmup(cls.ground_ik.default_configuration())
        cls.facing_ik.warmup(cls.facing_ik.default_configuration())

    def test_second_stage_preserves_ground_and_reduces_facing_error(self) -> None:
        from igris_ik.hand_ground_alignment import solve_ground_aligned_wrists
        from igris_ik.palm_facing import (
            palm_facing_diagnostics,
            solve_facing_palms,
        )

        measured = self.ground_ik.default_configuration()
        ground = solve_ground_aligned_wrists(
            self.ground_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )
        before = palm_facing_diagnostics(
            ground.solved_hands,
            pelvis_wxyz=[1.0, 0.0, 0.0, 0.0],
        )

        facing = solve_facing_palms(
            self.facing_ik,
            ground,
            pelvis_wxyz=[1.0, 0.0, 0.0, 0.0],
        )

        fixed = np.setdiff1d(
            np.arange(31), [19, 20, 21, 26, 27, 28]
        )
        np.testing.assert_array_equal(
            facing.configuration.q_sdk[fixed],
            ground.configuration.q_sdk[fixed],
        )
        self.assertLess(
            max(
                facing.diagnostics.left_facing_error_rad,
                facing.diagnostics.right_facing_error_rad,
            ),
            max(before.left_facing_error_rad, before.right_facing_error_rad),
        )
        self.assertLess(
            facing.diagnostics.ground_axis_error_rad,
            math.radians(8.0),
        )
        self.assertIs(facing.result, facing.ik_result)
        np.testing.assert_allclose(
            facing.solved_hands.left.position,
            self.facing_ik.forward(facing.configuration).left.position,
        )

    def test_one_call_pipeline_matches_the_two_explicit_stages(self) -> None:
        from igris_ik.hand_ground_alignment import solve_ground_aligned_wrists
        from igris_ik.palm_facing import (
            solve_facing_palms,
            solve_ground_aligned_facing_palms,
        )

        # A custom seed, but still bent past the packaged collision spheres: at -0.8/-0.9 rad
        # the forearms sit inside the torso and the wrist stage cannot undo that.
        measured = self.ground_ik.default_configuration()
        explicit_ground = solve_ground_aligned_wrists(
            self.ground_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            elbow_pitch_rad=[-1.1, -1.2],
        )
        explicit = solve_facing_palms(
            self.facing_ik,
            explicit_ground,
            pelvis_wxyz=[1.0, 0.0, 0.0, 0.0],
        )

        combined = solve_ground_aligned_facing_palms(
            self.ground_ik,
            self.facing_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            elbow_pitch_rad=[-1.1, -1.2],
        )

        # cuRobo's multi-seed global solve is not bit-reproducible, so the two pipelines
        # land a few milliradians apart (measured spread <= 1.5e-3 rad over six runs); a
        # wrapper that seeded or ordered the stages differently would miss by far more.
        np.testing.assert_allclose(combined.q_sdk, explicit.q_sdk, atol=0.01)
        np.testing.assert_allclose(
            combined.ground_solution.seed_configuration.q_sdk[[18, 25]],
            [-1.1, -1.2],
            atol=1.0e-12,
        )
        self.assertEqual(combined.success, explicit.success)
        self.assertEqual(combined.reasons, explicit.reasons)

    def test_degenerate_contact_center_line_is_rejected(self) -> None:
        from igris_ik.palm_facing import palm_facing_hand_root_targets

        hands = HandPoses(
            Pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0]),
        )
        with self.assertRaisesRegex(ValueError, "palm-center line"):
            palm_facing_hand_root_targets(
                hands,
                pelvis_wxyz=[1.0, 0.0, 0.0, 0.0],
            )

    def test_pipeline_success_includes_ground_stage_failure(self) -> None:
        import dataclasses

        from igris_ik.hand_ground_alignment import solve_ground_aligned_wrists
        from igris_ik.hand_ik import WristAxisAlignmentIK
        from igris_ik.palm_facing import solve_facing_palms

        strict_ground_ik = WristAxisAlignmentIK(
            dataclasses.replace(
                self.ground_ik.config, max_orientation_error_rad=1.0e-12
            )
        )
        measured = strict_ground_ik.default_configuration()
        ground = solve_ground_aligned_wrists(
            strict_ground_ik,
            measured,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )
        self.assertFalse(ground.success)

        facing = solve_facing_palms(
            self.facing_ik,
            ground,
            pelvis_wxyz=[1.0, 0.0, 0.0, 0.0],
        )

        self.assertFalse(facing.success)
        self.assertIn("axis_residual", facing.reasons)


if __name__ == "__main__":
    unittest.main()
