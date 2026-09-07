from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from igris_ik._rigid import quaternion_conjugate, rotate_vector
from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import FIXED_SDK_INDICES
from igris_ik.geometry import HandPoses, Pose


# Copied verbatim from igris_pyroki/palm_alignment.py; Task 4 ports the module itself and
# this test then imports it from igris_ik.palm_alignment instead.
def _quaternion_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to normalized wxyz."""

    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        value = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        value = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        value = np.array(
            [
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ]
        )
    else:
        scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        value = np.array(
            [
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    return value / np.linalg.norm(value)


def ground_normal_hand_root_targets(hands: HandPoses, *, pelvis_wxyz) -> HandPoses:
    """Point left -Y and right +Y up with +X/+Z in the ground plane."""

    if not isinstance(hands, HandPoses):
        raise ValueError("hands must be a HandPoses value")
    orientation = Pose([0.0, 0.0, 0.0], pelvis_wxyz).wxyz
    up = rotate_vector(quaternion_conjugate(orientation), [0.0, 0.0, 1.0])

    def target(current: Pose, up_axis_sign: float) -> Pose:
        frame_y = up * up_axis_sign
        current_x = rotate_vector(current.wxyz, [1.0, 0.0, 0.0])
        frame_x = current_x - frame_y * float(current_x @ frame_y)
        norm = float(np.linalg.norm(frame_x))
        if norm < 1.0e-9:
            current_z = rotate_vector(current.wxyz, [0.0, 0.0, 1.0])
            frame_z = current_z - frame_y * float(current_z @ frame_y)
            frame_z_norm = float(np.linalg.norm(frame_z))
            if frame_z_norm < 1.0e-9:
                raise ValueError("hand-root heading is degenerate")
            frame_z /= frame_z_norm
            frame_x = np.cross(frame_y, frame_z)
        else:
            frame_x /= norm
        frame_z = np.cross(frame_x, frame_y)
        frame_z /= np.linalg.norm(frame_z)
        frame_x = np.cross(frame_y, frame_z)
        frame_x /= np.linalg.norm(frame_x)
        rotation = np.column_stack((frame_x, frame_y, frame_z))
        return Pose(current.position, _quaternion_from_matrix(rotation))

    return HandPoses(target(hands.left, -1.0), target(hands.right, 1.0))


class BimanualIKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from igris_ik.hand_ik import BimanualIK

        cls.ik = BimanualIK()
        cls.q0 = cls.ik.default_configuration()
        cls.ik.warmup(cls.q0)

    def setUp(self):
        self.ik.reset()   # every test starts from a global solve, not the previous test's warm start

    def test_forward_matches_full_fk_and_reach(self):
        hands = self.ik.forward(self.q0)
        r = self.ik.solve(
            self.q0, hands.left.translated([0.03, 0.0, 0.0]), hands.right.translated([0.0, -0.03, 0.02])
        )
        self.assertTrue(r.success, r.reasons)
        np.testing.assert_array_equal(r.q_sdk[FIXED_SDK_INDICES], self.q0.q_sdk[FIXED_SDK_INDICES])
        self.assertLess(r.diagnostics.max_position_error_m, 0.008)

    def test_unreachable_reports_position_residual(self):
        hands = self.ik.forward(self.q0)
        r = self.ik.solve(self.q0, hands.left.translated([5.0, 0, 0]), hands.right)
        self.assertFalse(r.success)
        self.assertIn("position_residual", r.reasons)

    def test_locked_joints_follow_the_seed(self):
        q = self.q0.q_sdk.copy()
        q[0] = 0.3
        q[2] = -0.2  # waist yaw/pitch
        # Elbows bent: with the arms hanging at the package default pose, a waist yaw of 0.3
        # swings l_hand_root 1.8 mm *into* the left hip bracket, and no arm posture reaches
        # that hand pose collision-free (verified against the packaged collision spheres).
        q[[18, 25]] = -math.pi / 3
        hands = self.ik.forward(q)  # exact FK at the new waist
        r = self.ik.solve(q, hands.left.translated([0.02, 0, 0]), hands.right)
        self.assertTrue(r.success, r.reasons)
        np.testing.assert_array_equal(r.q_sdk[:3], q[:3])
        self.assertAlmostEqual(self.ik.model.locked_joint_values["waist_yaw"], 0.3)
        self.assertTrue(r.diagnostics.used_global)  # relock resets the warm start

    def test_solve_active_relocks_on_its_own_seed(self):
        """The hook Task 5 calls directly carries the lock check, not just solve()."""
        q = self.q0.q_sdk.copy()
        q[0] = 0.3               # waist yaw, a locked joint
        q[[18, 25]] = -math.pi / 3
        hands = self.ik.forward(q)
        at_default = self.ik.forward(self.q0)
        self.ik.solve(self.q0, at_default.left, at_default.right)   # locks and warm start at q0
        _, _, used_global = self.ik._solve_active(RobotConfiguration.from_sdk(q), hands.left, hands.right)
        self.assertAlmostEqual(self.ik.model.locked_joint_values["waist_yaw"], 0.3)
        self.assertTrue(used_global)   # the relock dropped the warm start

    def test_solve_delta_reference_modes(self):
        from igris_ik.geometry import PoseDelta

        r = self.ik.solve_delta(
            self.q0, PoseDelta([0.02, 0, 0], [1, 0, 0, 0]), PoseDelta.identity(), reference="default"
        )
        self.assertTrue(r.success)
        left = self.ik.forward(r.configuration).left.position - self.ik.forward(self.q0).left.position
        np.testing.assert_allclose(left, [0.02, 0, 0], atol=0.008)
        with self.assertRaises(ValueError):
            self.ik.solve_delta(self.q0, PoseDelta.identity(), PoseDelta.identity(), reference="nope")

    def test_forward_upper_body_carries_hands_torso_and_head(self):
        hands = self.ik.forward(self.q0)
        targets = self.ik.forward_upper_body(self.q0)
        np.testing.assert_array_equal(targets.left.position, hands.left.position)
        np.testing.assert_array_equal(targets.right.wxyz, hands.right.wxyz)
        self.assertIsNotNone(targets.torso)
        self.assertIsNotNone(targets.head)

    def test_sdk_limits_span_31_axes_and_are_read_only(self):
        lower, upper = self.ik.sdk_limits
        self.assertEqual(lower.shape, (31,))
        self.assertEqual(upper.shape, (31,))
        self.assertTrue(np.all(upper > lower))
        # the waist limits come from IKConfig, not from the packaged URDF
        self.assertAlmostEqual(float(lower[0]), math.radians(-88.0), places=5)
        self.assertAlmostEqual(float(upper[2]), math.radians(14.5), places=5)
        np.testing.assert_array_less(lower[15:29], self.q0.q_sdk[15:29] + 1e-9)
        with self.assertRaises(ValueError):
            lower[0] = 0.0

    def test_custom_rest_posture_does_not_leak_into_the_next_solve(self):
        """The _solve_active hook later tasks use restores the defaults on the next call."""
        from igris_ik.ik import _cspace_costs

        dof = len(self.ik.model.active_joint_names)

        def pinned(solver):
            return [
                (
                    cost._target_joint_state.position.detach().cpu().numpy().reshape(-1, dof),
                    cost.config.cspace_target_dof_weight.detach().cpu().numpy().reshape(-1, dof),
                )
                for cost in _cspace_costs(solver)
                if float(cost._cspace_target_weight) != 0.0
            ]

        hands = self.ik.forward(self.q0)
        self.ik.reset()
        self.ik.solve(self.q0, hands.left, hands.right)   # global; the calls below are local
        biased = self.ik.joint_map.sdk_to_active(self.q0.q_sdk) + 0.3
        self.ik._solve_active(
            self.q0, hands.left, hands.right, rest_active=biased, rest_dof_weights=[5.0] * dof
        )
        pins = pinned(self.ik._local)
        self.assertTrue(pins)
        for target, weights in pins:
            np.testing.assert_allclose(target, biased[None, :], atol=1e-6)
            np.testing.assert_allclose(weights, 5.0, atol=1e-6)
        self.ik._solve_active(self.q0, hands.left, hands.right)
        for target, weights in pinned(self.ik._local):
            np.testing.assert_allclose(target, self.ik._rest_target[None, :], atol=1e-6)
            np.testing.assert_allclose(weights, np.asarray(self.ik._rest_dof_weights)[None, :], atol=1e-6)

    def test_local_solve_latency(self):
        hands = self.ik.forward(self.q0)
        times = []
        for i in range(60):
            r = self.ik.solve(self.q0, hands.left.translated([0.0005 * i, 0, 0]), hands.right)
            times.append(r.diagnostics.solve_time_s)
        self.assertLess(sorted(times)[int(0.95 * 59)], 0.011)


class WristIKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from igris_ik.hand_ik import WristAxisAlignmentIK, WristOrientationIK

        cls.orient = WristOrientationIK()
        cls.axis = WristAxisAlignmentIK()
        cls.q0 = cls.orient.default_configuration()
        cls.orient.warmup(cls.q0)
        cls.axis.warmup(cls.q0)

    def setUp(self):
        self.orient.reset()
        self.axis.reset()

    def _seed(self):
        # Elbows bent 60 deg, hands in front of the thighs. The wrists cannot undo a body
        # self-collision, so the seed itself has to be collision-free: shifting the shoulders
        # by a common +0.20 would not be, since a positive roll turns the right arm inward
        # (43 mm into the torso against the packaged collision spheres).
        q = self.q0.q_sdk.copy()
        q[[18, 25]] = -math.pi / 3
        return q

    def test_only_wrists_move_and_shoulders_pass_through_bit_exact(self):
        q = self._seed()
        hands = self.orient.forward(q)
        from igris_ik._rigid import quaternion_multiply

        tw = np.array([math.cos(0.1), math.sin(0.1), 0, 0])
        r = self.orient.solve(q, Pose(hands.left.position, quaternion_multiply(tw, hands.left.wxyz)), hands.right)
        self.assertTrue(r.success, r.reasons)
        moved = np.abs(r.q_sdk - q) > 1e-9
        self.assertTrue(set(np.flatnonzero(moved)) <= {19, 20, 21, 26, 27, 28})
        np.testing.assert_array_equal(
            r.q_sdk[[15, 16, 17, 18, 22, 23, 24, 25]], q[[15, 16, 17, 18, 22, 23, 24, 25]]
        )

    def test_axis_alignment_reports_axis_error(self):
        q = self._seed()
        hands = self.axis.forward(q)
        targets = ground_normal_hand_root_targets(hands, pelvis_wxyz=[1, 0, 0, 0])
        r = self.axis.solve(q, targets.left, targets.right)
        self.assertTrue(r.success, r.reasons)
        got = self.axis.forward(r.configuration)
        for pose, sign in ((got.left, -1.0), (got.right, 1.0)):
            y = rotate_vector(pose.wxyz, [0, sign, 0])
            self.assertGreater(y @ np.array([0, 0, 1.0]), math.cos(0.13))
        strict = type(self.axis)(dataclasses.replace(self.axis.config, max_orientation_error_rad=1e-12))
        strict.warmup(self.q0)
        self.assertIn("axis_residual", strict.solve(q, targets.left, targets.right).reasons)


if __name__ == "__main__":
    unittest.main()
