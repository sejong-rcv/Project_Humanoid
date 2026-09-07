from __future__ import annotations

import math
import unittest

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.ik import UpperBodyIK, _cspace_costs, _orientation_error
from igris_ik.ik_config import IKConfig

WAIST = [0, 1, 2]          # yaw, roll, pitch (SDK order)
LEGS = list(range(3, 15))
ARMS = list(range(15, 29))
NECK = [29, 30]


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _axis_quat(axis, deg: float) -> np.ndarray:
    half = math.radians(deg) / 2.0
    a = np.asarray(axis, dtype=float)
    return np.concatenate([[math.cos(half)], math.sin(half) * a / np.linalg.norm(a)])


def _rot_pelvis(pose: Pose, axis, deg: float) -> Pose:
    """Rigidly rotate a pelvis-frame pose about the pelvis origin (also the waist_pitch origin)."""
    q = _axis_quat(axis, deg)
    conjugate = np.array([q[0], -q[1], -q[2], -q[3]])
    p = _quat_mul(_quat_mul(q, np.concatenate([[0.0], pose.position])), conjugate)
    return Pose(p[1:], _quat_mul(q, pose.wxyz))


def _rot_local(pose: Pose, axis, deg: float) -> Pose:
    """Turn a pose about one of its own axes: an HMD rotation with the head staying put."""
    return Pose(pose.position, _quat_mul(pose.wxyz, _axis_quat(axis, deg)))


def _rot_z(pose: Pose, deg: float) -> Pose:
    return _rot_pelvis(pose, (0.0, 0.0, 1.0), deg)


def _roll_x(pose: Pose, deg: float) -> Pose:
    return _rot_local(pose, (1.0, 0.0, 0.0), deg)


class UpperBodyIKTest(unittest.TestCase):
    """neck_mode="ik": the neck absorbs the head goal, so the waist only carries the torso.

    A solved neck separates the head from the torso, so this mode keeps the head as the
    third keypoint (third_keypoint="torso" is rejected with it).
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = UpperBodyIK(IKConfig(neck_mode="ik", third_keypoint="head"))
        cls.q0 = cls.ik.default_configuration()
        cls.ik.warmup(cls.q0)
        # natural teleop pose: hands raised in front
        q = cls.q0.q_sdk.copy()
        q[[15, 22]] = -0.8
        q[[18, 25]] = -1.3
        cls.q_front = q

    def setUp(self) -> None:
        self.ik.reset(self.q0)

    def test_reconstructs_perturbed_reference(self) -> None:
        q_ref = self.q_front.copy()
        q_ref[WAIST] += [0.15, -0.05, -0.10]
        q_ref[NECK] += [0.4, -0.2]
        targets = self.ik.forward(q_ref)
        result = self.ik.solve(self.q0, targets)
        self.assertTrue(result.success, result.reasons)
        self.assertLess(result.diagnostics.max_hand_position_error_m, 0.005)
        self.assertLess(result.diagnostics.max_hand_orientation_error_rad, math.radians(3.0))
        self.assertLess(result.diagnostics.head_orientation_error_rad, math.radians(3.0))
        self.assertTrue(result.diagnostics.used_global)

    def test_torso_turn_goes_to_waist_and_look_aside_goes_to_neck(self) -> None:
        base = self.ik.forward(self.q_front)
        turned = UpperBodyTargets(_rot_z(base.left, 40.0), _rot_z(base.right, 40.0), _rot_z(base.head, 40.0))
        r = self.ik.solve(self.q_front, turned)
        self.assertGreaterEqual(abs(r.q_sdk[0] - self.q_front[0]), math.radians(30.0))
        self.assertLessEqual(abs(r.q_sdk[29] - self.q_front[29]), math.radians(10.0))
        self.ik.reset(self.q_front)
        look = UpperBodyTargets(base.left, base.right, _rot_z(base.head, 40.0))
        r = self.ik.solve(self.q_front, look)
        self.assertGreaterEqual(abs(r.q_sdk[29] - self.q_front[29]), math.radians(30.0))
        self.assertLessEqual(abs(r.q_sdk[0] - self.q_front[0]), math.radians(5.0))

    def test_head_roll_does_not_move_waist(self) -> None:
        base = self.ik.forward(self.q_front)
        r = self.ik.solve(self.q_front, UpperBodyTargets(base.left, base.right, _roll_x(base.head, 20.0)))
        self.assertLess(abs(r.q_sdk[1] - self.q_front[1]), math.radians(3.0))
        self.assertLess(r.diagnostics.max_hand_position_error_m, 0.005)

    def test_unreachable_target_still_moves_toward_it(self) -> None:
        # Local solves are velocity-limited (about v_max * dt = 4.0 / 90 = 0.044 rad per step),
        # so drive 20 consecutive frames toward an unreachable target and check the arm keeps
        # moving toward it instead of freezing on the last successful solution.
        base = self.ik.forward(self.q_front)
        first = self.ik.solve(self.q_front, base)
        far = UpperBodyTargets(base.left.translated([0.40, 0.0, 0.0]), base.right, base.head)
        start_err = float(np.linalg.norm(base.left.position - far.left.position))
        prev = first.q_sdk
        errors = []
        for _ in range(20):
            r = self.ik.solve(prev, far)
            self.assertFalse(r.success)
            self.assertIn("hand_position_residual", r.reasons)
            errors.append(r.diagnostics.left_position_error_m)
            prev = r.q_sdk
        moved = np.abs(prev[ARMS] - first.q_sdk[ARMS]).max()
        self.assertGreater(moved, 0.2, moved)
        self.assertLess(errors[-1], start_err - 0.05)
        self.assertLessEqual(errors[-1], errors[0])

    def test_continuity_on_circle(self) -> None:
        base = self.ik.forward(self.q_front)
        center = base.left.position + np.array([0.05, 0.0, 0.0])
        prev = self.ik.solve(self.q_front, base).q_sdk
        worst = 0.0
        for k in range(1, 61):
            a = 2.0 * math.pi * k / 60.0
            p = center + [0.0, 0.10 * math.cos(a) - 0.10, 0.10 * math.sin(a)]
            r = self.ik.solve(prev, UpperBodyTargets(Pose(p, base.left.wxyz), base.right, base.head))
            worst = max(worst, float(np.abs(r.q_sdk[ARMS] - prev[ARMS]).max()))
            prev = r.q_sdk
        self.assertLessEqual(worst, 0.15, worst)

    def test_self_collision_check_keeps_the_hand_out_of_the_torso(self) -> None:
        # The torso centre is only reachable by putting the hand inside the body, so where the
        # solver settles is set by the self-collision constraint: with checking on it stops
        # 3.8 cm short, with it off it pushes 1.0 cm deeper (2.8 cm short) -- the gap was 3.1 cm
        # before the torso/pelvis/hip spheres were refit tight to the mesh. Both solvers disable mid-stream
        # global recovery because the 32-seed global solver is stochastic and a recovery frame
        # would make the comparison flaky; only the first (reachable) frame is global.
        def settle(ik):
            ik.warmup(ik.default_configuration())
            base = ik.forward(self.q_front)
            inside = UpperBodyTargets(Pose([0.0, 0.05, 0.25], base.left.wxyz), base.right, base.head)
            prev, result = ik.solve(self.q_front, base).q_sdk, None
            for _ in range(60):   # local solves are velocity limited: one frame barely moves
                result = ik.solve(prev, inside)
                prev = result.q_sdk
            return result

        checked = settle(
            UpperBodyIK(IKConfig(neck_mode="ik", third_keypoint="head", recovery_after_frames=0))
        )
        self.assertFalse(checked.success)
        self.assertGreaterEqual(checked.diagnostics.left_position_error_m, 0.03, checked.diagnostics)

        unchecked = settle(
            UpperBodyIK(
                IKConfig(
                    neck_mode="ik",
                    third_keypoint="head",
                    recovery_after_frames=0,
                    self_collision_check=False,
                )
            )
        )
        self.assertLessEqual(
            unchecked.diagnostics.left_position_error_m,
            checked.diagnostics.left_position_error_m - 0.005,
            (unchecked.diagnostics.left_position_error_m, checked.diagnostics.left_position_error_m),
        )

    def test_legs_and_fingers_pass_through(self) -> None:
        q = self.q_front.copy()
        q[LEGS] += np.linspace(-0.01, 0.01, 12)
        r = self.ik.solve(q, self.ik.forward(q))
        np.testing.assert_array_equal(r.q_sdk[LEGS], q[LEGS])

    def test_rest_cost_targets_the_package_default_pose(self) -> None:
        # cuRobo allocates this target as zeros and solve_pose never fills goal_js, so
        # without ik.py pinning it the rest cost pulls every joint toward 0 rad.
        expected = self.ik.joint_map.sdk_to_active(self.q0.q_sdk)
        for solver in (self.ik._global, self.ik._local):
            weighted = [c for c in _cspace_costs(solver) if float(c._cspace_target_weight) != 0.0]
            self.assertTrue(weighted)
            for cost in weighted:
                actual = cost._target_joint_state.position.detach().cpu().numpy().reshape(-1)
                np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_rest_target_is_never_reallocated_in_normal_use(self) -> None:
        # ik.solve re-pins the rest target if cuRobo hands it a fresh buffer; a non-zero count
        # here would mean the pin was being lost (and silently restored) every frame.
        for _ in range(5):
            self.ik.solve(self.q_front, self.ik.forward(self.q_front))
        self.assertEqual(self.ik._rest_repins, 0)

    def test_waist_holds_the_default_pose_over_repeated_local_solves(self) -> None:
        targets = self.ik.forward(self.q0)
        result = self.ik.solve(self.q0, targets)
        for _ in range(10):
            result = self.ik.solve(result.q_sdk, targets)
        np.testing.assert_allclose(result.q_sdk[WAIST], self.q0.q_sdk[WAIST], atol=0.03)

    def test_local_solve_is_fast(self) -> None:
        base = self.ik.forward(self.q_front)
        self.ik.solve(self.q_front, base)
        times = []
        for k in range(30):
            t = UpperBodyTargets(base.left.translated([0.0, 0.0, 0.002 * k]), base.right, base.head)
            r = self.ik.solve(self.q_front, t)
            times.append(r.diagnostics.solve_time_s)
            self.assertFalse(r.diagnostics.used_global)
        p95 = float(np.percentile(times, 95))
        self.assertLess(p95, 0.011, f"p95={p95*1000:.1f} ms")


class LocalIterationsTest(unittest.TestCase):
    def test_rejects_iteration_count_that_is_not_a_multiple_of_twenty(self) -> None:
        # cuRobo's lbfgs runs inner_iters=20 at a time; rejected here rather than deep
        # inside the optimizer after the robot model and CUDA graphs have been built.
        for iters in (0, -20, 30):
            with self.assertRaises(ValueError):
                UpperBodyIK(IKConfig(local_num_iters=iters))


class NeckFixedTest(unittest.TestCase):
    """Default mode: neck locked, third keypoint = torso, so an HMD rotation turns the waist."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = UpperBodyIK(IKConfig())          # neck_mode="fixed" is the default
        cls.q0 = cls.ik.default_configuration()
        cls.ik.warmup(cls.q0)
        q = cls.q0.q_sdk.copy()
        q[[15, 22]] = -0.8
        q[[18, 25]] = -1.3
        cls.q_front = q
        cls.base = cls.ik.forward(q)

    def setUp(self) -> None:
        self.ik.reset(self.q0)

    def test_forward_reports_the_torso_and_the_head(self) -> None:
        # The neck is locked at the package default pose (neck_pitch 0.0246 rad), not at zero,
        # so the head frame is the torso frame turned by a fixed 1.42 deg and shifted up the
        # neck. The head-compat path takes that rotation back out, so a head pose from
        # forward() lands exactly on the torso pose from the same forward().
        targets = self.ik.forward(self.q_front)
        neck_lock = _orientation_error(targets.head.wxyz, targets.torso.wxyz)
        self.assertAlmostEqual(math.degrees(neck_lock), 1.42, places=2)
        self.assertGreater(float(targets.head.position[2] - targets.torso.position[2]), 0.3)

        frame, third = self.ik._third_goal(
            UpperBodyTargets(targets.left, targets.right, head=targets.head)
        )
        self.assertEqual(frame, "torso")
        # 1e-6: the lock rotation is read from float32 FK, so the cancellation is exact to
        # rounding rather than to the bit -- the bias it removes is 0.0248 rad.
        self.assertLess(_orientation_error(third.wxyz, targets.torso.wxyz), 1e-6)

    def test_torso_and_head_keypoints_agree_on_the_same_pose(self) -> None:
        # The same reference posture handed to both modes -- as a torso target and as a head
        # target -- has to land on the same waist solution, since a locked neck makes the two
        # frames one rigid body.
        q_ref = self.q_front.copy()
        q_ref[0], q_ref[2] = q_ref[0] + 0.5, q_ref[2] - 0.2     # waist yaw +0.5, pitch -0.2
        reference = self.ik.forward(q_ref)
        hands = {"left": reference.left, "right": reference.right}

        def stream(ik, targets):
            ik.reset()
            q, result = self.q_front, None
            for _ in range(80):
                result = ik.solve(q, targets)
                q = result.q_sdk
            return result

        torso_mode = stream(self.ik, UpperBodyTargets(torso=reference.torso, **hands))
        head_ik = UpperBodyIK(IKConfig(third_keypoint="head"))
        head_ik.warmup(self.q0)
        head_mode = stream(head_ik, UpperBodyTargets(head=reference.head, **hands))

        # 0.013 rad measured: the two modes pose the same problem, but the streamed local
        # solver is velocity limited and its steady state is path dependent, so it settles a
        # fraction of a degree apart (torso mode lands closer to the reference here).
        waist_gap = np.abs(torso_mode.q_sdk[WAIST] - head_mode.q_sdk[WAIST]).max()
        self.assertLess(waist_gap, 0.02, waist_gap)
        for result in (torso_mode, head_mode):
            self.assertLess(result.diagnostics.max_hand_position_error_m, 0.008, result.diagnostics)
        # and both actually reached the reference posture, rather than agreeing on nothing
        np.testing.assert_allclose(torso_mode.q_sdk[WAIST], q_ref[WAIST], atol=0.05)

        # the multi-seed global solver has no such path: there the two modes agree to 5e-4 rad
        self.ik.reset()
        head_ik.reset()
        global_gap = np.abs(
            self.ik.solve(self.q_front, UpperBodyTargets(torso=reference.torso, **hands)).q_sdk[WAIST]
            - head_ik.solve(self.q_front, UpperBodyTargets(head=reference.head, **hands)).q_sdk[WAIST]
        ).max()
        self.assertLess(global_gap, 0.002, global_gap)

    def test_head_and_torso_targets_are_interchangeable_in_torso_mode(self) -> None:
        # The head-compat path takes the neck-lock rotation back out, so the same reference
        # posture handed over as a head pose or as a torso pose reaches the same torso
        # orientation -- no 1.42 deg bias between the two calls.
        q_ref = self.q_front.copy()
        q_ref[0], q_ref[2] = q_ref[0] + 0.5, q_ref[2] - 0.2
        reference = self.ik.forward(q_ref)
        hands = {"left": reference.left, "right": reference.right}

        def torso_of(targets):
            self.ik.reset()
            solved = self.ik.solve(self.q_front, targets)     # single global solve
            self.assertTrue(solved.diagnostics.used_global)
            return self.ik.forward(solved.configuration).torso.wxyz

        gap = _orientation_error(
            torso_of(UpperBodyTargets(head=reference.head, **hands)),
            torso_of(UpperBodyTargets(torso=reference.torso, **hands)),
        )
        # 5e-3: the 32-seed global solver repeats itself to ~2e-3 rad on one and the same
        # target, so that is the floor here; the bias this guards against is 0.0248 rad.
        self.assertLess(gap, 5e-3, gap)

    def test_a_head_only_target_still_drives_the_torso_keypoint(self) -> None:
        # The older three-pose call: no torso pose, so the head orientation is used as the
        # torso goal (they differ only by the fixed neck-lock rotation).
        turned = UpperBodyTargets(self.base.left, self.base.right, _rot_z(self.base.head, 30.0))
        result = self.ik.solve(self.q_front, turned)
        self.assertAlmostEqual(math.degrees(result.q_sdk[0] - self.q_front[0]), -30.0, delta=2.0)
        # the diagnostic is scored on the torso link now, against the torso goal
        self.assertLess(result.diagnostics.head_orientation_error_rad, math.radians(3.0))

    def test_neck_is_locked_and_passes_the_input_through(self) -> None:
        names = self.ik.model.active_joint_names
        self.assertEqual(len(names), 17, names)
        self.assertNotIn("neck_yaw", names)
        self.assertNotIn("neck_pitch", names)
        q = self.q_front.copy()
        q[NECK] = [0.21, -0.13]
        r = self.ik.solve(q, self.ik.forward(q))
        np.testing.assert_array_equal(r.q_sdk[NECK], q[NECK])

    def test_hmd_yaw_turns_the_waist(self) -> None:
        # waist_yaw turns about -z (URDF axis "0 0 -1"), so a +30 deg head turn about the
        # pelvis z axis is a -30 deg joint value. Measured -28.5 deg: the ~1.5 deg shortfall
        # is the waist_yaw null-space weight pulling back toward the default pose, and it is
        # also the whole ~2 deg head orientation residual.
        turned = UpperBodyTargets(self.base.left, self.base.right, _rot_z(self.base.head, 30.0))
        r = self.ik.solve(self.q_front, turned)
        self.assertAlmostEqual(math.degrees(r.q_sdk[0] - self.q_front[0]), -30.0, delta=2.0)
        self.assertLess(r.diagnostics.max_hand_position_error_m, 0.008)
        self.assertLess(r.diagnostics.head_orientation_error_rad, math.radians(3.0))

    def test_hmd_pitch_bends_the_waist_forward(self) -> None:
        # waist_pitch turns about -y, so nose-down (+10 deg about the head y axis) is a
        # negative joint value; the -20..+10 deg limit is 20 deg forward, 10 deg back.
        head = _rot_local(self.base.head, (0.0, 1.0, 0.0), 10.0)
        r = self.ik.solve(self.q_front, UpperBodyTargets(self.base.left, self.base.right, head))
        self.assertAlmostEqual(math.degrees(r.q_sdk[2] - self.q_front[2]), -10.0, delta=2.0)
        self.assertLess(r.diagnostics.max_hand_position_error_m, 0.005)

    def test_hmd_roll_tilts_the_waist(self) -> None:
        # waist_roll turns about -x, so a +5 deg head roll is a -5 deg joint value (limit +-8).
        # In neck_mode="ik" the same target changes nothing at all (see the class above).
        r = self.ik.solve(
            self.q_front, UpperBodyTargets(self.base.left, self.base.right, _roll_x(self.base.head, 5.0))
        )
        self.assertAlmostEqual(math.degrees(r.q_sdk[1] - self.q_front[1]), -5.0, delta=1.5)
        self.assertLess(r.diagnostics.max_hand_position_error_m, 0.005)

    def test_deep_lean_saturates_waist_pitch_and_still_returns_a_configuration(self) -> None:
        # Lean the whole rig -- hands included -- 70 deg forward about the pelvis origin, which
        # is also the waist_pitch joint origin, so the goal is exactly waist_pitch = -70 deg and
        # the -48 deg limit is what stops it. With the hands pinned in the pelvis frame instead,
        # the hand goals stall the lean near -10 deg and the joint limit never binds at all.
        # (40 deg was enough while the limit was -20; the SDK-wide limits reach -40.3 deg now.)
        lean = UpperBodyTargets(
            *(_rot_pelvis(p, (0.0, 1.0, 0.0), 70.0) for p in (self.base.left, self.base.right, self.base.head))
        )
        r = self.ik.solve(self.q_front, lean)
        self.assertAlmostEqual(r.q_sdk[2], math.radians(-48.0), places=4)
        self.assertIn("head_orientation_residual", r.reasons)
        self.assertEqual(r.q_sdk.shape, (31,))
        self.assertTrue(bool(np.all(np.isfinite(r.q_sdk))))

    def test_continuity_over_a_head_yaw_ramp(self) -> None:
        # 15 deg, not 30: the arm null-space term biases the hands further off target the
        # further the torso twists away from the rest posture (5.8 mm at 15 deg, 15 mm at 30),
        # and past ~20 deg that bias trips the 8 mm threshold on every frame -- which then
        # triggers global recovery solves and their unbounded joint jumps.
        prev = self.ik.solve(self.q_front, self.base).q_sdk
        worst_step, worst_hand = 0.0, 0.0
        for k in range(1, 31):
            head = _rot_z(self.base.head, 15.0 * k / 30.0)
            r = self.ik.solve(prev, UpperBodyTargets(self.base.left, self.base.right, head))
            worst_step = max(worst_step, float(np.abs(r.q_sdk - prev).max()))
            worst_hand = max(worst_hand, r.diagnostics.max_hand_position_error_m)
            prev = r.q_sdk
        self.assertLessEqual(worst_step, 0.15, worst_step)
        self.assertLess(worst_hand, 0.008, worst_hand)
        self.assertAlmostEqual(math.degrees(prev[0] - self.q_front[0]), -15.0, delta=2.0)

    def test_local_solve_is_fast(self) -> None:
        self.ik.solve(self.q_front, self.base)
        times = []
        for k in range(30):
            t = UpperBodyTargets(self.base.left.translated([0.0, 0.0, 0.002 * k]), self.base.right, self.base.head)
            r = self.ik.solve(self.q_front, t)
            times.append(r.diagnostics.solve_time_s)
            self.assertFalse(r.diagnostics.used_global)
        p95 = float(np.percentile(times, 95))
        self.assertLess(p95, 0.011, f"p95={p95*1000:.1f} ms")


class FixedWaistTest(unittest.TestCase):
    def test_waist_untouched(self) -> None:
        ik = UpperBodyIK(IKConfig(waist_mode="fixed"))
        q0 = ik.default_configuration()
        ik.warmup(q0)
        q = q0.q_sdk.copy()
        q[[15, 22]] = -0.8
        targets = ik.forward(q)
        r = ik.solve(q, UpperBodyTargets(targets.left.translated([0.05, 0.0, 0.05]), targets.right, targets.head))
        np.testing.assert_array_equal(r.q_sdk[WAIST], q[WAIST])


if __name__ == "__main__":
    unittest.main()
