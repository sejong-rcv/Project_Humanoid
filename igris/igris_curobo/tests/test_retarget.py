from __future__ import annotations

import math
import unittest

import numpy as np

from igris_ik.geometry import Pose, UpperBodyTargets, multiply_wxyz
from igris_ik.realtime.retarget import (
    REACH_M,
    SHOULDER_LEFT,
    SHOULDER_RIGHT,
    DeltaCalibration,
    ReferenceJumpChecker,
    StartGate,
    clamp_reach,
)

IDENTITY = np.asarray([1.0, 0.0, 0.0, 0.0])


def _yaw(deg: float) -> np.ndarray:
    half = math.radians(deg) / 2.0
    return np.asarray([math.cos(half), 0.0, 0.0, math.sin(half)])


def _rot(deg: float) -> np.ndarray:
    cos, sin = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.asarray([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


# left/right hand offsets from the HMD, in the operator's own body frame
LEFT_OFFSET = np.asarray([0.35, 0.20, -0.35])
RIGHT_OFFSET = np.asarray([0.35, -0.20, -0.35])


def _body(head_pos, head_yaw_deg, left_offset, right_offset) -> UpperBodyTargets:
    """An operator whose hands sit at fixed offsets *in his own body frame*."""
    spin = _yaw(head_yaw_deg)
    turn = _rot(head_yaw_deg)
    head = np.asarray(head_pos, dtype=float)
    return UpperBodyTargets(
        left=Pose(head + turn @ np.asarray(left_offset, dtype=float), spin),
        right=Pose(head + turn @ np.asarray(right_offset, dtype=float), spin),
        head=Pose(head, spin),
        torso=Pose(head + [0.0, 0.0, -0.3], spin),
    )


def _targets(left_pos, right_pos, *, hand_wxyz=IDENTITY, head_yaw_deg=0.0) -> UpperBodyTargets:
    return UpperBodyTargets(
        left=Pose(left_pos, hand_wxyz),
        right=Pose(right_pos, hand_wxyz),
        head=Pose([0.0, 0.0, 0.5], _yaw(head_yaw_deg)),
        torso=Pose([0.0, 0.0, 0.3], _yaw(head_yaw_deg)),
    )


class ReferenceJumpCheckerTest(unittest.TestCase):
    def setUp(self):
        self.checker = ReferenceJumpChecker()
        self.left = Pose([0.3, 0.2, 0.0], IDENTITY)
        self.right = Pose([0.3, -0.2, 0.0], IDENTITY)

    def test_the_first_pair_and_small_moves_pass(self):
        self.assertIsNone(self.checker.check(self.left, self.right))
        self.assertIsNone(
            self.checker.check(self.left.translated([0.05, 0.0, 0.0]), self.right)
        )

    def test_a_glitch_is_rejected_and_not_learned(self):
        self.checker.check(self.left, self.right)
        reason = self.checker.check(self.left.translated([0.5, 0.0, 0.0]), self.right)
        self.assertIsNotNone(reason)
        self.assertIn("left", reason)
        # the glitch did not become the reference, so the original pose is sane again
        self.assertIsNone(self.checker.check(self.left, self.right))

    def test_a_big_rotation_is_a_jump_too(self):
        self.checker.check(self.left, self.right)
        reason = self.checker.check(self.left, Pose(self.right.position, _yaw(41.0)))
        self.assertIsNotNone(reason)
        self.assertIn("right", reason)
        self.assertIn("deg", reason)

    def test_reset_forgets_everything(self):
        self.checker.check(self.left, self.right)
        self.checker.reset()
        self.assertIsNone(self.checker.check(self.left.translated([0.5, 0.0, 0.0]), self.right))


class ClampReachTest(unittest.TestCase):
    def test_a_target_inside_the_sphere_is_untouched(self):
        pose = Pose(SHOULDER_LEFT + np.asarray([0.2, 0.0, 0.0]), IDENTITY)
        clamped, hit = clamp_reach(pose, SHOULDER_LEFT, REACH_M)
        self.assertFalse(hit)
        self.assertIs(clamped, pose)

    def test_a_far_target_lands_on_the_sphere_along_the_same_ray(self):
        direction = np.asarray([1.0, 0.0, -1.0]) / math.sqrt(2.0)
        pose = Pose(SHOULDER_LEFT + direction * 0.9, _yaw(20.0))
        clamped, hit = clamp_reach(pose, SHOULDER_LEFT, REACH_M)
        self.assertTrue(hit)
        offset = clamped.position - SHOULDER_LEFT
        self.assertAlmostEqual(float(np.linalg.norm(offset)), REACH_M, places=9)
        np.testing.assert_allclose(offset / REACH_M, direction, atol=1e-9)
        np.testing.assert_allclose(clamped.wxyz, pose.wxyz)


class DeltaCalibrationTest(unittest.TestCase):
    """The world-delta mapping: ``body_relative=False``."""

    def setUp(self):
        self.robot = _targets([0.1, 0.25, -0.1], [0.1, -0.25, -0.1])
        self.calibration = DeltaCalibration(body_relative=False)

    def test_calibrating_on_the_robot_pose_is_the_identity(self):
        self.assertFalse(self.calibration.calibrated)
        self.calibration.calibrate(self.robot, self.robot)
        self.assertTrue(self.calibration.calibrated)
        mapped = self.calibration.map(self.robot)
        for name in ("left", "right"):
            np.testing.assert_allclose(
                getattr(mapped, name).position, getattr(self.robot, name).position, atol=1e-12
            )
            np.testing.assert_allclose(
                getattr(mapped, name).wxyz, getattr(self.robot, name).wxyz, atol=1e-12
            )
        self.assertIsNone(mapped.head)

    def test_an_operator_delta_moves_the_robot_target_by_the_same_delta(self):
        # an operator standing 2 m away with his hands nowhere near the robot's
        operator = _targets([1.5, 0.6, 0.4], [1.5, 0.1, 0.4])
        self.calibration.calibrate(operator, self.robot)
        moved = _targets(
            np.asarray([1.5, 0.6, 0.4]) + [0.10, 0.0, 0.0],
            np.asarray([1.5, 0.1, 0.4]) + [0.10, 0.0, 0.0],
        )
        mapped = self.calibration.map(moved)
        np.testing.assert_allclose(
            mapped.left.position, self.robot.left.position + [0.10, 0.0, 0.0], atol=1e-12
        )
        np.testing.assert_allclose(
            mapped.right.position, self.robot.right.position + [0.10, 0.0, 0.0], atol=1e-12
        )

    def test_the_head_yaw_anchors_the_hand_frame_and_turns_the_torso(self):
        # the operator faces 30 deg off the robot's heading when he calibrates
        operator = _targets([1.5, 0.6, 0.4], [1.5, 0.1, 0.4], head_yaw_deg=30.0)
        self.calibration.calibrate(operator, self.robot)
        self.assertAlmostEqual(math.degrees(self.calibration.head_yaw_rad), 30.0, places=9)

        delta = np.asarray([0.10, 0.0, 0.0])
        moved = _targets(
            operator.left.position + delta,
            operator.right.position + delta,
            hand_wxyz=_yaw(15.0),
            head_yaw_deg=30.0,
        )
        mapped = self.calibration.map(moved)
        # his +x is the robot's -30 deg about z
        turn = math.radians(-30.0)
        expected = np.asarray([0.10 * math.cos(turn), 0.10 * math.sin(turn), 0.0])
        np.testing.assert_allclose(
            mapped.left.position - self.robot.left.position, expected, atol=1e-12
        )
        # his 15 deg of hand yaw survives the anchoring (both are about z)
        np.testing.assert_allclose(
            mapped.left.wxyz, multiply_wxyz(_yaw(15.0), self.robot.left.wxyz), atol=1e-12
        )
        # the head has not moved since calibration, so neither has the torso
        np.testing.assert_allclose(mapped.torso.wxyz, self.robot.torso.wxyz, atol=1e-12)

        # turn the head 30 deg further: only that difference reaches the torso
        turned = self.calibration.map(_targets(*[p.position for p in (moved.left, moved.right)], head_yaw_deg=60.0))
        np.testing.assert_allclose(
            turned.torso.wxyz, multiply_wxyz(_yaw(30.0), self.robot.torso.wxyz), atol=1e-12
        )
        # and the hands still use the calibration yaw, not the new one
        np.testing.assert_allclose(
            turned.left.position - self.robot.left.position, expected, atol=1e-12
        )


    def test_a_delta_scale_shrinks_the_position_delta_only(self):
        operator = _targets([1.5, 0.6, 0.4], [1.5, 0.1, 0.4])
        calibration = DeltaCalibration(delta_scale=0.5, body_relative=False)
        calibration.calibrate(operator, self.robot)
        delta = np.asarray([0.10, 0.0, 0.0])
        mapped = calibration.map(
            _targets(
                operator.left.position + delta,
                operator.right.position + delta,
                hand_wxyz=_yaw(15.0),
            )
        )
        np.testing.assert_allclose(
            mapped.left.position - self.robot.left.position, delta * 0.5, atol=1e-12
        )
        # rotation deltas are not scaled: the whole 15 deg reaches the robot
        np.testing.assert_allclose(
            mapped.left.wxyz, multiply_wxyz(_yaw(15.0), self.robot.left.wxyz), atol=1e-12
        )

    def test_waist_yaw_off_keeps_the_torso_at_the_robots_own(self):
        operator = _targets([1.5, 0.6, 0.4], [1.5, 0.1, 0.4])
        calibration = DeltaCalibration(waist_yaw=False, body_relative=False)
        calibration.calibrate(operator, self.robot)
        mapped = calibration.map(
            _targets(operator.left.position, operator.right.position, head_yaw_deg=30.0)
        )
        np.testing.assert_allclose(mapped.torso.wxyz, self.robot.torso.wxyz, atol=1e-12)

    def test_a_non_positive_scale_is_refused(self):
        with self.assertRaises(ValueError):
            DeltaCalibration(delta_scale=0.0)


class BodyRelativeDeltaTest(unittest.TestCase):
    """The default mapping: the hands are measured against the operator's own body."""

    def setUp(self):
        self.robot = _targets([0.1, 0.25, -0.1], [0.1, -0.25, -0.1])
        self.zero = _body([1.0, 0.5, 1.6], 0.0, LEFT_OFFSET, RIGHT_OFFSET)
        # same hands on the body, 30 deg turned and 5-10 cm walked
        self.turned = _body([1.05, 0.6, 1.6], 30.0, LEFT_OFFSET, RIGHT_OFFSET)

    def test_turning_the_body_does_not_move_the_hands(self):
        calibration = DeltaCalibration(waist_yaw=False)
        calibration.calibrate(self.zero, self.robot)
        self.assertTrue(calibration.body_frame)
        mapped = calibration.map(self.turned)
        for name in ("left", "right"):
            np.testing.assert_allclose(
                getattr(mapped, name).position, getattr(self.robot, name).position, atol=1e-12
            )
            np.testing.assert_allclose(
                getattr(mapped, name).wxyz, getattr(self.robot, name).wxyz, atol=1e-12
            )
        np.testing.assert_allclose(mapped.torso.wxyz, self.robot.torso.wxyz, atol=1e-12)

    def test_with_the_waist_the_same_turn_spins_the_hands_about_the_pelvis(self):
        calibration = DeltaCalibration(waist_yaw=True)
        calibration.calibrate(self.zero, self.robot)
        mapped = calibration.map(self.turned)
        for name in ("left", "right"):
            robot0 = getattr(self.robot, name)
            np.testing.assert_allclose(
                getattr(mapped, name).position, _rot(30.0) @ robot0.position, atol=1e-12
            )
            np.testing.assert_allclose(
                getattr(mapped, name).wxyz, multiply_wxyz(_yaw(30.0), robot0.wxyz), atol=1e-12
            )
        np.testing.assert_allclose(
            mapped.torso.wxyz, multiply_wxyz(_yaw(30.0), self.robot.torso.wxyz), atol=1e-12
        )

    def test_a_forward_hand_step_lands_on_robot_x_at_any_head_yaw(self):
        step = np.asarray([0.10, 0.0, 0.0])
        for head_yaw_deg in (0.0, 30.0, -75.0):
            with self.subTest(head_yaw_deg=head_yaw_deg):
                calibration = DeltaCalibration(delta_scale=0.75, waist_yaw=False)
                calibration.calibrate(
                    _body([1.0, 0.5, 1.6], head_yaw_deg, LEFT_OFFSET, RIGHT_OFFSET), self.robot
                )
                mapped = calibration.map(
                    _body(
                        [1.0, 0.5, 1.6], head_yaw_deg, LEFT_OFFSET + step, RIGHT_OFFSET + step
                    )
                )
                for name in ("left", "right"):
                    np.testing.assert_allclose(
                        getattr(mapped, name).position - getattr(self.robot, name).position,
                        step * 0.75,
                        atol=1e-12,
                    )

    def test_a_sample_without_a_head_falls_back_to_the_world_delta(self):
        calibration = DeltaCalibration()
        calibration.calibrate(
            UpperBodyTargets(left=self.zero.left, right=self.zero.right, torso=self.zero.torso),
            self.robot,
        )
        self.assertFalse(calibration.body_frame)


class ShoulderConstantsTest(unittest.TestCase):
    """The clamp centres must be the robot's real shoulders (mujoco only, no CUDA)."""

    def test_the_constants_match_the_model(self):
        import mujoco

        from igris_ik.configuration import RobotConfiguration
        from igris_ik.sim.mujoco_model import load_fixed_hand_model

        bundle = load_fixed_hand_model()
        model = bundle.model
        data = mujoco.MjData(model)

        def solve(q=None) -> None:
            for index, address in enumerate(bundle.qpos_addresses):
                data.qpos[address] = 0.0 if q is None else q[index]
            mujoco.mj_forward(model, data)

        def body(name: str) -> np.ndarray:
            return data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]

        def span(side: str) -> float:
            return float(
                np.linalg.norm(body(f"{side}_wrist_connector") - body(f"{side}_shoulder_frame"))
            )

        solve()   # every joint at 0: the shoulders' own frames, and the arm straight
        pelvis = body("base_link")
        for name, constant in (
            ("l_shoulder_frame", SHOULDER_LEFT),
            ("r_shoulder_frame", SHOULDER_RIGHT),
        ):
            np.testing.assert_allclose(body(name) - pelvis, constant, atol=5e-3)
        self.assertAlmostEqual(span("l"), 0.487, delta=5e-3)
        self.assertLess(REACH_M, span("l"))   # inside the straight-arm singularity

        # ... and outside the pose the robot rests in, or the clamp would fire every frame
        solve(RobotConfiguration.default().q_sdk)
        for side, shoulder in (("l", SHOULDER_LEFT), ("r", SHOULDER_RIGHT)):
            self.assertLess(span(side), REACH_M, side)
            hand = Pose(body(f"{side}_wrist_connector") - pelvis, IDENTITY)
            self.assertFalse(clamp_reach(hand, shoulder, REACH_M)[1], side)


class StartGateTest(unittest.TestCase):
    def test_distances_and_the_verdict(self):
        gate = StartGate()
        measured = _targets([0.1, 0.25, -0.1], [0.1, -0.25, -0.1])
        near = _targets([0.15, 0.25, -0.1], [0.1, -0.25, -0.1], hand_wxyz=_yaw(20.0))
        distances = gate.distances(near, measured)
        self.assertAlmostEqual(distances["left_m"], 0.05, places=9)
        self.assertAlmostEqual(distances["left_deg"], 20.0, places=6)
        self.assertAlmostEqual(distances["right_m"], 0.0, places=9)
        self.assertTrue(gate.ok(distances))

        far = _targets([0.5, 0.25, -0.1], [0.1, -0.25, -0.1])
        self.assertFalse(gate.ok(gate.distances(far, measured)))
        spun = _targets([0.1, 0.25, -0.1], [0.1, -0.25, -0.1], hand_wxyz=_yaw(50.0))
        self.assertFalse(gate.ok(gate.distances(spun, measured)))


if __name__ == "__main__":
    unittest.main()
