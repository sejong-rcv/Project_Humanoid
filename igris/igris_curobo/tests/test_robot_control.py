from __future__ import annotations

import unittest

import numpy as np

from igris_ik.constants import ARM_SDK_INDICES, WAIST_SDK_INDICES
from igris_ik.realtime.robot_control import (ARM_GAIN_INIT, ARM_GAIN_MAX, ARM_GROUPS, ArmController, ControlConfig, VENDOR_HOLD_KD, VENDOR_HOLD_KP, VENDOR_SOFT_ARM_GAINS)
from igris_ik.realtime.robot_io import RobotState

ARM = np.asarray(ARM_SDK_INDICES)
WAIST = np.asarray(WAIST_SDK_INDICES)
FIXED = np.asarray([i for i in range(31) if i not in set(ARM.tolist())])
LOWER = np.full(31, -3.0)
UPPER = np.full(31, 3.0)
Q0 = np.linspace(-0.3, 0.3, 31)

def _state(q, t_wall=0.0, seq=1) -> RobotState:
    return RobotState(seq=seq, t_wall=t_wall, t_robot=None, ns="test", q=np.asarray(q, float), dq=np.zeros(31), tau=np.zeros(31), mode="PJS")

def _armed(q=Q0, lower=LOWER, upper=UPPER, **config) -> ArmController:
    controller = ArmController(ControlConfig(**config), lower, upper)
    controller.arm(_state(q))
    return controller

class HoldTest(unittest.TestCase):
    def test_disarmed_is_silent_and_arm_holds_all_31_axes(self) -> None:
        controller = ArmController(ControlConfig(), LOWER, UPPER)
        self.assertEqual(controller.mode, "DISARMED")
        self.assertIsNone(controller.tick(0.0, _state(Q0), None, True, 0.0))
        controller.arm(_state(Q0))
        self.assertEqual(controller.mode, "ARMED")
        command = controller.tick(0.0, _state(Q0), None, True, 0.0)
        np.testing.assert_allclose(command.q, Q0)
        np.testing.assert_allclose(command.dq, np.zeros(31))
        np.testing.assert_allclose(command.kp[:3], VENDOR_HOLD_KP[:3])
        np.testing.assert_allclose(command.kd[:3], VENDOR_HOLD_KD[:3])
        np.testing.assert_allclose(command.kp[ARM_GROUPS["wrist"]], ARM_GAIN_INIT["wrist"][0])
        self.assertEqual(command.kp[29], 0.0)
        self.assertEqual(command.kd[30], 0.0)
        self.assertEqual(list(command.kinematic_modes), [1] * 5)
        self.assertEqual(controller.tick(0.02, _state(Q0, t_wall=0.02), None, True, 0.0).seq, command.seq + 1)

    def test_arm_refuses_a_pose_outside_the_joint_limits(self) -> None:
        controller = ArmController(ControlConfig(), LOWER, UPPER)
        beyond = Q0.copy()
        beyond[ARM[0]] = UPPER[ARM[0]] + 0.1
        with self.assertRaisesRegex(ValueError, "outside joint limits"):
            controller.arm(_state(beyond))
        self.assertEqual(controller.mode, "DISARMED")
        # a hair over is still measurement noise, not a disagreement about the model
        beyond[ARM[0]] = UPPER[ARM[0]] + 0.04
        controller.arm(_state(beyond))
        self.assertEqual(controller.mode, "ARMED")
        self.assertAlmostEqual(controller.q_cmd[ARM[0]], UPPER[ARM[0]])

    def test_disarm_stops_producing_commands(self) -> None:
        controller = _armed()
        self.assertIsNotNone(controller.tick(0.0, _state(Q0), None, True, 0.0))
        controller.disarm()
        self.assertEqual(controller.mode, "DISARMED")
        self.assertIsNone(controller.tick(0.02, _state(Q0, t_wall=0.02), None, True, 0.0))

class FollowTest(unittest.TestCase):
    def test_follow_slews_arms_only_without_jumping(self) -> None:
        controller = _armed()
        controller.follow()
        self.assertEqual(controller.mode, "FOLLOWING")
        target = Q0[ARM] + 0.5
        previous = controller.q_cmd.copy()
        for step in range(1, 21):
            now = 0.02 * step
            command = controller.tick(now, _state(Q0, t_wall=now), target, True, 0.0)
            self.assertLessEqual(np.abs(command.q[ARM] - previous[ARM]).max(), 0.02 + 1e-9)
            np.testing.assert_allclose(command.q[FIXED], Q0[FIXED])
            previous = command.q.copy()
        np.testing.assert_allclose(previous[ARM] - Q0[ARM], np.full(14, 0.4), atol=1e-9)

    def test_stop_freezes_at_last_command_not_measurement(self) -> None:
        controller = _armed()
        controller.follow()
        target = Q0[ARM] + 0.5
        for step in range(1, 6):
            controller.tick(0.02 * step, _state(Q0, t_wall=0.02 * step), target, True, 0.0)
        frozen = controller.q_cmd.copy()
        controller.stop()
        self.assertEqual(controller.mode, "ARMED")
        drifted = Q0.copy()
        drifted[ARM] += 0.2
        command = controller.tick(0.12, _state(drifted, t_wall=0.12), target, True, 0.0)
        np.testing.assert_allclose(command.q, frozen)
        np.testing.assert_allclose(controller.tick(0.14, _state(drifted, t_wall=0.14), target, True, 0.0).q, frozen)

    def test_a_stalled_tick_still_moves_at_most_two_command_periods(self) -> None:
        # the cap is 2/cmd_hz, not state_timeout_s: a 0.3 s cap at 50 Hz would let a stalled
        # control thread spend a 0.3 rad step in one unslewed tick
        controller = _armed(slew_rad_s=1.0)
        controller.follow()
        controller.tick(0.0, _state(Q0, t_wall=0.0), Q0[ARM] + 5.0, True, 0.0)
        before = controller.q_cmd.copy()
        command = controller.tick(1.0, _state(Q0, t_wall=1.0), Q0[ARM] + 5.0, True, 0.0)
        self.assertEqual(controller.mode, "FOLLOWING")
        step = np.abs(command.q[ARM] - before[ARM])
        self.assertLessEqual(step.max(), 1.0 * 2.0 / 50.0 + 1e-9)
        self.assertAlmostEqual(step.max(), 0.04, places=9)

    def test_ik_target_is_clamped_to_joint_limits(self) -> None:
        upper = UPPER.copy()
        upper[ARM] = Q0[ARM] + 0.1
        controller = _armed(upper=upper, slew_rad_s=100.0)
        controller.follow()
        command = controller.tick(0.02, _state(Q0, t_wall=0.02), Q0[ARM] + 5.0, True, 0.0)
        np.testing.assert_allclose(command.q[ARM], upper[ARM])

class GateTest(unittest.TestCase):
    def _following(self, **config) -> ArmController:
        controller = _armed(**config)
        controller.follow()
        return controller

    def test_stale_state_trips(self) -> None:
        controller = self._following()
        controller.tick(1.0, _state(Q0, t_wall=0.6), Q0[ARM], True, 0.0)
        self.assertEqual((controller.mode, controller.last_trip), ("ARMED", "state_timeout"))
        controller = self._following()
        controller.tick(1.0, None, Q0[ARM], True, 0.0)
        self.assertEqual((controller.mode, controller.last_trip), ("ARMED", "state_timeout"))

    def test_tracking_error_trips(self) -> None:
        controller = self._following()
        drifted = Q0.copy()
        drifted[ARM[0]] += 0.6
        controller.tick(0.02, _state(drifted, t_wall=0.02), Q0[ARM], True, 0.0)
        self.assertEqual((controller.mode, controller.last_trip), ("ARMED", "tracking_error"))

    def test_ik_not_ok_trips(self) -> None:
        controller = self._following()
        controller.tick(0.02, _state(Q0, t_wall=0.02), Q0[ARM], False, 0.0)
        self.assertEqual((controller.mode, controller.last_trip), ("ARMED", "ik_collision"))

    def test_collision_hold_freezes_the_command_instead_of_tripping(self) -> None:
        controller = self._following(collision_hold=True)
        target = Q0[ARM] + 0.5
        controller.tick(0.02, _state(Q0, t_wall=0.02), target, True, 0.0)
        moved = controller.q_cmd
        command = controller.tick(0.04, _state(Q0, t_wall=0.04), target, False, 0.0)
        self.assertEqual((controller.mode, controller.last_trip), ("FOLLOWING", None))
        self.assertEqual(controller.collision_skips, 1)
        np.testing.assert_allclose(command.q, moved)

    def test_hand_residual_trips_only_after_30_frames(self) -> None:
        controller = self._following()
        for step in range(1, 30):
            now = 0.02 * step
            controller.tick(now, _state(Q0, t_wall=now), Q0[ARM], True, 0.1)
        self.assertEqual((controller.mode, controller.last_trip), ("FOLLOWING", None))
        controller.tick(0.6, _state(Q0, t_wall=0.6), Q0[ARM], True, 0.1)
        self.assertEqual((controller.mode, controller.last_trip), ("ARMED", "ik_residual"))

    def test_residual_counter_resets_on_a_good_frame(self) -> None:
        controller = self._following()
        for step in range(1, 60):
            now = 0.02 * step
            controller.tick(now, _state(Q0, t_wall=now), Q0[ARM], True, 0.1 if step % 2 else 0.0)
        self.assertEqual(controller.mode, "FOLLOWING")

class WaistCommandTest(unittest.TestCase):
    def test_waist_solution_is_ignored_unless_command_waist(self) -> None:
        controller = _armed()
        controller.follow()
        for step in range(1, 11):
            now = 0.02 * step
            command = controller.tick(
                now, _state(Q0, t_wall=now), Q0[ARM] + 0.5, True, 0.0, Q0[WAIST] + 0.5
            )
        np.testing.assert_allclose(command.q[WAIST], Q0[WAIST])
        np.testing.assert_allclose(command.q[FIXED], Q0[FIXED])

    def test_waist_slews_to_the_ik_solution_alongside_the_arms(self) -> None:
        controller = _armed(command_waist=True)
        controller.follow()
        arm_target, waist_target = Q0[ARM] + 0.5, Q0[WAIST] + 0.3
        previous = controller.q_cmd.copy()
        for step in range(1, 21):
            now = 0.02 * step
            command = controller.tick(
                # measured on the last command, so no gate fires while both groups slew
                now, _state(previous, t_wall=now), arm_target, True, 0.0, waist_target
            )
            self.assertLessEqual(np.abs(command.q[WAIST] - previous[WAIST]).max(), 0.02 + 1e-9)
            self.assertLessEqual(np.abs(command.q[ARM] - previous[ARM]).max(), 0.02 + 1e-9)
            previous = command.q.copy()
        # 20 ticks x 0.02 rad reaches the 0.3 rad waist target and is still climbing to the arms'
        np.testing.assert_allclose(previous[WAIST], waist_target, atol=1e-9)
        np.testing.assert_allclose(previous[ARM] - Q0[ARM], np.full(14, 0.4), atol=1e-9)
        legs = np.asarray([i for i in range(31) if i not in set(ARM.tolist() + WAIST.tolist())])
        np.testing.assert_allclose(previous[legs], Q0[legs])

    def test_stop_freezes_the_waist_too(self) -> None:
        controller = _armed(command_waist=True)
        controller.follow()
        waist_target = Q0[WAIST] + 0.3
        for step in range(1, 6):
            now = 0.02 * step
            controller.tick(now, _state(Q0, t_wall=now), Q0[ARM], True, 0.0, waist_target)
        frozen = controller.q_cmd.copy()
        self.assertGreater(np.abs(frozen[WAIST] - Q0[WAIST]).max(), 0.0)
        controller.stop()
        command = controller.tick(0.12, _state(Q0, t_wall=0.12), Q0[ARM], True, 0.0, waist_target)
        np.testing.assert_allclose(command.q, frozen)

    def test_waist_tracking_error_trips_only_when_the_waist_is_commanded(self) -> None:
        drifted = Q0.copy()
        drifted[WAIST[0]] += 0.6
        controller = _armed()
        controller.follow()
        controller.tick(0.02, _state(drifted, t_wall=0.02), Q0[ARM], True, 0.0, Q0[WAIST])
        self.assertEqual((controller.mode, controller.last_trip), ("FOLLOWING", None))
        controller = _armed(command_waist=True)
        controller.follow()
        controller.tick(0.02, _state(drifted, t_wall=0.02), Q0[ARM], True, 0.0, Q0[WAIST])
        self.assertEqual((controller.mode, controller.last_trip), ("ARMED", "tracking_error"))


class GainTest(unittest.TestCase):
    def test_gain_changes_ramp_over_half_a_second(self) -> None:
        controller = _armed()
        controller.set_gains("shoulder", 150.0, 7.0)
        start = controller.tick(0.0, _state(Q0), None, True, 0.0)
        np.testing.assert_allclose(start.kp[ARM_GROUPS["shoulder"]], ARM_GAIN_INIT["shoulder"][0])
        middle = controller.tick(0.25, _state(Q0, t_wall=0.25), None, True, 0.0)
        np.testing.assert_allclose(middle.kp[ARM_GROUPS["shoulder"]], 0.5 * (ARM_GAIN_INIT["shoulder"][0] + 150.0))
        np.testing.assert_allclose(middle.kd[ARM_GROUPS["shoulder"]], 0.5 * (ARM_GAIN_INIT["shoulder"][1] + 7.0))
        done = controller.tick(0.5, _state(Q0, t_wall=0.5), None, True, 0.0)
        np.testing.assert_allclose(done.kp[ARM_GROUPS["shoulder"]], 150.0)
        np.testing.assert_allclose(done.kd[ARM_GROUPS["shoulder"]], 7.0)
        np.testing.assert_allclose(done.kp[ARM_GROUPS["wrist"]], ARM_GAIN_INIT["wrist"][0])
        np.testing.assert_allclose(done.kp[FIXED], VENDOR_HOLD_KP[FIXED])

    def test_the_vendor_profile_is_soft_arms_and_zero_everywhere_else(self) -> None:
        controller = _armed(command_waist=False, arm_gains=VENDOR_SOFT_ARM_GAINS, hold_untracked=False)
        controller.follow()
        command = controller.tick(0.02, _state(Q0, t_wall=0.02), Q0[ARM], True, 0.0)
        np.testing.assert_allclose(command.kp[FIXED], 0.0)
        np.testing.assert_allclose(command.kd[FIXED], 0.0)
        for group in ("shoulder", "elbow"):
            np.testing.assert_allclose(command.kp[ARM_GROUPS[group]], 10.0)
            np.testing.assert_allclose(command.kd[ARM_GROUPS[group]], 0.05)
        np.testing.assert_allclose(command.kp[ARM_GROUPS["wrist"]], 5.0)
        np.testing.assert_allclose(command.kd[ARM_GROUPS["wrist"]], 0.05)
        # the waist is only the controller's to hold when it is the one following it
        controller = _armed(command_waist=True, arm_gains=VENDOR_SOFT_ARM_GAINS, hold_untracked=False)
        command = controller.tick(0.0, _state(Q0), None, True, 0.0)
        np.testing.assert_allclose(command.kp[WAIST], VENDOR_HOLD_KP[WAIST])
        np.testing.assert_allclose(command.kd[WAIST], VENDOR_HOLD_KD[WAIST])
        legs_neck = np.asarray([i for i in range(31) if i not in set(ARM.tolist() + WAIST.tolist())])
        np.testing.assert_allclose(command.kp[legs_neck], 0.0)
        np.testing.assert_allclose(command.kd[legs_neck], 0.0)

    def test_gains_are_clipped_and_negatives_rejected(self) -> None:
        controller = _armed()
        controller.set_gains("wrist", 999.0, 999.0)
        command = controller.tick(0.0, _state(Q0), None, True, 0.0)
        command = controller.tick(1.0, _state(Q0, t_wall=1.0), None, True, 0.0)
        np.testing.assert_allclose(command.kp[ARM_GROUPS["wrist"]], ARM_GAIN_MAX["wrist"][0])
        np.testing.assert_allclose(command.kd[ARM_GROUPS["wrist"]], ARM_GAIN_MAX["wrist"][1])
        with self.assertRaises(ValueError): controller.set_gains("shoulder", -1.0, 5.0)
        with self.assertRaises(ValueError): controller.set_gains("shoulder", 100.0, -1.0)
        with self.assertRaises(ValueError): controller.set_gains("knee", 100.0, 5.0)
        with self.assertRaises(ValueError): controller.set_slew(-1.0)

if __name__ == "__main__":
    unittest.main()
