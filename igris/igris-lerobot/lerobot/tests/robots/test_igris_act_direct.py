"""Offline guards and loopback-only DDS. Never use the robot's domain/namespace."""

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from contextlib import nullcontext, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from lerobot.robots.igris_c.act_direct import (
    PERIOD,
    InterpolatedTarget,
    polynomial_controls,
    require_deadline,
    selected_axes,
)
from lerobot.robots.igris_c.core_trajectory import OnlineJointTrajectory
from lerobot.robots.igris_c.direct_dds import DirectDDS, lowcmd, message_types, require_state
from lerobot.robots.igris_c.episode_replay import EpisodeReplay

ROOT = Path(__file__).resolve().parents[2]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


runner = module(ROOT / "examples/igris/run_act_direct.py", "direct_runner")
CONTRACT = SimpleNamespace(owned=(0, 1, 2, *range(15, 29)), fps=15)
CFG = {
    "start_tolerance": 0.1,
    "max_action_step": 0.05,
    "max_tracking_error": 0.15,
    "interpolation_delay": 0.35,
    "max_velocity": 0.5,
    "max_acceleration": 3.0,
    "max_jerk": 100.0,
}


def safe_state(now):
    return {
        "low_at": now,
        "robot_at": now,
        "web_at": now,
        "joint_q": [0.0] * 31,
        "mode": 6,
        "environment": 0,
        "web": {
            "source": "real",
            "status": {"initialized": True, "torqueOn": True, "estop": False},
            "command": {"position": [0.0] * 31, "kp": [10.0] * 31, "kd": [1.0] * 31},
        },
    }


class Guards(unittest.TestCase):
    def target(self, selection="model"):
        return InterpolatedTarget(
            np.zeros(31),
            CONTRACT,
            selected_axes(CONTRACT, selection),
            (np.full(31, -1.0), np.full(31, 1.0)),
            CFG,
        )

    def test_interpolation_progresses_between_policy_updates_and_leaves_unowned(self):
        target = self.target("arms")
        a = np.linspace(0.01, 0.03, 17)
        target.submit(0, 1.0, 1.01, a, np.zeros(31), 1.02)
        previous = 0.0
        for now in (1.02, 1.03, 1.04, 1.05, 1.06):
            q = target.sample(now, np.zeros(31))
            self.assertGreaterEqual(q[15], previous)
            self.assertLess(q[15], a[3])
            previous = q[15]
            np.testing.assert_array_equal(q[:15], 0.0)
            np.testing.assert_array_equal(q[29:], 0.0)

    def test_bad_actions_fail_without_clipping(self):
        for action in ([0.11] * 17, [float("nan")] * 17, [0.0] * 16, [2.0] * 17):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.target().submit(0, 1.0, 1.01, action, np.zeros(31), 1.02)

    def test_start_mismatch_reports_sdk_joint_and_positions(self):
        for selection, axis, name in (
            ("model", 0, "waist_yaw"),
            ("arms", 18, "left_elbow_pitch"),
        ):
            with self.subTest(selection=selection):
                target = self.target(selection)
                measured = np.zeros(31)
                measured[axis] = 0.25
                measured[3] = 5.0  # Unowned leg must not become the reported mismatch.
                with self.assertRaises(ValueError) as caught:
                    target.submit(0, 1, 1, np.full(17, 0.04), measured, 1)
                message = str(caught.exception)
                for detail in (name, f"axis {axis}", "0.21000 rad", "measured=0.250000", "target=0.040000"):
                    self.assertIn(detail, message)
                self.assertEqual(target.seq, -1)
                self.assertIsNone(target.pending)

    def test_step_tracking_ttl_and_sequence(self):
        t = self.target()
        t.submit(0, 1.0, 1.01, [0.01] * 17, np.zeros(31), 1.02)
        with self.assertRaises(ValueError):
            t.submit(1, 1.07, 1.08, [0.07] * 17, np.zeros(31), 1.09)
        with self.assertRaises(ValueError):
            t.submit(0, 1.07, 1.08, [0.01] * 17, np.zeros(31), 1.09)
        with self.assertRaises(TimeoutError):
            t.sample(1.151, np.zeros(31))
        with self.assertRaises(ValueError):
            t.sample(1.04, np.ones(31))
        with self.assertRaises(ValueError):
            t.submit(1, 1.10, 1.11, [0.01] * 17, np.zeros(31), 1.09)

    def test_step_rejection_reports_worst_sdk_joint_without_mutating_accepted_target(self):
        target = self.target("arms")
        initial = np.full(17, 0.02)
        target.submit(7, 1.0, 1.01, initial, np.zeros(31), 1.02)
        accepted_pending = target.pending
        accepted_curve = target.curve
        accepted_goal = target.goal.copy()
        accepted_requested = target.requested_goal.copy()
        action = initial.copy()
        action[0] = 100.0  # Unselected waist output must not become the reported worst joint.
        action[CONTRACT.owned.index(18)] = 0.08
        action[CONTRACT.owned.index(24)] = -0.06
        with self.assertRaises(ValueError) as caught:
            target.submit(10, 1.2, 1.21, action, np.zeros(31), 1.23)
        message = str(caught.exception)
        for detail in (
            "policy target step exceeds max_action_step",
            "right_shoulder_yaw",
            "axis 24",
            "step=-0.080000 rad",
            "abs=0.080000 rad, 4.58 deg",
            "limit=0.050000 rad",
            "previous=0.020000, target=-0.060000, requested=-0.060000 rad",
            "seq=7->10 (gap=3)",
            "observation_interval_ms=200.000",
            "observation_age_ms=30.000",
            "result_latency_ms=10.000",
            "projection=1.000000->1.000000",
            "left_elbow_pitch(axis 18):0.060000rad",
            "right_shoulder_yaw(axis 24):0.080000rad",
        ):
            self.assertIn(detail, message)
        self.assertNotIn("waist_yaw", message)
        np.testing.assert_array_equal(target.goal, accepted_goal)
        np.testing.assert_array_equal(target.requested_goal, accepted_requested)
        np.testing.assert_array_equal(target.q, np.zeros(31))
        self.assertIs(target.pending, accepted_pending)
        self.assertIs(target.curve, accepted_curve)
        self.assertEqual(target.seq, 7)
        self.assertEqual(target.observed, 1.0)
        self.assertEqual(target.projection_fraction, 1.0)
        self.assertFalse(target.holding)

    def test_step_limit_keeps_strict_greater_than_decision_and_first_frame_start_guard(self):
        for sign in (-1, 1):
            for magnitude, rejected in ((0.05, False), (np.nextafter(0.05, np.inf), True)):
                with self.subTest(sign=sign, magnitude=magnitude):
                    target = self.target("arms")
                    target.submit(0, 1.0, 1.0, np.zeros(17), np.zeros(31), 1.0)
                    action = np.zeros(17)
                    action[CONTRACT.owned.index(24)] = sign * magnitude
                    if rejected:
                        with self.assertRaisesRegex(ValueError, "policy target step exceeds max_action_step"):
                            target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.1)
                        self.assertEqual(target.seq, 0)
                    else:
                        target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.1)
                        self.assertEqual(target.seq, 1)
        first = self.target("arms")
        action = np.zeros(17)
        action[CONTRACT.owned.index(24)] = 0.101
        with self.assertRaisesRegex(ValueError, "start mismatch.*right_shoulder_yaw"):
            first.submit(10, 1.0, 1.0, action, np.zeros(31), 1.0)
        self.assertEqual(first.seq, -1)
        self.assertIsNone(first.pending)

    def test_waist_yaw_step_exemption_accepts_both_directions_without_changing_action(self):
        for enabled in (True, False):
            for sign in (-1, 1):
                with self.subTest(enabled=enabled, sign=sign):
                    target = self.target()
                    target.cfg = CFG | {"max_action_step": 0.25, "waist_yaw_step_gate": enabled}
                    target.submit(0, 1, 1, np.zeros(17), np.zeros(31), 1)
                    action = np.zeros(17)
                    action[0] = sign * 0.5
                    if enabled:
                        with self.assertRaisesRegex(ValueError, "max_action_step: waist_yaw"):
                            target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.1)
                    else:
                        target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.1)
                        self.assertEqual(target.goal[0], action[0])
                        self.assertAlmostEqual(target.pending[1][0], sign * 5.0)
                        np.testing.assert_array_equal(target.goal[1:], 0)

    def test_waist_yaw_exemption_keeps_every_other_joint_step_guard(self):
        for column, axis in enumerate(CONTRACT.owned[1:], 1):
            with self.subTest(axis=axis):
                target = self.target()
                target.cfg = CFG | {"waist_yaw_step_gate": False}
                target.submit(0, 1, 1, np.zeros(17), np.zeros(31), 1)
                action = np.zeros(17)
                action[0], action[column] = 0.5, 0.06
                with self.assertRaisesRegex(ValueError, "policy target step exceeds") as caught:
                    target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.1)
                self.assertIn(f"axis {axis}", str(caught.exception))
                self.assertNotIn("waist_yaw", str(caught.exception))
                self.assertEqual(target.seq, 0)
                np.testing.assert_array_equal(target.goal, 0)

    def test_waist_yaw_exemption_retains_start_position_finite_stale_and_velocity_guards(self):
        target = self.target()
        target.cfg = CFG | {"waist_yaw_step_gate": False}
        action = np.zeros(17)
        action[0] = 0.11
        with self.assertRaisesRegex(ValueError, "start mismatch.*waist_yaw"):
            target.submit(0, 1, 1, action, np.zeros(31), 1)
        target.submit(0, 1, 1, np.zeros(17), np.zeros(31), 1)
        action[0] = 1.01
        with self.assertRaisesRegex(ValueError, "outside joint limits"):
            target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.1)
        action[0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid unnormalized"):
            target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.1)
        action[0] = 0.5
        with self.assertRaises(TimeoutError):
            target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.251)
        target.submit(1, 1.1, 1.1, action, np.zeros(31), 1.1)
        with self.assertRaisesRegex(ValueError, "interpolation derivative 1 bound"):
            target.sample(1.1, np.zeros(31))

    def test_step_diagnostic_distinguishes_projected_from_requested_target(self):
        target = self.target("arms")
        # Isolate the step guard from the separate large-correction guard.
        target.cfg = CFG | {"boundary_policy": "project", "max_projection_correction_rad": 1.0}
        target.submit(0, 1.0, 1.0, np.zeros(17), np.zeros(31), 1.0)
        action = np.zeros(17)
        action[-1] = -0.9
        requested = np.zeros(31)
        requested[28] = action[-1]
        projected, fraction = target._prepare_goal(requested)
        self.assertEqual(fraction, 0)
        self.assertGreater(abs(projected[28]), CFG["max_action_step"])
        accepted_pending = target.pending
        with self.assertRaises(ValueError) as caught:
            target.submit(1, 1.07, 1.08, action, np.zeros(31), 1.09)
        for detail in (
            "right_wrist_pitch (axis 28)",
            f"previous=0.000000, target={projected[28]:.6f}, requested=-0.900000 rad",
            f"step={projected[28]:.6f} rad",
            f"projection=1.000000->{fraction:.6f}",
        ):
            self.assertIn(detail, str(caught.exception))
        self.assertIs(target.pending, accepted_pending)
        self.assertEqual(target.projection_fraction, 1.0)
        self.assertEqual(target.seq, 0)
        np.testing.assert_array_equal(target.goal, np.zeros(31))
        np.testing.assert_array_equal(target.requested_goal, np.zeros(31))

    def test_latest_action_error_includes_actual_inference_duration_and_keeps_value_error(self):
        from lerobot.robots.igris_c.act_direct import receive_latest

        target = self.target("arms")
        target.submit(7, 1.0, 1.0, np.zeros(17), np.zeros(31), 1.0)
        action = np.zeros(17)
        action[CONTRACT.owned.index(24)] = 0.08
        messages = [("action", 10, 1.2, 1.21, action.tolist(), 0.004321)]
        pipe = SimpleNamespace(poll=lambda: bool(messages), recv=lambda: messages.pop(0))
        worker = SimpleNamespace(is_alive=lambda: True)
        diagnostics = []
        with (
            patch("lerobot.robots.igris_c.act_direct.time.monotonic", return_value=1.23),
            self.assertRaisesRegex(ValueError, "inference_ms=4.321") as caught,
        ):
            receive_latest(pipe, worker, target, np.zeros(31), diagnostics)
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        self.assertIn("policy target step exceeds max_action_step", str(caught.exception))
        self.assertIn("step=+0.080000 rad", str(caught.exception))
        self.assertEqual(target.seq, 7)
        self.assertEqual(diagnostics, [])

    def test_tracking_mismatch_reports_command_and_measurement(self):
        target = self.target("arms")
        target.submit(0, 1, 1, np.zeros(17), np.zeros(31), 1)
        command, measured = np.zeros(31), np.zeros(31)
        command[24], measured[24] = 0.20, 0.04
        measured[3] = 5.0
        with self.assertRaises(ValueError) as caught:
            target.check(1.01, measured, command)
        for detail in (
            "right_shoulder_yaw",
            "axis 24",
            "0.16000 rad",
            "command=0.200000",
            "measured=0.040000",
            "limit=0.15000",
        ):
            self.assertIn(detail, str(caught.exception))

    def test_100hz_does_not_catch_up(self):
        self.assertEqual(PERIOD, 0.01)
        require_deadline(1.005, 1.0)
        with self.assertRaises(TimeoutError):
            require_deadline(1.011, 1.0)

    def test_relaxed_tracking_logs_error_but_keeps_freshness_and_finite_gates(self):
        target = self.target("arms")
        target.cfg = CFG | {"tracking_error_gate": False}
        target.submit(0, 1, 1, np.zeros(17), np.zeros(31), 1)
        measured = np.zeros(31)
        measured[24] = -0.20
        target.check(1.01, measured, np.zeros(31))
        self.assertAlmostEqual(target.tracking_error_rad, 0.20)
        self.assertEqual(target.tracking_error_axis, 24)
        with self.assertRaises(TimeoutError):
            target.check(1.151, measured, np.zeros(31))
        measured[24] = np.nan
        with self.assertRaises(ValueError):
            target.check(1.02, measured, np.zeros(31))

    def test_relaxed_deadline_restarts_clock_without_burst(self):
        from lerobot.robots.igris_c.act_direct import next_deadline

        self.assertAlmostEqual(require_deadline(1.034, 1.0, gate=False), 0.034)
        self.assertAlmostEqual(next_deadline(1.0, 1.034, gate=False), 1.044)
        self.assertAlmostEqual(next_deadline(1.0, 1.002, gate=False), 1.01)

    def test_project_goal_keeps_coupled_region_and_reports_conditioning(self):
        target = self.target("arms")
        target.cfg = CFG | {
            "boundary_policy": "project",
            "max_action_step": 2.0,
            "max_projection_correction_rad": 1.0,
            "endpoint_velocity": "zero",
        }
        target.submit(0, 1, 1, np.zeros(17), np.zeros(31), 1)
        target.sample(1, np.zeros(31))
        action = np.zeros(17)
        action[-2:] = [0.0, -0.9]
        target.submit(1, 1.07, 1.07, action, np.zeros(31), 1.07)
        target._positions(target.goal)
        self.assertTrue(target.target_projected)
        self.assertIn(28, target.correction_axes)
        self.assertEqual(target.requested_goal[28], -0.9)
        self.assertEqual(action[-1], -0.9)
        np.testing.assert_array_equal(target.goal[3:15], 0)
        with self.assertRaisesRegex(ValueError, "coupled"):
            target._positions(target.requested_goal)
        target.cfg = target.cfg | {"interpolation_delay": 3.0}
        target.sample(1.07, np.zeros(31))  # A projected endpoint still needs a valid C3 segment.
        target.q[28] = -0.9
        with self.assertRaisesRegex(ValueError, "coupled"):
            target._prepare_goal(target.requested_goal)
        start = self.target("arms")
        start.cfg = target.cfg
        with self.assertRaisesRegex(ValueError, "start mismatch"):
            start.submit(0, 1, 1, action, np.zeros(31), 1)

    def test_relaxed_yaml_booleans_and_cli_overrides(self):
        base = {"checkpoint": "/model", "dataset_info": "/info", "sample": "/sample", "output_dir": "/new"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    base
                    | {
                        "tracking_error_gate": False,
                        "sender_gap_gate": False,
                        "waist_yaw_step_gate": False,
                        "boundary_policy": "project",
                    }
                )
            )
            cfg = runner.arguments(["--config", str(path), "--tracking-error-gate"])
            self.assertIs(cfg["tracking_error_gate"], True)
            self.assertIs(cfg["sender_gap_gate"], False)
            self.assertIs(cfg["waist_yaw_step_gate"], False)
            self.assertIs(
                runner.arguments(["--config", str(path), "--waist-yaw-step-gate"])["waist_yaw_step_gate"], True
            )
            self.assertEqual(cfg["boundary_policy"], "project")
            for key in ("tracking_error_gate", "sender_gap_gate", "waist_yaw_step_gate"):
                path.write_text(json.dumps(base | {key: "false"}))
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.arguments(["--config", str(path)])

    def test_projected_wrist_endpoint_has_room_for_polynomial_roundoff(self):
        target = self.target("arms")
        target.cfg = CFG | {
            "boundary_policy": "project",
            "endpoint_velocity": "zero",
            "interpolation_delay": 0.7688343078000435,
            "max_velocity": 3.5,
        }
        initial = np.zeros(31)
        initial[27:29] = [0.21814380586147308, -0.4762689769268036]
        previous = initial.copy()
        previous[27:29] = [0.2379550305038174, -0.557053365235973]
        # Accepted first segment from the failed-run log; perturb only the next ACT wrist goal.
        target.rebase_before_arm(initial)
        target.curve.retarget(0, previous, 0.7548472720009158)
        now = 0.05248279194886672
        target.q = target.curve.sample(now)
        target.goal, target.seq, target.observed = previous, 0, 0.0
        requested = np.zeros(17)
        requested[-2:] = [0.24032537436987012, -0.5587489503096971]
        target.submit(1, now, now, requested, target.q, now)
        target._positions(target.goal)
        target.sample(now, target.q)  # Previously failed on a ~1e-14 cross-product difference.
        target._positions(target.curve.sample(np.linspace(now, now + target.last_duration, 1001)))

    def test_project_does_not_allow_real_interpolation_overshoot(self):
        target = self.target("arms")
        target.cfg = CFG | {
            "boundary_policy": "project",
            "endpoint_velocity": "zero",
            "interpolation_delay": 0.8,
            "max_velocity": 3.5,
        }
        initial = np.zeros(31)
        initial[28] = -0.54
        target.rebase_before_arm(initial)
        target.curve.start_s = 1
        target.curve.coefficients[1, 28] = -0.5  # Inherited motion toward the boundary.
        action = np.zeros(17)
        action[-1] = -0.53
        target.submit(0, 1, 1, action, initial, 1)
        target._positions(target.goal)
        with self.assertRaisesRegex(ValueError, "wrist_R coupled safe set"):
            target.sample(1, initial)

    def test_project_near_boundary_preserves_other_groups_and_can_move_inward(self):
        target = self.target("arms")
        target.cfg = CFG | {"boundary_policy": "project"}
        target.q[27:29] = [0.2379550305038174, -0.557053365235973]
        target._positions(target.q)
        outside = target.q.copy()
        outside[28] -= 0.005
        corrected, fraction = target._prepare_goal(outside)
        target._positions(corrected, projection=True)
        np.testing.assert_array_equal(corrected[:27], outside[:27])
        np.testing.assert_array_equal(corrected[29:], outside[29:])
        self.assertEqual(fraction, 0)
        inward = target.q.copy()
        inward[28] += 0.01
        goal, fraction = target._prepare_goal(inward)
        np.testing.assert_array_equal(goal, inward)
        self.assertEqual(fraction, 1)

    def test_repeated_boundary_targets_keep_valid_curve_and_resume(self):
        # Wrist goals from the 30-command failed run, at 15 Hz over a 100 Hz sender.
        goals = [
            [0.23848651349544525, -0.5585188865661621],
            [0.23851893842220306, -0.5586392283439636],
            [0.2385045737028122, -0.5585688948631287],
            [0.23848792910575867, -0.5585243105888367],
            [0.23847049474716187, -0.5584935545921326],
        ]
        target = self.target("arms")
        target.cfg = CFG | {
            "boundary_policy": "project",
            "endpoint_velocity": "zero",
            "interpolation_delay": 0.8,
            "max_velocity": 3.5,
        }
        initial = np.zeros(31)
        initial[27:29] = [0.21835316384437986, -0.47580509977307633]
        target.rebase_before_arm(initial)
        last = -1
        deferred = 0
        for tick in range(300):
            now = 0.04 + tick * 0.01
            seq = int(round((now - 0.04) * 15, 9))
            if seq != last:
                action = np.zeros(17)
                action[-2:] = goals[min(seq, 4)] if now < 1.5 else [0.23, -0.53]
                target.submit(seq, seq / 15, now, action, target.q, now)
                last = seq
            previous = target.curve
            q = target.sample(now, target.q)
            target._positions(q)
            if getattr(target, "replan_rejections", 0) > deferred:
                self.assertIs(target.curve, previous)
                np.testing.assert_array_equal(q, previous.sample(now))
                target._positions(previous.sample(np.linspace(now, now + 2, 1001)))
                deferred = target.replan_rejections
        np.testing.assert_allclose(target.q[27:29], [0.23, -0.53], atol=1e-6)

    def test_rejected_replan_keeps_valid_previous_curve(self):
        target = self.target("arms")
        target.cfg = CFG | {"boundary_policy": "project", "endpoint_velocity": "zero"}
        target.submit(0, 1., 1., np.zeros(17), np.zeros(31), 1.)
        target.sample(1., np.zeros(31))
        previous = target.curve
        target.cfg = target.cfg | {"interpolation_delay": .01}
        action = np.zeros(17)
        action[3] = .04
        target.submit(1, 1.07, 1.07, action, np.zeros(31), 1.07)
        q = target.sample(1.07, np.zeros(31))
        self.assertEqual(target.replan_rejections, 1)
        self.assertIn("interpolation derivative", target.last_replan_error)
        self.assertIs(target.curve, previous)
        np.testing.assert_array_equal(q, previous.sample(1.07))
        target._positions(previous.sample(np.linspace(1.07, 3., 1001)))

    def test_retarget_is_c3_continuous_and_reaches_moving_endpoint(self):
        curve = OnlineJointTrajectory(np.zeros(31))
        curve.retarget(1.0, np.full(31, 0.025), 0.3, velocity=np.full(31, 0.02))
        before = [curve.sample(1.07, d) for d in range(4)]
        curve.retarget(1.07, np.full(31, 0.04), 0.35, velocity=np.full(31, 0.03))
        for order, expected in enumerate(before):
            np.testing.assert_allclose(curve.sample(1.07, order), expected, atol=1e-10)
        np.testing.assert_allclose(curve.sample(1.42), 0.04, atol=1e-10)
        np.testing.assert_allclose(curve.sample(1.42, 1), 0.03, atol=1e-10)
        for order in range(1, 4):
            np.testing.assert_allclose(curve.sample(1.78, order), 0, atol=1e-10)

    def test_bounds_cover_between_tick_extrema(self):
        curve = OnlineJointTrajectory(np.zeros(31))
        curve.retarget(1.0, np.full(31, 0.03), 0.3, velocity=np.full(31, 0.02))
        for order in range(4):
            controls = polynomial_controls(curve.coefficients, 0.3, order)
            values = curve.sample(np.linspace(1, 1.3, 1001), order)
            self.assertGreaterEqual(values.min(), controls.min() - 1e-9)
            self.assertLessEqual(values.max(), controls.max() + 1e-9)

    def test_source_time_endpoint_and_fast_segment_rejected(self):
        target = self.target()
        target.submit(0, 1.0, 1.01, [0.033] * 17, np.zeros(31), 1.02)
        target.sample(1.02, np.zeros(31))
        self.assertAlmostEqual(target.curve.start_s + target.curve.duration_s, 1.35)
        fast = self.target()
        fast.cfg = CFG | {"interpolation_delay": 0.05}
        fast.submit(0, 1.0, 1.01, [0.033] * 17, np.zeros(31), 1.02)
        with self.assertRaisesRegex(ValueError, "derivative"):
            fast.sample(1.02, np.zeros(31))

    def test_identical_endpoint_keeps_curve_and_freshness_still_expires(self):
        target = self.target()
        goal = np.full(17, 0.02)
        target.submit(0, 1, 1, goal, np.zeros(31), 1)
        target.sample(1, np.zeros(31))
        curve = target.curve
        for seq in range(1, 10):
            now = 1 + seq / 15
            target.submit(seq, now, now, goal, target.q, now)
            target.sample(now, target.q)
            self.assertIs(target.curve, curve)
        np.testing.assert_allclose(target.q[target.axes], goal, atol=1e-12)
        with self.assertRaises(TimeoutError):
            target.sample(now + 0.151, target.q)
        target.rebase_before_arm(np.zeros(31))
        self.assertIsNone(target.planned_endpoint)

    def test_zero_endpoint_velocity_still_retargets_and_checks_limits(self):
        target = self.target()
        target.cfg = CFG | {"endpoint_velocity": "zero"}
        target.submit(0, 1, 1, np.full(17, 0.01), np.zeros(31), 1)
        target.sample(1, np.zeros(31))
        target.submit(1, 1.07, 1.07, np.full(17, 0.02), target.q, 1.07)
        np.testing.assert_array_equal(target.pending[1], 0)
        target.sample(1.07, target.q)
        np.testing.assert_allclose(target.curve.sample(1.42, 1), 0, atol=1e-10)
        with self.assertRaises(ValueError):
            target.submit(2, 1.14, 1.14, np.full(17, 0.20), target.q, 1.14)

    def test_policy_hold_repeats_last_command_and_resumes_from_rest(self):
        target = self.target()
        target.cfg = CFG | {"policy_stale_behavior": "hold", "endpoint_velocity": "zero"}
        target.submit(0, 1, 1, np.full(17, 0.02), target.q, 1)
        target.sample(1, target.q)
        last = target.sample(1.14, target.q)
        self.assertLess(last[15], target.goal[15])
        for tick in range(100):
            np.testing.assert_array_equal(target.sample(1.16 + tick / 100, last), last)
            self.assertTrue(target.holding)
        self.assertEqual(target.hold_events, 1)
        self.assertEqual(target.observed, 1)  # Holding never refreshes observation timestamps.
        target.submit(1, 2.2, 2.2, np.full(17, 0.02), last, 2.2)
        self.assertFalse(target.holding)
        np.testing.assert_allclose(target.sample(2.2, last), last, atol=1e-12)
        for order in (1, 2, 3):
            np.testing.assert_allclose(target.curve.sample(2.2, order), 0, atol=1e-12)
        self.assertGreater(target.sample(2.25, last)[15], last[15])

    def test_policy_hold_keeps_start_tracking_state_and_invalid_time_gates(self):
        target = self.target()
        target.cfg = CFG | {"policy_stale_behavior": "hold"}
        with self.assertRaises(TimeoutError):
            target.sample(1, target.q)  # No first result to hold.
        target.submit(0, 1, 1, np.zeros(17), target.q, 1)
        with self.assertRaises(ValueError):
            target.sample(2, np.ones(31))
        for now in (0.9, float("nan"), float("inf")):
            with self.assertRaises(TimeoutError):
                target.sample(now, target.q)
        state = safe_state(1)
        with self.assertRaisesRegex(TimeoutError, "low_at"):
            require_state(state, 1.2)

    def test_late_result_is_dropped_while_worker_errors_still_stop(self):
        from lerobot.robots.igris_c.act_direct import receive_latest

        target = self.target()
        target.cfg = CFG | {"policy_stale_behavior": "hold"}
        target.submit(0, 1, 1, np.zeros(17), target.q, 1)
        messages = [("action", 1, 1.1, 1.3, [0.01] * 17, 0.2)]
        pipe = SimpleNamespace(poll=lambda: bool(messages), recv=lambda: messages.pop(0))
        worker = SimpleNamespace(is_alive=lambda: True)
        with patch("lerobot.robots.igris_c.act_direct.time.monotonic", return_value=1.31):
            self.assertFalse(receive_latest(pipe, worker, target, target.q, []))
        self.assertEqual(target.seq, 0)
        self.assertEqual(target.stale_results_dropped, 1)
        messages.append(("error", "camera disconnected"))
        with self.assertRaisesRegex(RuntimeError, "camera disconnected"):
            receive_latest(pipe, worker, target, target.q, [])

    def test_slow_worker_drops_expired_action_and_recovers_schedule(self):
        from lerobot.robots.igris_c import act_direct, act_runtime

        for mode in ("hold", "stop"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                sample = Path(tmp) / "sample.npz"
                np.savez(sample, **{"observation.state": np.zeros(17)})
                clock = SimpleNamespace(now=1.0, calls=0, waits=0, resets=0)

                class Inference:
                    contract = SimpleNamespace(fps=15, images={}, state_indices=range(17))

                    def reset(self, clock=clock):
                        clock.resets += 1

                    def __call__(self, observation, clock=clock):
                        clock.calls += 1
                        clock.now += 0.22 if clock.calls == 9 else 0.01
                        return np.zeros(17)

                def wait(delay, clock=clock):
                    clock.now += max(0, delay)
                    clock.waits += 1
                    return clock.waits > 2

                messages = []
                cfg = {
                    "checkpoint": "/unused",
                    "dataset_info": str(Path(tmp) / "info.json"),
                    "device": "cpu",
                    "temporal_ensemble_coeff": 0.01,
                    "input_mode": "sample",
                    "sample": str(sample),
                    "policy_stale_behavior": mode,
                }
                Path(cfg["dataset_info"]).write_text("{}")
                torch_stub = SimpleNamespace(
                    set_num_threads=lambda _: None, set_num_interop_threads=lambda _: None
                )
                with (
                    patch.dict(sys.modules, {"torch": torch_stub}),
                    patch.object(act_runtime, "ActInference", return_value=Inference()),
                    patch.object(act_direct.time, "monotonic", side_effect=lambda clock=clock: clock.now),
                ):
                    act_direct.inference_worker(
                        cfg,
                        None,
                        SimpleNamespace(send=messages.append, close=lambda: None),
                        SimpleNamespace(wait=wait),
                    )
                if mode == "hold":
                    self.assertEqual([m[0] for m in messages], ["action", "action"])
                    self.assertGreater(messages[0][3] - messages[0][2], 0.15)
                    self.assertLess(messages[1][3] - messages[1][2], 0.15)
                    self.assertGreater(clock.resets, 1)
                else:
                    self.assertEqual(messages[0][0], "error")
                    self.assertIn("freshness", messages[0][1])

    def test_manual_generation_filters_old_actions_but_not_worker_errors(self):
        from lerobot.robots.igris_c.act_direct import receive_latest

        submissions, diagnostics = [], []
        target = SimpleNamespace(cfg={}, submit=lambda *args: submissions.append(args))
        worker = SimpleNamespace(is_alive=lambda: True)
        messages = [
            ("action", 1, 1.0, 1.01, [0.1] * 17, 0.01, 0),
            ("paused", 1),
            ("action", 2, 1.0, 1.01, [0.2] * 17, 0.01, 2),
            ("action", 3, 1.0, 1.01, [0.3] * 17, 0.01, 0),
            ("action", 4, 1.0, 1.01, [0.4] * 17, 0.01),
        ]
        pipe = SimpleNamespace(poll=lambda: bool(messages), recv=lambda: messages.pop(0))
        with patch("lerobot.robots.igris_c.act_direct.time.monotonic", return_value=1.02):
            self.assertTrue(receive_latest(pipe, worker, target, np.zeros(31), diagnostics, generation=2))
        self.assertEqual(len(submissions), 1)
        self.assertEqual(submissions[0][0], 2)
        self.assertEqual(diagnostics, [0.01])
        messages.extend([("paused", 3), ("action", 5, 1, 1.01, [0.5] * 17, 0.01, 2)])
        self.assertFalse(receive_latest(pipe, worker, target, np.zeros(31), diagnostics, generation=-1))
        self.assertEqual(len(submissions), 1)
        messages.append(("error", "sensor failed during reset"))
        with self.assertRaisesRegex(RuntimeError, "sensor failed during reset"):
            receive_latest(pipe, worker, target, np.zeros(31), diagnostics, generation=-1)

    def test_manual_pause_discards_inflight_action_and_keeps_resident_session_alive(self):
        from lerobot.robots.igris_c import act_direct, act_recording, act_server

        def exercise(interrupted_call):
            with tempfile.TemporaryDirectory() as tmp:
                sample = Path(tmp) / "sample.npz"
                np.savez(sample, **{"observation.state": np.zeros(17)})
                control = SimpleNamespace(value=0)
                clock = SimpleNamespace(now=1.0, paused_at=None, resumed_at=None, waits=0)
                messages, resets, frames = [], [], []

                class Command(list):
                    def get_lock(self):
                        return nullcontext()

                class Inference:
                    contract = SimpleNamespace(fps=15, images={}, state_indices=range(17))
                    server_pid = 123
                    calls = 0
                    ensemble_steps = 0
                    last_rpc = 1.0

                    def reset(self):
                        assert clock.now - self.last_rpc < 30, "resident session timed out while paused"
                        self.last_rpc = clock.now
                        self.ensemble_steps = 0
                        resets.append((clock.now, control.value))

                    def __call__(self, observation):
                        assert control.value % 2 == 0, "inference ran while paused"
                        self.calls += 1
                        self.ensemble_steps += 1
                        self.last_rpc = clock.now
                        clock.now += 0.01
                        if self.calls == interrupted_call:
                            control.value = 1
                            clock.paused_at = clock.now
                            return np.full(17, 999.0)
                        return np.full(17, self.ensemble_steps)

                    def close(self):
                        pass

                inference = Inference()

                def wait(delay):
                    clock.waits += 1
                    assert clock.waits < 1000, "worker failed to resume"
                    clock.now += max(0, delay)
                    if control.value == 1:
                        self.assertEqual(inference.calls, interrupted_call)
                        self.assertEqual(frames, [])
                        if clock.now - clock.paused_at >= 35:
                            control.value = 2
                            clock.resumed_at = clock.now
                    return any(message[0] == "action" for message in messages)

                cfg = {
                    "inference_server": "/unused.sock",
                    "input_mode": "sample",
                    "sample": str(sample),
                    "policy_stale_behavior": "stop",
                    "dataset_task": "manual pause test",
                }
                with (
                    patch.object(act_server, "RemoteActInference", return_value=inference),
                    patch.object(act_direct.time, "monotonic", side_effect=lambda: clock.now),
                    patch.object(
                        act_recording,
                        "recording_frame",
                        side_effect=lambda _, __, action, *args, **kwargs: action,
                    ),
                    patch("signal.signal"),
                ):
                    act_direct.inference_worker(
                        cfg,
                        None,
                        SimpleNamespace(send=messages.append, close=lambda: None),
                        SimpleNamespace(wait=wait),
                        SimpleNamespace(
                            put_nowait=frames.append, close=lambda: None, join_thread=lambda: None
                        ),
                        Command(np.zeros(32)),
                        control_generation=control,
                    )
                self.assertFalse([message for message in messages if message[0] == "error"], messages)
                self.assertEqual([message for message in messages if message[0] == "paused"], [("paused", 1)])
                actions = [message for message in messages if message[0] == "action"]
                self.assertEqual(len(actions), 1)
                self.assertEqual(actions[0][6], 2)
                self.assertGreaterEqual(actions[0][2], clock.resumed_at)
                np.testing.assert_array_equal(actions[0][4], np.ones(17))
                self.assertEqual(len(frames), 1)
                np.testing.assert_array_equal(frames[0], np.ones(17))
                paused_resets = [at for at, generation in resets if generation == 1]
                self.assertGreaterEqual(len(paused_resets), 4)
                self.assertLessEqual(max(np.diff(paused_resets)), 10.1)

        # Exercise interruption during warmup as well as the first published prediction.
        for interrupted_call in (1, 9):
            with self.subTest(interrupted_call=interrupted_call):
                exercise(interrupted_call)

    def test_resumed_worker_waits_for_samples_newer_than_reset(self):
        from lerobot.robots.igris_c import act_direct, act_runtime, act_server

        clock = SimpleNamespace(now=1.0, reads=0, waits=0)
        messages, predictions, previews = [], [], []
        tactile_image = np.zeros((80, 320, 3), np.uint8)

        class Inference:
            contract = SimpleNamespace(fps=15, images={}, state_indices=range(17))
            server_pid = 123

            def reset(self):
                pass

            def __call__(self, observation):
                assert set(observation) == {"observation.state"}, "monitor image leaked into inference"
                predictions.append(observation["observation.state"].copy())
                clock.now += 0.001
                return np.zeros(17)

            def close(self):
                pass

        def observe(*args, **kwargs):
            clock.reads += 1
            kwargs["preview_images"]["observation.images.tactile_left_heatmap"] = tactile_image
            # Buffered frames occur before warmup and before the first publishable prediction.
            buffered = clock.reads in (1, 10)
            observation = {"observation.state": np.full(17, 999 if buffered else 0)}
            return observation, 0.99 if buffered else clock.now

        def wait(delay):
            clock.waits += 1
            assert clock.waits < 100, "worker failed to obtain a new sample"
            clock.now += max(0, delay)
            return any(message[0] == "action" for message in messages)

        with (
            patch.object(act_server, "RemoteActInference", return_value=Inference()),
            patch.object(act_runtime, "make_sensors", return_value=({}, {}, None)),
            patch.object(act_runtime, "observe", side_effect=observe),
            patch.object(act_direct.time, "monotonic", side_effect=lambda: clock.now),
        ):
            act_direct.inference_worker(
                {"inference_server": "/unused.sock", "input_mode": "live", "sensors": None},
                None,
                SimpleNamespace(send=messages.append, close=lambda: None),
                SimpleNamespace(wait=wait),
                control_generation=SimpleNamespace(value=2),
                preview=SimpleNamespace(publish=lambda obs, *args, **kwargs: previews.append(obs)),
            )
        self.assertEqual([message[0] for message in messages], ["action"], messages)
        self.assertEqual(clock.reads, 11)
        self.assertEqual(len(predictions), 9)
        np.testing.assert_array_equal(predictions, np.zeros((9, 17)))
        self.assertEqual(messages[0][6], 2)
        self.assertGreaterEqual(messages[0][2], 1.0)
        self.assertEqual(len(previews), 1)
        self.assertIs(previews[0]["observation.images.tactile_left_heatmap"], tactile_image)

    def test_coupled_limit_rejected_even_when_scalar_limits_pass(self):
        target = self.target("arms")
        action = np.zeros(17)
        action[CONTRACT.owned.index(20)] = 0.8
        action[CONTRACT.owned.index(21)] = 0.6
        with self.assertRaisesRegex(ValueError, "coupled"):
            target.submit(0, 1, 1.01, action, np.zeros(31), 1.02)

    def test_15hz_targets_continue_to_change_at_100hz_and_keep_leg_neck(self):
        target = self.target("arms")
        initial = np.zeros(31)
        initial[3:15], initial[29:] = 0.23, -0.08
        target.rebase_before_arm(initial)
        history = []
        seq = 0
        for tick in range(1, 201):
            now = 1 + tick / 100
            if tick == 1 or now >= 1.01 + seq / 15:
                action = np.full(17, 0.01 + 0.01 * np.sin(now - 1))
                target.submit(seq, now - 0.01, now - 0.001, action, initial, now)
                seq += 1
            history.append(target.sample(now, initial))
        values = np.asarray(history)
        self.assertGreater(np.count_nonzero(abs(np.diff(values[:, 15])) > 1e-9), 180)
        np.testing.assert_allclose(values[:, 3:15], 0.23)
        np.testing.assert_allclose(values[:, 29:], -0.08)

    def test_act_select_action_uses_temporal_ensemble_before_postprocessing(self):
        import torch

        from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
        from lerobot.robots.igris_c.act_runtime import ActInference

        policy = ACTPolicy.__new__(ACTPolicy)
        torch.nn.Module.__init__(policy)
        policy.config = SimpleNamespace(temporal_ensemble_coeff=0.01)
        policy.temporal_ensembler = ACTTemporalEnsembler(0.01, 3)
        chunks = [torch.tensor([[[1.0], [2.0], [3.0]]]), torch.tensor([[[4.0], [5.0], [6.0]]])]
        policy.predict_action_chunk = lambda _: chunks.pop(0)
        inference = ActInference.__new__(ActInference)
        inference.device = torch.device("cpu")
        inference.attention_capture = None
        inference.policy, inference.pre = policy, lambda x: x
        inference.post = lambda x: x * 2
        inference.contract = SimpleNamespace(policy_type="act", action=lambda x: x)
        inference._forward_hooks = []
        inference.reset()
        with patch("lerobot.policies.utils.prepare_observation_for_inference", return_value={}):
            np.testing.assert_allclose(inference({}), [2.0])
            expected = 2 * (2 + 4 * np.exp(-0.01)) / (1 + np.exp(-0.01))
            np.testing.assert_allclose(inference({}), [expected], rtol=1e-6)

    def test_live_state_gates(self):
        require_state(safe_state(1.0), 1.01)
        for change in ({"mode": 3}, {"environment": 1}, {"low_at": 0.0}, {"robot_at": -2.0}):
            state = safe_state(1.0) | change
            with self.subTest(change=change), self.assertRaises((RuntimeError, TimeoutError)):
                require_state(state, 1.01)
        for key, value in (("initialized", False), ("torqueOn", False), ("estop", True), ("estop", None)):
            state = safe_state(1.0)
            state["web"]["status"][key] = value
            with self.assertRaises(RuntimeError):
                require_state(state, 1.01)

    def test_unowned_and_serial_controller_targets_preserved(self):
        state = safe_state(1.0)
        state["web"]["command"]["position"] = [0.03] * 31
        q, kp, kd = runner.initial_command(
            state, {"gains": {"left_elbow_pitch": {"kp": 100, "kd": 5}}}, CONTRACT.owned
        )
        self.assertEqual(q[29], 0.03)
        self.assertEqual(q[1], 0.0)
        self.assertEqual(q[3], 0.03)
        self.assertEqual(kp[18], 100)
        self.assertEqual(kd[18], 5)
        self.assertEqual(kp[3], 10)
        with self.assertRaises(ValueError):
            runner.initial_command(state, {"gains": {"neck_yaw": {"kp": 1, "kd": 1}}}, CONTRACT.owned)

    def test_yaml_cli_overrides_and_sample_cannot_send(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(
                "checkpoint: /model\ndataset_info: /info.json\nsample: /sample.npz\noutput_dir: /tmp/new\nseconds: 3\njoints: model\n"
            )
            cfg = runner.arguments(["--config_path", str(path), "--seconds", "1", "--joints", "arms"])
            self.assertEqual(cfg["seconds"], 1.0)
            self.assertEqual(cfg["joints"], "arms")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.arguments(["--config", str(path), "--output-mode", "dds"])
            path.write_text("typo: 1\n")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.arguments(["--config", str(path)])

    def test_episode_cli_requires_file_and_hardware_provenance(self):
        base = [
            "--checkpoint",
            "/model",
            "--dataset-info",
            "/info",
            "--output-dir",
            "/new",
            "--input-mode",
            "episode",
        ]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.arguments(base)
        base += ["--episode-file", "/episode.json"]
        self.assertEqual(runner.arguments(base)["output_mode"], "shadow")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.arguments([*base, "--output-mode", "dds"])
        cfg = runner.arguments(
            [*base, "--output-mode", "dds", "--cyclonedds-xml", "/nic.xml", "--pjs-provenance-confirmed"]
        )
        self.assertEqual(cfg["input_mode"], "episode")

    def test_web_cli_requires_pose_resident_server_and_valid_port(self):
        base = ["--config_path", str(ROOT / "examples/igris/act_inference_1kg40.yaml")]
        self.assertIsNone(runner.arguments(base)["web_port"])
        self.assertEqual(runner.arguments([*base, "--web-port", "8126"])["web_port"], 8126)
        self.assertEqual(runner.arguments(base)["web_host"], "0.0.0.0")
        self.assertEqual(runner.arguments([*base, "--web-host", "127.0.0.1"])["web_host"], "127.0.0.1")
        for extra in (
            ["--web-port", "0"],
            ["--web-port", "65536"],
            ["--web-port", "8126", "--pregrasp-pose", ""],
            ["--web-port", "8126", "--input-mode", "episode", "--episode-file", "/unused"],
        ):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.arguments([*base, *extra])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            cfg = yaml.safe_load((ROOT / "examples/igris/act_inference_1kg40.yaml").read_text())
            cfg.update(web_port=8126, inference_server=None)
            path.write_text(yaml.safe_dump(cfg))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.arguments(["--config_path", str(path)])
            cfg.update(web_host="evil.example", inference_server="/unused.sock")
            path.write_text(yaml.safe_dump(cfg))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.arguments(["--config_path", str(path)])

    def test_initial_pose_option_requires_pose_and_preserves_episode_replay(self):
        base = ["--config_path", str(ROOT / "examples/igris/act_inference_1kg40.yaml")]
        self.assertTrue(runner.arguments(base)["init_pose_on_start"])
        self.assertFalse(runner.arguments([*base, "--no-init-pose-on-start"])["init_pose_on_start"])
        episode = runner.arguments(
            [
                *base,
                "--input-mode",
                "episode",
                "--episode-file",
                "/unused",
                "--no-display-data",
                "--no-record-dataset",
            ]
        )
        self.assertFalse(episode["init_pose_on_start"])
        self.assertIsNone(episode["pregrasp_pose"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            cfg = yaml.safe_load((ROOT / "examples/igris/act_inference_1kg40.yaml").read_text())
            for changes in ({"pregrasp_pose": None}, {"init_pose_on_start": "true"}):
                path.write_text(yaml.safe_dump(cfg | changes))
                with (
                    self.subTest(changes=changes),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    runner.arguments(["--config_path", str(path)])

    def test_episode_timestamps_end_hold_and_invalid_data(self):
        contract = SimpleNamespace(
            **vars(CONTRACT),
            action_indices=CONTRACT.owned,
            state_indices=CONTRACT.owned,
            action=lambda a: np.asarray(a),
        )
        payload = {
            "episode": 7,
            "rows": {
                "timestamp": [2 + i / 15 for i in range(4)],
                "episode_index": [7] * 4,
                "observation.state": [[0.0] * 17] * 4,
                "action": [[0.001 * i] * 17 for i in range(4)],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.json"
            path.write_text(json.dumps(payload))
            replay = EpisodeReplay(path, contract)
            target = self.target()
            measured = replay.initial
            history = []
            for tick in range(101):
                now = 1 + tick / 100
                replay.update(target, now, measured)
                measured = target.sample(now, measured)
                history.append(measured)
            self.assertGreater(replay.next_index, 4)
            self.assertAlmostEqual(replay.origin, 1)
            self.assertLess(np.max(abs(measured[list(CONTRACT.owned)] - 0.003)), 1e-5)
            self.assertGreater(np.count_nonzero(np.diff(np.asarray(history)[:, 15])), 40)
            np.testing.assert_allclose(np.asarray(history)[-20:, 15], 0.003, atol=1e-12)
            np.testing.assert_array_equal(measured[3:15], 0)
            for key, bad in (
                ("timestamp", [0, 0, 0, 0]),
                ("episode_index", [7, 7, 8, 8]),
                ("action", [[float("nan")] * 17] * 4),
                ("action", [[0.0] * 16] * 4),
            ):
                with self.subTest(key=key):
                    changed = payload | {"rows": payload["rows"] | {key: bad}}
                    path.write_text(json.dumps(changed))
                    with self.assertRaises(ValueError):
                        EpisodeReplay(path, contract)

    def test_no_core_import_and_native_type_identifiers(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from lerobot.robots.igris_c import act_direct, act_runtime; "
                "assert not any(k == 'igris_core' or k.startswith('igris_core.') for k in sys.modules)",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        types = message_types()
        reference_path = Path(os.environ.get(
            "IGRIS_REFERENCE_TYPES",
            ROOT.parents[1] / "igris_object_qp/modules/igris_core/igris_core/transport/cyclone/types.py",
        ))
        reference = module(reference_path, "reference_dds")
        for name in ("LowCmd", "LowState", "RobotState"):
            self.assertEqual(
                getattr(types, name).__idl__.get_type_id(), getattr(reference, name).__idl__.get_type_id()
            )
        msg = lowcmd(types, [0.0] * 31, [10.0] * 31, [1.0] * 31, 4, "test")
        decoded = reference.LowCmd.deserialize(msg.serialize())
        self.assertEqual(decoded.header.seq, 4)
        self.assertEqual(len(decoded.motors), 31)
        self.assertEqual([m.id for m in decoded.motors], list(range(31)))
        self.assertEqual([m.value for m in decoded.kinematic_modes], [1] * 5)
        self.assertEqual(decoded.motors[0].kp, 10.0)


class Loopback(unittest.TestCase):
    def test_dds_wire_mapping_own_writer_and_foreign_writer_latch(self):
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.pub import DataWriter
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            xml = Path(tmp) / "loopback.xml"
            xml.write_text(
                '<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo" multicast="true"/></Interfaces><AllowMulticast>true</AllowMulticast></General></Domain></CycloneDDS>'
            )
            cfg = {"cyclonedds_xml": str(xml), "domain": 219, "namespace": "act_test_" + uuid.uuid4().hex}
            dds = DirectDDS(cfg)
            peer = topic = reader = foreign = None
            try:
                with patch.object(dds, "_status_thread", lambda: None):
                    dds.connect()
                dds.state = safe_state(time.monotonic())
                peer = DomainParticipant(219)
                topic = Topic(peer, cfg["namespace"] + "/rt/lowcmd", dds.types.LowCmd)
                reader = DataReader(peer, topic, qos=dds.qos)
                dds.arm(False)
                self.assertIsNone(dds.writer)
                dds.arm(True)
                until = time.monotonic() + 2
                while not dds.writer.get_matched_subscriptions() and time.monotonic() < until:
                    time.sleep(0.01)
                dds.poll()  # Our own discovered endpoint must not count as a foreign writer.
                sent = lowcmd(dds.types, np.arange(31) / 100, [10.0] * 31, [1.0] * 31, 7, dds.frame)
                dds.writer.write(sent)
                got = []
                while not got and time.monotonic() < until:
                    got = reader.take(N=10)
                    time.sleep(0.01)
                self.assertTrue(got)
                self.assertEqual(got[-1].header.seq, 7)
                self.assertAlmostEqual(got[-1].motors[28].q, 0.28)
                dds.poll()
                foreign = DataWriter(peer, topic, qos=dds.qos)
                foreign.write(lowcmd(dds.types, [0.0] * 31, [10.0] * 31, [1.0] * 31, 1, "foreign"))
                until = time.monotonic() + 2
                while dds.fault is None and time.monotonic() < until:
                    try:
                        dds.poll()
                    except RuntimeError:
                        break
                    time.sleep(0.01)
                self.assertIsNotNone(dds.fault)
            finally:
                dds.close()
                for entity in (foreign, reader, topic, peer):
                    if entity is not None:
                        entity.__del__()
            self.assertIsNone(dds.writer)


if __name__ == "__main__":
    unittest.main()
