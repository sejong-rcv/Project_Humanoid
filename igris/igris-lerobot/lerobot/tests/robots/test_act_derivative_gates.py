"""ACT connection derivative gates without robot, sensor, or model IO."""

import importlib.util
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lerobot.robots.igris_c.act_direct import InterpolatedTarget, polynomial_controls


GATES = ("velocity_limit_gate", "acceleration_limit_gate", "jerk_limit_gate")
ALL_OFF = {name: False for name in GATES}


def target(*, cls=InterpolatedTarget, **overrides):
    cfg = dict(start_tolerance=1., max_action_step=1.5, max_tracking_error=2.,
               interpolation_delay=.8, max_velocity=.001, max_acceleration=.001,
               max_jerk=.001, boundary_policy="reject", endpoint_velocity="zero",
               policy_stale_behavior="hold")
    cfg.update(overrides)
    return cls(np.zeros(31), SimpleNamespace(owned=(18,), fps=15), (18,),
               (np.full(31, -2.), np.full(31, 2.)), cfg)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DerivativeGates(unittest.TestCase):
    def test_missing_flags_preserve_each_derivative_limit(self):
        for order, overrides in (
            (1, {}),
            (2, {"velocity_limit_gate": False}),
            (3, {"velocity_limit_gate": False, "max_acceleration": 1000.}),
        ):
            with self.subTest(order=order):
                instance = target(**overrides)
                instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
                with self.assertRaisesRegex(ValueError, f"derivative {order}"):
                    instance.sample(1., np.zeros(31))

    def test_enabled_acceleration_or_jerk_still_rejects_independently(self):
        for order, name in ((2, "acceleration_limit_gate"), (3, "jerk_limit_gate")):
            with self.subTest(order=order):
                instance = target(**(ALL_OFF | {name: True}))
                instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
                with self.assertRaisesRegex(ValueError, f"derivative {order}"):
                    instance.sample(1., np.zeros(31))

    def test_all_disabled_applies_new_goals_despite_excess_in_all_derivatives(self):
        instance = target(boundary_policy="project", **ALL_OFF)
        for seq, goal in enumerate((.2, .4, -.1)):
            now = 1. + seq / 15
            instance.submit(seq, now, now, [goal], np.zeros(31), now)
            instance.sample(now, np.zeros(31))
            self.assertEqual(instance.applied_seq, seq)
            self.assertEqual(instance.replan_rejections, 0)
            self.assertEqual(instance.replan_status, "applied")
            self.assertAlmostEqual(instance.planned_endpoint[0][18], goal)
            for order, limit in enumerate(instance.derivative_limits, 1):
                bound = max(np.max(abs(polynomial_controls(c, instance.last_duration, order)[..., 18]))
                            for c in (instance.curve.coefficients, instance.curve.stop_coefficients))
                self.assertGreater(bound, limit)

    def test_mechanical_position_range_is_still_enforced(self):
        instance = target(**ALL_OFF)
        instance.upper[18] = .05
        with self.assertRaisesRegex(ValueError, "outside joint limits"):
            instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)

    def test_target_step_limit_is_still_enforced(self):
        instance = target(**ALL_OFF)
        instance.submit(0, 1., 1., [0.], np.zeros(31), 1.)
        instance.sample(1., np.zeros(31))
        with self.assertRaisesRegex(ValueError, "max_action_step"):
            instance.submit(1, 1.07, 1.07, [1.6], np.zeros(31), 1.07)

    def test_start_and_tracking_checks_are_still_enforced(self):
        instance = target(start_tolerance=.05, **ALL_OFF)
        with self.assertRaisesRegex(ValueError, "start mismatch"):
            instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
        instance = target(max_tracking_error=.01, **ALL_OFF)
        instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
        measured = np.zeros(31)
        measured[18] = .5
        with self.assertRaisesRegex(ValueError, "tracking error"):
            instance.sample(1., measured)

    def test_nonfinite_actions_and_old_results_are_still_rejected(self):
        for value in (float("nan"), float("inf")):
            instance = target(**ALL_OFF)
            with self.assertRaisesRegex(ValueError, "invalid unnormalized"):
                instance.submit(0, 1., 1., [value], np.zeros(31), 1.)
        instance = target(**ALL_OFF)
        with self.assertRaisesRegex(TimeoutError, "stale"):
            instance.submit(0, .5, .5, [.1], np.zeros(31), 1.)

    def test_stale_policy_still_holds_the_last_sampled_command(self):
        instance = target(**ALL_OFF)
        instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
        instance.sample(1., np.zeros(31))
        before = instance.sample(1.1, np.zeros(31))
        after = instance.sample(1.2, np.zeros(31))
        np.testing.assert_array_equal(before, after)
        self.assertTrue(instance.holding)
        self.assertEqual(instance.seq, 0)

    def test_all_disabled_first_entry_and_after_hold_keep_original_duration(self):
        root = Path(__file__).resolve().parents[2]
        entry = load_file("derivative_gate_entry", root / "examples/igris/pick_place_web/entry.py")
        profile = {"axes": (18,), "q0": np.zeros(1), "action0": np.zeros(1),
                   "measured_tolerance": .05, "action_tolerance": .05,
                   "episode_index": 0, "frame_index": 0}
        events = []
        cls = entry.first_frame_target_class(InterpolatedTarget, profile, events)
        instance = target(cls=cls, **ALL_OFF)
        instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
        instance.sample(1., np.zeros(31))
        self.assertAlmostEqual(instance.last_duration, .8)
        self.assertIsNone(instance.entry_until)
        instance.sample(1.1, np.zeros(31))
        instance.sample(1.3, np.zeros(31))
        self.assertTrue(instance.holding)
        self.assertIsNone(instance.planned_endpoint)
        instance.submit(1, 1.31, 1.31, [.2], np.zeros(31), 1.31)
        instance.sample(1.31, np.zeros(31))
        self.assertAlmostEqual(instance.last_duration, .8)
        self.assertEqual(instance.applied_seq, 1)
        self.assertEqual(instance.replan_rejections, 0)
        curves = [event for event in events if event["event"] == "first_command_curve"]
        self.assertEqual(len(curves), 2)
        for event in curves:
            self.assertFalse(event["fixed_entry_bridge"])
            self.assertTrue(all(event[name] is False for name in GATES))

    def test_cli_and_yaml_flags_are_strict_booleans_with_enabled_defaults(self):
        root = Path(__file__).resolve().parents[2]
        runner = load_file("derivative_gate_runner", root / "examples/igris/run_act_direct.py")
        args = ["--checkpoint", "/unused/model", "--dataset-info", "/unused/info.json",
                "--sample", "/unused/sample.npz", "--output-dir", "/unused/output"]
        defaults = runner.arguments(args)
        self.assertTrue(all(defaults[name] is True for name in GATES))
        cli = runner.arguments(args + ["--no-velocity-limit-gate", "--no-acceleration-limit-gate",
                                       "--no-jerk-limit-gate"])
        self.assertTrue(all(cli[name] is False for name in GATES))
        configured = runner.arguments(args, defaults=ALL_OFF)
        self.assertTrue(all(configured[name] is False for name in GATES))
        for name in GATES:
            with self.subTest(name=name), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.arguments(args, defaults={name: "false"})


if __name__ == "__main__":
    unittest.main()
