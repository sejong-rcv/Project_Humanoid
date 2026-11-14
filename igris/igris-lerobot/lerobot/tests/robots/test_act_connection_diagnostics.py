"""Real interpolation outcomes, diagnostic sequence ownership, and gate scope."""

import importlib.util
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lerobot.robots.igris_c.act_diagnostics import diagnostic_view
from lerobot.robots.igris_c.act_direct import InterpolatedTarget


def target(**overrides):
    cfg = dict(start_tolerance=2., max_action_step=2., max_tracking_error=2.,
               interpolation_delay=.8, max_velocity=.001, max_acceleration=1000., max_jerk=10000.,
               velocity_limit_gate=True, boundary_policy="reject", endpoint_velocity="zero",
               policy_stale_behavior="hold")
    cfg.update(overrides)
    return InterpolatedTarget(np.zeros(31), SimpleNamespace(owned=(18,), fps=15), (18,),
                              (np.full(31, -2.), np.full(31, 2.)), cfg)


class ConnectionDiagnostics(unittest.TestCase):
    def test_velocity_gate_off_allows_velocity_excess_but_enabled_gate_rejects(self):
        strict = target()
        strict.submit(0, 1., 1., [.1], np.zeros(31), 1.)
        with self.assertRaisesRegex(ValueError, "derivative 1"):
            strict.sample(1., np.zeros(31))
        relaxed = target(velocity_limit_gate=False)
        relaxed.submit(0, 1., 1., [.1], np.zeros(31), 1.)
        relaxed.sample(1., np.zeros(31))
        q = relaxed.sample(1.1, np.zeros(31))
        self.assertGreater(q[18], relaxed.cfg["max_velocity"] * .1)
        self.assertEqual(relaxed.diagnostics()["applied_seq"], 0)

    def test_velocity_gate_off_preserves_acceleration_and_jerk_rejection(self):
        for field, derivative in (("max_acceleration", 2), ("max_jerk", 3)):
            with self.subTest(field=field):
                instance = target(velocity_limit_gate=False, **{field: .001})
                instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
                with self.assertRaisesRegex(ValueError, f"derivative {derivative}"):
                    instance.sample(1., np.zeros(31))

    def test_velocity_gate_off_preserves_position_and_tracking_rejection(self):
        instance = target(velocity_limit_gate=False)
        instance.upper[18] = .05
        with self.assertRaisesRegex(ValueError, "outside joint limits"):
            instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
        instance = target(velocity_limit_gate=False, max_tracking_error=.01)
        instance.submit(0, 1., 1., [.1], np.zeros(31), 1.)
        measured = np.zeros(31)
        measured[18] = .5
        with self.assertRaisesRegex(ValueError, "tracking error"):
            instance.sample(1., measured)

    def test_fresh_results_can_be_rejected_while_previous_curve_stays_applied(self):
        instance = target(boundary_policy="project", max_velocity=10., max_acceleration=.01)
        instance.submit(0, 1., 1., [0.], np.zeros(31), 1.)
        instance.sample(1., np.zeros(31))
        first = instance.diagnostics()
        for seq, value in ((1, .1), (2, .2)):
            now = 1. + seq / 15
            instance.submit(seq, now, now, [value], np.zeros(31), now)
            q = instance.sample(now, np.zeros(31))
            np.testing.assert_array_equal(q, np.zeros(31))
            current = instance.diagnostics()
            self.assertEqual(current["policy_seq"], seq)
            self.assertEqual(current["applied_seq"], first["applied_seq"])
            self.assertEqual(current["applied_at"], first["applied_at"])
            self.assertEqual(current["replan_rejections"], seq)
            self.assertEqual(current["replan_status"], "rejected")
            self.assertIn("derivative 2", current["last_replan_error"])
            self.assertAlmostEqual(current["goal_gap_rad"], value)
            self.assertEqual(diagnostic_view(None, current, now=now, phase="policy")["sender"]["status"],
                             "retained_trajectory")

    def test_identical_fresh_goal_reports_same_goal_not_replan_failure(self):
        instance = target(max_velocity=10.)
        instance.submit(0, 1., 1., [0.], np.zeros(31), 1.)
        instance.sample(1., np.zeros(31))
        instance.submit(1, 1.066, 1.066, [0.], np.zeros(31), 1.066)
        instance.sample(1.066, np.zeros(31))
        current = instance.diagnostics()
        self.assertEqual(current["policy_seq"], 1)
        self.assertEqual(current["applied_seq"], 0)
        self.assertEqual(current["replan_rejections"], 0)
        self.assertEqual(diagnostic_view(None, current, now=1.07, phase="policy")["sender"]["status"], "same_goal")

    def test_stale_policy_reports_hold_without_accepting_new_result(self):
        instance = target(max_velocity=10.)
        instance.submit(5, 1., 1., [.1], np.zeros(31), 1.)
        instance.sample(1., np.zeros(31))
        before = instance.sample(1.1, np.zeros(31))
        after = instance.sample(1.2, np.zeros(31))
        np.testing.assert_array_equal(after, before)
        current = instance.diagnostics()
        self.assertEqual(current["policy_seq"], 5)
        self.assertEqual(current["applied_seq"], 5)
        self.assertEqual(diagnostic_view(None, current, now=1.2, phase="policy")["sender"]["status"], "stale_hold")

    def test_velocity_flag_accepts_booleans_and_rejects_string_yaml_default(self):
        path = Path(__file__).resolve().parents[2] / "examples/igris/run_act_direct.py"
        spec = importlib.util.spec_from_file_location("freshness_direct_runner", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = ["--checkpoint", "/unused/model", "--dataset-info", "/unused/info.json",
                "--sample", "/unused/sample.npz", "--output-dir", "/unused/out"]
        self.assertTrue(runner.arguments(args)["velocity_limit_gate"])
        self.assertFalse(runner.arguments([*args, "--no-velocity-limit-gate"])["velocity_limit_gate"])
        self.assertFalse(runner.arguments(args, defaults={"velocity_limit_gate": False})["velocity_limit_gate"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.arguments(args, defaults={"velocity_limit_gate": "false"})


if __name__ == "__main__":
    unittest.main()
