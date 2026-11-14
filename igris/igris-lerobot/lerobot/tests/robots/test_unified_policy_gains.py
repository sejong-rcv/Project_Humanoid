"""Explicit inference gains across first-pose and pause paths; no hardware IO."""

import importlib.util
import json
import os
from contextlib import chdir
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from lerobot.robots.igris_c.act_catalog import load_catalog
from lerobot.robots.igris_c.act_direct import InterpolatedTarget
from lerobot.robots.igris_c.act_pregrasp import PreGraspReset, UPPER_BODY
from lerobot.robots.igris_c.igris_c import joint_names


ROOT = Path(os.environ.get("IGRIS_LEROBOT_ROOT", Path(__file__).resolve().parents[2]))
OVERLAY = Path(os.environ.get("IGRIS_WEB_OVERLAY", str(
    ROOT / "examples/igris/pick_place_web")))
KP17 = np.asarray([100, 100, 100, *([150, 150, 150, 100, 20, 20, 20] * 2)], dtype=float)
KD17 = np.asarray([14, 18, 18, 5, 5, 5, 5, 3, 3, 3, 5, 5, 5, 3, 3, 3, 3], dtype=float)
UNOWNED = sorted(set(range(31)) - set(UPPER_BODY))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class UnifiedInferenceGains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load_module("gain_test_runner", ROOT / "examples/igris/run_act_direct.py")
        cls.overlay = load_module("gain_test_overlay", OVERLAY / "control.py")

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.pose = Path(self.folder.name) / "action_pose.json"
        positions = np.zeros(17)
        positions[0], positions[3] = .03, -.05
        self.pose.write_text(json.dumps({
            "schema": "igris-init-pose-v1", "coordinate_space": "joint", "unit": "rad",
            "joint_names": [joint_names()[i].replace("left_", "l_").replace("right_", "r_")
                            for i in UPPER_BODY],
            "positions": positions.tolist(), "dataset_source": {"feature": "action"},
        }))
        self.gains = {joint_names()[axis]: {"kp": float(kp), "kd": float(kd)}
                      for axis, kp, kd in zip(UPPER_BODY, KP17, KD17)}

    def initial_command(self, offset):
        q = np.linspace(-.1, .1, 31)
        current_kp = np.arange(31, dtype=float) + offset
        current_kd = (np.arange(31, dtype=float) + offset) / 10
        state = {"joint_q": q.copy(), "web": {"command": {
            "position": q.copy(), "kp": current_kp.copy(), "kd": current_kd.copy()}}}
        result = self.runner.initial_command(state, {"gains": self.gains}, UPPER_BODY)
        return result, current_kp, current_kd

    def test_explicit_inference_gains_override_owned_axes_and_preserve_other_axes(self):
        (_, kp, kd), previous_kp, previous_kd = self.initial_command(123.)
        np.testing.assert_array_equal(kp[UPPER_BODY], KP17)
        np.testing.assert_array_equal(kd[UPPER_BODY], KD17)
        np.testing.assert_array_equal(kp[UNOWNED], previous_kp[UNOWNED])
        np.testing.assert_array_equal(kd[UNOWNED], previous_kd[UNOWNED])

    def test_previous_controller_gains_cannot_contaminate_next_inference_start(self):
        for previous in (1., 50., 200.):
            with self.subTest(previous=previous):
                (_, kp, kd), previous_kp, previous_kd = self.initial_command(previous)
                np.testing.assert_array_equal(kp[UPPER_BODY], KP17)
                np.testing.assert_array_equal(kd[UPPER_BODY], KD17)
                np.testing.assert_array_equal(kp[UNOWNED], previous_kp[UNOWNED])
                np.testing.assert_array_equal(kd[UNOWNED], previous_kd[UNOWNED])

    def test_both_web_catalogs_apply_restored_gains_to_every_policy(self):
        catalogs = [ROOT / "examples/igris/act_web_policies.yaml"]
        active = OVERLAY.parent / "active_catalog.txt"
        if active.is_file():
            catalogs.append(Path(active.read_text().strip()))
        with chdir(ROOT):
            for catalog in catalogs:
                for policy_id, policy in load_catalog(catalog).items():
                    with self.subTest(catalog=catalog, policy=policy_id):
                        self.assertEqual(policy["config"]["gains"], self.gains)

    def reset(self, *, overlay):
        # Deliberately distinct from READY constants, so a hidden phase override fails.
        kp = np.arange(31, dtype=float) + 20
        kd = (np.arange(31, dtype=float) + 1) / 10
        contract = SimpleNamespace(owned=tuple(UPPER_BODY), fps=15, images={})
        config = dict(start_tolerance=.2, max_action_step=1.5, max_tracking_error=.3,
                      tracking_error_gate=False, interpolation_delay=.8,
                      max_velocity=.5, max_acceleration=1., max_jerk=100.)
        target = InterpolatedTarget(np.zeros(31), contract, UPPER_BODY,
                                    (np.full(31, -3.), np.full(31, 3.)), config)
        reset_class = self.overlay.guarded_reset_class(PreGraspReset) if overlay else PreGraspReset
        reset = reset_class(target, self.pose, kp, kd, execute=False)
        return reset, kp, kd

    def sample(self, reset, now, kp, kd):
        q, actual_kp, actual_kd = reset.sample(now, reset.q)
        np.testing.assert_array_equal(actual_kp, kp)
        np.testing.assert_array_equal(actual_kd, kd)
        return q

    def approach(self, reset, start, kp, kd):
        reset.transition("ready_gains", start)
        for elapsed in (0., .25, .5):
            self.sample(reset, start + elapsed, kp, kd)
        self.assertEqual(reset.phase, "moving")
        end = reset.curve.start_s + reset.curve.duration_s
        for now in np.linspace(start + .5, end, 10):
            self.sample(reset, float(now), kp, kd)
        self.sample(reset, end + .01, kp, kd)
        self.sample(reset, end + .27, kp, kd)
        self.assertEqual(reset.phase, "waiting")
        self.sample(reset, end + .4, kp, kd)
        return end + .5

    def test_base_first_pose_move_wait_and_resume_preserve_inference_gains(self):
        reset, kp, kd = self.reset(overlay=False)
        start = self.approach(reset, 0., kp, kd)
        reset.key("space", start, start)
        for elapsed in (0., .25, .5):
            self.sample(reset, start + elapsed, kp, kd)
        self.assertEqual(reset.phase, "resuming")

    def paused(self):
        reset, kp, kd = self.reset(overlay=True)
        start = self.approach(reset, 0., kp, kd)
        reset.key("r", start, start)
        self.sample(reset, start + .5, kp, kd)
        self.assertEqual(reset.phase, "resuming")
        start += .6
        reset.target.rebase_before_arm(reset.q)
        reset.transition("policy", start)
        goal = reset.q.copy()
        goal[15] += .01
        reset.target.curve.retarget(start, goal, .2)
        self.assertTrue(reset.key("p", start + .1, start + .1))
        self.assertEqual(reset.phase, "braking")
        for now in (start + .1, start + .2, start + .41, start + .5):
            self.sample(reset, now, kp, kd)
        self.assertEqual(reset.phase, "paused")
        return reset, start + .6, kp, kd

    def test_web_pause_and_resume_keep_the_same_inference_gains(self):
        reset, start, kp, kd = self.paused()
        reset.key("r", start, start)
        for elapsed in (0., .25, .5):
            self.sample(reset, start + elapsed, kp, kd)
        self.assertEqual(reset.phase, "resuming")

    def test_web_first_pose_after_pause_keeps_the_same_inference_gains(self):
        reset, start, kp, kd = self.paused()
        reset.key("i", start, start)
        self.assertEqual(reset.phase, "ready_gains")
        self.approach(reset, start, kp, kd)


if __name__ == "__main__":
    unittest.main()
