"""Real C3 planner integration without DDS, cameras, or model inference."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from . import test_control
from .test_control import InterpolatedTarget, UPPER_BODY, make_target
from .entry import first_frame_target_class, load_entry_profile
from lerobot.robots.igris_c.act_direct import polynomial_controls


class EntryGuard(unittest.TestCase):
    def setUp(self):
        test_control.Controls.setUp(self)
        self.q0 = np.zeros(17)
        self.action0 = self.q0.copy()
        self.action0[5] = -.278007
        original = self.folder / "original.npz"
        sample = self.folder / "sample.npz"
        np.savez(original, **{"observation.state": self.q0, "action": self.action0})
        np.savez(sample, **{"observation.state": self.q0})
        train = self.folder / "train_config.json"
        train.write_text(json.dumps({"dataset": {"episodes": [4, 8]}}))
        info = self.folder / "info.json"
        info.write_text("{}")
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        pose = json.loads(self.pose.read_text())
        pose["positions"] = self.q0.tolist()
        pose["dataset_source"] = dict(feature="observation.state", episode_index=4, frame_index=0,
                                      sample=str(sample), sample_sha256=digest(sample),
                                      original_sample=str(original), original_sample_sha256=digest(original),
                                      dataset_info_sha256=digest(info), train_config_sha256=digest(train),
                                      recorded_action17=self.action0.tolist())
        self.pose.write_text(json.dumps(pose))
        self.profile_cfg = dict(pregrasp_pose=str(self.pose), sample=str(sample), checkpoint=str(self.folder),
                                dataset_info=str(info))

    def entry_target(self):
        profile = load_entry_profile(self.profile_cfg)
        q = np.zeros(31)
        q[UPPER_BODY] = self.q0
        original = make_target(q)
        cfg = {**original.cfg, "start_tolerance": .2, "interpolation_delay": .8,
               "policy_stale_behavior": "hold", "boundary_policy": "project"}
        events = []
        target = first_frame_target_class(InterpolatedTarget, profile, events)(
            q, type("Contract", (), {"owned": tuple(UPPER_BODY), "fps": 15})(), UPPER_BODY,
            (original.lower, original.upper), cfg)
        return target, events

    def test_known_recorded_offset_retimes_bounded_curve_without_changing_global_gate(self):
        target, events = self.entry_target()
        action = self.action0.copy()
        action[5] -= .009
        target.submit(0, 1., 1., action, target.q, 1.)
        target.sample(1., target.q)
        self.assertTrue(events[0]["known_offset_used"])
        self.assertGreater(target.last_duration, 1.5)
        self.assertEqual(target.cfg["start_tolerance"], .2)
        self.assertEqual(target.cfg["interpolation_delay"], .8)
        for coefficients in (target.curve.coefficients, target.curve.stop_coefficients):
            target._positions(polynomial_controls(coefficients, target.last_duration))
            for order, limit in enumerate(target.derivative_limits, 1):
                bound = np.max(abs(polynomial_controls(coefficients, target.last_duration, order)[..., target.axes]))
                self.assertLessEqual(bound, limit)

    def test_normal_first_or_resumed_command_retimes_without_recorded_offset_exception(self):
        # Match the reported bound with a synthetic rest-to-rest command, not recorded live inputs.
        offset = 1.3354 * .8 ** 2 / 7.875
        for initial_offset in (0., .4):
            with self.subTest(initial_offset=initial_offset):
                target, events = self.entry_target()
                initial = target.q.copy()
                initial[17] = initial_offset
                target.rebase_before_arm(initial)
                action = initial[UPPER_BODY].copy()
                action[5] += offset
                self.assertFalse(target._entry_matches(target.initial, initial))
                target.submit(0, 1., 1., action, initial, 1.)
                target.sample(1., initial)
                self.assertGreater(target.last_duration, .8)
                self.assertEqual(target.cfg["interpolation_delay"], .8)
                self.assertEqual(target.cfg["start_tolerance"], .2)
                self.assertFalse(target.entry_known_offset)
                self.assertEqual(len(events), 1)
                self.assertFalse(events[0]["known_offset_used"])
                for coefficients in (target.curve.coefficients, target.curve.stop_coefficients):
                    target._positions(polynomial_controls(coefficients, target.last_duration))
                    for order, limit in enumerate(target.derivative_limits, 1):
                        bound = np.max(abs(polynomial_controls(coefficients, target.last_duration, order)[..., target.axes]))
                        self.assertLessEqual(bound, limit)

    def test_normal_first_command_needing_no_extension_keeps_original_duration(self):
        target, events = self.entry_target()
        action = np.zeros(17)
        action[5] = .01
        target.submit(0, 1., 1., action, target.q, 1.)
        target.sample(1., target.q)
        self.assertAlmostEqual(target.last_duration, .8)
        self.assertIsNone(target.entry_until)
        self.assertFalse(events[0]["fixed_entry_bridge"])

    def test_normal_entry_retiming_cannot_replace_a_moving_command(self):
        target, _ = self.entry_target()
        target.curve.start_s = 1.
        target.curve.coefficients[1, 17] = .01
        action = np.zeros(17)
        action[5] = .1
        target.submit(0, 1., 1., action, target.q, 1.)
        with self.assertRaisesRegex(ValueError, "stationary command"):
            target.sample(1., target.q)

    def test_unknown_offset_and_out_of_pose_still_rejected(self):
        for change_pose in (False, True):
            target, _ = self.entry_target()
            measured = target.q.copy()
            action = self.action0.copy()
            if change_pose:
                measured[17] += .051
            else:
                action[5] -= .051
            with self.assertRaisesRegex(ValueError, "start mismatch"):
                target.submit(0, 1., 1., action, measured, 1.)

    def test_first_command_still_enforces_joint_limits(self):
        target, _ = self.entry_target()
        target.cfg["boundary_policy"] = "reject"
        target.lower[17] = -.1
        with self.assertRaisesRegex(ValueError, "outside joint limits"):
            target.submit(0, 1., 1., self.action0, target.q, 1.)

    def test_fresh_updates_cannot_shorten_first_curve_and_gate_expires(self):
        target, _ = self.entry_target()
        target.submit(0, 1., 1., self.action0, target.q, 1.)
        target.sample(1., target.q)
        curve = target.curve
        coefficients = curve.coefficients.copy()
        deadline = target.entry_until
        seq = 0
        for now in np.arange(1.01, deadline, .01):
            seq += 1
            action = self.action0.copy()
            action[5] += seq * .0001
            target.submit(seq, now, now, action, target.q, now)
            target.sample(now, target.q)
            self.assertIs(target.curve, curve)
            np.testing.assert_array_equal(target.curve.coefficients, coefficients)
            self.assertEqual(target.entry_until, deadline)
        target.sample(deadline + .001, target.q)
        self.assertIsNone(target.entry_until)
        bad = np.zeros(31)
        bad[UPPER_BODY] = self.action0
        with self.assertRaisesRegex(ValueError, "start mismatch"):
            target.check_start(bad, np.zeros(31))

    def test_stale_policy_interrupts_bridge_and_cannot_restore_its_future_curve(self):
        target, events = self.entry_target()
        target.submit(0, 1., 1., self.action0, target.q, 1.)
        q = target.sample(1., target.q)
        target.sample(1.2, q)
        self.assertIsNone(target.entry_until)
        self.assertFalse(target.entry_available)
        self.assertEqual(events[-1]["event"], "first_command_interrupted_by_stale_policy")

    def test_fresh_result_after_stale_hold_retimes_without_reopening_offset_exception(self):
        for known_offset in (False, True):
            with self.subTest(known_offset=known_offset):
                target, events = self.entry_target()
                target.cfg.update(endpoint_velocity="zero", max_action_step=.25)
                action = self.action0.copy() if known_offset else np.zeros(17)
                if not known_offset:
                    action[5] = 1.3354 * .8 ** 2 / 7.875
                target.submit(0, 1., 1., action, target.q, 1.)
                target.sample(1., target.q)
                last = target.sample(1.1, target.q)
                for now in (1.2, 1.3, 1.8):
                    np.testing.assert_array_equal(target.sample(now, last), last)
                self.assertIsNone(target.entry_until)
                self.assertIsNone(target.entry_deferred)
                self.assertIsNone(target.planned_endpoint)
                self.assertFalse(target.entry_available)

                action = last[UPPER_BODY].copy()
                action[5] += (-1 if known_offset else 1) * 1.3354 * .8 ** 2 / 7.875
                target.submit(1, 2., 2., action, last, 2.)
                np.testing.assert_array_equal(target.sample(2., last), last)
                self.assertGreater(target.last_duration, .8)
                self.assertFalse(target.entry_available)
                self.assertFalse(events[-1]["known_offset_used"])
                for coefficients in (target.curve.coefficients, target.curve.stop_coefficients):
                    target._positions(polynomial_controls(coefficients, target.last_duration))
                    for order, limit in enumerate(target.derivative_limits, 1):
                        bound = np.max(abs(polynomial_controls(coefficients, target.last_duration, order)[..., target.axes]))
                        self.assertLessEqual(bound, limit)
                exception_goal = np.zeros(31)
                exception_goal[UPPER_BODY] = self.action0
                with self.assertRaisesRegex(ValueError, "start mismatch"):
                    target.check_start(exception_goal, np.zeros(31))

                curve = target.curve
                action[5] += .001
                target.submit(2, 2.05, 2.05, action, last, 2.05)
                self.assertEqual(target.observed, 2.05)
                self.assertIsNone(target.pending)
                self.assertIsNotNone(target.entry_deferred)
                last = target.sample(2.05, last)
                self.assertIs(target.curve, curve)
                with self.assertRaisesRegex(TimeoutError, "policy result stale"):
                    target.submit(3, 2.055, 2.21, action, last, 2.21)
                self.assertEqual(target.observed, 2.05)
                np.testing.assert_array_equal(target.sample(2.21, last), last)
                self.assertIsNone(target.entry_until)
                self.assertIsNone(target.entry_deferred)
                self.assertIsNone(target.pending)
                self.assertFalse(target.entry_available)
                self.assertEqual(events[-1]["event"], "first_command_interrupted_by_stale_policy")

    def test_new_result_at_bridge_completion_takes_precedence_over_deferred_result(self):
        target, _ = self.entry_target()
        target.cfg["endpoint_velocity"] = "zero"
        target.submit(0, 1., 1., self.action0, target.q, 1.)
        target.sample(1., target.q)
        end = target.entry_until
        deferred = self.action0.copy()
        deferred[5] += .001
        target.submit(1, end - .01, end - .01, deferred, target.q, end - .01)
        latest = self.action0.copy()
        latest[5] += .002
        target.submit(2, end, end, latest, target.q, end)
        target.sample(end, target.q)
        np.testing.assert_array_equal(target.planned_endpoint[0][UPPER_BODY], latest)

    def test_profile_hash_mismatch_rejected_before_runner(self):
        with Path(self.profile_cfg["sample"]).open("ab") as file:
            file.write(b"modified")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_entry_profile(self.profile_cfg)

    def test_wrong_first_training_episode_or_frame_rejected(self):
        for key, bad in (("episode_index", 8), ("frame_index", 1)):
            pose = json.loads(self.pose.read_text())
            original = pose["dataset_source"][key]
            pose["dataset_source"][key] = bad
            self.pose.write_text(json.dumps(pose))
            with self.assertRaisesRegex(ValueError, "first training episode/frame"):
                load_entry_profile(self.profile_cfg)
            pose["dataset_source"][key] = original
            self.pose.write_text(json.dumps(pose))

    def test_metadata_cannot_replace_recorded_action(self):
        pose = json.loads(self.pose.read_text())
        pose["dataset_source"]["recorded_action17"][5] = -.7
        self.pose.write_text(json.dumps(pose))
        with self.assertRaisesRegex(ValueError, "differs from the verified recording"):
            load_entry_profile(self.profile_cfg)


if __name__ == "__main__":
    unittest.main()
