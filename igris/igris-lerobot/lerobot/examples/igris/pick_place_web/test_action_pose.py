"""Exercise recorded-action first poses through the real reset without hardware IO."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from . import test_control
from . import test_entry
from .control import guarded_reset_class, overlay_page
from .entry import first_frame_target_class, load_entry_profile
from .test_control import InterpolatedTarget, PAGE, PreGraspReset, UPPER_BODY, make_target


class ActionPose(unittest.TestCase):
    def setUp(self):
        test_entry.EntryGuard.setUp(self)
        pose = json.loads(self.pose.read_text())
        pose["dataset_source"]["feature"] = "action"
        pose["positions"] = self.action0.tolist()
        self.pose.write_text(json.dumps(pose))

    def target(self, initial17):
        profile = load_entry_profile(self.profile_cfg)
        initial = np.zeros(31)
        initial[UPPER_BODY] = initial17
        original = make_target(initial)
        cfg = {**original.cfg, "start_tolerance": .2, "interpolation_delay": .8,
               "policy_stale_behavior": "hold", "boundary_policy": "project"}
        events = []
        target = first_frame_target_class(InterpolatedTarget, profile, events)(
            initial, type("Contract", (), {"owned": tuple(UPPER_BODY), "fps": 15})(),
            UPPER_BODY, (original.lower, original.upper), cfg)
        return target, events

    def test_action_pose_is_recorded_action_while_observation_remains_measured(self):
        pose = json.loads(self.pose.read_text())
        paths = [Path(pose["dataset_source"][key]) for key in ("sample", "original_sample")]
        before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        profile = load_entry_profile(self.profile_cfg)
        self.assertEqual(profile["feature"], "action")
        np.testing.assert_array_equal(profile["q0"], self.q0)
        np.testing.assert_array_equal(profile["action0"], self.action0)
        np.testing.assert_array_equal(profile["pose0"], self.action0)
        self.assertFalse(np.array_equal(profile["pose0"], profile["q0"]))
        for path, digest in zip(paths, before):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        with np.load(paths[0], allow_pickle=False) as sample:
            np.testing.assert_array_equal(sample["observation.state"], self.q0)

    def test_state_values_cannot_be_labeled_as_action_pose(self):
        pose = json.loads(self.pose.read_text())
        pose["positions"] = self.q0.tolist()
        self.pose.write_text(json.dumps(pose))
        with self.assertRaisesRegex(ValueError, "differs from the verified recording"):
            load_entry_profile(self.profile_cfg)

    def test_legacy_observation_pose_still_verifies_its_actual_feature(self):
        pose = json.loads(self.pose.read_text())
        pose["dataset_source"]["feature"] = "observation.state"
        pose["positions"] = self.q0.tolist()
        self.pose.write_text(json.dumps(pose))
        profile = load_entry_profile(self.profile_cfg)
        self.assertEqual(profile["feature"], "observation.state")
        np.testing.assert_array_equal(profile["pose0"], self.q0)

    def test_unknown_pose_feature_is_rejected(self):
        pose = json.loads(self.pose.read_text())
        pose["dataset_source"]["feature"] = "observation.velocity"
        self.pose.write_text(json.dumps(pose))
        with self.assertRaises(ValueError):
            load_entry_profile(self.profile_cfg)

    def test_real_reset_reaches_action_target_and_keeps_unowned_joints(self):
        initial = np.zeros(31)
        initial[UPPER_BODY] = self.q0
        unowned = sorted(set(range(31)) - set(UPPER_BODY))
        initial[unowned] = .12
        target = make_target(initial)
        reset = guarded_reset_class(PreGraspReset)(
            target, self.pose, np.full(31, 10.), np.full(31, 2.), execute=False)
        np.testing.assert_array_equal(reset.pose_q, self.action0)
        reset.transition("ready_gains", 0.)
        reset.sample(.5, initial)
        np.testing.assert_array_equal(reset.goal[UPPER_BODY], self.action0)
        np.testing.assert_array_equal(reset.goal[unowned], initial[unowned])
        end = reset.curve.start_s + reset.curve.duration_s
        for now in (end, end + .1, end + .4):
            command, _, _ = reset.sample(now, reset.goal)
        self.assertEqual(reset.phase, "waiting")
        np.testing.assert_array_equal(command[UPPER_BODY], self.action0)
        np.testing.assert_array_equal(command[unowned], initial[unowned])
        self.assertFalse(reset.key("space", end + .5, end + .5))
        self.assertEqual(reset.phase, "waiting")

    def test_action_pose_starts_without_recorded_state_offset_exception(self):
        target, events = self.target(self.action0)
        target.submit(0, 1., 1., self.action0, target.q, 1.)
        target.sample(1., target.q)
        self.assertFalse(target.entry_known_offset)
        self.assertTrue(events)
        self.assertTrue(all(not event.get("known_offset_used", False) for event in events))

    def test_action_pose_does_not_waive_start_mismatch_from_old_state_pose(self):
        target, _ = self.target(self.q0)
        with self.assertRaisesRegex(ValueError, "start mismatch"):
            target.submit(0, 1., 1., self.action0, target.q, 1.)

    def test_status_reports_feature_of_selected_policy(self):
        web = test_control.Controls.web(self)
        for name in web.policies:
            web.policies[name]["first_frame"] = {"feature": "action"}
            web.set_resident(name, dict(status="ready", pid=123, error=None))
        web.policies["place_60"]["first_frame"]["feature"] = "observation.state"
        web.select_policy("pick_60")
        self.assertEqual(web.snapshot()["first_pose_feature"], "action")
        web.select_policy("place_60")
        self.assertEqual(web.snapshot()["first_pose_feature"], "observation.state")
        self.assertFalse(web.started.is_set())
        self.assertEqual(web.snapshot()["dds_writes"], 0)

    def test_ui_names_recorded_action_as_first_pose(self):
        page = overlay_page(PAGE)
        self.assertIn("action", page)
        self.assertNotIn("첫 프레임 observation.state입니다", page)


if __name__ == "__main__":
    unittest.main()
