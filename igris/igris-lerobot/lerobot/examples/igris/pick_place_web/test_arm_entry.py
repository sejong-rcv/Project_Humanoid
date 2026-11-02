import hashlib
import json
import unittest

import numpy as np

from . import test_entry
from .control import guarded_reset_class
from .entry import load_entry_profile
from .test_control import InterpolatedTarget, PreGraspReset, make_target


class ArmEntry(unittest.TestCase):
    def setUp(self):
        test_entry.EntryGuard.setUp(self)
        self.q0, self.action0 = self.q0[3:], self.action0[3:]
        original, sample = self.folder / 'original.npz', self.folder / 'sample.npz'
        np.savez(original, **{'observation.state': self.q0, 'action': self.action0})
        np.savez(sample, **{'observation.state': self.q0})
        pose = json.loads(self.pose.read_text())
        pose.update(schema='igris-pre-grasp-pose-v1', joint_names=pose['joint_names'][3:],
                    positions=self.action0.tolist())
        source = pose['dataset_source']
        source.pop('recorded_action17')
        source.update(feature='action', recorded_action14=self.action0.tolist(),
                      sample_sha256=hashlib.sha256(sample.read_bytes()).hexdigest(),
                      original_sample_sha256=hashlib.sha256(original.read_bytes()).hexdigest())
        self.pose.write_text(json.dumps(pose))

    def test_arm_profile_owns_only_fourteen_arm_axes(self):
        profile = load_entry_profile(self.profile_cfg)
        self.assertEqual(profile['axes'], tuple(range(15, 29)))
        np.testing.assert_array_equal(profile['pose0'], self.action0)

    def test_reordered_arm_names_rejected(self):
        pose = json.loads(self.pose.read_text())
        pose['joint_names'][0], pose['joint_names'][1] = pose['joint_names'][1], pose['joint_names'][0]
        self.pose.write_text(json.dumps(pose))
        with self.assertRaisesRegex(ValueError, 'joint order'):
            load_entry_profile(self.profile_cfg)

    def test_arm_first_pose_preserves_waist_and_other_unowned_commands(self):
        profile = load_entry_profile(self.profile_cfg)
        axes = profile['axes']
        initial = np.full(31, .12)
        initial[list(axes)] = self.q0
        old = make_target(initial)
        contract = type('Contract', (), {'owned': axes, 'fps': 15})()
        target = InterpolatedTarget(initial, contract, axes, (old.lower, old.upper), old.cfg)
        reset = guarded_reset_class(PreGraspReset)(
            target, self.pose, np.full(31, 10.), np.full(31, 2.), execute=False)
        reset.transition('ready_gains', 0.)
        reset.sample(.5, initial)
        end = reset.curve.start_s + reset.curve.duration_s
        for now in (end, end + .1, end + .4):
            command, _, _ = reset.sample(now, reset.goal)
        np.testing.assert_array_equal(command[list(axes)], self.action0)
        unowned = sorted(set(range(31)) - set(axes))
        np.testing.assert_array_equal(command[unowned], initial[unowned])
        self.assertEqual(reset.phase, 'waiting')
        self.assertFalse(reset.key('space', end + .5, end + .5))


if __name__ == '__main__':
    unittest.main()
