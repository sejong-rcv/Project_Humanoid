"""WALK_LOW adapter tests; no DDS connection or physical control."""
import copy
import unittest

import numpy as np

from igris_core import SdkBackend, UPPER_BODY_INDICES, URDF_JOINT_NAMES, upper_body_gains
from igris_core.streaming import WALK_MODE, WalkLowCommandGate, validate_upper_body_command
from tests.test_sdk_backend import FakeSdk


def profile():
    return {'motion': {'gains': {URDF_JOINT_NAMES[i]: {'kp': 400., 'kd': 1.}
                                for i in UPPER_BODY_INDICES}}}


def command():
    kp, kd = upper_body_gains(profile())
    return dict(seq=1, t_wall=1., q=[0.]*31, dq=[0.]*31,
                kp=kp.tolist(), kd=kd.tolist(), kinematic_modes=[1]*5)


class StreamingTest(unittest.TestCase):
    def test_gain_aliases_have_same_layout_and_do_not_inherit_unowned_axes(self):
        config = profile()
        entries = config['motion']['gains']
        entries['left_shoulder_pitch'] = entries.pop('l_shoulder_pitch')
        kp, kd = upper_body_gains(config)
        np.testing.assert_array_equal(kp[list(UPPER_BODY_INDICES)], [400.]*17)
        np.testing.assert_array_equal(kd[list(UPPER_BODY_INDICES)], [1.]*17)
        self.assertEqual(np.count_nonzero(kp), 17)
        entries['l_shoulder_pitch'] = {'kp': 400., 'kd': 1.}
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            upper_body_gains(config)

    def test_sdk_encoding_is_io_free_preserves_pjs_gains_and_axis_mask(self):
        backend = SdkBackend(sdk=FakeSdk)
        cmd = command()
        cmd['tau'] = [0.]*31
        cmd['q'][0], cmd['q'][15], cmd['q'][28] = .02, -.8, .3
        first = backend.make_lowcmd(cmd, active_indices=UPPER_BODY_INDICES)
        second = backend.make_lowcmd(cmd, active_indices=UPPER_BODY_INDICES)
        self.assertFalse(backend._connected)
        self.assertIsNone(backend._pub)
        self.assertEqual(second.header().seq(), first.header().seq()+1)
        self.assertEqual(first.header().frame_id(), second.header().frame_id())
        self.assertEqual(first.kinematic_modes(), [1]*5)
        for i, motor in enumerate(first.motors()):
            self.assertEqual(motor.id(), i)
            self.assertEqual(motor.q(), cmd['q'][i])
            self.assertEqual(motor.kp(), cmd['kp'][i])
            self.assertEqual(motor.kd(), cmd['kd'][i])
        with self.assertRaisesRegex(ValueError, 'positive'):
            backend.make_lowcmd(cmd)  # default full-body contract still requires all gains
        for field in ('q', 'dq', 'tau', 'kp', 'kd'):
            bad = copy.deepcopy(cmd)
            bad[field][29] = .1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'unowned'):
                backend.make_lowcmd(bad, active_indices=UPPER_BODY_INDICES)

    def test_stream_rejects_malformed_values_and_excessive_steps(self):
        cmd = command()
        validate_upper_body_command(cmd, command_waist=True)
        for field, index, value in [('q', 15, float('nan')), ('dq', 15, .01),
                                    ('kd', 15, 5.01), ('kp', 3, 1.),
                                    ('kp', 15, -1.), ('kinematic_modes', 0, 0)]:
            bad = copy.deepcopy(cmd)
            bad[field][index] = value
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                validate_upper_body_command(bad, command_waist=True)
        moved = copy.deepcopy(cmd)
        moved['q'][15] = .301
        with self.assertRaisesRegex(ValueError, 'jumps'):
            validate_upper_body_command(moved, cmd, command_waist=True)

    def test_stale_telemetry_drops_hold_even_when_state_resumes(self):
        gate = WalkLowCommandGate(command_waist=True)
        state = dict(q=[0.]*31, mode=WALK_MODE)
        gate.observe(state, now=1.)
        gate.accept(command(), now=1., wall_now=1.)
        self.assertIsNotNone(gate.command(now=1.1))
        gate.observe(state, now=1.5)
        self.assertIsNone(gate.command(now=1.5))
        cmd = command()
        cmd['t_wall'] = 1.5
        cmd['q'][15] = .11
        with self.assertRaisesRegex(ValueError, 'near measured'):
            gate.accept(cmd, now=1.5, wall_now=1.5)


if __name__ == '__main__':
    unittest.main()
