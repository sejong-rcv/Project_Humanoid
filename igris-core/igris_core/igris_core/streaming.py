"""Upper-body PJS streaming contract for an already running WALK_LOW policy.

This module validates values and manages a last-command hold. It creates no
transport, changes no modes, and does not run Robot.motion's full-body blend.
The caller remains responsible for trajectory and self-collision validation.
"""
import math

import numpy as np

from .config import load_config
from .control_types import LowCmdSnapshot
from .joints import ARM_INDICES, JOINT_COUNT, UPPER_BODY_INDICES, joint_index

WALK_MODE = 'ROBOT_STATE_WALK_LOW'


def validate_upper_body_command(command, previous=None, *, command_waist=False):
    """Validate the existing ZMQ contract using core's SDK-neutral record.

    Kp has no inferred upper bound: a tested preset is not a vendor maximum.
    Arm Kd <= 5 is the operator's explicit constraint for this control path.
    """
    sample = LowCmdSnapshot(command['q'], command['dq'], [0.] * JOINT_COUNT,
                            command['kp'], command['kd'], command['kinematic_modes'],
                            command['t_wall'], command['seq'])
    if np.any(sample.kinematic_modes != 1):
        raise ValueError('IK output must be PJS joint angles, never MS motor angles')
    owned = UPPER_BODY_INDICES if command_waist else ARM_INDICES
    fixed = [i for i in range(JOINT_COUNT) if i not in owned]
    if np.any(sample.kp < 0) or np.any(sample.kd < 0):
        raise ValueError('kp/kd must be non-negative')
    if np.any(sample.kp[fixed] != 0) or np.any(sample.kd[fixed] != 0):
        raise ValueError('profile requires zero gains on unowned axes')
    if np.any(sample.kd[list(ARM_INDICES)] > 5.):
        raise ValueError('arm Kd must not exceed the requested 5.0 limit')
    if np.any(sample.dq != 0):
        raise ValueError('arm position profile requires zero dq')
    if previous is not None:
        step = np.abs(sample.q - np.asarray(previous['q']))
        if np.max(step) > .3:
            raise ValueError(f'q jumps {np.max(step):.3f} rad on joint {np.argmax(step)} (limit 0.300)')
    return command


def upper_body_gains(config, *, command_waist=True):
    """Read explicit per-joint TOML gains without inheriting leg/neck gains."""
    values = load_config(config).get('motion', {}).get('gains', {})
    owned = UPPER_BODY_INDICES if command_waist else ARM_INDICES
    kp, kd = np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT)
    seen = set()
    for name, pair in values.items():
        index = joint_index(name)
        if index not in owned:
            raise ValueError(f'gain joint {name!r} is unowned')
        if index in seen:
            raise ValueError(f'duplicate gain aliases for joint {name!r}')
        seen.add(index)
        if not isinstance(pair, dict) or set(pair) != {'kp', 'kd'}:
            raise ValueError(f'{name}: expected exactly kp and kd')
        for key, target in (('kp', kp), ('kd', kd)):
            value = pair[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name}.{key}: expected a finite non-negative number')
            if key == 'kd' and value > 5.:
                raise ValueError(f'{name}.kd: must not exceed the requested 5.0 limit')
            target[index] = value
    if seen != set(owned):
        raise ValueError(f'missing gain joints at SDK indices {sorted(set(owned)-seen)}')
    validate_upper_body_command(dict(seq=0, t_wall=0., q=[0.] * JOINT_COUNT,
        dq=[0.] * JOINT_COUNT, kp=kp, kd=kd, kinematic_modes=[1] * 5), command_waist=command_waist)
    return kp, kd


class WalkLowCommandGate:
    """Hold only with fresh WALK_LOW; reconnect within 0.1 rad of measured q."""
    def __init__(self, *, command_waist=False):
        self.command_waist = command_waist
        self.indices = UPPER_BODY_INDICES if command_waist else ARM_INDICES
        self.state = self.latest = None
        self.state_at = self.command_at = float('-inf')

    def observe(self, state, *, now):
        # Do not revive a stale hold when telemetry resumes.
        self.command(now=now)
        try:
            valid = len(state['q']) == JOINT_COUNT and all(math.isfinite(float(v)) for v in state['q'])
        except (KeyError, TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            self.state = self.latest = None
            return
        self.state, self.state_at = state, now
        if state['mode'] != WALK_MODE:
            self.latest = None

    def command(self, *, now):
        if self.state is None or self.state['mode'] != WALK_MODE or now-self.state_at > .3:
            self.latest = None
        return self.latest

    def accept(self, command, *, now, wall_now=None):
        previous = self.command(now=now)
        if self.state is None or self.state['mode'] != WALK_MODE or now-self.state_at > .3:
            raise ValueError('fresh WALK_LOW state required')
        continuous = previous is not None and now-self.command_at <= .3
        validate_upper_body_command(command, previous if continuous else None,
                                    command_waist=self.command_waist)
        if wall_now is not None and not -.05 <= wall_now-float(command['t_wall']) <= .3:
            raise ValueError('command timestamp is stale or ahead of the bridge clock')
        if not continuous and max(abs(command['q'][i]-self.state['q'][i]) for i in self.indices) > .1:
            raise ValueError('first command must be near measured owned joints; re-arm')
        self.latest, self.command_at = command, now
