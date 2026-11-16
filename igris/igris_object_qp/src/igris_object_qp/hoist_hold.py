"""Pure command composition for hoisted legs; no transport or mode commands."""
import copy
import math
from dataclasses import dataclass

LEG_AXES = tuple(range(3, 15))
MODES = (1, 0, 0, 1, 1)
LEG_KP = (500., 200., 50., 500., 300., 300.) * 2
LEG_KD = (15., 17., 2.5, 6.5, 2.5, 2.5) * 2


def hoist_motion(robot):
    """Create a Core session after caller-prepared LOW; never prepare/enable.

    Core captures measured coordinates and validates them before publishing.
    No post-validation frame replacement is used.
    """
    from igris_core import URDF_JOINT_NAMES
    if tuple(robot.kinematic_modes) != MODES:
        raise ValueError('hoist requires waist/wrists PJS and ankles MS')
    gains = {URDF_JOINT_NAMES[i]: dict(kp=LEG_KP[j], kd=LEG_KD[j])
             for j, i in enumerate(LEG_AXES)}
    return robot.motion(owned_joints=['arms', 'waist_yaw', 'waist_roll', 'waist_pitch'], gains=gains,
                        initial_position_source='measured', hoist_leg_hold=True,
                        tracking_error_gate=False, sender_gap_gate=False)


@dataclass(frozen=True)
class HoistLegHold:
    positions: tuple

    @classmethod
    def capture(cls, state):
        if state.get('fresh') is not True:
            raise ValueError('fresh telemetry required for leg capture')
        q = state.get('motor_q', ())
        if len(q) != 31 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                               or not math.isfinite(v) for v in q):
            raise ValueError('31 finite measured motor positions required')
        return cls(tuple(float(q[i]) for i in LEG_AXES))

    def compose(self, frame):
        if tuple(frame.get('kinematic_modes', ())) != MODES:
            raise ValueError('hoist requires waist/wrists PJS and ankles MS')
        for key in ('q', 'dq', 'tau', 'kp', 'kd'):
            if len(frame.get(key, ())) != 31:
                raise ValueError('expected full 31-axis frame: '+key)
        result = copy.deepcopy(frame)
        for j, i in enumerate(LEG_AXES):
            result['q'][i] = self.positions[j]
            result['dq'][i] = result['tau'][i] = 0.
            result['kp'][i], result['kd'][i] = LEG_KP[j], LEG_KD[j]
        return result
