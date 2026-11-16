"""User-supplied TOW3 PD values, scoped to READY/GoTOHome arm playback."""
from igris_core import URDF_JOINT_NAMES

ARM_NAMES = tuple(URDF_JOINT_NAMES[15:29])
# Screenshot supplied by the operator. Axis direction switches are NOT gains.
READY_PD = dict(zip(ARM_NAMES, [dict(kp=p, kd=d) for p, d in
    [(75., .5), (75., .5), (45., .15), (45., .15),
     (20., .5), (20., .5), (20., .5)]*2]))


def enter_ready_gains(motion, stopped):
    return enter_pose_gains(motion, READY_PD, stopped)


def enter_pose_gains(motion, gains, stopped):
    """Ramp a pose's arm gains and retain the original tracking profile once."""
    state = getattr(motion, '_ready_gain_state', None)
    if state is None:
        state = dict(original=motion.gains_snapshot(ARM_NAMES), active=False)
        motion._ready_gain_state = state
    if state['active'] and state.get('applied_gains') == gains:
        return not stopped()
    # Mark before ramp so cancellation never treats partial ramp as normal gains.
    state['active'] = True
    state['applied_gains'] = None  # An interrupted ramp is not a completed profile.
    if not motion.transition_gains(gains, duration=.5, stopped=stopped):
        return False
    state['applied_gains'] = {name:dict(pair) for name,pair in gains.items()}
    return True


def restore_tracking_gains(motion, stopped):
    state = getattr(motion, '_ready_gain_state', None)
    if state is None or not state['active']:
        return not stopped()
    if not motion.transition_gains(state['original'], duration=.5, stopped=stopped):
        return False
    state['active'] = False
    state['applied_gains'] = None
    return True
