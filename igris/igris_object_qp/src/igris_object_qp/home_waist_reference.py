"""Persist a confirmed HOME PJS waist sample, never a drifting WALK_LOW sample."""
import math
import time
from pathlib import Path
import tomllib

from .simulator_ipc import read_packet, write_packet


def robot_identity(profile):
    with Path(profile).open('rb') as source:
        robot = tomllib.load(source)['robot']
    return {key: robot[key] for key in ('namespace', 'domain_id', 'status_url')}


def _angles(values):
    if not isinstance(values, (list, tuple)) or len(values) != 2 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in values):
        raise ValueError('HOME waist requires two finite PJS angles: roll, pitch [rad]')
    return [float(v) for v in values]


def capture_home_waist(state, identity):
    # A persisted need_to_go_home=False alone does not mean the current pose is HOME.
    if (state.get('fresh') is not True or state.get('real') is not True
            or state.get('mode') != 'HIGH_MOTION_STANDBY'
            or state.get('home_progress') != 1 or state.get('need_to_go_home') is not False
            or state.get('initialized') is not True or state.get('torque_on') is not True
            or state.get('estop') is not False):
        raise RuntimeError('HOME waist capture requires confirmed completed manufacturer HOME')
    age = state.get('ages_s', {}).get('lowstate')
    if isinstance(age, bool) or not isinstance(age, (int, float)) or not 0 <= age <= .25:
        raise RuntimeError('HOME waist capture requires LowState age <= 250 ms')
    q = state.get('joint_q')
    if not isinstance(q, (list, tuple)) or len(q) != 31:
        raise ValueError('HOME waist capture requires 31-axis joint_q, not motor command_q')
    return dict(schema='igris-home-waist-reference', version=1, robot=dict(identity),
                frame='PJS', axes=['waist_roll', 'waist_pitch'],
                reference_rad=_angles(q[1:3]), source='confirmed_HOME_joint_feedback',
                captured_wall_time_ns=time.time_ns(), lowstate_age_s=age)


def validate_home_waist(packet, identity):
    if not isinstance(packet, dict) or packet.get('schema') != 'igris-home-waist-reference' or packet.get('version') != 1:
        raise RuntimeError('HOME waist reference missing; complete HOME once before WALK_LOW attachment')
    if (packet.get('robot') != identity or packet.get('frame') != 'PJS'
            or packet.get('axes') != ['waist_roll', 'waist_pitch']
            or packet.get('source') != 'confirmed_HOME_joint_feedback'):
        raise ValueError('HOME waist reference identity/frame/source mismatch; recapture HOME')
    return _angles(packet.get('reference_rad'))


def save_home_waist(path, state, identity):
    packet = capture_home_waist(state, identity)
    write_packet(path, packet)
    return packet


def load_home_waist(path, identity):
    packet = read_packet(path)
    validate_home_waist(packet, identity)
    return packet


def configure_home_waist(motion, packet, identity):
    roll, pitch = validate_home_waist(packet, identity)
    motion.set_home_waist_reference(roll=roll, pitch=pitch)
    return motion
