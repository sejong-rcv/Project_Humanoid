"""Online MoveL-style VR waypoints; advance only after the IK/path checks pass."""
import math

import numpy as np

from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.robot.trajectory import _slerp_wxyz


def waypoint(start, goal, dt, *, speed_m_s=.15, angular_speed_rad_s=.6):
    """One shared fraction for both hands and HMD/torso; no queued stale goals."""
    if not all(math.isfinite(v) and v > 0 for v in (dt, speed_m_s, angular_speed_rad_s)):
        raise ValueError("Cartesian dt and speeds must be finite and positive")
    dt = min(dt, .05)  # no catch-up jump after a late frame
    fraction = 1.
    for name in ('left', 'right', 'head', 'torso'):
        a, b = getattr(start, name), getattr(goal, name)
        if (a is None) != (b is None):
            raise ValueError("Cartesian start and goal must use the same tracking frames")
        if a is None:
            continue
        distance = float(np.linalg.norm(b.position - a.position)) if name in ('left', 'right') else 0.
        angle = 2 * math.acos(float(np.clip(abs(np.dot(a.wxyz, b.wxyz)), 0., 1.)))
        fraction = min(fraction, speed_m_s * dt / max(distance, 1e-12),
                       angular_speed_rad_s * dt / max(angle, 1e-12))
    return interpolate(start, goal, fraction), fraction


def interpolate(start, goal, fraction):
    poses = {}
    for name in ('left', 'right', 'head', 'torso'):
        a, b = getattr(start, name), getattr(goal, name)
        poses[name] = None if a is None else Pose(a.position + fraction * (b.position - a.position),
                                                 _slerp_wxyz(a.wxyz, b.wxyz, fraction))
    return UpperBodyTargets(**poses)


def track_step(monitor, start, goal, dt, *, elbow_targets=None):
    """Back off a rejected Cartesian step without advancing its origin or the command cache."""
    if (getattr(getattr(getattr(monitor, 'ik', None), 'config', None), 'base_link', None) == 'torso'
            and elbow_targets is None
            and all(np.linalg.norm(getattr(start, side).position-getattr(goal, side).position) < 1e-9
                    and abs(np.dot(getattr(start, side).wxyz, getattr(goal, side).wxyz)) > 1.-1e-14
                    for side in ('left', 'right'))):
        # An unchanged arm target is a hold, including during a waist-only turn.
        # Revalidate it without letting redundant IK/null-space drift move the arms.
        checked = monitor.check_cartesian_hold()
        return checked, start, 1. if checked.success else 0.
    target, fraction = waypoint(start, goal, dt)
    for backoff in (1., .5, .25):
        candidate = target if backoff == 1. else interpolate(start, target, backoff)
        result = monitor.set_hand_targets(candidate.left, candidate.right, candidate.torso,
                                          elbow_targets=elbow_targets, reject_invalid=True, cartesian_step=True)
        if result.success:
            return result, candidate, fraction * backoff
    return result, start, 0.
