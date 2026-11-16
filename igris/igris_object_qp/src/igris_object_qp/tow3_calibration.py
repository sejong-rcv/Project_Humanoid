"""Operator-specific TOW3 input calibration, before handover or object FK.

Raw DDS samples and saved robot/READY poses must not be modified. Apply once
at each application input boundary, never to already-calibrated IPC targets.
"""
import numpy as np
from igris_core import JOINT_POSITION_MIN, JOINT_POSITION_MAX


SHOULDER_PITCH_AXES = (15, 22)
# User-confirmed positive input endpoints, 2026-09-21 (both shoulders).
# Operator calibration endpoints, not mechanical TOW3 limits.
POSITIVE_INPUT_MAX_RAD = (0.170, 0.170)
POSITIVE_INPUT_MAX_DEG = tuple(np.rad2deg(POSITIVE_INPUT_MAX_RAD))
POSITIVE_TARGET_DEG = 55.0
SHOULDER_ROLL_AXES = (16, 23)
ROLL_START_DEG = 1.0


def calibrate_tow3_shoulder_pitch(q31):
    """Copy SDK-order radians; scale only positive shoulder pitch and saturate.

    0 and negative angles are unchanged. Manufacturer limits are not widened
    (the 55-degree target is below the current 1.047 rad shoulder upper bound).
    This position mapping is continuous at zero, but is not temporal smoothing.
    """
    q = np.array(q31, dtype=float, copy=True)
    if q.shape != (31,) or not np.isfinite(q).all():
        raise ValueError('TOW3 calibration requires 31 finite joint angles')
    for axis, endpoint in zip(SHOULDER_PITCH_AXES, POSITIVE_INPUT_MAX_RAD):
        if q[axis] > 0.:
            q[axis] = min(q[axis] * np.deg2rad(POSITIVE_TARGET_DEG) / endpoint,
                          np.deg2rad(POSITIVE_TARGET_DEG), JOINT_POSITION_MAX[axis])
    return q


def calibrate_tow3_shoulders(q31):
    """Apply pitch and outward roll mapping once to a raw TOW3 sample.

    Roll zero means arms inward: L +1 degree, R -1 degree. Preserve
    the existing outer endpoint (+/-3.140 rad), not a recorded human maximum.
    Clamp inward/over-range input to the endpoints; do not modify robot poses.
    """
    q = calibrate_tow3_shoulder_pitch(q31)
    start = np.deg2rad(ROLL_START_DEG)
    for axis, sign in zip(SHOULDER_ROLL_AXES, (1., -1.)):
        outer = JOINT_POSITION_MAX[axis] if sign > 0 else -JOINT_POSITION_MIN[axis]
        outward = np.clip(sign * q[axis], 0., outer)
        q[axis] = sign * (start + (outer - start) * outward / outer)
    return q
