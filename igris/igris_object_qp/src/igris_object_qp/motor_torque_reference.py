"""User-provided motor ceilings (2026-09-23), diagnostic only, NOT a limiter.

User numbering is 1-based; DDS arrays are 0-based. Continuous vs peak rating
and dwell-time/derating semantics have not been supplied. Parallel motor
ceilings must not be compared directly with joint-space tau_est.
"""
import math

MOTOR_TORQUE_REFERENCE_NM = (
    60., 60., 60., 150., 120., 60., 150., 90., 90.,
    150., 120., 60., 150., 90., 90.,
    60., 60., 60., 60., 8., 8., 8.,
    60., 60., 60., 60., 8., 8., 8., 7., 7.,
)


def motor_load_ratio(index, tau_est):
    """Return |motor tau_est| / user reference, None when load is unknown."""
    if type(index) is not int or not 0 <= index < len(MOTOR_TORQUE_REFERENCE_NM):
        raise ValueError('expected zero-based DDS motor index 0..30')
    if isinstance(tau_est, bool) or not isinstance(tau_est, (int, float)) or not math.isfinite(tau_est):
        return None
    return abs(tau_est) / MOTOR_TORQUE_REFERENCE_NM[index]
