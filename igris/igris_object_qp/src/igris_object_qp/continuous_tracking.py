"""Bounded nominal-100Hz position-setpoint conditioning.

Used only by hoist normal TOW3 tracking, NOT by the QP output path. This
preserves command velocity between ticks, not a torque/force loop. Core must
check every output sample; this is NOT a rigid-grasp guarantee.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ArmTrackingLimits:
    shoulder: float = .6
    elbow: float = .8
    wrist: float = 1.
    ramp_seconds: float = .25  # Offline assumption, not hardware-validated.

    def __post_init__(self):
        for name, lo, hi in [('shoulder', .4, .6), ('elbow', .5, .8), ('wrist', .8, 1.2)]:
            value = getattr(self, name)
            if not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'{name} must be within [{lo}, {hi}] rad/s')
        if not np.isfinite(self.ramp_seconds) or self.ramp_seconds <= 0:
            raise ValueError('positive finite ramp_seconds required')

    @property
    def velocity(self):
        return np.array([self.shoulder]*3 + [self.elbow] + [self.wrist]*3)*np.ones((2, 7))

    def core_velocity_limits(self):
        from igris_core import URDF_JOINT_NAMES
        return dict(zip(URDF_JOINT_NAMES[15:29], self.velocity.ravel()))


class ContinuousArmTracker:
    """Pure stateful target conditioner. Caller owns fresh data and clock.

    One 10ms tick per call. Never integrates a long scheduler gap to catch up.
    Mode change/resume uses begin_transition(); pause/gap/HOLD uses hold().
    READY remains outside this controller and is followed by reset().
    """
    period = .01

    def __init__(self, q, limits=None):
        self.limits = limits or ArmTrackingLimits()
        self.handover_velocity_limit = None
        self.reset(q)

    @staticmethod
    def _vector(q):
        q = np.asarray(q, float)
        if q.shape != (31,) or not np.isfinite(q).all():
            raise ValueError('31 finite joint positions required')
        return q.copy()

    def reset(self, q):
        self.q = self._vector(q)
        self.velocity = np.zeros(14)
        self.transition_origin = None
        self.transition_time = 0.

    def hold(self):
        # Deliberate emergency/input-hold override of the acceleration ramp.
        self.reset(self.q)
        return self.q.copy()

    def begin_transition(self):
        self.transition_origin = self.q[15:29].copy()
        self.transition_time = 0.
        # Retain velocity for mode transitions; explicit HOLD already resets it.

    def step(self, target, *, shoulder_interpolation_enabled=True):
        target = self._vector(target)[15:29]
        if self.transition_origin is not None:
            u = min(self.transition_time / 2., 1.)
            blend = u**3 * (10 + u*(-15 + 6*u))
            target = self.transition_origin + blend*(target-self.transition_origin)
            self.transition_time += self.period
            if u >= 1.:
                self.transition_origin = None
        vmax = self.limits.velocity.ravel()
        if self.handover_velocity_limit is not None:
            vmax = np.minimum(vmax, self.handover_velocity_limit)
        amax = vmax / self.limits.ramp_seconds
        # Retain damping after the earlier undamped variant's reported torque increase.
        omega = 14.
        acceleration = np.clip(omega**2*(target-self.q[15:29]) - 2*omega*self.velocity,
                               -amax, amax)
        self.velocity = np.clip(self.velocity + acceleration*self.period, -vmax, vmax)
        if not shoulder_interpolation_enabled:
            # Bypass damping only for shoulder pitch/roll/yaw; retain per-axis speed caps.
            shoulders = [0, 1, 2, 7, 8, 9]
            self.velocity[shoulders] = np.clip(
                (target-self.q[15:29])[shoulders]/self.period,
                -vmax[shoulders], vmax[shoulders])
        self.q[15:29] += self.velocity*self.period
        return self.q.copy()
