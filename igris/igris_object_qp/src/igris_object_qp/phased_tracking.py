"""Offline-only phased handover. No DDS or actuator side effects.

Legacy transition / READY / HOLD; continuous conditioner only during normal
tracking, after QP alignment has been stable for 100ms. Outputs two 10ms
position samples. Caller must validate/publish them and acknowledge any
projection instead of feeding an unapplied target back to the next QP.
"""
import numpy as np
from .integrated_handover import IntegratedHandover
from .continuous_tracking import ContinuousArmTracker


class PhasedContinuousHandover(IntegratedHandover):
    def __init__(self, held_q, qp, ready_q, *, limits=None, allow_waist=True):
        super().__init__(held_q, qp, ready_q, allow_waist=allow_waist)
        self.tracker = ContinuousArmTracker(held_q, limits)
        self.continuous = False
        self.aligned_ticks = 0
        self._unlimited_goal = False

    def _bounded_arm_delta(self, delta, dt):
        if self._unlimited_goal:
            return delta  # The downstream tracker owns v/a limits.
        return super()._bounded_arm_delta(delta, dt)

    def _can_stream(self, fresh):
        normal = (fresh and self.enabled and not self.reanchor and self.elapsed >= 2.
                  and not self.returning and not self.arm_hold and not self.at_ready)
        if not normal:
            self.aligned_ticks = 0
            return False
        if self.mode == 'TOW3':
            self.aligned_ticks = 0
            return True
        aligned = (not self.pending and self.qp.mode == 'QP'
                   and self.qp.alignment_progress >= 1.
                   and np.isfinite(self.qp.contact_errors).all()
                   and np.max(self.qp.contact_errors) < 5.
                   and np.isfinite(self.qp.alignment_rotation_errors).all()
                   and np.max(self.qp.alignment_rotation_errors) < 5.)
        self.aligned_ticks = self.aligned_ticks + 1 if aligned else 0
        return self.aligned_ticks >= 5

    def samples(self, source, *, fresh, now=0., width_axis=0., waist_axis=0.):
        start = self.q.copy()
        previous_continuous = self.continuous
        self._unlimited_goal = self._can_stream(fresh)
        target, status = super().step(source, fresh=fresh, dt=.02, now=now,
                                     width_axis=width_axis, waist_axis=waist_axis)
        use_continuous = self._unlimited_goal and status in ('TRACKING', 'QP_TRACKING')
        self._unlimited_goal = False
        if use_continuous:
            if not previous_continuous:
                self.tracker.reset(start)
            samples = []
            for fraction in (.5, 1.):
                q = self.tracker.step(target)
                # Waist remains on the original bounded handover trajectory.
                q[0] = start[0] + fraction*(target[0]-start[0])
                samples.append(q)
            self.q = samples[-1].copy()
            self.tracker.q = self.q.copy()
        else:
            # Existing 20ms quintic has blend=.5 at t=10ms, 1 at t=20ms.
            samples = [start+.5*(target-start), target.copy()]
            self.tracker.reset(target)
        self.continuous = use_continuous
        return np.asarray(samples), status

    def acknowledge(self, applied_q):
        """Call on rejection/projection/HOLD; never keep integrating a rejected pose."""
        self.q = self.tracker._vector(applied_q)
        self.tracker.reset(self.q)
        self.continuous = False
        self.aligned_ticks = 0
        self.reanchor = True
        if self.mode == 'QP':
            self.pending = True
            self.qp.mode = 'TOW3'
