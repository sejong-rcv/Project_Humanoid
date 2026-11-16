"""Blend from the held Record command toward live TOW input without stopping."""
import numpy as np
from .tow3_continuous import Tow3ContinuousHandover

RECORD_ENTRY_ANGLE_RAD = np.deg2rad(30.)
RECORD_ENTRY_SECONDS = 1.2
RECORD_ENTRY_PEAK_VELOCITY = 1.875*RECORD_ENTRY_ANGLE_RAD/RECORD_ENTRY_SECONDS


class Tow3LiveHandover(Tow3ContinuousHandover):
    def __init__(self, *args, record_handover=False, record_entry_seconds=RECORD_ENTRY_SECONDS, **kwargs):
        super().__init__(*args, **kwargs)
        self.live_entry_elapsed = None
        self.record_handover_pending = record_handover
        self.record_entry_seconds = record_entry_seconds
        self.record_entry_peak_velocity = 1.875*RECORD_ENTRY_ANGLE_RAD/record_entry_seconds
        self.record_entry_origin = None
        self.record_entry_elapsed = 0.

    def enable(self, source=None):
        super().enable()  # Do not capture an absolute entry goal.
        self.live_entry_elapsed = None
        self.record_entry_origin = None
        if source is not None and self.mode == 'TOW3' and not (self.returning or self.arm_hold):
            try:
                self._condition_target(source)
            except (ValueError, TypeError):
                return  # Preserve the existing invalid-input hold/recovery path.
            self.tracker.reset(self.q)
            self.stream_samples = None
            self._waist_interpolator = None
            self.origin = self.q[15:29].copy()
            self.reanchor = False
            self.elapsed = 2.  # The bounded tracker replaces the parent entry blend.
            self.live_entry_elapsed = 0.

    def acknowledge(self, applied_q):
        if self.handover_velocity_limit is not None:
            self.record_handover_pending = True
        super().acknowledge(applied_q)
        self.live_entry_elapsed = None
        self.record_entry_origin = None

    def step(self, source, *, fresh, dt=.02, shoulder_interpolation_enabled=True, **kwargs):
        live_source = source
        record_entry = (self.record_handover_pending and self.mode == 'TOW3'
                      and not (self.returning or self.arm_hold or self.at_ready))
        self.handover_velocity_limit = self.record_entry_peak_velocity if record_entry else None
        self.tracker.handover_velocity_limit = self.handover_velocity_limit
        if (not self.enabled or not fresh or source is None or self.mode != 'TOW3'
                or self.arm_hold or self.at_ready or self.returning):
            self.live_entry_elapsed = None
            self.record_entry_origin = None
        if ((record_entry or self.live_entry_elapsed is not None) and self.reanchor
                and self.enabled and fresh and source is not None):
            self.enable(source)  # A queued reconnect must also use the fresh entry path.
        axes = [*range(15,29), *([1,2] if self.allow_waist else [])]
        if record_entry and self.enabled and fresh and source is not None:
            try:
                raw, target = self._condition_target(source)
                target[1:3] = raw[1:3]
                if self.record_entry_origin is None:
                    ratio = np.max(np.abs(self.q[axes]-target[axes]))/RECORD_ENTRY_ANGLE_RAD
                    duration = self.record_entry_seconds*max(ratio, np.sqrt(ratio))
                    if not np.isfinite(duration):
                        raise ValueError('invalid Record entry duration')
                    self.entry_duration = .02*max(1, np.ceil(duration/.02-1e-12))
                    self.record_entry_origin = self.q[axes].copy()
                    self.record_entry_elapsed = 0.
                u = min((self.record_entry_elapsed+dt)/self.entry_duration, 1.)
                blend = u**3*(10+u*(-15+6*u))
                mapped = raw.copy()
                # Retarget every tick; do not replay the enable-time TOW pose or offset.
                mapped[axes] = self.record_entry_origin+blend*(target[axes]-self.record_entry_origin)
                source = mapped
            except (ValueError, TypeError):
                self.record_entry_origin = None
                source = np.full(31, np.nan)  # Preserve the parent's input-rejection hold.
        entering = self.live_entry_elapsed is not None
        q, status = super().step(source, fresh=fresh, dt=dt,
            shoulder_interpolation_enabled=record_entry or entering or shoulder_interpolation_enabled,
            live_source=live_source, **kwargs)
        if record_entry and status == 'TRACKING' and self.stream_samples is not None:
            self.record_entry_elapsed += dt
            if self.record_entry_elapsed >= self.entry_duration-1e-12:
                self.record_handover_pending = False
                self.record_entry_origin = None
                self.live_entry_elapsed = None
                entering = False
            status = 'BLENDING'
        if entering:
            if status in ('TRACKING', 'BLENDING'):
                self.live_entry_elapsed += dt
                if self.live_entry_elapsed >= .8-1e-12:
                    self.live_entry_elapsed = None
                # Entry still smooths acceleration even when shoulder damping is OFF.
                status = 'BLENDING'
            else:
                self.live_entry_elapsed = None
        return q, status
