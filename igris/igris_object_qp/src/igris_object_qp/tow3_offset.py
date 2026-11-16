"""Post Grasp-relative TOW control; calibrate once per uninterrupted operation."""
import numpy as np
from igris_core import JOINT_POSITION_MIN, JOINT_POSITION_MAX

from .tow3_continuous import Tow3ContinuousHandover


class Tow3OffsetHandover(Tow3ContinuousHandover):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offset_axes = np.array([*range(15,29), *([1,2] if self.allow_waist else [])])
        self.offset = None
        self.calibration = None
        self.calibration_event = None
        self.calibration_count = 0

    def _calibrate(self, source):
        source = self.tracker._vector(source)
        self.limits.validate(self.q)
        offset = np.zeros(31)
        with np.errstate(over='raise', invalid='raise'):
            offset[self.offset_axes] = self.q[self.offset_axes]-source[self.offset_axes]
        self.offset = offset
        self.command_reference = self.q.copy()
        self.tow_reference = source.copy()
        self.calibration_count += 1
        self.calibration = dict(
            sequence=self.calibration_count, axes=self.offset_axes.tolist(),
            reference='last_applied_command', command_q=self.q.tolist(),
            tow_q=source.tolist(), offset_q=offset.tolist())
        self.calibration_event = dict(self.calibration)
        self.tracker.reset(self.q)
        self.stream_samples = None
        self._waist_interpolator = None
        self._previous_waist_input = None

    def enable(self, source=None):
        super().enable()  # No absolute TOW entry target or alignment trajectory.
        self.offset = self.calibration = self.calibration_event = None
        if source is not None:
            try:
                self._calibrate(source)
            except (ValueError, TypeError, OverflowError, FloatingPointError):
                pass  # Keep holding until the input-validation path sees a fresh valid sample.

    def pause(self):
        super().pause()
        self.offset = None

    def acknowledge(self, applied_q):
        super().acknowledge(applied_q)
        self.offset = None

    def action(self, action):
        suspended = self.arm_hold or self.returning or self.at_ready or self.mode != 'TOW3'
        super().action(action)
        if suspended and not (self.arm_hold or self.returning or self.at_ready or self.mode != 'TOW3'):
            self.offset = None

    def step(self, source, *, fresh, **kwargs):
        mapping_error = None
        active = self.enabled and self.mode == 'TOW3' and not self.returning and not self.at_ready
        if active and fresh and source is not None:
            try:
                raw = self.tracker._vector(source)
                if self.offset is None:
                    self._calibrate(raw)
                mapped = raw.copy()
                # Equivalent to TOW + offset; exact zero delta at the captured sample.
                with np.errstate(over='raise', invalid='raise'):
                    mapped[self.offset_axes] = (self.command_reference[self.offset_axes]
                        + (raw[self.offset_axes]-self.tow_reference[self.offset_axes]))
                if self.allow_waist:
                    mapped[1:3] = np.clip(mapped[1:3], JOINT_POSITION_MIN[1:3], JOINT_POSITION_MAX[1:3])
                source = mapped
                if not self.arm_hold:
                    self.reanchor = False
                    self.elapsed = max(self.elapsed, 2.)
            except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
                mapping_error = str(exc)
                source = np.full(31, np.nan)
        q, status = super().step(source, fresh=fresh, **kwargs)
        if status in ('INPUT_HOLD', 'INPUT_REJECTED', 'PAUSED', 'READY', 'RETURNING_READY'):
            self.offset = None
        if mapping_error is not None:
            self.input_event = dict(kind='rejected', reason='TOW offset: '+mapping_error)
        return q, status
