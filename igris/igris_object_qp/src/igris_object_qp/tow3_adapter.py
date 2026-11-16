"""Map normalized igris-teleop TOW3 samples into neutral QP commands."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from igris_pyroki.object_command import ObjectOperatorCommand
from tow3.transport import MasterArmSample
from .tow3_calibration import calibrate_tow3_shoulders


@dataclass(frozen=True)
class AdaptedTow3Command:
    command: ObjectOperatorCommand
    sequence: int
    received_at: float
    enable_toggle: bool
    waist_axis: float
    arm_hold_toggle: bool = False


class Tow3ObjectCommandAdapter:
    """Stateful physical-button edge decoder; no DDS or robot ownership."""

    def __init__(self, *, stale_s: float = 0.25, deadband: float = 0.05):
        if not np.isfinite(stale_s) or stale_s <= 0.0:
            raise ValueError("stale_s must be finite and positive")
        if not np.isfinite(deadband) or not 0.0 <= deadband < 1.0:
            raise ValueError("deadband must be in [0, 1)")
        self.stale_s = float(stale_s)
        self.deadband = float(deadband)
        self._previous_buttons: tuple[int, ...] | None = None
        self._last_sequence: int | None = None
        self._last_received_at = -np.inf

    def _axis(self, value: float) -> float:
        value = float(np.clip(value, -1.0, 1.0))
        return 0.0 if abs(value) < self.deadband else value

    def consume(self, sample: MasterArmSample, *, now: float | None = None) -> AdaptedTow3Command:
        if not isinstance(sample, MasterArmSample):
            raise TypeError("MasterArmSample required")
        now = time.monotonic() if now is None else float(now)
        received_at = sample.received_ns / 1e9
        if not np.isfinite(now) or not 0.0 <= now - received_at <= self.stale_s:
            raise ValueError("TOW3 sample is stale or clock-reversed")
        if self._last_sequence is not None and (
            sample.sequence <= self._last_sequence or received_at <= self._last_received_at
        ):
            raise ValueError("TOW3 sample is duplicate or out of order")
        axes = np.asarray(sample.axes, dtype=float)
        buttons = tuple(int(value) for value in sample.buttons)
        if axes.shape != (6,) or not np.isfinite(axes).all() or len(buttons) != 8:
            raise ValueError("normalized TOW3 controls are malformed")
        previous = self._previous_buttons
        mode_request = None
        enable_toggle = False
        arm_hold_toggle = False
        if previous is not None:
            # Left A is reserved for the manufacturer waist-IMU reset.
            # Right C controls application start/pause/resume.
            enable_toggle = bool(buttons[4] and not previous[4])
            arm_hold_toggle = bool(buttons[1] and not previous[1])
            if buttons[5] and not previous[5]:
                mode_request = "RAW"
            elif buttons[6] and not previous[6]:
                mode_request = "OBJECT"
        self._previous_buttons = buttons
        self._last_sequence = int(sample.sequence)
        self._last_received_at = received_at
        return AdaptedTow3Command(
            command=ObjectOperatorCommand(
                q=calibrate_tow3_shoulders(sample.q31),
                source_fresh=True,
                controls_fresh=True,
                mode_request=mode_request,
                width_axis=self._axis(axes[3]),
                q_age_s=now - received_at,
                controls_age_s=now - received_at,
            ),
            sequence=int(sample.sequence),
            received_at=received_at,
            enable_toggle=enable_toggle,
            waist_axis=self._axis(axes[0]),
            arm_hold_toggle=arm_hold_toggle,
        )
