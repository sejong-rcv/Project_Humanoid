from __future__ import annotations

from dataclasses import dataclass

from .calibration import BaselineModel, TorqueCalibrationModel
from .config import FilterConfig, SignConfig
from .models import MotionDirection


def clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


@dataclass(frozen=True)
class TorqueEstimate:
    tau_motor: float
    tau_free: float
    tau_external_raw: float
    tau_external_filtered: float
    contact: bool


class ExternalTorqueEstimator:
    """Estimate generalized MCP load, not individual contact forces."""

    def __init__(
        self,
        torque_calibration: TorqueCalibrationModel,
        baseline: BaselineModel,
        filters: FilterConfig,
        signs: SignConfig,
    ) -> None:
        self.torque_calibration = torque_calibration
        self.baseline = baseline
        self.filters = filters
        self.signs = signs
        self.filtered = 0.0
        self.contact = False
        self.previous_direction = MotionDirection.CLOSE

    def update(
        self,
        position_rad: float,
        velocity_rad_s: float,
        current_A: float,
        direction: MotionDirection,
        freeze_direction: bool = False,
    ) -> TorqueEstimate:
        if not freeze_direction and direction is not MotionDirection.STATIONARY:
            self.previous_direction = direction
        effective_direction = self.previous_direction
        tau_motor = self.torque_calibration.evaluate(current_A, effective_direction)
        tau_free = self.baseline.evaluate(
            position_rad,
            self.signs.closing_direction * velocity_rad_s,
            self.filters.velocity_threshold,
            forced_direction=effective_direction if freeze_direction else None,
        )
        raw = self.signs.external_torque_sign * (tau_motor - tau_free)
        raw = clamp(
            raw,
            -self.filters.maximum_external_torque,
            self.filters.maximum_external_torque,
        )
        alpha = self.filters.ema_alpha
        self.filtered = alpha * raw + (1.0 - alpha) * self.filtered
        if abs(self.filtered) <= self.filters.torque_deadzone:
            output = 0.0
        else:
            output = self.filtered
        magnitude = abs(output)
        if not self.contact and magnitude >= self.filters.contact_on_threshold:
            self.contact = True
        elif self.contact and magnitude <= self.filters.contact_off_threshold:
            self.contact = False
        return TorqueEstimate(tau_motor, tau_free, raw, output, self.contact)
