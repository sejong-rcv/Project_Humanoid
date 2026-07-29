from __future__ import annotations

from dataclasses import dataclass

from .calibration import BaselineModel, TorqueCalibrationModel
from .config import ControllerConfig
from .estimator import ExternalTorqueEstimator
from .models import RawMotorState
from .units import raw_to_motor_state


@dataclass(frozen=True)
class TorqueSensorSample:
    timestamp: float
    motor_id: int
    position_rad: float
    velocity_rad_s: float
    current_A: float
    external_mcp_torque_Nm: float
    contact: bool


class GeneralizedTorqueSensor:
    """Calibrated motor-current load sensor reusable by one- or two-hand control."""

    def __init__(
        self,
        config: ControllerConfig,
        torque_calibration: TorqueCalibrationModel,
        baseline: BaselineModel,
    ) -> None:
        self.config = config
        self.estimator = ExternalTorqueEstimator(
            torque_calibration, baseline, config.filters, config.signs
        )

    def update(
        self, raw: RawMotorState, *, freeze_direction: bool = False
    ) -> TorqueSensorSample:
        state = raw_to_motor_state(raw, self.config)
        estimate = self.estimator.update(
            state.position_rad,
            state.velocity_rad_s,
            state.current_A,
            state.motion_direction,
            freeze_direction=freeze_direction,
        )
        return TorqueSensorSample(
            timestamp=state.timestamp,
            motor_id=state.motor_id,
            position_rad=state.position_rad,
            velocity_rad_s=state.velocity_rad_s,
            current_A=state.current_A,
            external_mcp_torque_Nm=estimate.tau_external_filtered,
            contact=estimate.contact,
        )

