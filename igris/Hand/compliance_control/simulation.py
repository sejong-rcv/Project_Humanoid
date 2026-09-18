from __future__ import annotations

import math

from .calibration import (
    BaselineBranch,
    BaselineModel,
    DirectionalLinearCalibration,
    TorqueCalibrationModel,
)
from .config import ControllerConfig
from .controller import ComplianceController
from .models import ControlRecord, MotionDirection, RawMotorState
from .units import position_rad_to_raw


def synthetic_calibrations() -> tuple[TorqueCalibrationModel, BaselineModel]:
    """Known models for tests/dry-run only; never valid for physical hardware."""

    torque = TorqueCalibrationModel(
        positive=DirectionalLinearCalibration(1.0, 0.0),
        negative=DirectionalLinearCalibration(1.0, 0.0),
        metadata={"synthetic_only": True},
    )
    baseline = BaselineModel(
        close=BaselineBranch(
            method="lookup", positions=[-1.0, 1.0], torques=[0.02, 0.02]
        ),
        open=BaselineBranch(
            method="lookup", positions=[-1.0, 1.0], torques=[-0.02, -0.02]
        ),
        metadata={"synthetic_only": True},
    )
    return torque, baseline


class SyntheticGripper:
    def __init__(
        self, config: ControllerConfig, motor_id: int = 1, initial_position: float = 0.0
    ) -> None:
        self.config = config
        self.motor_id = motor_id
        self.position = initial_position
        self.velocity = 0.0
        self.previous_goal = initial_position

    def sample(
        self,
        timestamp: float,
        applied_external_mcp_torque: float,
        baseline: BaselineModel,
    ) -> RawMotorState:
        direction = (
            MotionDirection.CLOSE
            if self.velocity > self.config.filters.velocity_threshold
            else MotionDirection.OPEN
            if self.velocity < -self.config.filters.velocity_threshold
            else MotionDirection.STATIONARY
        )
        tau_free = baseline.evaluate(
            self.position,
            self.config.signs.closing_direction * self.velocity,
            self.config.filters.velocity_threshold,
        )
        # Invert tau_ext = external_sign * (tau_motor - tau_free).
        tau_motor = tau_free + (
            applied_external_mcp_torque / self.config.signs.external_torque_sign
        )
        current_A = tau_motor  # synthetic Kt is exactly 1 Nm/A.
        raw_current = round(
            current_A
            / (
                self.config.signs.current_sign
                * self.config.units.current_A_per_count
            )
        )
        raw_velocity = round(
            self.velocity
            / (
                self.config.signs.position_sign
                * self.config.units.velocity_rad_s_per_count
            )
        )
        return RawMotorState(
            timestamp=timestamp,
            motor_id=self.motor_id,
            present_position_raw=position_rad_to_raw(self.position, self.config),
            present_velocity_raw=raw_velocity,
            present_current_raw=raw_current,
            present_pwm_raw=round(0.1 / self.config.units.pwm_ratio_per_count),
            input_voltage_raw=round(5.0 / self.config.units.voltage_V_per_count),
            temperature_raw=30,
        )

    def follow_goal(self, goal: float, dt: float) -> None:
        old = self.position
        max_step = 0.3 * dt
        step = min(max(goal - old, -max_step), max_step)
        self.position += step
        self.velocity = step / dt
        self.previous_goal = goal


def run_synthetic(
    config: ControllerConfig,
    steps: int = 250,
    desired_position: float = 0.60,
    motor_id: int = 1,
    external_profile: list[float] | None = None,
) -> list[ControlRecord]:
    torque, baseline = synthetic_calibrations()
    controller = ComplianceController(config, torque, baseline)
    plant = SyntheticGripper(config, motor_id=motor_id)
    records: list[ControlRecord] = []
    dt = config.admittance.control_dt
    for index in range(steps):
        if external_profile is not None:
            external = external_profile[index]
        elif index < steps // 4:
            external = 0.0
        elif index < 3 * steps // 4:
            external = -0.08
        else:
            external = 0.0
        timestamp = index * dt
        raw = plant.sample(timestamp, external, baseline)
        result = controller.update(raw, desired_position, "close", now=timestamp)
        records.append(result.record)
        if result.goal_position_rad is not None:
            plant.follow_goal(result.goal_position_rad, dt)
    return records


def external_sine_profile(steps: int, amplitude: float = 0.08) -> list[float]:
    return [amplitude * math.sin(index * 2.0 * math.pi / steps) for index in range(steps)]
