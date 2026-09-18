from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class MotionDirection(str, Enum):
    OPEN = "open"
    STATIONARY = "stationary"
    CLOSE = "close"


class ControllerState(str, Enum):
    OPEN = "OPEN"
    APPROACH = "APPROACH"
    SLOW_CLOSE = "SLOW_CLOSE"
    CONTACT_DETECTED = "CONTACT_DETECTED"
    COMPLIANT_GRASP = "COMPLIANT_GRASP"
    HOLD = "HOLD"
    RELEASE = "RELEASE"
    FAULT = "FAULT"


@dataclass(frozen=True)
class RawMotorState:
    """One coherent control-table snapshot with one host timestamp."""

    timestamp: float
    motor_id: int
    present_position_raw: int
    present_velocity_raw: int
    present_current_raw: int
    present_pwm_raw: int
    input_voltage_raw: int
    temperature_raw: int
    communication_ok: bool = True


@dataclass(frozen=True)
class MotorState:
    timestamp: float
    motor_id: int
    present_position_raw: int
    position_rad: float
    present_velocity_raw: int
    velocity_rad_s: float
    present_current_raw: int
    current_A: float
    present_pwm_raw: int
    pwm_ratio: float
    input_voltage_V: float
    temperature_C: float
    motion_direction: MotionDirection


@dataclass
class ControlRecord:
    timestamp: float
    motor_id: int
    present_position_raw: int
    position_rad: float
    present_velocity_raw: int
    velocity_rad_s: float
    present_current_raw: int
    current_A: float
    present_pwm_raw: int
    pwm_ratio: float
    input_voltage_V: float
    temperature_C: float
    motion_direction: str
    goal_position_original: float
    goal_position_compliant: float
    tau_motor: float
    tau_free: float
    tau_external_raw: float
    tau_external_filtered: float
    generalized_grasp_load: float
    internal_position_mode: str
    controller_state: str
    safety_flags: list[str] = field(default_factory=list)
    contact: bool = False

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["safety_flags"] = "|".join(self.safety_flags)
        return result


@dataclass(frozen=True)
class ControlResult:
    goal_position_rad: float | None
    record: ControlRecord
    write_allowed: bool
