from __future__ import annotations

import math

from .config import SafetyConfig
from .models import MotorState, RawMotorState


def safety_flags(
    raw: RawMotorState,
    state: MotorState,
    safety: SafetyConfig,
    now: float,
    sample_dt: float | None,
) -> list[str]:
    flags: list[str] = []
    numeric = (
        state.timestamp,
        state.position_rad,
        state.velocity_rad_s,
        state.current_A,
        state.pwm_ratio,
        state.input_voltage_V,
        state.temperature_C,
    )
    if not all(math.isfinite(value) for value in numeric):
        flags.append("NONFINITE_MEASUREMENT")
    if not raw.communication_ok:
        flags.append("COMMUNICATION_ERROR")
    if now - state.timestamp > safety.measurement_timeout:
        flags.append("MEASUREMENT_TIMEOUT")
    if sample_dt is not None and sample_dt > safety.maximum_control_dt:
        flags.append("CONTROL_PERIOD_OVERRUN")
    if abs(state.current_A) > safety.maximum_current:
        flags.append("CURRENT_LIMIT")
    if abs(state.pwm_ratio) > safety.maximum_pwm:
        flags.append("PWM_LIMIT")
    if state.temperature_C > safety.maximum_temperature:
        flags.append("TEMPERATURE_LIMIT")
    if not safety.minimum_position <= state.position_rad <= safety.maximum_position:
        flags.append("POSITION_LIMIT")
    elif (
        state.position_rad <= safety.minimum_position + safety.joint_limit_margin
        or state.position_rad >= safety.maximum_position - safety.joint_limit_margin
    ):
        flags.append("JOINT_LIMIT_MARGIN")
    return flags

