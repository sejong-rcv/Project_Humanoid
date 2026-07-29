from __future__ import annotations

from .config import ControllerConfig
from .models import MotionDirection, MotorState, RawMotorState


def raw_to_motor_state(raw: RawMotorState, config: ControllerConfig) -> MotorState:
    units = config.units
    signs = config.signs
    position = (
        signs.position_sign
        * (raw.present_position_raw - signs.position_zero_raw)
        * units.position_rad_per_count
    )
    velocity = (
        signs.position_sign
        * raw.present_velocity_raw
        * units.velocity_rad_s_per_count
    )
    signed_closing_velocity = signs.closing_direction * velocity
    if signed_closing_velocity > config.filters.velocity_threshold:
        direction = MotionDirection.CLOSE
    elif signed_closing_velocity < -config.filters.velocity_threshold:
        direction = MotionDirection.OPEN
    else:
        direction = MotionDirection.STATIONARY
    return MotorState(
        timestamp=raw.timestamp,
        motor_id=raw.motor_id,
        present_position_raw=raw.present_position_raw,
        position_rad=position,
        present_velocity_raw=raw.present_velocity_raw,
        velocity_rad_s=velocity,
        present_current_raw=raw.present_current_raw,
        current_A=signs.current_sign
        * raw.present_current_raw
        * units.current_A_per_count,
        present_pwm_raw=raw.present_pwm_raw,
        pwm_ratio=raw.present_pwm_raw * units.pwm_ratio_per_count,
        input_voltage_V=raw.input_voltage_raw * units.voltage_V_per_count,
        temperature_C=raw.temperature_raw * units.temperature_C_per_count,
        motion_direction=direction,
    )


def position_rad_to_raw(position_rad: float, config: ControllerConfig) -> int:
    return round(
        config.signs.position_zero_raw
        + position_rad
        / (config.signs.position_sign * config.units.position_rad_per_count)
    )

