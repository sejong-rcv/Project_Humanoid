from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import json
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass
class UnitConfig:
    # XC330-M288-T control-table units from the ROBOTIS e-Manual.
    position_rad_per_count: float = 2.0 * 3.141592653589793 / 4096.0
    velocity_rad_s_per_count: float = 0.229 * 2.0 * 3.141592653589793 / 60.0
    current_A_per_count: float = 0.001
    pwm_ratio_per_count: float = 0.00113
    voltage_V_per_count: float = 0.1
    temperature_C_per_count: float = 1.0


@dataclass
class SignConfig:
    """All signs must be verified on the assembled gripper before hardware use.

    Joint angle: positive after position_sign is applied.
    Motor torque: positive after current_sign and calibrated Kt are applied.
    Closing: `closing_direction` (+1 or -1) in joint coordinates.
    External load: `external_torque_sign * (tau_motor - tau_free)`.
    Configure it so positive external torque acts in positive joint coordinates.
    """

    position_sign: int = 1
    current_sign: int = 1
    closing_direction: int = 1
    external_torque_sign: int = -1
    position_zero_raw: int = 0
    verified: bool = False


@dataclass
class FilterConfig:
    ema_alpha: float = 0.2
    torque_deadzone: float = 0.01
    maximum_external_torque: float = 0.30
    velocity_threshold: float = 0.01
    contact_on_threshold: float = 0.05
    contact_off_threshold: float = 0.03


@dataclass
class AdmittanceConfig:
    virtual_inertia: float = 0.02
    active_stiffness: float = 2.0
    damping_ratio: float = 1.0
    explicit_damping: float | None = None
    closing_torque_bias: float = 0.0
    control_dt: float = 0.02


@dataclass
class SafetyConfig:
    minimum_position: float = -1.0
    maximum_position: float = 1.0
    joint_limit_margin: float = 0.01
    maximum_compliance_offset: float = 0.25
    maximum_reference_velocity: float = 0.5
    maximum_reference_acceleration: float = 5.0
    maximum_current: float = 0.50
    maximum_pwm: float = 0.80
    maximum_temperature: float = 55.0
    maximum_external_torque: float = 0.30
    measurement_timeout: float = 0.10
    maximum_control_dt: float = 0.10


@dataclass
class StateMachineConfig:
    approach_velocity: float = 0.20
    slow_close_velocity: float = 0.06


@dataclass
class HardwareConfig:
    model: str = "XC330-M288-T"
    protocol_version: float = 2.0
    device: str = "TODO"
    baud_rate: int | None = None
    operating_mode: int | None = None
    motor_id: int | None = None
    control_frequency_hz: float = 50.0


@dataclass
class BimanualConfig:
    enabled: bool = False
    left_motor_id: int | None = None
    right_motor_id: int | None = None
    balance_gain_rad_per_Nm: float = 0.0
    maximum_balance_offset: float = 0.03
    maximum_balance_velocity: float = 0.03


@dataclass
class ControllerConfig:
    units: UnitConfig = field(default_factory=UnitConfig)
    signs: SignConfig = field(default_factory=SignConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    admittance: AdmittanceConfig = field(default_factory=AdmittanceConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    state_machine: StateMachineConfig = field(default_factory=StateMachineConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    bimanual: BimanualConfig = field(default_factory=BimanualConfig)

    def validate(self) -> None:
        if self.signs.position_sign not in (-1, 1):
            raise ValueError("position_sign must be -1 or +1")
        if self.signs.current_sign not in (-1, 1):
            raise ValueError("current_sign must be -1 or +1")
        if self.signs.closing_direction not in (-1, 1):
            raise ValueError("closing_direction must be -1 or +1")
        if self.signs.external_torque_sign not in (-1, 1):
            raise ValueError("external_torque_sign must be -1 or +1")
        if not 0.0 < self.filters.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.filters.contact_off_threshold >= self.filters.contact_on_threshold:
            raise ValueError("contact_off_threshold must be below contact_on_threshold")
        if self.admittance.virtual_inertia <= 0 or self.admittance.active_stiffness <= 0:
            raise ValueError("virtual_inertia and active_stiffness must be positive")
        if self.safety.minimum_position >= self.safety.maximum_position:
            raise ValueError("minimum_position must be below maximum_position")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> "ControllerConfig":
        with Path(path).open(encoding="utf-8") as stream:
            data = json.load(stream)
        cfg = _dataclass_from_dict(cls, data)
        cfg.validate()
        return cfg

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as stream:
            json.dump(self.to_dict(), stream, indent=2, sort_keys=True)
            stream.write("\n")


def _dataclass_from_dict(cls: type[T], data: dict[str, Any]) -> T:
    kwargs: dict[str, Any] = {}
    for item in fields(cls):
        value = data.get(item.name)
        default_value = getattr(cls(), item.name)
        if value is None:
            kwargs[item.name] = default_value
        elif is_dataclass(default_value):
            kwargs[item.name] = _dataclass_from_dict(type(default_value), value)
        else:
            kwargs[item.name] = value
    return cls(**kwargs)

