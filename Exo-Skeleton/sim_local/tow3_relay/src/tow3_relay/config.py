from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


class RelayMode(str, Enum):
    DUAL_SIM = "dual-sim"
    RELAY = "relay"


class SimulatorRole(str, Enum):
    VALIDATION = "validation"
    TARGET = "target"


@dataclass(frozen=True)
class DdsEndpoint:
    domain_id: int
    namespace: str


@dataclass(frozen=True)
class Tow3Config(DdsEndpoint):
    http_port: int = 80
    websocket_port: int = 8765


@dataclass(frozen=True)
class TargetConfig(DdsEndpoint):
    pass


@dataclass(frozen=True)
class SimulationConfig:
    archive: Path
    image: str
    validation_container: str
    target_container: str
    startup_timeout: float


@dataclass(frozen=True)
class WaistHoldConfig:
    joint_ids: tuple[int, int, int]
    blend_seconds: float


@dataclass(frozen=True)
class WaistTurnConfig:
    joint_id: int
    target_degrees: float
    duration_seconds: float


@dataclass(frozen=True)
class PyrokiConfig:
    enabled: bool
    runtime_image: str
    socket_path: Path
    checkout: Path
    double_click_seconds: float
    minimum_palm_gap_m: float
    approach_speed_m_s: float
    twist_min_degrees: float
    twist_max_degrees: float
    twist_speed_degrees_s: float
    arm_joint_ids: tuple[int, ...]
    target_timeout_seconds: float
    return_blend_seconds: float


@dataclass(frozen=True)
class ButtonsConfig:
    joystick_deadband: float
    joystick_max_hz: float
    dummy_selects: tuple[str, ...]


@dataclass(frozen=True)
class SafetyConfig:
    lowstate_max_age: float
    lowcmd_timeout: float
    websocket_timeout: float
    operator_timeout: float = 300.0


@dataclass(frozen=True)
class RelayConfig:
    tow3: Tow3Config
    target: TargetConfig
    simulation: SimulationConfig
    waist_hold: WaistHoldConfig
    waist_turn: WaistTurnConfig
    pyroki: PyrokiConfig
    buttons: ButtonsConfig
    safety: SafetyConfig


def endpoint_for_role(config: RelayConfig, role: SimulatorRole) -> DdsEndpoint:
    if role is SimulatorRole.VALIDATION:
        return config.tow3
    if role is SimulatorRole.TARGET:
        return config.target
    raise ConfigError(f"unknown simulator role: {role}")


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"missing or invalid '{name}' section")
    return value


def _positive(value: float, name: str) -> None:
    if value <= 0:
        raise ConfigError(f"{name} must be positive")


def validate_config(config: RelayConfig) -> None:
    for label, endpoint in (("tow3", config.tow3), ("target", config.target)):
        if not 0 <= endpoint.domain_id <= 232:
            raise ConfigError(f"{label}.domain_id must be in 0..232")
        if not endpoint.namespace.startswith("igris_c_") or len(endpoint.namespace) <= len("igris_c_"):
            raise ConfigError(f"{label}.namespace must match igris_c_<suffix>")
    if (config.tow3.domain_id, config.tow3.namespace) == (
        config.target.domain_id, config.target.namespace
    ):
        raise ConfigError("tow3 and target DDS endpoints must differ")
    if config.simulation.image != "igris-c-vanilla:2.1.0post1":
        raise ConfigError("simulation.image must be igris-c-vanilla:2.1.0post1")
    containers = {
        "simulation.validation_container": config.simulation.validation_container,
        "simulation.target_container": config.simulation.target_container,
    }
    for name, container in containers.items():
        if not container.strip():
            raise ConfigError(f"{name} must not be blank")
        if container != container.strip():
            raise ConfigError(f"{name} must not have surrounding whitespace")
    if config.simulation.validation_container == config.simulation.target_container:
        raise ConfigError("simulation container names must differ")
    if config.waist_hold.joint_ids != (0, 1, 2):
        raise ConfigError("waist_hold.joint_ids must be exactly [0, 1, 2]")
    if len(set(config.waist_hold.joint_ids)) != 3:
        raise ConfigError("waist_hold.joint_ids must be unique")
    if config.waist_turn.joint_id != config.waist_hold.joint_ids[0]:
        raise ConfigError("waist_turn.joint_id must be waist yaw joint 0")
    if not 0 < config.waist_turn.target_degrees <= 90:
        raise ConfigError("waist_turn.target_degrees must be in (0, 90]")
    if not config.pyroki.runtime_image.strip():
        raise ConfigError("pyroki.runtime_image must not be blank")
    if config.pyroki.socket_path != Path("/tmp/tow3-pyroki.sock"):
        raise ConfigError("pyroki.socket_path must be /tmp/tow3-pyroki.sock")
    if config.pyroki.arm_joint_ids != tuple(range(15, 29)):
        raise ConfigError("pyroki.arm_joint_ids must be exactly 15..28")
    if not str(config.pyroki.checkout).strip():
        raise ConfigError("pyroki.checkout must not be blank")
    if config.pyroki.minimum_palm_gap_m < 0:
        raise ConfigError("pyroki.minimum_palm_gap_m must be non-negative")
    if config.pyroki.twist_min_degrees >= config.pyroki.twist_max_degrees:
        raise ConfigError("pyroki twist minimum must be below maximum")
    for name, value in (
        ("simulation.startup_timeout", config.simulation.startup_timeout),
        ("waist_hold.blend_seconds", config.waist_hold.blend_seconds),
        ("waist_turn.duration_seconds", config.waist_turn.duration_seconds),
        ("pyroki.double_click_seconds", config.pyroki.double_click_seconds),
        ("pyroki.approach_speed_m_s", config.pyroki.approach_speed_m_s),
        ("pyroki.twist_speed_degrees_s", config.pyroki.twist_speed_degrees_s),
        ("pyroki.target_timeout_seconds", config.pyroki.target_timeout_seconds),
        ("pyroki.return_blend_seconds", config.pyroki.return_blend_seconds),
        ("buttons.joystick_max_hz", config.buttons.joystick_max_hz),
        ("safety.lowstate_max_age", config.safety.lowstate_max_age),
        ("safety.lowcmd_timeout", config.safety.lowcmd_timeout),
        ("safety.websocket_timeout", config.safety.websocket_timeout),
        ("safety.operator_timeout", config.safety.operator_timeout),
    ):
        _positive(value, name)
    if not 0 <= config.buttons.joystick_deadband < 1:
        raise ConfigError("buttons.joystick_deadband must be in [0, 1)")
    for name, port in (("tow3.http_port", config.tow3.http_port),
                       ("tow3.websocket_port", config.tow3.websocket_port)):
        if not 1 <= port <= 65535:
            raise ConfigError(f"{name} must be in 1..65535")


def load_config(path: Path) -> RelayConfig:
    try:
        config_path = Path(path).resolve()
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ConfigError("configuration root must be a mapping")
        tow3 = _section(data, "tow3")
        target = _section(data, "target")
        simulation = _section(data, "simulation")
        waist = _section(data, "waist_hold")
        waist_turn = _section(data, "waist_turn")
        pyroki = _section(data, "pyroki")
        buttons = _section(data, "buttons")
        safety = _section(data, "safety")
        ids = tuple(int(v) for v in waist["joint_ids"])
        config = RelayConfig(
            tow3=Tow3Config(int(tow3["domain_id"]), str(tow3["namespace"]),
                            int(tow3["http_port"]), int(tow3["websocket_port"])),
            target=TargetConfig(int(target["domain_id"]), str(target["namespace"])),
            simulation=SimulationConfig(
                archive=(config_path.parent / Path(str(simulation["archive"]))).resolve(),
                image=str(simulation["image"]),
                validation_container=str(simulation["validation_container"]),
                target_container=str(simulation["target_container"]),
                startup_timeout=float(simulation["startup_timeout"]),
            ),
            waist_hold=WaistHoldConfig(ids, float(waist["blend_seconds"])),  # type: ignore[arg-type]
            waist_turn=WaistTurnConfig(
                int(waist_turn["joint_id"]),
                float(waist_turn["target_degrees"]),
                float(waist_turn["duration_seconds"]),
            ),
            pyroki=PyrokiConfig(
                bool(pyroki["enabled"]),
                str(pyroki["runtime_image"]),
                Path(str(pyroki["socket_path"])),
                Path(str(pyroki["checkout"])).expanduser().resolve(),
                float(pyroki["double_click_seconds"]),
                float(pyroki["minimum_palm_gap_m"]),
                float(pyroki["approach_speed_m_s"]),
                float(pyroki["twist_min_degrees"]),
                float(pyroki["twist_max_degrees"]),
                float(pyroki["twist_speed_degrees_s"]),
                tuple(int(v) for v in pyroki["arm_joint_ids"]),
                float(pyroki["target_timeout_seconds"]),
                float(pyroki["return_blend_seconds"]),
            ),
            buttons=ButtonsConfig(float(buttons["joystick_deadband"]),
                                  float(buttons["joystick_max_hz"]),
                                  tuple(str(v) for v in buttons.get("dummy_selects", ()))),
            safety=SafetyConfig(float(safety["lowstate_max_age"]),
                                float(safety["lowcmd_timeout"]),
                                float(safety["websocket_timeout"]),
                                float(safety.get("operator_timeout", 300.0))),
        )
    except ConfigError:
        raise
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"invalid configuration {path}: {exc}") from exc
    validate_config(config)
    return config
