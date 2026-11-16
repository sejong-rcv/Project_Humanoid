"""SDK-neutral immutable records for guarded IGRIS-C control."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np

from .joints import JOINT_COUNT


def _finite_vector(values: Sequence[float], size: int, label: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind == "b":
        raise ValueError(f"{label} must contain {size} finite real values")
    try:
        result = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {size} finite real values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite real values")
    result.setflags(write=False)
    return result


def _kinematic_modes(values: Sequence[int]) -> np.ndarray:
    raw = np.asarray(values)
    if raw.shape != (5,) or raw.dtype.kind == "b":
        raise ValueError("kinematic_modes must contain five MS/PJS values")
    try:
        numeric = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("kinematic_modes must contain five MS/PJS values") from exc
    if not np.isfinite(numeric).all() or not np.isin(numeric, (0.0, 1.0)).all():
        raise ValueError("kinematic_modes must contain five MS/PJS values")
    result = numeric.astype(np.uint8)
    result.setflags(write=False)
    return result


def _timestamp(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


def _count(value: int, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be a non-negative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return result


class ControlState(str, Enum):
    MONITOR = "MONITOR"
    CAPTURED = "CAPTURED"
    READY = "READY"
    ACTIVE = "ACTIVE"
    RELEASED = "RELEASED"
    FAULT_LOCKED = "FAULT_LOCKED"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class LowCmdSnapshot:
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    kinematic_modes: np.ndarray
    received_at_s: float
    sequence: int

    def __post_init__(self) -> None:
        for name in ("q", "dq", "tau", "kp", "kd"):
            object.__setattr__(
                self, name, _finite_vector(getattr(self, name), JOINT_COUNT, name)
            )
        object.__setattr__(self, "kinematic_modes", _kinematic_modes(self.kinematic_modes))
        object.__setattr__(self, "received_at_s", _timestamp(self.received_at_s, "received_at_s"))
        object.__setattr__(self, "sequence", _count(self.sequence, "sequence"))


@dataclass(frozen=True)
class LowStateSnapshot:
    q_joint: np.ndarray
    received_at_s: float
    imu_wxyz: np.ndarray | None = None
    imu_rpy: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "q_joint", _finite_vector(self.q_joint, JOINT_COUNT, "q_joint")
        )
        object.__setattr__(self, "received_at_s", _timestamp(self.received_at_s, "received_at_s"))
        if self.imu_wxyz is not None:
            quaternion = _finite_vector(self.imu_wxyz, 4, "imu_wxyz")
            norm = float(np.linalg.norm(quaternion))
            if norm <= 1.0e-12:
                raise ValueError("imu_wxyz must have non-zero norm")
            quaternion = np.array(quaternion / norm, dtype=np.float64, copy=True)
            quaternion.setflags(write=False)
            object.__setattr__(self, "imu_wxyz", quaternion)
        if self.imu_rpy is not None:
            object.__setattr__(self, "imu_rpy", _finite_vector(self.imu_rpy, 3, "imu_rpy"))


@dataclass(frozen=True)
class CommandFrame:
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    kp: np.ndarray
    kd: np.ndarray

    def __post_init__(self) -> None:
        for name in ("q", "dq", "tau", "kp", "kd"):
            object.__setattr__(
                self, name, _finite_vector(getattr(self, name), JOINT_COUNT, name)
            )


@dataclass(frozen=True)
class RobotControlConfig:
    source_quiet_period_s: float = 0.25
    publisher_warmup_s: float = 5.0
    lowstate_timeout_s: float = 0.10
    stream_echo_timeout_s: float = 0.10
    native_command_timeout_s: float = 0.25
    arm_velocity_limit_rad_s: float = 0.50
    smoothing_seconds: float = 0.0
    capture_position_tolerance_rad: float = 0.20
    capture_feedforward_tolerance: float = 1.0e-6
    fixed_axis_tracking_error_limit_rad: float = 0.15
    arm_tracking_error_limit_rad: float = 0.35
    max_deadline_miss_delta: int = 10
    deadline_miss_window_s: float = 1.0
    guard_mode: str = "strict"
    research_abort_multiplier: float = 2.0
    safe_set_coefficient: float = 0.95
    boundary_policy: str = "reject"

    def __post_init__(self) -> None:
        if self.guard_mode not in {"strict", "research"}:
            raise ValueError("guard_mode must be 'strict' or 'research'")
        multiplier = float(self.research_abort_multiplier)
        if not math.isfinite(multiplier) or multiplier < 1.0:
            raise ValueError(
                "research_abort_multiplier must be a finite number >= 1"
            )
        object.__setattr__(self, "research_abort_multiplier", multiplier)
        coefficient = float(self.safe_set_coefficient)
        if not math.isfinite(coefficient) or not 0.0 < coefficient <= 1.0:
            raise ValueError(
                "safe_set_coefficient must be a finite number in (0, 1]"
            )
        object.__setattr__(self, "safe_set_coefficient", coefficient)
        if (
            not isinstance(self.boundary_policy, str)
            or self.boundary_policy not in {"reject", "truncate"}
        ):
            raise ValueError("boundary_policy must be 'reject' or 'truncate'")
        for name in (
            "source_quiet_period_s",
            "lowstate_timeout_s",
            "stream_echo_timeout_s",
            "native_command_timeout_s",
            "arm_velocity_limit_rad_s",
            "capture_position_tolerance_rad",
            "fixed_axis_tracking_error_limit_rad",
            "arm_tracking_error_limit_rad",
            "deadline_miss_window_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        for name in (
            "publisher_warmup_s",
            "smoothing_seconds",
            "capture_feedforward_tolerance",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if self.smoothing_seconds != 0.0:
            raise ValueError("smoothing_seconds must be zero to preserve frozen-axis dq")
        object.__setattr__(
            self,
            "max_deadline_miss_delta",
            _count(self.max_deadline_miss_delta, "max_deadline_miss_delta"),
        )


@dataclass(frozen=True)
class SessionStatus:
    state: ControlState
    blockers: tuple[str, ...]
    fault_reason: str | None
    lowcmd_age_s: float | None
    lowstate_age_s: float | None
    publish_count: int
    deadline_miss_count: int
    recent_deadline_miss_count: int = 0
    publish_rate_hz: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, ControlState):
            raise ValueError("state must be a ControlState")
        blockers = tuple(str(value) for value in self.blockers)
        if any(not value for value in blockers):
            raise ValueError("blockers must be non-empty strings")
        object.__setattr__(self, "blockers", blockers)
        if self.fault_reason is not None and not str(self.fault_reason):
            raise ValueError("fault_reason must be None or a non-empty string")
        for name in ("lowcmd_age_s", "lowstate_age_s"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _timestamp(value, name))
        object.__setattr__(self, "publish_count", _count(self.publish_count, "publish_count"))
        object.__setattr__(
            self,
            "deadline_miss_count",
            _count(self.deadline_miss_count, "deadline_miss_count"),
        )
        object.__setattr__(
            self,
            "recent_deadline_miss_count",
            _count(self.recent_deadline_miss_count, "recent_deadline_miss_count"),
        )
        if self.publish_rate_hz is not None:
            rate = float(self.publish_rate_hz)
            if not math.isfinite(rate) or rate < 0.0:
                raise ValueError("publish_rate_hz must be finite and non-negative")
            object.__setattr__(self, "publish_rate_hz", rate)


__all__ = [
    "CommandFrame",
    "ControlState",
    "LowCmdSnapshot",
    "LowStateSnapshot",
    "RobotControlConfig",
    "SessionStatus",
]
