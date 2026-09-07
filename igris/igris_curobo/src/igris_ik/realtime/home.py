"""Read-only SDK GUI Home detection and measured-neutral capture."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np

from igris_ik.configuration import RobotConfiguration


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


def _timestamp(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


@dataclass(frozen=True)
class LowStateSnapshot:
    """One measured 31-axis LowState sample with an optional IMU reading."""

    q_joint: np.ndarray
    received_at_s: float
    imu_wxyz: np.ndarray | None = None
    imu_rpy: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "q_joint", _finite_vector(self.q_joint, 31, "q_joint"))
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


SDK_GUI_HOME_Q = np.zeros(31, dtype=np.float64)
SDK_GUI_HOME_Q[16] = 0.4
SDK_GUI_HOME_Q[23] = -0.4
SDK_GUI_HOME_Q.setflags(write=False)


class HomeState(str, Enum):
    NOT_HOME = "NOT_HOME"
    HOME_MOVING = "HOME_MOVING"
    HOME_READY = "HOME_READY"
    ROBOT_NEUTRAL_CAPTURED = "ROBOT_NEUTRAL_CAPTURED"


@dataclass(frozen=True)
class HomeDetectorConfig:
    position_tolerance_rad: float = 0.05
    max_velocity_rad_s: float = 0.02
    settle_duration_s: float = 1.0
    capture_duration_s: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "position_tolerance_rad",
            "max_velocity_rad_s",
            "settle_duration_s",
            "capture_duration_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class HomeStatus:
    state: HomeState
    max_position_error_rad: float | None
    max_velocity_rad_s: float | None
    stable_duration_s: float
    sample_count: int
    neutral: RobotConfiguration | None


class RobotHomeDetector:
    """Recognize stable SDK GUI Home from position-only LowState samples."""

    def __init__(self, config: HomeDetectorConfig | None = None) -> None:
        self.config = config or HomeDetectorConfig()
        self._samples: list[LowStateSnapshot] = []
        self._stable_since_s: float | None = None
        self._state = HomeState.NOT_HOME
        self._max_position_error_rad: float | None = None
        self._max_velocity_rad_s: float | None = None
        self._neutral: RobotConfiguration | None = None

    def observe(self, state: LowStateSnapshot) -> HomeStatus:
        if not isinstance(state, LowStateSnapshot):
            raise ValueError("state must be a LowStateSnapshot")
        if self._samples and state.received_at_s <= self._samples[-1].received_at_s:
            raise ValueError("LowState timestamps must increase")

        position_error = float(np.max(np.abs(state.q_joint - SDK_GUI_HOME_Q)))
        if self._samples:
            previous = self._samples[-1]
            elapsed_s = state.received_at_s - previous.received_at_s
            velocity = float(
                np.max(np.abs((state.q_joint - previous.q_joint) / elapsed_s))
            )
        else:
            velocity = 0.0

        self._samples.append(state)
        self._trim_samples(state.received_at_s)
        self._max_position_error_rad = position_error
        self._max_velocity_rad_s = velocity

        at_home = position_error <= self.config.position_tolerance_rad
        stable = velocity <= self.config.max_velocity_rad_s
        if not at_home:
            self._invalidate(HomeState.NOT_HOME)
        elif not stable:
            self._invalidate(HomeState.HOME_MOVING)
        else:
            if self._stable_since_s is None:
                self._stable_since_s = state.received_at_s
            required_s = max(
                self.config.settle_duration_s,
                self.config.capture_duration_s,
            )
            if self._state is HomeState.ROBOT_NEUTRAL_CAPTURED:
                pass
            elif state.received_at_s - self._stable_since_s >= required_s:
                self._state = HomeState.HOME_READY
            else:
                self._state = HomeState.HOME_MOVING
        return self.status()

    def _invalidate(self, state: HomeState) -> None:
        self._stable_since_s = None
        self._neutral = None
        self._state = state

    def _trim_samples(self, now_s: float) -> None:
        keep_after_s = now_s - max(
            self.config.settle_duration_s,
            self.config.capture_duration_s,
        )
        first_kept = 0
        while (
            first_kept < len(self._samples) - 1
            and self._samples[first_kept].received_at_s < keep_after_s
        ):
            first_kept += 1
        if first_kept:
            del self._samples[:first_kept]

    def capture(self) -> RobotConfiguration:
        if self._state is not HomeState.HOME_READY:
            raise RuntimeError("robot Home is not stable")
        latest_s = self._samples[-1].received_at_s
        cutoff_s = latest_s - self.config.capture_duration_s
        window = [
            sample for sample in self._samples if sample.received_at_s >= cutoff_s
        ]
        if not window or window[0].received_at_s > cutoff_s + 1.0e-9:
            raise RuntimeError("robot Home capture window is incomplete")
        q_mean = np.mean(np.stack([sample.q_joint for sample in window]), axis=0)
        self._neutral = RobotConfiguration.from_sdk(q_mean)
        self._state = HomeState.ROBOT_NEUTRAL_CAPTURED
        return self._neutral

    def status(self) -> HomeStatus:
        if self._samples and self._stable_since_s is not None:
            stable_duration_s = max(
                0.0,
                self._samples[-1].received_at_s - self._stable_since_s,
            )
        else:
            stable_duration_s = 0.0
        return HomeStatus(
            state=self._state,
            max_position_error_rad=self._max_position_error_rad,
            max_velocity_rad_s=self._max_velocity_rad_s,
            stable_duration_s=stable_duration_s,
            sample_count=len(self._samples),
            neutral=self._neutral,
        )
