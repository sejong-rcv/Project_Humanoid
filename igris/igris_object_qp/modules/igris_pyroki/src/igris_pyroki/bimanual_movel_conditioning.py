"""Timestamp-aware SE(3) target deadband and smoothing for bimanual MoveL.

Inputs and outputs use caller-selected coordinates and ``wxyz`` quaternions.
This module performs no frame conversion.  Deadbands decide when the retained
goal changes; exponential smoothing continues toward that goal, preventing a
deadband-sized permanent following bias.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


def _vector(value: object, size: int, name: str) -> np.ndarray:
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain {size} finite values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return result


def _unit_quaternion(value: object, name: str) -> np.ndarray:
    quaternion = _vector(value, 4, name)
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1.0e-12:
        raise ValueError(f"{name} must have nonzero norm")
    return quaternion / norm


def _readonly(value: np.ndarray) -> np.ndarray:
    value.setflags(write=False)
    return value


def _align_hemisphere(quaternion: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return -quaternion if float(quaternion @ reference) < 0.0 else quaternion


def _angular_distance(left: np.ndarray, right: np.ndarray) -> float:
    dot = float(np.clip(abs(left @ right), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def _slerp(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    right = _align_hemisphere(right, left)
    dot = float(np.clip(left @ right, -1.0, 1.0))
    if dot > 0.9995:
        blended = left + fraction * (right - left)
        return blended / np.linalg.norm(blended)
    angle = math.acos(dot)
    sine = math.sin(angle)
    blended = (
        math.sin((1.0 - fraction) * angle) / sine * left
        + math.sin(fraction * angle) / sine * right
    )
    return blended / np.linalg.norm(blended)


@dataclass(frozen=True)
class SE3Target:
    """A frame-agnostic translation and normalized ``wxyz`` quaternion."""

    translation: np.ndarray
    wxyz: np.ndarray

    def __post_init__(self) -> None:
        translation = _vector(self.translation, 3, "translation")
        quaternion = _unit_quaternion(self.wxyz, "wxyz")
        object.__setattr__(self, "translation", _readonly(translation))
        object.__setattr__(self, "wxyz", _readonly(quaternion))


@dataclass(frozen=True)
class SE3TargetConditionerConfig:
    translation_deadband: float = 5.0e-4
    rotation_deadband_rad: float = math.radians(0.25)
    smoothing_time_constant_s: float = 0.08

    def __post_init__(self) -> None:
        for name in (
            "translation_deadband",
            "rotation_deadband_rad",
            "smoothing_time_constant_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.translation_deadband < 0.0 or self.rotation_deadband_rad < 0.0:
            raise ValueError("deadbands must be non-negative")
        if self.smoothing_time_constant_s <= 0.0:
            raise ValueError("smoothing_time_constant_s must be positive")


class SE3TargetConditioner:
    """Stateful deadband and first-order smoothing driven by sample timestamps."""

    def __init__(self, config: SE3TargetConditionerConfig | None = None) -> None:
        self.config = SE3TargetConditionerConfig() if config is None else config
        if not isinstance(self.config, SE3TargetConditionerConfig):
            raise ValueError("config must be SE3TargetConditionerConfig")
        self._goal: SE3Target | None = None
        self._output: SE3Target | None = None
        self._last_timestamp_s: float | None = None
        self.last_dt_s: float | None = None

    @property
    def initialized(self) -> bool:
        return self._output is not None

    @property
    def goal(self) -> SE3Target | None:
        return self._goal

    @property
    def output(self) -> SE3Target | None:
        return self._output

    def reset(self) -> None:
        self._goal = None
        self._output = None
        self._last_timestamp_s = None
        self.last_dt_s = None

    def update(self, target: SE3Target, *, timestamp_s: float) -> SE3Target:
        """Condition one target; timestamps must be finite and strictly increasing."""

        if not isinstance(target, SE3Target):
            raise ValueError("target must be an SE3Target")
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        if self._last_timestamp_s is None:
            self._goal = target
            self._output = target
            self._last_timestamp_s = timestamp
            self.last_dt_s = None
            return target
        if timestamp <= self._last_timestamp_s:
            raise ValueError("timestamp_s must be strictly increasing")

        assert self._goal is not None and self._output is not None
        dt_s = timestamp - self._last_timestamp_s
        incoming_quaternion = _align_hemisphere(target.wxyz, self._goal.wxyz)
        translation_goal = self._goal.translation
        if (
            np.linalg.norm(target.translation - self._goal.translation)
            > self.config.translation_deadband
        ):
            translation_goal = target.translation
        quaternion_goal = self._goal.wxyz
        if (
            _angular_distance(incoming_quaternion, self._goal.wxyz)
            > self.config.rotation_deadband_rad
        ):
            quaternion_goal = incoming_quaternion
        self._goal = SE3Target(translation_goal, quaternion_goal)

        fraction = -math.expm1(-dt_s / self.config.smoothing_time_constant_s)
        translation = self._output.translation + fraction * (
            self._goal.translation - self._output.translation
        )
        quaternion = _slerp(self._output.wxyz, self._goal.wxyz, fraction)
        self._output = SE3Target(translation, quaternion)
        self._last_timestamp_s = timestamp
        self.last_dt_s = dt_s
        return self._output


__all__ = [
    "SE3Target",
    "SE3TargetConditioner",
    "SE3TargetConditionerConfig",
]
