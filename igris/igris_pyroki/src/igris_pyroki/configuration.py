"""Immutable 31-axis robot configuration in authoritative SDK order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from igris_pyroki.constants import (
    LEFT_ARM_SDK_INDICES,
    RIGHT_ARM_SDK_INDICES,
    URDF_JOINT_NAMES,
)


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


@dataclass(frozen=True)
class RobotConfiguration:
    """Owned, read-only IGRIS-C joint positions in 31-axis SDK order."""

    q_sdk: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "q_sdk", _finite_vector(self.q_sdk, 31, "q_sdk"))

    @classmethod
    def from_sdk(cls, values: Sequence[float]) -> "RobotConfiguration":
        return cls(values)

    @classmethod
    def from_dict(cls, values: Mapping[str, float]) -> "RobotConfiguration":
        if not isinstance(values, Mapping):
            raise ValueError("named configuration must be a mapping")
        actual = set(values)
        expected = set(URDF_JOINT_NAMES)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(f"joint mismatch: missing={missing}, extra={extra}")
        if any(isinstance(values[name], (bool, np.bool_)) for name in URDF_JOINT_NAMES):
            raise ValueError("named configuration values must be finite real values")
        return cls([values[name] for name in URDF_JOINT_NAMES])

    @classmethod
    def default(cls) -> "RobotConfiguration":
        from igris_pyroki.assets import load_default_pose

        return load_default_pose()

    @property
    def left_arm_q(self) -> np.ndarray:
        result = self.q_sdk[LEFT_ARM_SDK_INDICES].copy()
        result.setflags(write=False)
        return result

    @property
    def right_arm_q(self) -> np.ndarray:
        result = self.q_sdk[RIGHT_ARM_SDK_INDICES].copy()
        result.setflags(write=False)
        return result

    def to_dict(self) -> dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(URDF_JOINT_NAMES, self.q_sdk, strict=True)
        }
