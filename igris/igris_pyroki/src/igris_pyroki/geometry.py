"""Immutable pelvis-frame hand pose values and explicit pose deltas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _vector(values: Sequence[float], size: int, label: str) -> np.ndarray:
    try:
        result = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {size} finite values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite values")
    result.setflags(write=False)
    return result


def _unit_quaternion(values: Sequence[float], label: str) -> np.ndarray:
    quaternion = _vector(values, 4, label).copy()
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        raise ValueError(f"{label} has zero norm")
    quaternion /= norm
    quaternion.setflags(write=False)
    return quaternion


def _quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class Pose:
    """Absolute hand-root transform in the pelvis/base frame."""

    position: np.ndarray
    wxyz: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _vector(self.position, 3, "position"))
        object.__setattr__(self, "wxyz", _unit_quaternion(self.wxyz, "wxyz"))

    def translated(self, delta: Sequence[float]) -> "Pose":
        return Pose(self.position + _vector(delta, 3, "translation"), self.wxyz)


@dataclass(frozen=True)
class PoseDelta:
    """Pelvis-frame translation and relative orientation change."""

    position: np.ndarray
    wxyz: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _vector(self.position, 3, "position"))
        object.__setattr__(self, "wxyz", _unit_quaternion(self.wxyz, "wxyz"))

    @classmethod
    def identity(cls) -> "PoseDelta":
        return cls(np.zeros(3), np.asarray([1.0, 0.0, 0.0, 0.0]))

    def apply(self, pose: Pose) -> Pose:
        if not isinstance(pose, Pose):
            raise ValueError("pose must be a Pose")
        return Pose(
            pose.position + self.position,
            _quaternion_multiply(self.wxyz, pose.wxyz),
        )


@dataclass(frozen=True)
class HandPoses:
    left: Pose
    right: Pose

    def __post_init__(self) -> None:
        if not isinstance(self.left, Pose) or not isinstance(self.right, Pose):
            raise ValueError("left and right must be Pose values")


@dataclass(frozen=True)
class UpperBodyPoses:
    """Torso and hand-root transforms expressed in the pelvis frame."""

    torso: Pose
    left: Pose
    right: Pose

    def __post_init__(self) -> None:
        if not all(isinstance(value, Pose) for value in (self.torso, self.left, self.right)):
            raise ValueError("torso, left, and right must be Pose values")
