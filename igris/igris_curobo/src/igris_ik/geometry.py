"""Immutable poses; coordinates use the selected solver's base_link."""

from __future__ import annotations

from dataclasses import dataclass
import math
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


def multiply_wxyz(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    """Quaternion product ``left * right``, both wxyz."""
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ]
    )


def conjugate_wxyz(wxyz: Sequence[float]) -> np.ndarray:
    """Inverse rotation of a unit quaternion."""
    w, x, y, z = wxyz
    return np.asarray([w, -x, -y, -z])


@dataclass(frozen=True)
class Pose:
    """Absolute rigid transform in the caller's explicitly selected reference frame."""

    position: np.ndarray
    wxyz: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _vector(self.position, 3, "position"))
        object.__setattr__(self, "wxyz", _unit_quaternion(self.wxyz, "wxyz"))

    def translated(self, delta: Sequence[float]) -> "Pose":
        return Pose(self.position + _vector(delta, 3, "translation"), self.wxyz)


@dataclass(frozen=True)
class UpperBodyTargets:
    """URDF end_effector_left/right poses in the selected solver's base frame.

    TorsoArmIK uses torso coordinates and needs only left/right; head/torso are ignored.
    The legacy UpperBodyIK uses pelvis coordinates and a third keypoint as below.

    Which of the two the solver reads is :attr:`IKConfig.third_keypoint`. In the default
    ``"torso"`` mode only the torso *orientation* is a goal, ``head`` is ignored, and a
    missing ``torso`` falls back to the orientation of ``head`` turned back by the fixed
    neck-lock rotation (the neck is locked there, so the two frames are one rigid body).
    ``torso_yaw`` is the older yaw-only hint and applies to ``"head"`` mode alone.
    """

    left: Pose
    right: Pose
    head: Pose | None = None
    torso: Pose | None = None
    torso_yaw: float | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(value, Pose) for value in (self.left, self.right)):
            raise ValueError("left and right must be Pose values")
        for name in ("head", "torso"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Pose):
                raise ValueError(f"{name} must be a Pose value or None")
        if self.torso_yaw is not None:
            value = float(self.torso_yaw)
            if not math.isfinite(value):
                raise ValueError("torso_yaw must be finite")
            object.__setattr__(self, "torso_yaw", value)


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
            multiply_wxyz(self.wxyz, pose.wxyz),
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
    """Torso and end-effector transforms expressed in the pelvis frame."""

    torso: Pose
    left: Pose
    right: Pose

    def __post_init__(self) -> None:
        if not all(isinstance(value, Pose) for value in (self.torso, self.left, self.right)):
            raise ValueError("torso, left, and right must be Pose values")
