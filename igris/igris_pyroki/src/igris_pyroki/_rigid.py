"""Dependency-light rigid-transform primitives for domain modules."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from igris_pyroki.geometry import Pose


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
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


def quaternion_conjugate(value: np.ndarray) -> np.ndarray:
    return np.asarray([value[0], -value[1], -value[2], -value[3]], dtype=np.float64)


def rotate_vector(wxyz: np.ndarray, vector: Sequence[float]) -> np.ndarray:
    raw = np.asarray(vector, dtype=np.float64)
    if raw.shape != (3,) or not np.isfinite(raw).all():
        raise ValueError("vector must contain three finite values")
    pure = np.asarray([0.0, *raw], dtype=np.float64)
    return quaternion_multiply(
        quaternion_multiply(wxyz, pure), quaternion_conjugate(wxyz)
    )[1:]


def compose_pose(parent: Pose, child: Pose) -> Pose:
    """Compose ``world_T_parent`` with ``parent_T_child``."""

    if not isinstance(parent, Pose) or not isinstance(child, Pose):
        raise ValueError("parent and child must be Pose values")
    return Pose(
        parent.position + rotate_vector(parent.wxyz, child.position),
        quaternion_multiply(parent.wxyz, child.wxyz),
    )


def inverse_pose(value: Pose) -> Pose:
    if not isinstance(value, Pose):
        raise ValueError("value must be a Pose")
    inverse_rotation = quaternion_conjugate(value.wxyz)
    return Pose(
        -rotate_vector(inverse_rotation, value.position),
        inverse_rotation,
    )


def relative_pose(parent: Pose, child: Pose) -> Pose:
    if not isinstance(parent, Pose) or not isinstance(child, Pose):
        raise ValueError("parent and child must be Pose values")
    return compose_pose(inverse_pose(parent), child)


def quaternion_angle(left: np.ndarray, right: np.ndarray) -> float:
    """Shortest unsigned angular distance between unit quaternions."""

    dot = float(np.clip(abs(np.dot(left, right)), 0.0, 1.0))
    return 2.0 * float(np.arccos(dot))


def slerp_wxyz(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-path normalized quaternion interpolation."""

    amount = float(alpha)
    if not math.isfinite(amount) or not 0.0 <= amount <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    for label, value in (("left", first), ("right", second)):
        if value.shape != (4,) or not np.isfinite(value).all():
            raise ValueError(f"{label} must contain four finite values")
        norm = float(np.linalg.norm(value))
        if norm < 1e-12:
            raise ValueError(f"{label} has zero norm")
        if label == "left":
            first = value / norm
        else:
            second = value / norm
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        result = first + amount * (second - first)
        return result / np.linalg.norm(result)
    angle = math.acos(dot)
    sin_angle = math.sin(angle)
    return (
        math.sin((1.0 - amount) * angle) / sin_angle * first
        + math.sin(amount * angle) / sin_angle * second
    )
