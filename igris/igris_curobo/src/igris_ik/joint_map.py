"""Validated name-based conversion between SDK and cuRobo active joint orders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from igris_ik.constants import URDF_JOINT_NAMES


def _finite_vector(values: Sequence[float], size: int, label: str) -> np.ndarray:
    try:
        result = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {size} finite values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite values")
    return result


@dataclass(frozen=True)
class ActiveJointMap:
    """SDK 31-axis <-> an arbitrary subset of URDF joints (cuRobo active joints)."""

    active_names: tuple[str, ...]
    sdk_indices: np.ndarray

    @classmethod
    def from_names(cls, active_names: Sequence[str]) -> "ActiveJointMap":
        names = tuple(str(name) for name in active_names)
        if len(names) != len(set(names)):
            raise ValueError("active joint names contain duplicates")
        unknown = [name for name in names if name not in URDF_JOINT_NAMES]
        if unknown:
            raise ValueError(f"unknown joints: {unknown}")
        indices = np.asarray([URDF_JOINT_NAMES.index(name) for name in names], dtype=np.int32)
        indices.setflags(write=False)
        return cls(names, indices)

    def sdk_to_active(self, q_sdk: Sequence[float]) -> np.ndarray:
        return _finite_vector(q_sdk, 31, "SDK configuration")[self.sdk_indices].copy()

    def active_to_sdk(self, q_active: Sequence[float], base_sdk: Sequence[float]) -> np.ndarray:
        result = _finite_vector(base_sdk, 31, "base SDK configuration").copy()
        result[self.sdk_indices] = _finite_vector(
            q_active, len(self.active_names), "active configuration"
        )
        return result
