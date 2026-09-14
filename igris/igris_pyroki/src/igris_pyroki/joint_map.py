"""Validated name-based conversion between SDK and PyRoki joint orders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from igris_pyroki.assets import DEFAULT_HAND_Q, HAND_JOINT_NAMES
from igris_pyroki.constants import ARM_SDK_INDICES, SDK_JOINT_NAMES, URDF_JOINT_NAMES


SDK_TO_URDF_NAME = dict(zip(SDK_JOINT_NAMES, URDF_JOINT_NAMES, strict=True))


def _finite_vector(values: Sequence[float], size: int, label: str) -> np.ndarray:
    try:
        result = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {size} finite values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite values")
    return result


@dataclass(frozen=True)
class IgrisJointMap:
    pyroki_joint_names: tuple[str, ...]
    sdk_to_pyroki_indices: np.ndarray
    hand_to_pyroki_indices: np.ndarray

    @classmethod
    def from_pyroki_names(cls, names: Sequence[str]) -> "IgrisJointMap":
        names = tuple(str(name) for name in names)
        if len(names) != len(set(names)):
            raise ValueError("PyRoki joint order contains duplicate names")
        expected = set(URDF_JOINT_NAMES) | set(HAND_JOINT_NAMES)
        actual = set(names)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(f"PyRoki joint mismatch: missing={missing}, extra={extra}")
        sdk_indices = np.asarray(
            [names.index(SDK_TO_URDF_NAME[name]) for name in SDK_JOINT_NAMES],
            dtype=np.int32,
        )
        hand_indices = np.asarray(
            [names.index(name) for name in HAND_JOINT_NAMES], dtype=np.int32
        )
        sdk_indices.setflags(write=False)
        hand_indices.setflags(write=False)
        return cls(names, sdk_indices, hand_indices)

    def sdk_to_pyroki(
        self,
        q_sdk: Sequence[float],
        hand_q: Sequence[float] | None = None,
    ) -> np.ndarray:
        body = _finite_vector(q_sdk, 31, "SDK configuration")
        hands = (
            _finite_vector(DEFAULT_HAND_Q, 8, "default hand configuration")
            if hand_q is None
            else _finite_vector(hand_q, 8, "hand configuration")
        )
        result = np.zeros(len(self.pyroki_joint_names), dtype=np.float64)
        result[self.sdk_to_pyroki_indices] = body
        result[self.hand_to_pyroki_indices] = hands
        return result

    def pyroki_to_sdk(
        self,
        q_pyroki: Sequence[float],
        *,
        fixed_sdk: Sequence[float],
    ) -> np.ndarray:
        pyroki = _finite_vector(
            q_pyroki, len(self.pyroki_joint_names), "PyRoki configuration"
        )
        result = _finite_vector(fixed_sdk, 31, "fixed SDK configuration").copy()
        body = pyroki[self.sdk_to_pyroki_indices]
        result[ARM_SDK_INDICES] = body[ARM_SDK_INDICES]
        return result
