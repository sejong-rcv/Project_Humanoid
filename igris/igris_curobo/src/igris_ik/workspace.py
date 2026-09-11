"""Conservative pelvis-frame workspace for fixed-waist bimanual IK."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
from igris_ik._rigid import rotate_vector

from igris_ik.assets import hand_tool_transforms
from igris_ik.geometry import Pose


def _vector3(values: Sequence[float], label: str) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain three finite values")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ArmWorkspace:
    shoulder_xyz_m: np.ndarray
    lower_xyz_m: np.ndarray
    upper_xyz_m: np.ndarray
    min_radius_m: float
    max_radius_m: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "shoulder_xyz_m", _vector3(self.shoulder_xyz_m, "shoulder_xyz_m")
        )
        object.__setattr__(self, "lower_xyz_m", _vector3(self.lower_xyz_m, "lower_xyz_m"))
        object.__setattr__(self, "upper_xyz_m", _vector3(self.upper_xyz_m, "upper_xyz_m"))
        if np.any(self.lower_xyz_m >= self.upper_xyz_m):
            raise ValueError("workspace lower bounds must be below upper bounds")
        if not 0.0 <= self.min_radius_m < self.max_radius_m:
            raise ValueError("workspace radii must satisfy 0 <= min < max")


@dataclass(frozen=True)
class WorkspaceResult:
    accepted: bool
    reasons: tuple[str, ...]
    left_radius_m: float
    right_radius_m: float


class FixedWaistWorkspace:
    """Shoulder radial shells intersected with pelvis-frame axis bounds."""

    def __init__(self, left: ArmWorkspace, right: ArmWorkspace) -> None:
        self.sides: Mapping[str, ArmWorkspace] = MappingProxyType(
            {"left": left, "right": right}
        )
        self._wrist_offsets = [-t[:3, :3].T @ t[:3, 3] for t in hand_tool_transforms()]

    @classmethod
    def igris_default(cls) -> "FixedWaistWorkspace":
        return cls(
            left=ArmWorkspace(
                shoulder_xyz_m=(-0.0472, 0.1700, 0.3331),
                lower_xyz_m=(-0.58, -0.08, -0.48),
                upper_xyz_m=(0.68, 0.78, 0.78),
                min_radius_m=0.14,
                max_radius_m=0.52,
            ),
            right=ArmWorkspace(
                shoulder_xyz_m=(-0.0457, -0.1720, 0.3319),
                lower_xyz_m=(-0.58, -0.78, -0.48),
                upper_xyz_m=(0.68, 0.08, 0.78),
                min_radius_m=0.14,
                max_radius_m=0.52,
            ),
        )

    @staticmethod
    def _check_side(
        side: str, target: Pose, config: ArmWorkspace
    ) -> tuple[list[str], float]:
        if not isinstance(target, Pose):
            raise ValueError(f"{side} target must be a Pose")
        reasons: list[str] = []
        radius = float(np.linalg.norm(target.position - config.shoulder_xyz_m))
        if radius < config.min_radius_m:
            reasons.append(f"{side}_workspace_min_radius")
        if radius > config.max_radius_m:
            reasons.append(f"{side}_workspace_max_radius")
        for axis, value, lower, upper in zip(
            "xyz", target.position, config.lower_xyz_m, config.upper_xyz_m, strict=True
        ):
            if value < lower:
                reasons.append(f"{side}_workspace_{axis}_min")
            if value > upper:
                reasons.append(f"{side}_workspace_{axis}_max")
        return reasons, radius

    def check(self, left: Pose, right: Pose) -> WorkspaceResult:
        # The calibrated bounds describe wrist origins, while callers supply EE poses.
        left, right = [p.translated(rotate_vector(p.wxyz, offset))
                       for p, offset in zip((left, right), self._wrist_offsets)]
        left_reasons, left_radius = self._check_side("left", left, self.sides["left"])
        right_reasons, right_radius = self._check_side("right", right, self.sides["right"])
        reasons = tuple(left_reasons + right_reasons)
        return WorkspaceResult(not reasons, reasons, left_radius, right_radius)

    def summary(self) -> dict[str, dict[str, float | tuple[float, ...]]]:
        return {
            side: {
                "shoulder_xyz_m": tuple(float(v) for v in config.shoulder_xyz_m),
                "lower_xyz_m": tuple(float(v) for v in config.lower_xyz_m),
                "upper_xyz_m": tuple(float(v) for v in config.upper_xyz_m),
                "min_radius_m": config.min_radius_m,
                "max_radius_m": config.max_radius_m,
            }
            for side, config in self.sides.items()
        }
