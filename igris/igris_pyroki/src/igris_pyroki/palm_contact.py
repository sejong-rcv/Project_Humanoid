"""Robot wrist, palm-contact, and box grasp-site geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.realtime.transforms import (
    compose_pose,
    inverse_pose,
    quaternion_angle,
)


@dataclass(frozen=True)
class PalmContactConfig:
    """Fixed wrist contacts and object-relative nominal grasp sites."""

    wrist_palms: HandPoses
    object_grasp_sites: HandPoses

    def __post_init__(self) -> None:
        if not isinstance(self.wrist_palms, HandPoses):
            raise ValueError("wrist_palms must be a HandPoses value")
        if not isinstance(self.object_grasp_sites, HandPoses):
            raise ValueError("object_grasp_sites must be a HandPoses value")

    @classmethod
    def for_box(
        cls,
        dimensions_m: Sequence[float],
        *,
        wrist_palms: HandPoses | None = None,
    ) -> "PalmContactConfig":
        try:
            dimensions = np.asarray(dimensions_m, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "dimensions_m must contain three finite values"
            ) from exc
        if dimensions.shape != (3,) or not np.isfinite(dimensions).all():
            raise ValueError("dimensions_m must contain three finite values")
        if np.any(dimensions <= 0.0):
            raise ValueError("dimensions_m values must be positive")
        identity = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        contacts = wrist_palms or HandPoses(identity, identity)
        if not isinstance(contacts, HandPoses):
            raise ValueError("wrist_palms must be a HandPoses value")
        half_y = float(dimensions[1] / 2.0)
        half_angle = math.pi / 4.0
        grasp_sites = HandPoses(
            Pose(
                [0.0, half_y, 0.0],
                [math.cos(half_angle), 0.0, 0.0, -math.sin(half_angle)],
            ),
            Pose(
                [0.0, -half_y, 0.0],
                [math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)],
            ),
        )
        return cls(contacts, grasp_sites)


@dataclass(frozen=True)
class PalmResidual:
    position_m: float
    orientation_rad: float

    def __post_init__(self) -> None:
        for name in ("position_m", "orientation_rad"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class BimanualPalmResiduals:
    left: PalmResidual
    right: PalmResidual

    def __post_init__(self) -> None:
        if not isinstance(self.left, PalmResidual) or not isinstance(
            self.right, PalmResidual
        ):
            raise ValueError("left and right must be PalmResidual values")

    @property
    def max_position_m(self) -> float:
        return max(self.left.position_m, self.right.position_m)

    @property
    def max_orientation_rad(self) -> float:
        return max(self.left.orientation_rad, self.right.orientation_rad)


class PalmContactModel:
    """Convert wrist FK to physical palm frames and nominal box contacts."""

    def __init__(self, config: PalmContactConfig) -> None:
        if not isinstance(config, PalmContactConfig):
            raise ValueError("config must be a PalmContactConfig")
        self.config = config

    def palms_from_wrists(self, wrists: HandPoses) -> HandPoses:
        if not isinstance(wrists, HandPoses):
            raise ValueError("wrists must be a HandPoses value")
        return HandPoses(
            compose_pose(wrists.left, self.config.wrist_palms.left),
            compose_pose(wrists.right, self.config.wrist_palms.right),
        )

    def wrists_from_palms(self, palms: HandPoses) -> HandPoses:
        if not isinstance(palms, HandPoses):
            raise ValueError("palms must be a HandPoses value")
        return HandPoses(
            compose_pose(palms.left, inverse_pose(self.config.wrist_palms.left)),
            compose_pose(palms.right, inverse_pose(self.config.wrist_palms.right)),
        )

    def grasp_palms(self, world_object: Pose) -> HandPoses:
        if not isinstance(world_object, Pose):
            raise ValueError("world_object must be a Pose")
        return HandPoses(
            compose_pose(world_object, self.config.object_grasp_sites.left),
            compose_pose(world_object, self.config.object_grasp_sites.right),
        )

    def residuals(
        self, actual_palms: HandPoses, world_object: Pose
    ) -> BimanualPalmResiduals:
        if not isinstance(actual_palms, HandPoses):
            raise ValueError("actual_palms must be a HandPoses value")
        expected = self.grasp_palms(world_object)

        def error(actual: Pose, target: Pose) -> PalmResidual:
            return PalmResidual(
                position_m=float(
                    np.linalg.norm(actual.position - target.position)
                ),
                orientation_rad=quaternion_angle(actual.wxyz, target.wxyz),
            )

        return BimanualPalmResiduals(
            error(actual_palms.left, expected.left),
            error(actual_palms.right, expected.right),
        )
