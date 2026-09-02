"""Continuous palm alignment and solved-FK grasp eligibility."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.palm_contact import (
    BimanualPalmResiduals,
    PalmContactModel,
)
from igris_pyroki._rigid import slerp_wxyz


@dataclass(frozen=True)
class GraspApproachConfig:
    assist_outer_distance_m: float = 0.10
    assist_inner_distance_m: float = 0.03
    ready_position_error_m: float = 0.01
    ready_orientation_error_rad: float = math.radians(10.0)
    readiness_position_m: float = 0.05
    readiness_orientation_rad: float = math.radians(45.0)

    def __post_init__(self) -> None:
        for name in (
            "assist_outer_distance_m",
            "assist_inner_distance_m",
            "ready_position_error_m",
            "ready_orientation_error_rad",
            "readiness_position_m",
            "readiness_orientation_rad",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if self.assist_inner_distance_m >= self.assist_outer_distance_m:
            raise ValueError("assist inner distance must be below outer distance")


@dataclass(frozen=True)
class GraspApproachResult:
    palms: HandPoses
    weights: tuple[float, float]

    def __post_init__(self) -> None:
        if not isinstance(self.palms, HandPoses):
            raise ValueError("palms must be a HandPoses value")
        if len(self.weights) != 2 or any(
            not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0
            for value in self.weights
        ):
            raise ValueError("weights must contain two finite values in [0, 1]")
        object.__setattr__(self, "weights", tuple(float(v) for v in self.weights))


class GraspReadiness(str, Enum):
    FAR = "FAR"
    NEAR = "NEAR"
    ALIGNED = "ALIGNED"


@dataclass(frozen=True)
class GraspEligibility:
    ready: bool
    blockers: tuple[str, ...]
    residuals: BimanualPalmResiduals
    readiness: GraspReadiness

    def __post_init__(self) -> None:
        if type(self.ready) is not bool:
            raise ValueError("ready must be bool")
        blockers = tuple(str(value) for value in self.blockers)
        if any(not value for value in blockers):
            raise ValueError("blockers must contain non-empty strings")
        object.__setattr__(self, "blockers", blockers)
        if not isinstance(self.residuals, BimanualPalmResiduals):
            raise ValueError("residuals must be BimanualPalmResiduals")
        if self.ready != (not blockers):
            raise ValueError("ready must agree with blockers")
        if not isinstance(self.readiness, GraspReadiness):
            raise ValueError("readiness must be a GraspReadiness value")


def _assist_weight(distance_m: float, inner_m: float, outer_m: float) -> float:
    normalized = float(
        np.clip((outer_m - distance_m) / (outer_m - inner_m), 0.0, 1.0)
    )
    return normalized * normalized * (3.0 - 2.0 * normalized)


class GraspApproachController:
    """Blend user palms toward nominal contacts and report lock eligibility."""

    def __init__(
        self,
        contact: PalmContactModel,
        config: GraspApproachConfig = GraspApproachConfig(),
    ) -> None:
        if not isinstance(contact, PalmContactModel):
            raise ValueError("contact must be a PalmContactModel")
        if not isinstance(config, GraspApproachConfig):
            raise ValueError("config must be a GraspApproachConfig")
        self.contact = contact
        self.config = config

    def assist(self, raw_palms: HandPoses, world_object: Pose) -> GraspApproachResult:
        if not isinstance(raw_palms, HandPoses):
            raise ValueError("raw_palms must be a HandPoses value")
        nominal = self.contact.grasp_palms(world_object)

        def blend(raw: Pose, target: Pose) -> tuple[Pose, float]:
            distance = float(np.linalg.norm(raw.position - target.position))
            weight = _assist_weight(
                distance,
                self.config.assist_inner_distance_m,
                self.config.assist_outer_distance_m,
            )
            if weight == 0.0:
                return raw, 0.0
            return (
                Pose(
                    (1.0 - weight) * raw.position + weight * target.position,
                    slerp_wxyz(raw.wxyz, target.wxyz, weight),
                ),
                weight,
            )

        left, left_weight = blend(raw_palms.left, nominal.left)
        right, right_weight = blend(raw_palms.right, nominal.right)
        return GraspApproachResult(
            HandPoses(left, right),
            (left_weight, right_weight),
        )

    def eligibility(
        self,
        solved_wrists: HandPoses,
        world_object: Pose,
        *,
        ik_success: bool,
        sources_valid: bool,
        collision_free: bool,
        joint_limits_ok: bool,
    ) -> GraspEligibility:
        for name, value in (
            ("ik_success", ik_success),
            ("sources_valid", sources_valid),
            ("collision_free", collision_free),
            ("joint_limits_ok", joint_limits_ok),
        ):
            if type(value) is not bool:
                raise ValueError(f"{name} must be bool")
        palms = self.contact.palms_from_wrists(solved_wrists)
        residuals = self.contact.residuals(palms, world_object)
        blockers: list[str] = []
        for side, residual in (
            ("left", residuals.left),
            ("right", residuals.right),
        ):
            if residual.position_m > self.config.ready_position_error_m:
                blockers.append(f"{side}_grasp_position")
            if residual.orientation_rad > self.config.ready_orientation_error_rad:
                blockers.append(f"{side}_grasp_orientation")
        if not sources_valid:
            blockers.append("source_invalid")
        if not ik_success:
            blockers.append("ik_invalid")
        if not collision_free:
            blockers.append("self_collision")
        if not joint_limits_ok:
            blockers.append("joint_limits")
        position_near = all(
            residual.position_m <= self.config.readiness_position_m
            for residual in (residuals.left, residuals.right)
        )
        orientation_aligned = all(
            residual.orientation_rad <= self.config.readiness_orientation_rad
            for residual in (residuals.left, residuals.right)
        )
        readiness = (
            GraspReadiness.ALIGNED
            if position_near and orientation_aligned
            else GraspReadiness.NEAR
            if position_near
            else GraspReadiness.FAR
        )
        return GraspEligibility(
            ready=not blockers,
            blockers=tuple(blockers),
            residuals=residuals,
            readiness=readiness,
        )
