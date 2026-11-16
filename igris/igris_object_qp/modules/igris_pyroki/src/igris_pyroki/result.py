"""Immutable inverse-kinematics result and diagnostic records."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from igris_pyroki.configuration import RobotConfiguration


@dataclass(frozen=True)
class SolverDiagnostics:
    solve_time_s: float
    left_position_error_m: float
    right_position_error_m: float
    left_orientation_error_rad: float
    right_orientation_error_rad: float
    min_collision_distance_m: float

    def __post_init__(self) -> None:
        finite_fields = (
            self.solve_time_s,
            self.left_position_error_m,
            self.right_position_error_m,
            self.left_orientation_error_rad,
            self.right_orientation_error_rad,
        )
        if not all(math.isfinite(float(value)) and float(value) >= 0.0 for value in finite_fields):
            raise ValueError("solver diagnostics must be finite and non-negative")
        if math.isnan(float(self.min_collision_distance_m)):
            raise ValueError("collision distance cannot be NaN")

    @property
    def max_position_error_m(self) -> float:
        return max(self.left_position_error_m, self.right_position_error_m)

    @property
    def max_orientation_error_rad(self) -> float:
        return max(self.left_orientation_error_rad, self.right_orientation_error_rad)


@dataclass(frozen=True)
class IKResult:
    configuration: RobotConfiguration
    success: bool
    collision_free: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)
    diagnostics: SolverDiagnostics | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if type(self.success) is not bool or type(self.collision_free) is not bool:
            raise ValueError("success and collision_free must be bool")
        reasons = tuple(str(reason) for reason in self.reasons)
        if any(not reason for reason in reasons):
            raise ValueError("reasons must be non-empty strings")
        object.__setattr__(self, "reasons", reasons)

    @property
    def q_sdk(self) -> np.ndarray:
        return self.configuration.q_sdk

    @property
    def left_arm_q(self) -> np.ndarray:
        return self.configuration.left_arm_q

    @property
    def right_arm_q(self) -> np.ndarray:
        return self.configuration.right_arm_q


@dataclass(frozen=True)
class UpperBodyDiagnostics:
    solve_time_s: float
    torso_position_error_m: float
    torso_orientation_error_rad: float
    left_position_error_m: float
    right_position_error_m: float
    left_orientation_error_rad: float
    right_orientation_error_rad: float
    min_collision_distance_m: float

    def __post_init__(self) -> None:
        values = (
            self.solve_time_s,
            self.torso_position_error_m,
            self.torso_orientation_error_rad,
            self.left_position_error_m,
            self.right_position_error_m,
            self.left_orientation_error_rad,
            self.right_orientation_error_rad,
        )
        if not all(math.isfinite(float(value)) and float(value) >= 0.0 for value in values):
            raise ValueError("upper-body diagnostics must be finite and non-negative")
        if math.isnan(float(self.min_collision_distance_m)):
            raise ValueError("collision distance cannot be NaN")

    @property
    def max_hand_position_error_m(self) -> float:
        return max(self.left_position_error_m, self.right_position_error_m)

    @property
    def max_hand_orientation_error_rad(self) -> float:
        return max(self.left_orientation_error_rad, self.right_orientation_error_rad)


@dataclass(frozen=True)
class UpperBodyIKResult:
    configuration: RobotConfiguration
    success: bool
    collision_free: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)
    diagnostics: UpperBodyDiagnostics | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if type(self.success) is not bool or type(self.collision_free) is not bool:
            raise ValueError("success and collision_free must be bool")
        reasons = tuple(str(reason) for reason in self.reasons)
        if any(not reason for reason in reasons):
            raise ValueError("reasons must be non-empty strings")
        object.__setattr__(self, "reasons", reasons)

    @property
    def q_sdk(self) -> np.ndarray:
        return self.configuration.q_sdk


@dataclass(frozen=True)
class WaistAssistDiagnostics(SolverDiagnostics):
    max_reach_ratio: float = 0.0
    pitch_assistance: float = 0.0
    waist_yaw_rad: float = 0.0
    waist_pitch_rad: float = 0.0
    palm_facing_weight: float = 0.0
    palm_angle_error_rad: float = 0.0
    finger_alignment_error_rad: float = 0.0
    hand_separation_m: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(float(self.max_reach_ratio)) or self.max_reach_ratio < 0.0:
            raise ValueError("max_reach_ratio must be finite and non-negative")
        if not math.isfinite(float(self.pitch_assistance)) or not 0.0 <= self.pitch_assistance <= 1.0:
            raise ValueError("pitch_assistance must be finite and between zero and one")
        if not all(
            math.isfinite(float(value))
            for value in (self.waist_yaw_rad, self.waist_pitch_rad)
        ):
            raise ValueError("waist angles must be finite")
        if not math.isfinite(float(self.palm_facing_weight)) or not 0.0 <= self.palm_facing_weight <= 1.0:
            raise ValueError("palm_facing_weight must be finite and between zero and one")
        if not math.isfinite(float(self.palm_angle_error_rad)) or self.palm_angle_error_rad < 0.0:
            raise ValueError("palm_angle_error_rad must be finite and non-negative")
        if (
            not math.isfinite(float(self.finger_alignment_error_rad))
            or self.finger_alignment_error_rad < 0.0
        ):
            raise ValueError(
                "finger_alignment_error_rad must be finite and non-negative"
            )
        if not math.isfinite(float(self.hand_separation_m)) or self.hand_separation_m < 0.0:
            raise ValueError("hand_separation_m must be finite and non-negative")


@dataclass(frozen=True)
class WaistAssistIKResult(IKResult):
    diagnostics: WaistAssistDiagnostics | None = None
