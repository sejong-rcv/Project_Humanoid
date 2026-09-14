"""Immutable inverse-kinematics result and diagnostic records."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from igris_ik.configuration import RobotConfiguration


@dataclass(frozen=True)
class IKDiagnostics:
    solve_time_s: float
    left_position_error_m: float
    right_position_error_m: float
    left_orientation_error_rad: float
    right_orientation_error_rad: float
    # The third keypoint's orientation residual, kept under its original name: with the
    # default IKConfig.third_keypoint="torso" it is measured on the *torso* link against the
    # torso target, not on the head. IKConfig.max_head_orientation_error_rad gates it either way.
    head_orientation_error_rad: float
    # True on the first solve, after reset() and on recovery_after_frames recovery. The global
    # solver has no velocity regularisation, so such a frame may step the joints arbitrarily far
    # from the previous command: ramp or slew-limit it before sending it to a real robot.
    used_global: bool

    def __post_init__(self) -> None:
        values = (
            self.solve_time_s,
            self.left_position_error_m,
            self.right_position_error_m,
            self.left_orientation_error_rad,
            self.right_orientation_error_rad,
            self.head_orientation_error_rad,
        )
        if not all(math.isfinite(float(value)) and float(value) >= 0.0 for value in values):
            raise ValueError("diagnostics must be finite and non-negative")
        if type(self.used_global) is not bool:
            raise ValueError("used_global must be bool")

    @property
    def max_hand_position_error_m(self) -> float:
        return max(self.left_position_error_m, self.right_position_error_m)

    @property
    def max_hand_orientation_error_rad(self) -> float:
        return max(self.left_orientation_error_rad, self.right_orientation_error_rad)


@dataclass(frozen=True)
class HandIKDiagnostics:
    """Hand-only residuals: no third-keypoint goal, so no head/torso error term."""

    solve_time_s: float
    left_position_error_m: float
    right_position_error_m: float
    left_orientation_error_rad: float
    right_orientation_error_rad: float
    used_global: bool

    def __post_init__(self) -> None:
        values = (
            self.solve_time_s,
            self.left_position_error_m,
            self.right_position_error_m,
            self.left_orientation_error_rad,
            self.right_orientation_error_rad,
        )
        if not all(math.isfinite(float(value)) and float(value) >= 0.0 for value in values):
            raise ValueError("diagnostics must be finite and non-negative")
        if type(self.used_global) is not bool:
            raise ValueError("used_global must be bool")

    @property
    def max_position_error_m(self) -> float:
        return max(self.left_position_error_m, self.right_position_error_m)

    @property
    def max_orientation_error_rad(self) -> float:
        return max(self.left_orientation_error_rad, self.right_orientation_error_rad)

    # Same two values under the names the waist-assist and object-control callers use.
    @property
    def max_hand_position_error_m(self) -> float:
        return self.max_position_error_m

    @property
    def max_hand_orientation_error_rad(self) -> float:
        return self.max_orientation_error_rad


@dataclass(frozen=True)
class WaistAssistDiagnostics(HandIKDiagnostics):
    """Hand residuals plus what the waist assist did to reach them."""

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
class SolveResult:
    configuration: RobotConfiguration
    success: bool
    collision_free: bool
    reasons: tuple[str, ...]
    diagnostics: IKDiagnostics | HandIKDiagnostics
    constraints_satisfied: bool = True

    @property
    def feasible(self) -> bool:
        """All hard constraints; distinct from pose convergence and collision alone."""
        return self.collision_free and self.constraints_satisfied

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if any(type(v) is not bool for v in (self.success, self.collision_free, self.constraints_satisfied)):
            raise ValueError("success, collision_free and constraints_satisfied must be bool")
        reasons = tuple(str(reason) for reason in self.reasons)
        if any(not reason for reason in reasons):
            raise ValueError("reasons must be non-empty strings")
        object.__setattr__(self, "reasons", reasons)
        if not isinstance(self.diagnostics, (IKDiagnostics, HandIKDiagnostics)):
            raise ValueError("diagnostics must be IKDiagnostics or HandIKDiagnostics")

    @property
    def q_sdk(self) -> np.ndarray:
        return self.configuration.q_sdk

    @property
    def left_arm_q(self) -> np.ndarray:
        return self.configuration.left_arm_q

    @property
    def right_arm_q(self) -> np.ndarray:
        return self.configuration.right_arm_q


IKResult = SolveResult
