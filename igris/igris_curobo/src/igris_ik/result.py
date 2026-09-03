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
class SolveResult:
    configuration: RobotConfiguration
    success: bool
    collision_free: bool
    reasons: tuple[str, ...]
    diagnostics: IKDiagnostics

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if type(self.success) is not bool or type(self.collision_free) is not bool:
            raise ValueError("success and collision_free must be bool")
        reasons = tuple(str(reason) for reason in self.reasons)
        if any(not reason for reason in reasons):
            raise ValueError("reasons must be non-empty strings")
        object.__setattr__(self, "reasons", reasons)
        if not isinstance(self.diagnostics, IKDiagnostics):
            raise ValueError("diagnostics must be IKDiagnostics")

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
