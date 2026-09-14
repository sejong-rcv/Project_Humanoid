"""Atomic offline IK planning and global time scaling for arm trajectories."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
from typing import Protocol

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.result import IKResult
from igris_pyroki.robot.trajectory import (
    BimanualPoseTrajectory,
    ProfileSpec,
    TrajectoryLimits,
    generate_profile,
)


class _BimanualIK(Protocol):
    sdk_limits: tuple[np.ndarray, np.ndarray]

    def solve(
        self, seed: RobotConfiguration, left: Pose, right: Pose
    ) -> IKResult: ...


class _WorkspaceResult(Protocol):
    accepted: bool
    reasons: tuple[str, ...]


class _Workspace(Protocol):
    def check(self, left: Pose, right: Pose) -> _WorkspaceResult: ...


def _read_only_matrix(values: np.ndarray, label: str) -> np.ndarray:
    try:
        result = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite (frames, 31) matrix") from exc
    if result.ndim != 2 or result.shape[0] < 2 or result.shape[1] != 31:
        raise ValueError(f"{label} must have shape (frames, 31) with at least 2 frames")
    if not np.isfinite(result).all():
        raise ValueError(f"{label} must contain finite values")
    result.setflags(write=False)
    return result


def _finite_nonnegative(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class ArmJointTrajectory:
    rate_hz: float
    full_q: np.ndarray
    duration_s: float
    max_joint_velocity_rad_s: float
    max_joint_acceleration_rad_s2: float

    def __post_init__(self) -> None:
        rate_hz = float(self.rate_hz)
        duration_s = float(self.duration_s)
        if not math.isfinite(rate_hz) or rate_hz <= 0.0:
            raise ValueError("rate_hz must be finite and positive")
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        object.__setattr__(self, "rate_hz", rate_hz)
        object.__setattr__(self, "full_q", _read_only_matrix(self.full_q, "full_q"))
        object.__setattr__(self, "duration_s", duration_s)
        object.__setattr__(
            self,
            "max_joint_velocity_rad_s",
            _finite_nonnegative(
                self.max_joint_velocity_rad_s, "max_joint_velocity_rad_s"
            ),
        )
        object.__setattr__(
            self,
            "max_joint_acceleration_rad_s2",
            _finite_nonnegative(
                self.max_joint_acceleration_rad_s2,
                "max_joint_acceleration_rad_s2",
            ),
        )


@dataclass(frozen=True)
class PlannedArmTrajectory:
    pose_trajectory: BimanualPoseTrajectory
    command: ArmJointTrajectory
    max_position_residual_m: float
    max_orientation_residual_rad: float
    min_collision_distance_m: float
    time_scale: float

    def __post_init__(self) -> None:
        if not isinstance(self.pose_trajectory, BimanualPoseTrajectory):
            raise ValueError("pose_trajectory must be a BimanualPoseTrajectory")
        if not isinstance(self.command, ArmJointTrajectory):
            raise ValueError("command must be an ArmJointTrajectory")
        if len(self.pose_trajectory.samples) != self.command.full_q.shape[0]:
            raise ValueError("pose and command trajectories must have equal lengths")
        object.__setattr__(
            self,
            "max_position_residual_m",
            _finite_nonnegative(
                self.max_position_residual_m, "max_position_residual_m"
            ),
        )
        object.__setattr__(
            self,
            "max_orientation_residual_rad",
            _finite_nonnegative(
                self.max_orientation_residual_rad,
                "max_orientation_residual_rad",
            ),
        )
        collision = float(self.min_collision_distance_m)
        if math.isnan(collision):
            raise ValueError("min_collision_distance_m cannot be NaN")
        scale = float(self.time_scale)
        if not math.isfinite(scale) or scale < 1.0:
            raise ValueError("time_scale must be finite and at least one")
        object.__setattr__(self, "min_collision_distance_m", collision)
        object.__setattr__(self, "time_scale", scale)


class PlanFailure(RuntimeError):
    def __init__(self, sample_index: int, reasons: tuple[str, ...]) -> None:
        normalized = tuple(str(reason) for reason in reasons)
        if not normalized or any(not reason for reason in normalized):
            raise ValueError("reasons must contain non-empty strings")
        self.sample_index = int(sample_index)
        self.reasons = normalized
        super().__init__(
            f"trajectory planning failed at sample {self.sample_index}: "
            + ",".join(self.reasons)
        )


class BimanualTrajectoryPlanner:
    """Precompute every IK sample; return nothing unless the whole plan is valid."""

    def __init__(self, ik: _BimanualIK, workspace: _Workspace) -> None:
        if not callable(getattr(ik, "solve", None)):
            raise ValueError("ik must provide solve(seed, left, right)")
        if not callable(getattr(workspace, "check", None)):
            raise ValueError("workspace must provide check(left, right)")
        try:
            lower, upper = ik.sdk_limits
            lower = np.asarray(lower, dtype=np.float64)
            upper = np.asarray(upper, dtype=np.float64)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("ik.sdk_limits must contain two 31-axis arrays") from exc
        if (
            lower.shape != (31,)
            or upper.shape != (31,)
            or not np.isfinite(lower).all()
            or not np.isfinite(upper).all()
            or np.any(lower > upper)
        ):
            raise ValueError("ik.sdk_limits must contain valid 31-axis bounds")
        self.ik = ik
        self.workspace = workspace
        self._lower = lower.copy()
        self._upper = upper.copy()

    def plan(
        self,
        capture: RobotConfiguration,
        capture_hands: HandPoses,
        spec: ProfileSpec,
        limits: TrajectoryLimits,
        *,
        rate_hz: float = 100.0,
        progress: Callable[[int, int], None] | None = None,
    ) -> PlannedArmTrajectory:
        if not isinstance(capture, RobotConfiguration):
            raise ValueError("capture must be a RobotConfiguration")
        if not isinstance(capture_hands, HandPoses):
            raise ValueError("capture_hands must be a HandPoses")
        if not isinstance(spec, ProfileSpec):
            raise ValueError("spec must be a ProfileSpec")
        if not isinstance(limits, TrajectoryLimits):
            raise ValueError("limits must be a TrajectoryLimits")
        if progress is not None and not callable(progress):
            raise ValueError("progress must be callable")

        cumulative_scale = 1.0
        completed_samples = 0
        for attempt in range(4):
            scaled_spec = replace(spec, duration_s=spec.duration_s * cumulative_scale)
            poses = generate_profile(capture_hands, scaled_spec, rate_hz=rate_hz)
            iteration_total = completed_samples + len(poses.samples)
            reset_ik = getattr(self.ik, "reset", None)
            if callable(reset_ik):
                reset_ik(capture)
            command, residuals = self._solve_once(
                capture,
                poses,
                limits,
                progress,
                completed_samples,
                iteration_total,
            )
            completed_samples = iteration_total
            velocity_ratio = (
                command.max_joint_velocity_rad_s
                / limits.max_joint_velocity_rad_s
            )
            acceleration_ratio = math.sqrt(
                command.max_joint_acceleration_rad_s2
                / limits.max_joint_acceleration_rad_s2
            )
            required_scale = max(1.0, velocity_ratio, acceleration_ratio)
            if required_scale <= 1.0 + 1e-12:
                return PlannedArmTrajectory(
                    pose_trajectory=poses,
                    command=command,
                    max_position_residual_m=residuals[0],
                    max_orientation_residual_rad=residuals[1],
                    min_collision_distance_m=residuals[2],
                    time_scale=cumulative_scale,
                )
            if attempt == 3:
                break
            cumulative_scale *= required_scale * 1.01

        raise PlanFailure(-1, ("time_scaling_failed",))

    def _solve_once(
        self,
        capture: RobotConfiguration,
        poses: BimanualPoseTrajectory,
        limits: TrajectoryLimits,
        progress: Callable[[int, int], None] | None,
        completed_before: int,
        progress_total: int,
    ) -> tuple[ArmJointTrajectory, tuple[float, float, float]]:
        seed = capture
        frames: list[np.ndarray] = []
        max_position = 0.0
        max_orientation = 0.0
        min_collision = math.inf
        for index, sample in enumerate(poses.samples):
            workspace = self.workspace.check(sample.left, sample.right)
            if not workspace.accepted:
                raise PlanFailure(index, tuple(workspace.reasons))
            try:
                result = self.ik.solve(seed, sample.left, sample.right)
            except Exception as exc:
                raise PlanFailure(index, ("solver_exception",)) from exc
            if not isinstance(result, IKResult):
                raise PlanFailure(index, ("solver_invalid",))
            if not result.success:
                raise PlanFailure(
                    index, result.reasons if result.reasons else ("solver_invalid",)
                )
            if result.diagnostics is None:
                raise PlanFailure(index, ("missing_diagnostics",))
            diagnostic = result.diagnostics
            reasons: list[str] = []
            if diagnostic.max_position_error_m > limits.max_position_residual_m:
                reasons.append("position_residual")
            if (
                diagnostic.max_orientation_error_rad
                > limits.max_orientation_residual_rad
            ):
                reasons.append("orientation_residual")
            if not result.collision_free or diagnostic.min_collision_distance_m < 0.0:
                reasons.append("collision")
            if reasons:
                raise PlanFailure(index, tuple(reasons))
            q = np.asarray(result.q_sdk, dtype=np.float64)
            if q.shape != (31,) or not np.isfinite(q).all():
                raise PlanFailure(index, ("nonfinite_configuration",))
            if np.any(q < self._lower) or np.any(q > self._upper):
                raise PlanFailure(index, ("joint_limit",))
            frame = q.copy()
            frame[FIXED_SDK_INDICES] = capture.q_sdk[FIXED_SDK_INDICES]
            frames.append(frame)
            seed = RobotConfiguration.from_sdk(frame)
            max_position = max(max_position, diagnostic.max_position_error_m)
            max_orientation = max(
                max_orientation, diagnostic.max_orientation_error_rad
            )
            min_collision = min(
                min_collision, float(diagnostic.min_collision_distance_m)
            )
            if progress is not None:
                progress(completed_before + index + 1, progress_total)

        full_q = np.stack(frames)
        times = np.asarray([sample.time_s for sample in poses.samples])
        dt = np.diff(times)
        arm_q = full_q[:, ARM_SDK_INDICES]
        velocities = np.diff(arm_q, axis=0) / dt[:, None]
        max_velocity = float(np.max(np.abs(velocities), initial=0.0))
        if velocities.shape[0] > 1:
            acceleration_dt = 0.5 * (dt[:-1] + dt[1:])
            accelerations = np.diff(velocities, axis=0) / acceleration_dt[:, None]
            max_acceleration = float(np.max(np.abs(accelerations), initial=0.0))
        else:
            max_acceleration = 0.0
        command = ArmJointTrajectory(
            rate_hz=poses.rate_hz,
            full_q=full_q,
            duration_s=times[-1] - times[0],
            max_joint_velocity_rad_s=max_velocity,
            max_joint_acceleration_rad_s2=max_acceleration,
        )
        return command, (max_position, max_orientation, min_collision)


__all__ = [
    "ArmJointTrajectory",
    "BimanualTrajectoryPlanner",
    "PlanFailure",
    "PlannedArmTrajectory",
]
