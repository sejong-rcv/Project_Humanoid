"""Atomic offline IK planning and global time scaling for arm trajectories."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import math
from typing import Protocol

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES, URDF_JOINT_NAMES
from igris_ik.geometry import HandPoses, Pose
from igris_ik.result import IKResult
from igris_ik.robot.trajectory import (
    BimanualPoseTrajectory,
    ProfileSpec,
    TrajectoryLimits,
    generate_profile,
    generate_move_l,
    _positive_finite,
    _quintic,
    _slerp_wxyz,
)


class _BimanualIK(Protocol):
    sdk_limits: tuple[np.ndarray, np.ndarray]

    def solve(
        self, seed: RobotConfiguration, left: Pose, right: Pose
    ) -> IKResult: ...

    def forward(self, q: RobotConfiguration) -> HandPoses: ...

    def constraint_reasons(self, q) -> tuple[str, ...]: ...

    def prime(self, q) -> None: ...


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


def _orientation_error(actual: np.ndarray, target: np.ndarray) -> float:
    """Angle between two unit quaternions, as ``igris_ik.ik`` measures it."""
    return 2.0 * math.acos(float(np.clip(abs(np.dot(actual, target)), -1.0, 1.0)))


def _smooth_arms(full_q: np.ndarray, window: int) -> np.ndarray:
    """Median-3 then centred moving average over the arm columns, edge padded.

    Edge padding repeats the first and last samples, so the frame count and every non-arm
    column stay exactly as solved. ``window < 1`` returns the raw trajectory.
    """
    if window < 1:
        return full_q
    arms = full_q[:, ARM_SDK_INDICES]
    padded = np.pad(arms, ((1, 1), (0, 0)), mode="edge")
    arms = np.median(np.stack((padded[:-2], padded[1:-1], padded[2:])), axis=0)
    size = window if window % 2 else window + 1
    if size > 1:
        padded = np.pad(arms, ((size // 2, size // 2), (0, 0)), mode="edge")
        kernel = np.full(size, 1.0 / size)
        arms = np.stack(
            [
                np.convolve(padded[:, column], kernel, mode="valid")
                for column in range(arms.shape[1])
            ],
            axis=1,
        )
    result = full_q.copy()
    result[:, ARM_SDK_INDICES] = arms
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
        if not math.isclose(duration_s, (len(self.full_q) - 1) / rate_hz,
                            rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("duration_s must match the sample count and rate_hz")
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
        scale = float(self.time_scale)
        if not math.isfinite(scale) or scale < 1.0:
            raise ValueError("time_scale must be finite and at least one")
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
    """Precompute every IK sample; return nothing unless the whole plan is valid.

    Consecutive cuRobo solutions differ by a few mrad of null-space chatter, and a second
    difference divides that by dt^2, so the solved arm columns are filtered
    (``TrajectoryLimits.smoothing_window_s``) and then re-verified frame by frame with
    ``ik.forward``: the reported residuals, the velocity/acceleration measurements and the
    time scaling all describe the *filtered* trajectory that the executor will replay.

    Build a dedicated solver with recovery disabled -- ``BimanualIK(HandIKConfig(
    recovery_after_frames=0))`` -- because a recovery (global) solve inside a trajectory is a
    branch jump rather than a continuation; the planner rejects one with ``solver_recovery``.
    Each pass primes the local solver and rest posture from capture. Both the
    smoothed configurations and their sampled joint corridors are checked again.
    """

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
        self._arm_lower = lower[ARM_SDK_INDICES].copy()
        self._arm_upper = upper[ARM_SDK_INDICES].copy()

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

        return self._plan_generated(capture, limits, lambda scale: generate_profile(
            capture_hands, replace(spec, duration_s=spec.duration_s * scale), rate_hz=rate_hz),
            progress=progress)

    def plan_move_l(self, capture: RobotConfiguration, *, left: Pose | None = None,
                    right: Pose | None = None, duration_s: float,
                    limits: TrajectoryLimits = TrajectoryLimits(), rate_hz: float = 100.0
                    ) -> PlannedArmTrajectory:
        """Arm-only moveL in pelvis coordinates, at the supplied IK's TCP frames.

        An omitted hand holds its capture pose. Time may increase to satisfy joint
        limits; an invalid Cartesian path rejects the entire plan. No robot I/O.
        """
        if not isinstance(capture, RobotConfiguration):
            raise ValueError("capture must be a RobotConfiguration")
        if left is None and right is None:
            raise ValueError("moveL needs at least one hand target")
        duration = _positive_finite(duration_s, "duration_s")
        hands = self.ik.forward(capture)
        goal = HandPoses(left if left is not None else hands.left,
                         right if right is not None else hands.right)
        plan = self._plan_generated(capture, limits, lambda scale: generate_move_l(
            hands, goal, duration_s=duration * scale, rate_hz=rate_hz))
        position, orientation = self._validate_cartesian_segments(plan, limits)
        return replace(plan, max_position_residual_m=position,
                       max_orientation_residual_rad=orientation)

    def _validate_cartesian_segments(self, plan, limits):
        position, orientation = plan.max_position_residual_m, plan.max_orientation_residual_rad
        frames, poses = plan.command.full_q, plan.pose_trajectory.samples
        for index in range(1, len(frames)):
            delta = frames[index] - frames[index - 1]
            count = max(2, math.ceil(float(np.max(np.abs(delta[ARM_SDK_INDICES]))) / .01))
            for alpha in np.linspace(0., 1., count + 1)[1:-1]:
                actual = self.ik.forward(RobotConfiguration.from_sdk(frames[index-1] + alpha*delta))
                for name in ('left', 'right'):
                    a, b = getattr(poses[index-1], name), getattr(poses[index], name)
                    hand = getattr(actual, name)
                    position = max(position, float(np.linalg.norm(
                        hand.position - (a.position + alpha*(b.position-a.position)))))
                    orientation = max(orientation, _orientation_error(
                        hand.wxyz, _slerp_wxyz(a.wxyz, b.wxyz, alpha)))
                reasons = []
                if position > limits.max_position_residual_m:
                    reasons.append('position_residual')
                if orientation > limits.max_orientation_residual_rad:
                    reasons.append('orientation_residual')
                if reasons:
                    raise PlanFailure(index, tuple(reasons))
        return position, orientation

    def plan_move_j(self, capture: RobotConfiguration, goals: Mapping[str, float], *,
                    duration_s: float, limits: TrajectoryLimits = TrajectoryLimits(),
                    rate_hz: float = 100.0) -> ArmJointTrajectory:
        """Synchronized quintic moveJ over named arm joints, preserving all other axes.

        Uses analytic peak derivatives (including the start/end at rest), then
        validates the complete joint corridor against IGRIS geometry and limits.
        """
        if not isinstance(capture, RobotConfiguration) or not isinstance(limits, TrajectoryLimits):
            raise ValueError("capture and limits must be their typed values")
        names = {URDF_JOINT_NAMES[i]: i for i in ARM_SDK_INDICES}
        if not isinstance(goals, Mapping) or not goals or not set(goals) <= names.keys():
            raise ValueError("moveJ goals must name only IGRIS arm joints")
        duration = _positive_finite(duration_s, "duration_s")
        rate = _positive_finite(rate_hz, "rate_hz")
        target = capture.q_sdk.copy()
        for name, value in goals.items():
            target[names[name]] = float(value)
        if not np.isfinite(target).all():
            raise ValueError("joint goals must be finite")
        distance = float(np.max(np.abs(target - capture.q_sdk)))
        duration = max(duration, 1.875 * distance / limits.max_joint_velocity_rad_s,
                       math.sqrt((10 / math.sqrt(3)) * distance /
                                 limits.max_joint_acceleration_rad_s2))
        intervals = max(2, math.ceil(duration * rate))
        duration = intervals / rate
        blend = _quintic(np.linspace(0., 1., intervals + 1))
        frames = capture.q_sdk + blend[:, None] * (target - capture.q_sdk)
        self.validate_joint_path(frames)
        return ArmJointTrajectory(rate, frames, duration, 1.875 * distance / duration,
                                  (10 / math.sqrt(3)) * distance / duration**2)

    def _plan_generated(self, capture, limits, generate, *, progress=None):
        if not isinstance(limits, TrajectoryLimits):
            raise ValueError("limits must be a TrajectoryLimits")
        cumulative_scale = 1.0
        completed_samples = 0
        for attempt in range(4):
            poses = generate(cumulative_scale)
            iteration_total = completed_samples + len(poses.samples)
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
                    time_scale=cumulative_scale,
                )
            if attempt == 3:
                break
            # Measured acceleration is the profile's plus a scale-invariant chatter floor, so
            # near the cap the sqrt() step collapses to ~1.02 and four passes crawl (0.527 ->
            # 0.518 -> 0.509) instead of converging. Stretch by at least 10 % per retry.
            cumulative_scale *= max(required_scale * 1.01, 1.10)

        raise PlanFailure(-1, ("time_scaling_failed",))

    def _solve_once(
        self,
        capture: RobotConfiguration,
        poses: BimanualPoseTrajectory,
        limits: TrajectoryLimits,
        progress: Callable[[int, int], None] | None,
        completed_before: int,
        progress_total: int,
    ) -> tuple[ArmJointTrajectory, tuple[float, float]]:
        prime = getattr(self.ik, "prime", None)
        if callable(prime):
            try:
                prime(capture)
            except ValueError as exc:
                raise PlanFailure(0, ("initial_configuration", str(exc))) from exc
        seed = capture
        frames: list[np.ndarray] = []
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
            # The global solver has no velocity regularisation: mid-trajectory it steps the
            # joints arbitrarily far from the previous frame, which the executor would replay
            # as a jump. Plan with HandIKConfig(recovery_after_frames=0).
            if index > 0 and diagnostic.used_global:
                raise PlanFailure(index, ("solver_recovery",))
            reasons: list[str] = []
            if diagnostic.max_position_error_m > limits.max_position_residual_m:
                reasons.append("position_residual")
            if (
                diagnostic.max_orientation_error_rad
                > limits.max_orientation_residual_rad
            ):
                reasons.append("orientation_residual")
            if not result.collision_free:
                reasons.append("collision")
            if reasons:
                raise PlanFailure(index, tuple(reasons))
            q = np.asarray(result.q_sdk, dtype=np.float64)
            if q.shape != (31,) or not np.isfinite(q).all():
                raise PlanFailure(index, ("nonfinite_configuration",))
            # Only the arm axes are the planner's: the other 17 are the capture's own
            # values, copied through verbatim, and a leg the operator parked a hair outside
            # the SDK bounds is not a reason to refuse an arm trajectory.
            if np.any(q[ARM_SDK_INDICES] < self._arm_lower) or np.any(
                q[ARM_SDK_INDICES] > self._arm_upper
            ):
                raise PlanFailure(index, ("joint_limit",))
            frame = q.copy()
            frame[FIXED_SDK_INDICES] = capture.q_sdk[FIXED_SDK_INDICES]
            if index == 0:
                frame[:] = capture.q_sdk
            frames.append(frame)
            seed = RobotConfiguration.from_sdk(frame)
            if progress is not None:
                progress(completed_before + index + 1, progress_total)

        full_q = _smooth_arms(
            np.stack(frames), int(round(limits.smoothing_window_s * poses.rate_hz))
        )
        full_q[0] = capture.q_sdk
        full_q[-1] = frames[-1]
        self.validate_joint_path(full_q)
        max_position = 0.0
        max_orientation = 0.0
        for index, sample in enumerate(poses.samples):
            frame = full_q[index]
            if np.any(frame[ARM_SDK_INDICES] < self._arm_lower) or np.any(
                frame[ARM_SDK_INDICES] > self._arm_upper
            ):
                raise PlanFailure(index, ("joint_limit",))
            hands = self.ik.forward(RobotConfiguration.from_sdk(frame))
            position = max(
                float(np.linalg.norm(hands.left.position - sample.left.position)),
                float(np.linalg.norm(hands.right.position - sample.right.position)),
            )
            orientation = max(
                _orientation_error(hands.left.wxyz, sample.left.wxyz),
                _orientation_error(hands.right.wxyz, sample.right.wxyz),
            )
            reasons = []
            if position > limits.max_position_residual_m:
                reasons.append("position_residual")
            if orientation > limits.max_orientation_residual_rad:
                reasons.append("orientation_residual")
            if reasons:
                raise PlanFailure(index, tuple(reasons))
            max_position = max(max_position, position)
            max_orientation = max(max_orientation, orientation)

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
        return command, (max_position, max_orientation)

    def validate_joint_path(self, full_q: np.ndarray) -> None:
        """Recheck postprocessed configurations and sampled connecting segments."""
        check = getattr(self.ik, "constraint_reasons", None)
        if not callable(check):
            raise PlanFailure(-1, ("missing_constraint_checker",))
        previous = full_q[0]
        for index, frame in enumerate(full_q):
            if (not np.isfinite(frame).all() or
                    np.any(frame[ARM_SDK_INDICES] < self._arm_lower) or
                    np.any(frame[ARM_SDK_INDICES] > self._arm_upper)):
                raise PlanFailure(index, ("joint_limit",))
            # ponytail: <= 0.01 rad joint sampling, not continuous swept collision proof.
            count = max(1, math.ceil(float(np.max(np.abs(
                frame[ARM_SDK_INDICES] - previous[ARM_SDK_INDICES]))) / 0.01))
            for alpha in np.linspace(0.0, 1.0, count + 1)[1:]:
                reasons = check(previous + alpha * (frame - previous))
                if reasons:
                    raise PlanFailure(index, tuple(reasons))
            previous = frame


__all__ = [
    "ArmJointTrajectory",
    "BimanualTrajectoryPlanner",
    "PlanFailure",
    "PlannedArmTrajectory",
]
