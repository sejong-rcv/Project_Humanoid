"""Preview-gated orchestration for preplanned real-robot arm motion."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import Enum
import math
import threading
import time
from typing import Any, Protocol

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_pyroki.geometry import HandPoses
from igris_pyroki.robot.experiment_log import ExperimentRecorder
from igris_pyroki.robot.trajectory import ProfileSpec, TrajectoryLimits
from igris_pyroki.robot.trajectory_executor import ExecutorStatus, TrajectoryExecutor
from igris_pyroki.robot.trajectory_planner import (
    ArmJointTrajectory,
    BimanualTrajectoryPlanner,
    PlanFailure,
    PlannedArmTrajectory,
)
from igris_pyroki.robot.types import ControlState


class _ForwardKinematics(Protocol):
    def forward(self, configuration: RobotConfiguration) -> HandPoses: ...


class MotionState(str, Enum):
    HOLD = "HOLD"
    PLANNING = "PLANNING"
    PREVIEW_READY = "PREVIEW_READY"
    EXECUTING = "EXECUTING"
    RETURNING = "RETURNING"
    COMPLETE = "COMPLETE"
    ABORTED = "ABORTED"


@dataclass(frozen=True)
class MotionStatus:
    state: MotionState
    progress: float
    plan_generation: int
    reasons: tuple[str, ...]
    planned_duration_s: float | None
    max_position_residual_m: float | None
    max_orientation_residual_rad: float | None
    max_joint_velocity_rad_s: float | None
    max_joint_acceleration_rad_s2: float | None
    executor: ExecutorStatus | None
    return_completed: bool = False


class BimanualMotionController:
    """Keep planning, preview, execution, return, and release explicitly separate."""

    def __init__(
        self,
        session: Any,
        ik: _ForwardKinematics,
        planner: BimanualTrajectoryPlanner,
        *,
        recorder_factory: Callable[[], ExperimentRecorder],
        executor_factory: Callable[[], TrajectoryExecutor] = TrajectoryExecutor,
        clock: Callable[[], float] = time.monotonic,
        trajectory_rate_hz: float = 100.0,
        return_tolerance_rad: float = 0.01,
    ) -> None:
        if not callable(getattr(ik, "forward", None)):
            raise ValueError("ik must provide forward(configuration)")
        if not callable(getattr(planner, "plan", None)):
            raise ValueError("planner must provide plan(...)")
        if not callable(recorder_factory) or not callable(executor_factory):
            raise ValueError("recorder_factory and executor_factory must be callable")
        if not callable(clock):
            raise ValueError("clock must be callable")
        rate = float(trajectory_rate_hz)
        if not math.isfinite(rate) or rate != 100.0:
            raise ValueError("trajectory_rate_hz must be 100 for the validated campaign")
        return_tolerance = float(return_tolerance_rad)
        if not math.isfinite(return_tolerance) or not 0.0 < return_tolerance <= 0.01:
            raise ValueError("return_tolerance_rad must be in (0, 0.01]")
        self.session = session
        self.ik = ik
        self.planner = planner
        self._recorder_factory = recorder_factory
        self._executor_factory = executor_factory
        self._clock = clock
        self._trajectory_rate_hz = rate
        self._return_tolerance_rad = return_tolerance
        self._lock = threading.RLock()
        self._state = MotionState.HOLD
        self._progress = 0.0
        self._generation = 0
        self._planned_generation: int | None = None
        self._reasons: tuple[str, ...] = ()
        self._spec: ProfileSpec | None = None
        self._limits: TrajectoryLimits | None = None
        self._plan: PlannedArmTrajectory | None = None
        self._planner_thread: threading.Thread | None = None
        self._executor: Any | None = None
        self._recorder: Any | None = None
        self._run_start_misses: int | None = None
        self._return_completed = False
        self._closed = False

    def set_spec(self, spec: ProfileSpec, limits: TrajectoryLimits) -> None:
        if not isinstance(spec, ProfileSpec) or not isinstance(limits, TrajectoryLimits):
            raise ValueError("spec and limits must be trajectory values")
        with self._lock:
            if self._state in (MotionState.PLANNING, MotionState.EXECUTING, MotionState.RETURNING):
                raise RuntimeError("motion configuration cannot change during an operation")
            self._generation += 1
            self._spec = spec
            self._limits = limits
            self._plan = None
            self._planned_generation = None
            self._progress = 0.0
            self._reasons = ()
            self._return_completed = False
            self._state = MotionState.HOLD

    def start_plan(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("motion controller is closed")
            if self._spec is None or self._limits is None:
                raise RuntimeError("set_spec() is required before planning")
            if self._state in (MotionState.PLANNING, MotionState.EXECUTING, MotionState.RETURNING):
                raise RuntimeError("another motion operation is active")
            capture = self.session.captured_configuration()
            if capture is None:
                raise RuntimeError("a captured robot configuration is required")
            generation = self._generation
            spec, limits = self._spec, self._limits
            self._state = MotionState.PLANNING
            self._progress = 0.0
            self._reasons = ()
            worker = threading.Thread(
                target=self._plan_worker,
                args=(generation, capture, spec, limits),
                name="igris-trajectory-planner",
                daemon=False,
            )
            self._planner_thread = worker
        worker.start()

    def planned_trajectory(self) -> PlannedArmTrajectory | None:
        with self._lock:
            return self._plan

    def execute(self) -> None:
        with self._lock:
            if (
                self._state is not MotionState.PREVIEW_READY
                or self._plan is None
                or self._planned_generation != self._generation
            ):
                raise RuntimeError("a current validated preview is required")
            session_status = self.session.status()
            if session_status.state is not ControlState.ACTIVE:
                raise RuntimeError("session must be ACTIVE before Execute")
            if session_status.lowstate_age_s is None or session_status.lowstate_age_s > 0.10:
                raise RuntimeError("fresh LowState is required before Execute")
            if session_status.recent_deadline_miss_count:
                raise RuntimeError("recent DDS deadline misses block Execute")
            plan = self._plan
            validator = getattr(self.planner, "validate_execution", None)
            if validator is not None:
                command = self.session.latest_command_frame()
                validator(plan, None if command is None else RobotConfiguration(command.q))
            recorder = self._recorder_factory()
            recorder.start_run(
                getattr(self.planner, "profile_label",
                        self._spec.kind.value if self._spec is not None else "trajectory"),
                plan,
                metadata={"plan_generation": self._generation},
            )
            executor = self._executor_factory()
            self._recorder = recorder
            self._executor = executor
            self._run_start_misses = session_status.deadline_miss_count
            self._return_completed = False
            self._state = MotionState.EXECUTING
            self._reasons = ()

        def submit(q: np.ndarray, index: int) -> bool:
            began = time.perf_counter()
            accepted = self.session.submit_arm_configuration(
                RobotConfiguration.from_sdk(q)
            )
            command_done = time.perf_counter()
            if not accepted:
                return False
            lowstate = self.session.latest_lowstate()
            command = self.session.latest_command_frame()
            if lowstate is None or command is None:
                return False
            session_status = self.session.status()
            executor_status = executor.status()
            state_done = time.perf_counter()
            timestamp = float(self._clock())
            recorder.record_sample(
                timestamp,
                command.q,
                lowstate.q_joint,
                session_status,
                executor_status,
            )
            record_done = time.perf_counter()
            # In-memory only. Timing-event overhead is included in the outer
            # executor submit duration, but not in these three stage durations.
            recorder.record_event("submit_stages", timestamp, {
                "target_index": index,
                "command_s": command_done-began,
                "state_s": state_done-command_done,
                "record_s": record_done-state_done,
            })
            return True

        try:
            executor.start(plan.command, submit)
        except Exception:
            with self._lock:
                self._state = MotionState.ABORTED
                self._reasons = ("executor_start_failed",)
            self._finish_recorder("aborted")
            raise

    def freeze(self) -> None:
        with self._lock:
            executor = self._executor
            if self._state is MotionState.ABORTED:
                return
            if self._state not in (MotionState.EXECUTING, MotionState.RETURNING):
                return
            self._state = MotionState.ABORTED
            self._reasons = ("operator_freeze",)
        if executor is not None:
            executor.freeze()
        try:
            self.session.freeze_arms()
        except RuntimeError:
            pass
        self._finish_recorder("aborted")

    def return_to_capture(self) -> None:
        with self._lock:
            if self._state not in (
                MotionState.ABORTED,
                MotionState.COMPLETE,
                MotionState.PREVIEW_READY,
            ):
                raise RuntimeError("Return is unavailable in the current motion state")
            if self.session.status().state is not ControlState.ACTIVE:
                raise RuntimeError("session must be ACTIVE to Return")
            capture = self.session.captured_configuration()
            current = self.session.latest_command_frame()
            if capture is None or current is None or self._limits is None:
                raise RuntimeError("capture, command, and limits are required to Return")
            command = self._return_trajectory(current.q, capture.q_sdk, self._limits)
            validator = getattr(self.planner, "validate_return", None)
            if validator is not None:
                validator(current.q, capture.q_sdk)
            executor = self._executor_factory()
            self._executor = executor
            self._return_completed = False
            self._state = MotionState.RETURNING
            self._reasons = ()

        executor.start(
            command,
            lambda q, index: self.session.submit_arm_configuration(
                RobotConfiguration.from_sdk(q)
            ),
        )

    def release_control(self) -> None:
        with self._lock:
            if not self._return_completed or self._state is not MotionState.COMPLETE:
                raise RuntimeError("Return to capture must complete before Release")
            status = self.session.status()
            if status.state is not ControlState.ACTIVE:
                raise RuntimeError("session must be ACTIVE before Release")
            if status.lowstate_age_s is None or status.lowstate_age_s > 0.10:
                raise RuntimeError("fresh LowState is required before Release")
            if status.recent_deadline_miss_count:
                raise RuntimeError("recent DDS deadline misses block Release")
            capture_error = self.session.capture_arm_error_rad()
            if capture_error is None or capture_error > self._return_tolerance_rad:
                raise RuntimeError("capture arm error blocks Release")
            command = self.session.latest_command_frame()
            lowstate = self.session.latest_lowstate()
            if command is None or lowstate is None:
                raise RuntimeError("command and LowState are required before Release")
            fixed_error = float(
                np.max(
                    np.abs(
                        command.q[FIXED_SDK_INDICES]
                        - lowstate.q_joint[FIXED_SDK_INDICES]
                    )
                )
            )
            if fixed_error > 0.02:
                raise RuntimeError("fixed-axis tracking error blocks Release")
        self.session.release_control()

    def poll(self) -> None:
        with self._lock:
            state = self._state
            executor = self._executor
        if state not in (MotionState.EXECUTING, MotionState.RETURNING) or executor is None:
            return
        session_status = self.session.status()
        executor_status = executor.status()
        if session_status.state is ControlState.FAULT_LOCKED:
            executor.freeze()
            with self._lock:
                self._state = MotionState.ABORTED
                self._reasons = (session_status.fault_reason or "session_fault",)
            self._finish_recorder("aborted")
            return
        if executor_status.max_lateness_s > 0.050:
            executor.freeze()
            try:
                self.session.freeze_arms()
            except RuntimeError:
                pass
            with self._lock:
                self._state = MotionState.ABORTED
                self._reasons = ("executor_lateness_abort",)
            self._finish_recorder("aborted")
            return
        if executor_status.aborted:
            with self._lock:
                self._state = MotionState.ABORTED
                self._reasons = (executor_status.error or "executor_aborted",)
            self._finish_recorder("aborted")
            return
        if not executor_status.completed:
            return
        if state is MotionState.RETURNING:
            with self._lock:
                self._return_completed = True
                self._state = MotionState.COMPLETE
            return
        reasons: list[str] = []
        if (
            self._run_start_misses is not None
            and session_status.deadline_miss_count > self._run_start_misses
        ):
            reasons.append("dds_deadline_miss")
        if executor_status.skipped_samples:
            reasons.append("executor_skipped_samples")
        if executor_status.max_lateness_s > 0.005:
            reasons.append("executor_lateness")
        rate = session_status.publish_rate_hz
        if rate is None or not 95.0 <= rate <= 105.0:
            reasons.append("native_publish_rate")
        with self._lock:
            self._state = MotionState.ABORTED if reasons else MotionState.COMPLETE
            self._reasons = tuple(reasons)
        self._finish_recorder("failed" if reasons else "passed")

    def status(self) -> MotionStatus:
        with self._lock:
            plan = self._plan
            executor_status = None if self._executor is None else self._executor.status()
            return MotionStatus(
                state=self._state,
                progress=self._progress,
                plan_generation=self._generation,
                reasons=self._reasons,
                planned_duration_s=None if plan is None else plan.command.duration_s,
                max_position_residual_m=None if plan is None else plan.max_position_residual_m,
                max_orientation_residual_rad=None if plan is None else plan.max_orientation_residual_rad,
                max_joint_velocity_rad_s=None if plan is None else plan.command.max_joint_velocity_rad_s,
                max_joint_acceleration_rad_s2=None if plan is None else plan.command.max_joint_acceleration_rad_s2,
                executor=executor_status,
                return_completed=self._return_completed,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            planner_thread = self._planner_thread
            executor = self._executor
        if executor is not None:
            executor.freeze()
            executor.join(timeout=2.0)
        if planner_thread is not None:
            planner_thread.join(timeout=10.0)
            if planner_thread.is_alive():
                raise TimeoutError("planner worker did not stop")
        self._finish_recorder("aborted")

    def _plan_worker(
        self,
        generation: int,
        capture: RobotConfiguration,
        spec: ProfileSpec,
        limits: TrajectoryLimits,
    ) -> None:
        def progress(completed: int, total: int) -> None:
            with self._lock:
                if generation == self._generation and total > 0:
                    self._progress = min(1.0, completed / total)

        try:
            hands = self.ik.forward(capture)
            plan = self.planner.plan(
                capture,
                hands,
                spec,
                limits,
                rate_hz=self._trajectory_rate_hz,
                progress=progress,
            )
        except PlanFailure as exc:
            with self._lock:
                if generation == self._generation and not self._closed:
                    self._state = MotionState.ABORTED
                    self._reasons = exc.reasons
            return
        except Exception as exc:
            with self._lock:
                if generation == self._generation and not self._closed:
                    self._state = MotionState.ABORTED
                    self._reasons = (f"planning_error:{exc}",)
            return
        with self._lock:
            if generation != self._generation or self._closed:
                return
            self._plan = plan
            self._planned_generation = generation
            self._progress = 1.0
            self._state = MotionState.PREVIEW_READY

    def _finish_recorder(self, result: str) -> None:
        with self._lock:
            recorder = self._recorder
            self._recorder = None
        if recorder is None:
            return
        try:
            timing_samples = getattr(self._executor, "timing_samples", None)
            if timing_samples is not None:
                recorder.record_event("executor_timing", float(self._clock()), {
                    "samples": [asdict(row) for row in timing_samples()],
                    "complete_attempts_only": True,
                })
            recorder.finish(result)
        except Exception as exc:
            with self._lock:
                self._state = MotionState.ABORTED
                self._reasons = self._reasons + (f"log_finalize_error:{exc}",)

    @staticmethod
    def _return_trajectory(
        start_q: np.ndarray,
        capture_q: np.ndarray,
        limits: TrajectoryLimits,
    ) -> ArmJointTrajectory:
        duration = 1.0
        start = np.asarray(start_q, dtype=np.float64)
        target = np.asarray(capture_q, dtype=np.float64)
        for _ in range(4):
            intervals = max(1, int(round(duration * 100.0)))
            s = np.linspace(0.0, 1.0, intervals + 1)
            blend = 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3
            q = start[None, :] + blend[:, None] * (target - start)[None, :]
            q[:, FIXED_SDK_INDICES] = target[FIXED_SDK_INDICES]
            velocities = np.diff(q[:, ARM_SDK_INDICES], axis=0) * 100.0
            accelerations = np.diff(velocities, axis=0) * 100.0
            max_velocity = float(np.max(np.abs(velocities), initial=0.0))
            max_acceleration = float(np.max(np.abs(accelerations), initial=0.0))
            scale = max(
                1.0,
                max_velocity / limits.max_joint_velocity_rad_s,
                math.sqrt(max_acceleration / limits.max_joint_acceleration_rad_s2),
            )
            if scale <= 1.0 + 1e-12:
                return ArmJointTrajectory(
                    100.0, q, intervals / 100.0, max_velocity, max_acceleration
                )
            duration *= scale * 1.01
        raise RuntimeError("capture return time scaling failed")


__all__ = ["BimanualMotionController", "MotionState", "MotionStatus"]
