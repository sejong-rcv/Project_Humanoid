"""Replaceable adapters for the Stage-A executive."""

from __future__ import annotations

from collections import deque
from threading import Lock

from .approach_contracts import (
    ApproachReason,
    ApproachRun,
    ApproachSample,
    ApproachSnapshot,
    ApproachStatus,
)
from .approach_coordinator import (
    ApproachCoordinator,
    SimulatedVlaAdapter,
    VlaLifecycleAdapter,
)
from .contracts import (
    ActiveSkill,
    MonitorStatus,
    Phase,
    TraceRun,
)
from .monitor import RuleBasedMonitor
from .stage_a_contracts import (
    ActuationAuthority,
    StageAEvidenceItem,
    StageAStep,
    StepOutcome,
    StepResult,
)


class SimulatedSkillAdapter:
    """Attempt-indexed deterministic lifecycle adapter with no actuation."""

    actuation_authority = ActuationAuthority.NONE

    def __init__(
        self,
        step: StageAStep,
        *,
        attempts: tuple[tuple[StepResult, ...], ...],
    ) -> None:
        self.step = step
        self._attempts = attempts
        self._start_count = 0
        self._active_results: tuple[StepResult, ...] | None = None
        self._result_index = 0
        self._cancel_reasons: list[str] = []

    @property
    def start_count(self) -> int:
        return self._start_count

    @property
    def cancel_count(self) -> int:
        return len(self._cancel_reasons)

    @property
    def cancel_reasons(self) -> tuple[str, ...]:
        return tuple(self._cancel_reasons)

    def start(self, run_id: str, t_s: float) -> None:
        attempt_index = min(self._start_count, len(self._attempts) - 1)
        self._active_results = self._attempts[attempt_index]
        self._result_index = 0
        self._start_count += 1

    def poll(self, t_s: float) -> StepResult:
        if self._active_results is None:
            raise RuntimeError("adapter has not been started")
        result = self._active_results[
            min(self._result_index, len(self._active_results) - 1)
        ]
        self._result_index += 1
        return result

    def cancel(self, reason: str, t_s: float) -> None:
        self._cancel_reasons.append(reason)
        self._active_results = None


class ApproachReplayAdapter:
    """Normalize the existing approach coordinator into one Stage-A step."""

    actuation_authority = ActuationAuthority.NONE

    def __init__(self, run: ApproachRun) -> None:
        self._run = run
        self._coordinator: ApproachCoordinator | None = None
        self._sample_index = 0

    @property
    def stop_request_count(self) -> int:
        if self._coordinator is None:
            return 0
        adapter = self._coordinator.adapter
        assert isinstance(adapter, SimulatedVlaAdapter)
        return adapter.request_count

    def start(self, run_id: str, t_s: float) -> None:
        schedule = tuple(
            (sample.t_s, sample.vla_status) for sample in self._run.samples
        )
        self._coordinator = ApproachCoordinator(SimulatedVlaAdapter(schedule))
        self._sample_index = 0

    def poll(self, t_s: float) -> StepResult:
        if self._coordinator is None:
            raise RuntimeError("adapter has not been started")
        if self._sample_index >= len(self._run.samples):
            return StepResult(
                StepOutcome.UNKNOWN,
                "APPROACH_INPUT_EXHAUSTED",
            )
        sample = self._run.samples[self._sample_index]
        self._sample_index += 1
        snapshot = self._coordinator.process(sample)
        return _approach_step_result(snapshot)

    def cancel(self, reason: str, t_s: float) -> None:
        self._coordinator = None


class ObservationIngressAdapter:
    """Accept approach observations after the Stage-A run has started."""

    actuation_authority = ActuationAuthority.NONE

    def __init__(
        self,
        lifecycle_adapter: VlaLifecycleAdapter,
        *,
        input_timeout_s: float,
    ) -> None:
        self._lifecycle_adapter = lifecycle_adapter
        self._input_timeout_s = input_timeout_s
        self._queue: deque[ApproachSample] = deque()
        self._lock = Lock()
        self._run_id: str | None = None
        self._coordinator: ApproachCoordinator | None = None
        self._started_t_s: float | None = None
        self._last_observation_t_s: float | None = None

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def start(self, run_id: str, t_s: float) -> None:
        with self._lock:
            self._run_id = run_id
            self._queue.clear()
            self._coordinator = ApproachCoordinator(self._lifecycle_adapter)
            self._started_t_s = t_s
            self._last_observation_t_s = None

    def push(self, sample: ApproachSample) -> None:
        with self._lock:
            if self._coordinator is None or self._run_id is None:
                raise RuntimeError("adapter has not been started")
            if sample.run_id != self._run_id:
                raise ValueError("observation run_id does not match active Stage-A run")
            self._queue.append(sample)

    def poll(self, t_s: float) -> StepResult:
        with self._lock:
            if self._coordinator is None:
                raise RuntimeError("adapter has not been started")
            if not self._queue:
                assert self._started_t_s is not None
                anchor_t_s = (
                    self._last_observation_t_s
                    if self._last_observation_t_s is not None
                    else self._started_t_s
                )
                elapsed_s = t_s - anchor_t_s
                if elapsed_s >= self._input_timeout_s:
                    return StepResult(
                        StepOutcome.UNKNOWN,
                        "APPROACH_OBSERVATION_TIMEOUT",
                        (
                            StageAEvidenceItem(
                                "approach_ingress:input_timeout",
                                {
                                    "elapsed_s": elapsed_s,
                                    "timeout_s": self._input_timeout_s,
                                },
                            ),
                        ),
                    )
                return StepResult(
                    StepOutcome.RUNNING,
                    "WAITING_FOR_APPROACH_OBSERVATION",
                )
            sample = self._queue.popleft()
            self._last_observation_t_s = t_s
            coordinator = self._coordinator
        return _approach_step_result(coordinator.process(sample))

    def cancel(self, reason: str, t_s: float) -> None:
        with self._lock:
            self._queue.clear()
            self._coordinator = None
            self._run_id = None
            self._started_t_s = None
            self._last_observation_t_s = None


def _approach_step_result(snapshot: ApproachSnapshot) -> StepResult:
    evidence = tuple(
        StageAEvidenceItem(f"approach:{item.rule}", item.values)
        for item in snapshot.evidence
    )
    if snapshot.transition_allowed:
        outcome = StepOutcome.SUCCEEDED
    elif snapshot.status is ApproachStatus.UNKNOWN:
        outcome = StepOutcome.UNKNOWN
    elif snapshot.status is ApproachStatus.FAILED:
        outcome = (
            StepOutcome.TIMEOUT
            if snapshot.primary_reason is ApproachReason.VLA_STOP_TIMEOUT
            else StepOutcome.FAILED
        )
    else:
        outcome = StepOutcome.RUNNING
    return StepResult(
        outcome,
        snapshot.primary_reason.value,
        evidence,
    )


_TASK_SKILL_BY_STEP = {
    StageAStep.OBSERVE: ActiveSkill.OBSERVE_OBJECT,
    StageAStep.GRASP: ActiveSkill.GRASP_OBJECT,
    StageAStep.LIFT: ActiveSkill.LIFT_AND_HOLD,
    StageAStep.HOLD: ActiveSkill.LIFT_AND_HOLD,
    StageAStep.SETDOWN: ActiveSkill.SETDOWN_OBJECT,
}


class _TaskReplaySession:
    def __init__(self, run: TraceRun) -> None:
        self.run = run
        self.monitor = RuleBasedMonitor()
        self.sample_index = 0

    def poll(self, step: StageAStep) -> StepResult:
        if self.sample_index >= len(self.run.samples):
            return StepResult(StepOutcome.UNKNOWN, "TASK_INPUT_EXHAUSTED")
        sample = self.run.samples[self.sample_index]
        expected_skill = _TASK_SKILL_BY_STEP[step]
        if sample.active_skill is not expected_skill:
            return StepResult(
                StepOutcome.UNKNOWN,
                "TASK_TRACE_STEP_MISMATCH",
                (
                    StageAEvidenceItem(
                        "task_adapter:step_mismatch",
                        {
                            "step": step.value,
                            "expected_skill": expected_skill.value,
                            "sample_skill": sample.active_skill.value,
                        },
                    ),
                ),
            )
        self.sample_index += 1
        snapshot = self.monitor.evaluate(sample)
        evidence = tuple(
            StageAEvidenceItem(f"task_monitor:{item.rule}", item.values)
            for item in snapshot.evidence
        )

        if snapshot.status is MonitorStatus.UNKNOWN:
            outcome = StepOutcome.UNKNOWN
        elif snapshot.status in (MonitorStatus.FAILED, MonitorStatus.STALLED):
            outcome = StepOutcome.FAILED
        elif self._step_succeeded(step, sample, snapshot):
            outcome = StepOutcome.SUCCEEDED
        else:
            outcome = StepOutcome.RUNNING

        source_reason = (
            snapshot.primary_reason.value
            if snapshot.primary_reason is not None
            else self._source_reason(step, outcome)
        )
        return StepResult(outcome, source_reason, evidence)

    @staticmethod
    def _step_succeeded(step, sample, snapshot) -> bool:
        if step is StageAStep.OBSERVE:
            return sample.signals.object_visible is True
        if step is StageAStep.GRASP:
            return sample.signals.bilateral_grasp_confirmed is True
        if step is StageAStep.LIFT:
            return snapshot.phase is Phase.HOLD
        if step is StageAStep.HOLD:
            return any(
                item.values.get("hold_complete") is True
                for item in snapshot.evidence
            )
        return snapshot.status is MonitorStatus.DONE

    @staticmethod
    def _source_reason(step: StageAStep, outcome: StepOutcome) -> str:
        if outcome is StepOutcome.RUNNING:
            return f"{step.value}_RUNNING"
        return {
            StageAStep.OBSERVE: "OBJECT_VISIBLE",
            StageAStep.GRASP: "BILATERAL_GRASP_CONFIRMED",
            StageAStep.LIFT: "TARGET_LIFT_REACHED",
            StageAStep.HOLD: "HOLD_COMPLETED",
            StageAStep.SETDOWN: "TASK_COMPLETED",
        }[step]


class TaskReplayAdapter:
    """One step view over a shared task-monitor replay session."""

    actuation_authority = ActuationAuthority.NONE

    def __init__(self, session: _TaskReplaySession, step: StageAStep) -> None:
        self._session = session
        self.step = step
        self._started = False

    def start(self, run_id: str, t_s: float) -> None:
        self._started = True

    def poll(self, t_s: float) -> StepResult:
        if not self._started:
            raise RuntimeError("adapter has not been started")
        return self._session.poll(self.step)

    def cancel(self, reason: str, t_s: float) -> None:
        self._started = False


def make_task_replay_adapters(
    run: TraceRun,
) -> dict[StageAStep, TaskReplayAdapter]:
    session = _TaskReplaySession(run)
    return {
        step: TaskReplayAdapter(session, step)
        for step in _TASK_SKILL_BY_STEP
    }
