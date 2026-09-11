"""Fixed-path deterministic executive for the Stage-A research loop."""

from __future__ import annotations

from threading import Condition
from typing import Mapping, Protocol

from .stage_a_contracts import (
    RecoveryDecision,
    StageAEvidenceItem,
    StageASnapshot,
    StageAStatus,
    StageAStep,
    StepOutcome,
)


class SkillLifecycleAdapter(Protocol):
    def start(self, run_id: str, t_s: float) -> None:
        raise NotImplementedError

    def poll(self, t_s: float):
        raise NotImplementedError

    def cancel(self, reason: str, t_s: float) -> None:
        raise NotImplementedError


_NORMAL_STEPS = (
    StageAStep.OBSERVE,
    StageAStep.VLA_APPROACH,
    StageAStep.GRASP,
    StageAStep.LIFT,
    StageAStep.HOLD,
    StageAStep.SETDOWN,
)

_ACTIVE_SKILL = {
    StageAStep.PREPARE_HANDS: "PREPARE_HANDS",
    StageAStep.OBSERVE: "OBSERVE_OBJECT",
    StageAStep.VLA_APPROACH: "VLA_APPROACH",
    StageAStep.GRASP: "GRASP_OBJECT",
    StageAStep.LIFT: "LIFT_AND_HOLD",
    StageAStep.HOLD: "LIFT_AND_HOLD",
    StageAStep.SETDOWN: "SETDOWN_OBJECT",
    StageAStep.DONE: "NONE",
}

_RECOVERY_OPTIONS = (
    RecoveryDecision.RETRY,
    RecoveryDecision.REOBSERVE,
    RecoveryDecision.SETDOWN,
    RecoveryDecision.ABORT,
)


class StageAExecutive:
    def __init__(
        self,
        adapters: Mapping[StageAStep, SkillLifecycleAdapter],
    ) -> None:
        self._adapters = dict(adapters)
        self._run_id: str | None = None
        self._seq = -1
        self._phase = StageAStep.IDLE
        self._snapshot: StageASnapshot | None = None
        self._events: dict[str, StageASnapshot] = {}
        self._condition = Condition()

    def start_stage_a(
        self,
        run_id: str,
        *,
        t_s: float,
        prepare_hands: bool = False,
    ) -> StageASnapshot:
        self._run_id = run_id
        self._seq = 0
        self._phase = (
            StageAStep.PREPARE_HANDS if prepare_hands else StageAStep.OBSERVE
        )
        self._adapters[self._phase].start(run_id, t_s)
        snapshot = StageASnapshot(
            run_id=run_id,
            seq=self._seq,
            t_s=t_s,
            phase=self._phase,
            status=StageAStatus.RUNNING,
            active_skill=_ACTIVE_SKILL[self._phase],
            primary_reason="TASK_STARTED",
            event_id=self._event_id(),
            evidence=(
                StageAEvidenceItem(
                    "task_started",
                    {
                        "initial_step": self._phase.value,
                        "prepare_hands": prepare_hands,
                    },
                ),
            ),
        )
        return self._publish(snapshot)

    def tick(self, t_s: float) -> StageASnapshot:
        assert self._run_id is not None
        if self._snapshot is None or self._snapshot.status is not StageAStatus.RUNNING:
            raise RuntimeError("Stage-A executive is not running")
        result = self._adapters[self._phase].poll(t_s)
        if result.outcome in (
            StepOutcome.FAILED,
            StepOutcome.UNKNOWN,
            StepOutcome.TIMEOUT,
            StepOutcome.SAFETY_STOPPED,
        ):
            self._seq += 1
            safety_stopped = result.outcome is StepOutcome.SAFETY_STOPPED
            uncertain = result.outcome is StepOutcome.UNKNOWN
            snapshot = StageASnapshot(
                run_id=self._run_id,
                seq=self._seq,
                t_s=t_s,
                phase=self._phase,
                status=(
                    StageAStatus.SAFETY_STOPPED
                    if safety_stopped
                    else StageAStatus.RECOVERY_REQUIRED
                ),
                active_skill=_ACTIVE_SKILL[self._phase],
                primary_reason=(
                    "SAFETY_STOPPED"
                    if safety_stopped
                    else f"STEP_{result.outcome.value}"
                ),
                event_id=self._event_id(),
                source_reason=result.source_reason,
                recovery_options=() if safety_stopped else _RECOVERY_OPTIONS,
                uncertain=uncertain,
                uncertainty_reasons=(
                    (result.source_reason,) if uncertain else ()
                ),
                evidence=result.evidence
                + (
                    StageAEvidenceItem(
                        "step_outcome",
                        {
                            "step": self._phase.value,
                            "outcome": result.outcome.value,
                            "source_reason": result.source_reason,
                        },
                    ),
                ),
            )
            return self._publish(snapshot)
        if result.outcome is StepOutcome.RUNNING:
            self._seq += 1
            snapshot = StageASnapshot(
                run_id=self._run_id,
                seq=self._seq,
                t_s=t_s,
                phase=self._phase,
                status=StageAStatus.RUNNING,
                active_skill=_ACTIVE_SKILL[self._phase],
                primary_reason="STEP_RUNNING",
                event_id=self._event_id(),
                source_reason=result.source_reason,
                evidence=result.evidence
                + (
                    StageAEvidenceItem(
                        "step_outcome",
                        {
                            "step": self._phase.value,
                            "outcome": result.outcome.value,
                            "source_reason": result.source_reason,
                        },
                    ),
                ),
            )
            return self._publish(snapshot)
        if result.outcome is not StepOutcome.SUCCEEDED:
            raise NotImplementedError(result.outcome)

        previous = self._phase
        if previous is StageAStep.PREPARE_HANDS:
            self._phase = StageAStep.OBSERVE
        else:
            index = _NORMAL_STEPS.index(previous)
            self._phase = (
                StageAStep.DONE
                if index == len(_NORMAL_STEPS) - 1
                else _NORMAL_STEPS[index + 1]
            )
        self._seq += 1
        status = (
            StageAStatus.SUCCEEDED
            if self._phase is StageAStep.DONE
            else StageAStatus.RUNNING
        )
        if self._phase is not StageAStep.DONE:
            self._adapters[self._phase].start(self._run_id, t_s)
        snapshot = StageASnapshot(
            run_id=self._run_id,
            seq=self._seq,
            t_s=t_s,
            phase=self._phase,
            status=status,
            active_skill=_ACTIVE_SKILL[self._phase],
            primary_reason=(
                "TASK_COMPLETED"
                if self._phase is StageAStep.DONE
                else "STEP_SUCCEEDED"
            ),
            event_id=self._event_id(),
            source_reason=result.source_reason,
            evidence=result.evidence
            + (
                StageAEvidenceItem(
                    "step_transition",
                    {
                        "from": previous.value,
                        "to": self._phase.value,
                        "source_reason": result.source_reason,
                    },
                ),
            ),
        )
        return self._publish(snapshot)

    def submit_recovery_decision(
        self,
        decision: RecoveryDecision,
        *,
        t_s: float,
    ) -> StageASnapshot:
        assert self._run_id is not None
        if self._snapshot is None or (
            self._snapshot.status is not StageAStatus.RECOVERY_REQUIRED
        ):
            raise RuntimeError("no recovery decision is pending")
        if decision is RecoveryDecision.ABORT:
            return self.abort_stage_a("AGENT_RECOVERY_ABORT", t_s=t_s)
        if decision is RecoveryDecision.REOBSERVE:
            self._phase = StageAStep.OBSERVE
        elif decision is RecoveryDecision.SETDOWN:
            self._phase = StageAStep.SETDOWN
        elif decision is not RecoveryDecision.RETRY:
            raise ValueError(f"unsupported recovery decision: {decision}")
        self._adapters[self._phase].start(self._run_id, t_s)
        self._seq += 1
        snapshot = StageASnapshot(
            run_id=self._run_id,
            seq=self._seq,
            t_s=t_s,
            phase=self._phase,
            status=StageAStatus.RUNNING,
            active_skill=_ACTIVE_SKILL[self._phase],
            primary_reason=f"RECOVERY_{decision.value}",
            event_id=self._event_id(),
            evidence=(
                StageAEvidenceItem(
                    "recovery_decision",
                    {
                        "decision": decision.value,
                        "next_step": self._phase.value,
                    },
                ),
            ),
        )
        return self._publish(snapshot)

    def abort_stage_a(self, reason: str, *, t_s: float) -> StageASnapshot:
        assert self._run_id is not None
        if self._snapshot is not None and (
            self._snapshot.status is StageAStatus.RUNNING
        ):
            self._adapters[self._phase].cancel(reason, t_s)
        self._seq += 1
        snapshot = StageASnapshot(
            run_id=self._run_id,
            seq=self._seq,
            t_s=t_s,
            phase=self._phase,
            status=StageAStatus.ABORTED,
            active_skill="NONE",
            primary_reason="ABORTED",
            event_id=self._event_id(),
            source_reason=reason,
            evidence=(
                StageAEvidenceItem(
                    "abort",
                    {"step": self._phase.value, "reason": reason},
                ),
            ),
        )
        return self._publish(snapshot)

    def get_stage_a_snapshot(self) -> StageASnapshot | None:
        with self._condition:
            return self._snapshot

    def wait_for_stage_a_event(self, timeout_s: float) -> StageASnapshot | None:
        with self._condition:
            if self._snapshot is not None:
                return self._snapshot
            self._condition.wait_for(
                lambda: self._snapshot is not None,
                timeout=timeout_s,
            )
            return self._snapshot

    def get_stage_a_evidence(
        self,
        event_id: str,
    ) -> tuple[StageAEvidenceItem, ...]:
        with self._condition:
            try:
                return self._events[event_id].evidence
            except KeyError:
                raise KeyError(f"unknown Stage-A event: {event_id}") from None

    def _event_id(self) -> str:
        assert self._run_id is not None
        return f"{self._run_id}:{self._seq}"

    def _publish(self, snapshot: StageASnapshot) -> StageASnapshot:
        with self._condition:
            self._snapshot = snapshot
            self._events[snapshot.event_id] = snapshot
            self._condition.notify_all()
            return snapshot
