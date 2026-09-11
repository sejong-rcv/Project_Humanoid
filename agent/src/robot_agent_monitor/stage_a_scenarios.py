"""Synthetic end-to-end replays for the fixed Stage-A executive."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .approach_contracts import VlaStatus
from .approach_scenarios import make_approach_scenario_source
from .approach_sources import materialize_approach_trace
from .approach_coordinator import SimulatedVlaAdapter
from .contracts import TraceRunMetadata, TransportKind
from .scenarios import make_scenario_source
from .sources import materialize_trace
from .stage_a_adapters import (
    ApproachReplayAdapter,
    ObservationIngressAdapter,
    SimulatedSkillAdapter,
    make_task_replay_adapters,
)
from .stage_a_contracts import (
    RecoveryDecision,
    StageASnapshot,
    StageAStatus,
    StageAStep,
    StepOutcome,
    StepResult,
)
from .stage_a_executive import StageAExecutive


@dataclass(frozen=True, slots=True)
class StageAReplayAction:
    schema_version: str
    run_id: str
    seq: int
    t_s: float
    action: str
    requested_step: StageAStep | None = None
    recovery_decision: str | None = None
    pushed_observation_seq: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "seq": self.seq,
            "t_s": self.t_s,
            "action": self.action,
            "requested_step": (
                self.requested_step.value
                if self.requested_step is not None
                else None
            ),
            "recovery_decision": self.recovery_decision,
            "pushed_observation_seq": self.pushed_observation_seq,
        }


@dataclass(frozen=True, slots=True)
class StageAEvaluation:
    metadata: TraceRunMetadata
    actions: tuple[StageAReplayAction, ...]
    snapshots: tuple[StageASnapshot, ...]
    adapter_summary: dict[str, object]


STAGE_A_SCENARIO_NAMES = (
    "stage_a_success",
    "stage_a_retry",
    "stage_a_ingress",
    "stage_a_ingress_timeout",
)
STAGE_A_SCENARIO_DESCRIPTIONS = {
    "stage_a_success": "Existing monitors compose through the full fixed path",
    "stage_a_retry": "Lift failure pauses for an Agent RETRY decision",
    "stage_a_ingress": "Approach observations are pushed after execution starts",
    "stage_a_ingress_timeout": "Missing runtime approach input requires recovery",
}


def evaluate_stage_a_scenario(name: str) -> StageAEvaluation:
    if name == "stage_a_success":
        return _evaluate_success()
    if name == "stage_a_retry":
        return _evaluate_retry()
    if name == "stage_a_ingress":
        return _evaluate_ingress()
    if name == "stage_a_ingress_timeout":
        return _evaluate_ingress_timeout()
    raise ValueError(f"unknown Stage-A scenario: {name}")


def _evaluate_success() -> StageAEvaluation:
    run_id = "stage-a-success-001"
    task_run = materialize_trace(make_scenario_source("success"))
    approach_run = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    adapters = make_task_replay_adapters(task_run)
    approach = ApproachReplayAdapter(approach_run)
    adapters[StageAStep.VLA_APPROACH] = approach
    executive = StageAExecutive(adapters)

    first = executive.start_stage_a(run_id, t_s=0.0)
    actions = [
        StageAReplayAction("0.1", run_id, 0, 0.0, "START", first.phase)
    ]
    snapshots = [first]
    for seq in range(1, 33):
        action = StageAReplayAction(
            "0.1",
            run_id,
            seq,
            float(seq),
            "TICK",
            snapshots[-1].phase,
        )
        actions.append(action)
        snapshots.append(executive.tick(action.t_s))
        if snapshots[-1].status is not StageAStatus.RUNNING:
            break

    return StageAEvaluation(
        metadata=TraceRunMetadata(
            run_id=run_id,
            data_origin="SYNTHETIC",
            source_id="built-in:stage_a_success",
            transport_kind=TransportKind.BUILTIN_SCENARIO,
        ),
        actions=tuple(actions),
        snapshots=tuple(snapshots),
        adapter_summary={
            "kind": "SIMULATED_REPLAY",
            "actuation_authority": "NONE",
            "approach_stop_request_count": approach.stop_request_count,
            "uses_existing_approach_monitor": True,
            "uses_existing_task_monitor": True,
        },
    )


def _evaluate_retry() -> StageAEvaluation:
    run_id = "stage-a-retry-001"
    normal_steps = (
        StageAStep.OBSERVE,
        StageAStep.VLA_APPROACH,
        StageAStep.GRASP,
        StageAStep.LIFT,
        StageAStep.HOLD,
        StageAStep.SETDOWN,
    )
    adapters = {
        step: SimulatedSkillAdapter(
            step,
            attempts=((StepResult(StepOutcome.SUCCEEDED, "SIMULATED_SUCCESS"),),),
        )
        for step in normal_steps
    }
    adapters[StageAStep.LIFT] = SimulatedSkillAdapter(
        StageAStep.LIFT,
        attempts=(
            (StepResult(StepOutcome.FAILED, "LIFT_STALLED"),),
            (StepResult(StepOutcome.SUCCEEDED, "LIFT_RETRY_SUCCEEDED"),),
        ),
    )
    executive = StageAExecutive(adapters)
    first = executive.start_stage_a(run_id, t_s=0.0)
    actions = [
        StageAReplayAction("0.1", run_id, 0, 0.0, "START", first.phase)
    ]
    snapshots = [first]
    recovery_decisions = 0
    for seq in range(1, 33):
        t_s = float(seq)
        if snapshots[-1].status is StageAStatus.RECOVERY_REQUIRED:
            action = StageAReplayAction(
                "0.1",
                run_id,
                seq,
                t_s,
                "RECOVERY_DECISION",
                snapshots[-1].phase,
                RecoveryDecision.RETRY.value,
            )
            snapshot = executive.submit_recovery_decision(
                RecoveryDecision.RETRY,
                t_s=t_s,
            )
            recovery_decisions += 1
        else:
            action = StageAReplayAction(
                "0.1",
                run_id,
                seq,
                t_s,
                "TICK",
                snapshots[-1].phase,
            )
            snapshot = executive.tick(t_s)
        actions.append(action)
        snapshots.append(snapshot)
        if snapshot.status in (StageAStatus.SUCCEEDED, StageAStatus.ABORTED):
            break

    return StageAEvaluation(
        metadata=TraceRunMetadata(
            run_id=run_id,
            data_origin="SYNTHETIC",
            source_id="built-in:stage_a_retry",
            transport_kind=TransportKind.BUILTIN_SCENARIO,
        ),
        actions=tuple(actions),
        snapshots=tuple(snapshots),
        adapter_summary={
            "kind": "SIMULATED",
            "actuation_authority": "NONE",
            "agent_recovery_decisions": recovery_decisions,
            "uses_existing_approach_monitor": False,
            "uses_existing_task_monitor": False,
        },
    )


def _evaluate_ingress() -> StageAEvaluation:
    run_id = "stage-a-ingress-001"
    task_run = materialize_trace(make_scenario_source("success"))
    approach_run = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    lifecycle = SimulatedVlaAdapter(
        tuple((sample.t_s, sample.vla_status) for sample in approach_run.samples)
    )
    ingress = ObservationIngressAdapter(lifecycle, input_timeout_s=0.5)
    adapters = make_task_replay_adapters(task_run)
    adapters[StageAStep.VLA_APPROACH] = ingress
    executive = StageAExecutive(adapters)

    first = executive.start_stage_a(run_id, t_s=0.0)
    actions = [
        StageAReplayAction("0.1", run_id, 0, 0.0, "START", first.phase)
    ]
    snapshots = [first]
    observation_index = 0
    for seq in range(1, 33):
        active_step = snapshots[-1].phase
        pushed_seq: int | None = None
        action_name = "TICK"
        if active_step is StageAStep.VLA_APPROACH:
            sample = replace(
                approach_run.samples[observation_index],
                run_id=run_id,
                data_origin="SYNTHETIC_RUNTIME",
                source_id="manual-producer:stage_a_ingress",
            )
            ingress.push(sample)
            pushed_seq = sample.seq
            observation_index += 1
            action_name = "PUSH_AND_TICK"
        action = StageAReplayAction(
            "0.1",
            run_id,
            seq,
            float(seq),
            action_name,
            active_step,
            pushed_observation_seq=pushed_seq,
        )
        actions.append(action)
        snapshots.append(executive.tick(action.t_s))
        if snapshots[-1].status is not StageAStatus.RUNNING:
            break

    return StageAEvaluation(
        metadata=TraceRunMetadata(
            run_id=run_id,
            data_origin="SYNTHETIC_RUNTIME",
            source_id="manual-producer:stage_a_ingress",
            transport_kind=TransportKind.BUILTIN_SCENARIO,
        ),
        actions=tuple(actions),
        snapshots=tuple(snapshots),
        adapter_summary={
            "kind": "RUNTIME_INGRESS",
            "actuation_authority": "NONE",
            "observations_pushed": observation_index,
            "approach_stop_request_count": lifecycle.request_count,
            "uses_existing_approach_monitor": True,
            "uses_existing_task_monitor": True,
        },
    )


def _evaluate_ingress_timeout() -> StageAEvaluation:
    run_id = "stage-a-ingress-timeout-001"
    ingress = ObservationIngressAdapter(
        SimulatedVlaAdapter(((0.0, VlaStatus.RUNNING),)),
        input_timeout_s=0.5,
    )
    normal_steps = (
        StageAStep.OBSERVE,
        StageAStep.GRASP,
        StageAStep.LIFT,
        StageAStep.HOLD,
        StageAStep.SETDOWN,
    )
    adapters = {
        step: SimulatedSkillAdapter(
            step,
            attempts=((StepResult(StepOutcome.SUCCEEDED, "SIMULATED_SUCCESS"),),),
        )
        for step in normal_steps
    }
    adapters[StageAStep.VLA_APPROACH] = ingress
    executive = StageAExecutive(adapters)

    first = executive.start_stage_a(run_id, t_s=0.0)
    actions = [
        StageAReplayAction("0.1", run_id, 0, 0.0, "START", first.phase)
    ]
    snapshots = [first]
    for seq, t_s in enumerate((1.0, 1.49, 1.5), start=1):
        action = StageAReplayAction(
            "0.1",
            run_id,
            seq,
            t_s,
            "TICK",
            snapshots[-1].phase,
        )
        actions.append(action)
        snapshots.append(executive.tick(t_s))

    return StageAEvaluation(
        metadata=TraceRunMetadata(
            run_id=run_id,
            data_origin="SYNTHETIC_RUNTIME",
            source_id="manual-producer:stage_a_ingress_timeout",
            transport_kind=TransportKind.BUILTIN_SCENARIO,
        ),
        actions=tuple(actions),
        snapshots=tuple(snapshots),
        adapter_summary={
            "kind": "RUNTIME_INGRESS",
            "actuation_authority": "NONE",
            "observations_pushed": 0,
            "input_timeout_s": 0.5,
            "uses_existing_approach_monitor": True,
            "uses_existing_task_monitor": False,
        },
    )
