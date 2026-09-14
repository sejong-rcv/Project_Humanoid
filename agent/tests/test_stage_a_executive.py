from robot_agent_monitor.stage_a_adapters import SimulatedSkillAdapter
from robot_agent_monitor.stage_a_contracts import (
    ActuationAuthority,
    RecoveryDecision,
    StageAStatus,
    StageAStep,
    StepOutcome,
    StepResult,
)
import pytest

from robot_agent_monitor.stage_a_executive import StageAExecutive


NORMAL_STEPS = (
    StageAStep.OBSERVE,
    StageAStep.VLA_APPROACH,
    StageAStep.GRASP,
    StageAStep.LIFT,
    StageAStep.HOLD,
    StageAStep.SETDOWN,
)


def _success_adapters() -> dict[StageAStep, SimulatedSkillAdapter]:
    return {
        step: SimulatedSkillAdapter(
            step,
            attempts=((StepResult(StepOutcome.SUCCEEDED, "SIMULATED_SUCCESS"),),),
        )
        for step in NORMAL_STEPS
    }


def test_normal_path_advances_deterministically_to_done() -> None:
    adapters = _success_adapters()
    executive = StageAExecutive(adapters)

    snapshot = executive.start_stage_a("stage-a-success", t_s=0.0)
    assert snapshot.phase is StageAStep.OBSERVE
    assert snapshot.status is StageAStatus.RUNNING

    expected_phases = (
        StageAStep.VLA_APPROACH,
        StageAStep.GRASP,
        StageAStep.LIFT,
        StageAStep.HOLD,
        StageAStep.SETDOWN,
        StageAStep.DONE,
    )
    for t_s, expected_phase in enumerate(expected_phases, start=1):
        snapshot = executive.tick(float(t_s))
        assert snapshot.phase is expected_phase

    assert snapshot.status is StageAStatus.SUCCEEDED
    assert snapshot.active_skill == "NONE"
    assert all(
        adapter.actuation_authority is ActuationAuthority.NONE
        for adapter in adapters.values()
    )


def test_failed_step_waits_for_agent_retry_then_restarts_same_step() -> None:
    adapters = _success_adapters()
    adapters[StageAStep.LIFT] = SimulatedSkillAdapter(
        StageAStep.LIFT,
        attempts=(
            (StepResult(StepOutcome.FAILED, "LIFT_STALLED"),),
            (StepResult(StepOutcome.SUCCEEDED, "LIFT_RETRY_SUCCEEDED"),),
        ),
    )
    executive = StageAExecutive(adapters)
    executive.start_stage_a("stage-a-retry", t_s=0.0)
    executive.tick(1.0)
    executive.tick(2.0)
    executive.tick(3.0)

    failed = executive.tick(4.0)
    assert failed.phase is StageAStep.LIFT
    assert failed.status is StageAStatus.RECOVERY_REQUIRED
    assert failed.source_reason == "LIFT_STALLED"
    assert failed.recovery_options == (
        RecoveryDecision.RETRY,
        RecoveryDecision.REOBSERVE,
        RecoveryDecision.SETDOWN,
        RecoveryDecision.ABORT,
    )

    resumed = executive.submit_recovery_decision(
        RecoveryDecision.RETRY,
        t_s=5.0,
    )
    assert resumed.phase is StageAStep.LIFT
    assert resumed.status is StageAStatus.RUNNING
    assert executive.tick(6.0).phase is StageAStep.HOLD


def test_prepare_hands_is_agent_selected_not_part_of_default_path() -> None:
    prepare = SimulatedSkillAdapter(
        StageAStep.PREPARE_HANDS,
        attempts=((StepResult(StepOutcome.SUCCEEDED, "CANDIDATE_READY"),),),
    )

    default_adapters = _success_adapters()
    default_adapters[StageAStep.PREPARE_HANDS] = prepare
    default_run = StageAExecutive(default_adapters)
    assert default_run.start_stage_a("default", t_s=0.0).phase is StageAStep.OBSERVE
    assert prepare.start_count == 0

    selected_prepare = SimulatedSkillAdapter(
        StageAStep.PREPARE_HANDS,
        attempts=((StepResult(StepOutcome.SUCCEEDED, "CANDIDATE_READY"),),),
    )
    selected_adapters = _success_adapters()
    selected_adapters[StageAStep.PREPARE_HANDS] = selected_prepare
    selected_run = StageAExecutive(selected_adapters)
    snapshot = selected_run.start_stage_a(
        "with-prepare",
        t_s=0.0,
        prepare_hands=True,
    )
    assert snapshot.phase is StageAStep.PREPARE_HANDS
    assert selected_prepare.start_count == 1
    assert selected_run.tick(1.0).phase is StageAStep.OBSERVE


def test_agent_queries_expose_failure_event_and_evidence() -> None:
    adapters = _success_adapters()
    adapters[StageAStep.OBSERVE] = SimulatedSkillAdapter(
        StageAStep.OBSERVE,
        attempts=((StepResult(StepOutcome.FAILED, "OBJECT_NOT_VISIBLE"),),),
    )
    executive = StageAExecutive(adapters)
    executive.start_stage_a("query-run", t_s=0.0)

    failed = executive.tick(1.0)
    assert executive.get_stage_a_snapshot() == failed
    assert executive.wait_for_stage_a_event(0.0) == failed
    assert failed.event_id == "query-run:1"
    assert executive.get_stage_a_evidence(failed.event_id)[-1].to_dict() == {
        "rule": "step_outcome",
        "values": {
            "step": "OBSERVE",
            "outcome": "FAILED",
            "source_reason": "OBJECT_NOT_VISIBLE",
        },
    }
    payload = failed.to_dict()
    assert payload["phase"] == "OBSERVE"
    assert payload["status"] == "RECOVERY_REQUIRED"
    assert payload["recovery_options"] == [
        "RETRY",
        "REOBSERVE",
        "SETDOWN",
        "ABORT",
    ]


@pytest.mark.parametrize(
    ("outcome", "expected_status", "uncertain"),
    [
        (StepOutcome.UNKNOWN, StageAStatus.RECOVERY_REQUIRED, True),
        (StepOutcome.TIMEOUT, StageAStatus.RECOVERY_REQUIRED, False),
        (StepOutcome.SAFETY_STOPPED, StageAStatus.SAFETY_STOPPED, False),
    ],
)
def test_exceptional_outcomes_stop_normal_transitions(
    outcome: StepOutcome,
    expected_status: StageAStatus,
    uncertain: bool,
) -> None:
    adapters = _success_adapters()
    adapters[StageAStep.OBSERVE] = SimulatedSkillAdapter(
        StageAStep.OBSERVE,
        attempts=((StepResult(outcome, f"SOURCE_{outcome.value}"),),),
    )
    executive = StageAExecutive(adapters)
    executive.start_stage_a(f"run-{outcome.value}", t_s=0.0)

    snapshot = executive.tick(1.0)
    assert snapshot.phase is StageAStep.OBSERVE
    assert snapshot.status is expected_status
    assert snapshot.uncertain is uncertain
    assert bool(snapshot.recovery_options) is (
        expected_status is StageAStatus.RECOVERY_REQUIRED
    )
    with pytest.raises(RuntimeError, match="not running"):
        executive.tick(2.0)


@pytest.mark.parametrize(
    ("decision", "expected_phase", "expected_status"),
    [
        (RecoveryDecision.REOBSERVE, StageAStep.OBSERVE, StageAStatus.RUNNING),
        (RecoveryDecision.SETDOWN, StageAStep.SETDOWN, StageAStatus.RUNNING),
        (RecoveryDecision.ABORT, StageAStep.LIFT, StageAStatus.ABORTED),
    ],
)
def test_agent_recovery_decision_selects_the_next_state(
    decision: RecoveryDecision,
    expected_phase: StageAStep,
    expected_status: StageAStatus,
) -> None:
    adapters = _success_adapters()
    adapters[StageAStep.LIFT] = SimulatedSkillAdapter(
        StageAStep.LIFT,
        attempts=((StepResult(StepOutcome.FAILED, "LIFT_STALLED"),),),
    )
    executive = StageAExecutive(adapters)
    executive.start_stage_a(f"recover-{decision.value}", t_s=0.0)
    executive.tick(1.0)
    executive.tick(2.0)
    executive.tick(3.0)
    executive.tick(4.0)

    snapshot = executive.submit_recovery_decision(decision, t_s=5.0)
    assert snapshot.phase is expected_phase
    assert snapshot.status is expected_status
    assert snapshot.active_skill == (
        "NONE" if decision is RecoveryDecision.ABORT else _active_skill(expected_phase)
    )


def _active_skill(step: StageAStep) -> str:
    return {
        StageAStep.OBSERVE: "OBSERVE_OBJECT",
        StageAStep.SETDOWN: "SETDOWN_OBJECT",
    }[step]


def test_abort_cancels_the_active_skill_lifecycle_once() -> None:
    adapters = _success_adapters()
    executive = StageAExecutive(adapters)
    executive.start_stage_a("abort-running", t_s=0.0)

    snapshot = executive.abort_stage_a("USER_ABORT", t_s=0.5)

    assert snapshot.status is StageAStatus.ABORTED
    assert snapshot.phase is StageAStep.OBSERVE
    assert adapters[StageAStep.OBSERVE].cancel_count == 1
    assert adapters[StageAStep.OBSERVE].cancel_reasons == ("USER_ABORT",)
