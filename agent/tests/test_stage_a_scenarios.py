from robot_agent_monitor.stage_a_contracts import (
    RecoveryDecision,
    StageAStatus,
    StageAStep,
)
from robot_agent_monitor.stage_a_scenarios import (
    STAGE_A_SCENARIO_NAMES,
    evaluate_stage_a_scenario,
)


def test_integrated_success_scenario_serializes_full_fixed_path() -> None:
    assert STAGE_A_SCENARIO_NAMES[0] == "stage_a_success"

    evaluation = evaluate_stage_a_scenario("stage_a_success")

    assert len(evaluation.actions) == len(evaluation.snapshots)
    assert evaluation.metadata.data_origin == "SYNTHETIC"
    assert evaluation.snapshots[-1].phase is StageAStep.DONE
    assert evaluation.snapshots[-1].status is StageAStatus.SUCCEEDED
    assert evaluation.adapter_summary == {
        "kind": "SIMULATED_REPLAY",
        "actuation_authority": "NONE",
        "approach_stop_request_count": 1,
        "uses_existing_approach_monitor": True,
        "uses_existing_task_monitor": True,
    }


def test_retry_scenario_records_agent_decision_before_resuming() -> None:
    assert STAGE_A_SCENARIO_NAMES[:2] == ("stage_a_success", "stage_a_retry")

    evaluation = evaluate_stage_a_scenario("stage_a_retry")
    recovery_index = next(
        index
        for index, snapshot in enumerate(evaluation.snapshots)
        if snapshot.status is StageAStatus.RECOVERY_REQUIRED
    )

    assert evaluation.snapshots[recovery_index].phase is StageAStep.LIFT
    assert evaluation.actions[recovery_index + 1].action == "RECOVERY_DECISION"
    assert (
        evaluation.actions[recovery_index + 1].recovery_decision
        == RecoveryDecision.RETRY.value
    )
    assert evaluation.snapshots[recovery_index + 1].phase is StageAStep.LIFT
    assert evaluation.snapshots[recovery_index + 1].status is StageAStatus.RUNNING
    assert evaluation.snapshots[-1].phase is StageAStep.DONE
    assert evaluation.snapshots[-1].status is StageAStatus.SUCCEEDED


def test_ingress_scenario_pushes_observations_during_execution() -> None:
    assert "stage_a_ingress" in STAGE_A_SCENARIO_NAMES

    evaluation = evaluate_stage_a_scenario("stage_a_ingress")
    pushed = [
        action
        for action in evaluation.actions
        if action.action == "PUSH_AND_TICK"
    ]

    assert [action.pushed_observation_seq for action in pushed] == [0, 1, 2, 3, 4]
    assert evaluation.snapshots[-1].phase is StageAStep.DONE
    assert evaluation.snapshots[-1].status is StageAStatus.SUCCEEDED
    assert evaluation.adapter_summary["kind"] == "RUNTIME_INGRESS"
    assert evaluation.adapter_summary["observations_pushed"] == 5
    assert evaluation.adapter_summary["actuation_authority"] == "NONE"


def test_ingress_timeout_scenario_stops_for_agent_recovery() -> None:
    assert "stage_a_ingress_timeout" in STAGE_A_SCENARIO_NAMES

    evaluation = evaluate_stage_a_scenario("stage_a_ingress_timeout")
    final = evaluation.snapshots[-1]

    assert final.phase is StageAStep.VLA_APPROACH
    assert final.status is StageAStatus.RECOVERY_REQUIRED
    assert final.uncertain is True
    assert final.source_reason == "APPROACH_OBSERVATION_TIMEOUT"
    assert evaluation.adapter_summary["observations_pushed"] == 0
