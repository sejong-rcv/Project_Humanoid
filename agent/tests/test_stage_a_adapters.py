from dataclasses import replace

from robot_agent_monitor.approach_scenarios import make_approach_scenario_source
from robot_agent_monitor.approach_sources import materialize_approach_trace
from robot_agent_monitor.approach_coordinator import SimulatedVlaAdapter
from robot_agent_monitor.approach_contracts import VlaStatus
from robot_agent_monitor.scenarios import make_scenario_source
from robot_agent_monitor.sources import materialize_trace
from robot_agent_monitor.stage_a_adapters import (
    ApproachReplayAdapter,
    ObservationIngressAdapter,
    SimulatedSkillAdapter,
    make_task_replay_adapters,
)
from robot_agent_monitor.stage_a_contracts import (
    ActuationAuthority,
    StageAStatus,
    StageAStep,
    StepOutcome,
    StepResult,
)
from robot_agent_monitor.stage_a_executive import StageAExecutive


def test_approach_adapter_reuses_coordinator_until_ready_stable() -> None:
    run = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    adapter = ApproachReplayAdapter(run)
    adapter.start("stage-a-approach", 0.0)

    results = tuple(adapter.poll(float(index)) for index in range(5))

    assert tuple(result.outcome for result in results) == (
        StepOutcome.RUNNING,
        StepOutcome.RUNNING,
        StepOutcome.RUNNING,
        StepOutcome.RUNNING,
        StepOutcome.SUCCEEDED,
    )
    assert results[-1].source_reason == "READY_STABLE"
    assert adapter.stop_request_count == 1
    assert adapter.actuation_authority is ActuationAuthority.NONE


def test_task_adapters_reuse_one_monitor_across_lift_hold_and_setdown() -> None:
    run = materialize_trace(make_scenario_source("success"))
    adapters = make_task_replay_adapters(run)

    def outcomes(step: StageAStep, count: int) -> tuple[StepOutcome, ...]:
        adapter = adapters[step]
        adapter.start("stage-a-task", 0.0)
        return tuple(adapter.poll(float(index)).outcome for index in range(count))

    assert outcomes(StageAStep.OBSERVE, 1) == (StepOutcome.SUCCEEDED,)
    assert outcomes(StageAStep.GRASP, 1) == (StepOutcome.SUCCEEDED,)
    assert outcomes(StageAStep.LIFT, 3) == (
        StepOutcome.RUNNING,
        StepOutcome.RUNNING,
        StepOutcome.SUCCEEDED,
    )
    assert outcomes(StageAStep.HOLD, 1) == (StepOutcome.SUCCEEDED,)
    assert outcomes(StageAStep.SETDOWN, 2) == (
        StepOutcome.RUNNING,
        StepOutcome.SUCCEEDED,
    )
    assert all(
        adapter.actuation_authority is ActuationAuthority.NONE
        for adapter in adapters.values()
    )


def test_existing_monitors_compose_into_one_successful_stage_a_run() -> None:
    task_run = materialize_trace(make_scenario_source("success"))
    approach_run = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    adapters = make_task_replay_adapters(task_run)
    approach = ApproachReplayAdapter(approach_run)
    adapters[StageAStep.VLA_APPROACH] = approach
    executive = StageAExecutive(adapters)

    snapshots = [executive.start_stage_a("integrated-success", t_s=0.0)]
    for tick in range(1, 20):
        snapshots.append(executive.tick(float(tick)))
        if snapshots[-1].status is StageAStatus.SUCCEEDED:
            break

    assert snapshots[-1].phase is StageAStep.DONE
    assert snapshots[-1].status is StageAStatus.SUCCEEDED
    assert approach.stop_request_count == 1
    assert {snapshot.phase for snapshot in snapshots} >= {
        StageAStep.OBSERVE,
        StageAStep.VLA_APPROACH,
        StageAStep.GRASP,
        StageAStep.LIFT,
        StageAStep.HOLD,
        StageAStep.SETDOWN,
        StageAStep.DONE,
    }


def test_runtime_observation_push_advances_approach_to_grasp() -> None:
    run_id = "runtime-ingress-success"
    approach_run = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    lifecycle = SimulatedVlaAdapter(
        tuple((sample.t_s, sample.vla_status) for sample in approach_run.samples)
    )
    ingress = ObservationIngressAdapter(lifecycle, input_timeout_s=0.5)
    other_steps = (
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
        for step in other_steps
    }
    adapters[StageAStep.VLA_APPROACH] = ingress
    executive = StageAExecutive(adapters)

    executive.start_stage_a(run_id, t_s=0.0)
    assert executive.tick(1.0).phase is StageAStep.VLA_APPROACH

    snapshot = executive.get_stage_a_snapshot()
    for poll_index, sample in enumerate(approach_run.samples, start=2):
        ingress.push(replace(sample, run_id=run_id))
        snapshot = executive.tick(float(poll_index))

    assert snapshot is not None
    assert snapshot.phase is StageAStep.GRASP
    assert snapshot.status is StageAStatus.RUNNING
    assert snapshot.source_reason == "READY_STABLE"
    assert lifecycle.request_count == 1
    assert ingress.pending_count == 0
    assert ingress.actuation_authority is ActuationAuthority.NONE


def test_runtime_observation_timeout_requires_agent_recovery() -> None:
    ingress = ObservationIngressAdapter(
        SimulatedVlaAdapter(((0.0, VlaStatus.RUNNING),)),
        input_timeout_s=0.5,
    )
    other_steps = (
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
        for step in other_steps
    }
    adapters[StageAStep.VLA_APPROACH] = ingress
    executive = StageAExecutive(adapters)

    executive.start_stage_a("runtime-ingress-timeout", t_s=0.0)
    assert executive.tick(1.0).phase is StageAStep.VLA_APPROACH
    assert executive.tick(1.49).status is StageAStatus.RUNNING

    timeout = executive.tick(1.5)
    assert timeout.phase is StageAStep.VLA_APPROACH
    assert timeout.status is StageAStatus.RECOVERY_REQUIRED
    assert timeout.uncertain is True
    assert timeout.source_reason == "APPROACH_OBSERVATION_TIMEOUT"
    assert timeout.evidence[0].to_dict() == {
        "rule": "approach_ingress:input_timeout",
        "values": {
            "elapsed_s": 0.5,
            "timeout_s": 0.5,
        },
    }
