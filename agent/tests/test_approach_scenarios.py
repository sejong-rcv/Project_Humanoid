import pytest

from robot_agent_monitor.approach_contracts import (
    ApproachPhase,
    ApproachReason,
    ApproachStatus,
)
from robot_agent_monitor.approach_scenarios import (
    APPROACH_SCENARIO_NAMES,
    evaluate_approach_run,
    get_approach_scenario_definition,
    make_approach_scenario_source,
)
from robot_agent_monitor.approach_sources import materialize_approach_trace


EXPECTED_NAMES = (
    "approach_success",
    "left_marker_loss",
    "stale_right",
    "camera_skew",
    "box_displaced",
    "vla_stop_timeout",
    "vla_stop_failure",
    "pose_lost_after_stop",
    "dwell_boundaries",
    "stop_idempotency",
)


def test_catalog_contains_the_ten_spec_scenarios() -> None:
    assert APPROACH_SCENARIO_NAMES == EXPECTED_NAMES


@pytest.mark.parametrize("name", EXPECTED_NAMES)
def test_scenario_replay_matches_declared_final_state(name: str) -> None:
    definition = get_approach_scenario_definition(name)
    run = materialize_approach_trace(make_approach_scenario_source(name))
    result = evaluate_approach_run(run)
    final = result.snapshots[-1]
    assert (
        final.phase,
        final.status,
        final.primary_reason,
        final.transition_allowed,
    ) == definition.expected_final
    assert result.adapter_request_count == definition.expected_stop_requests
    assert len(result.snapshots) == len(run.samples)


def test_success_means_visual_pregrasp_only() -> None:
    run = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    result = evaluate_approach_run(run)
    final = result.snapshots[-1]
    assert final.phase is ApproachPhase.READY_STABLE
    assert final.status is ApproachStatus.SUCCEEDED
    assert final.primary_reason is ApproachReason.READY_STABLE
    assert final.transition_allowed is True
    assert result.adapter_request_count == 1


def test_dwell_boundary_trace_contains_both_sides_of_exact_limits() -> None:
    run = materialize_approach_trace(
        make_approach_scenario_source("dwell_boundaries")
    )
    assert tuple(row.t_s for row in run.samples) == (
        0.0,
        0.399,
        0.4,
        0.5,
        0.6,
        0.899,
        0.9,
    )
    snapshots = evaluate_approach_run(run).snapshots
    assert snapshots[1].phase is ApproachPhase.APPROACHING
    assert snapshots[2].phase is ApproachPhase.APPROACH_READY
    assert snapshots[-2].phase is ApproachPhase.VLA_STOPPING
    assert snapshots[-1].phase is ApproachPhase.READY_STABLE
