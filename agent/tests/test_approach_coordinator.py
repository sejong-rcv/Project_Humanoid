import pytest

from robot_agent_monitor.approach_contracts import (
    ApproachPhase,
    ApproachReason,
    ApproachSample,
    ApproachStatus,
    VlaStatus,
    parse_approach_sample,
)
from robot_agent_monitor.approach_coordinator import (
    ApproachCoordinator,
    SimulatedVlaAdapter,
)


def sample(
    seq: int,
    t_s: float,
    *,
    ready: bool,
    vla: VlaStatus = VlaStatus.RUNNING,
) -> ApproachSample:
    error = 0.01 if ready else 0.20

    def wrist(side: str) -> dict[str, object]:
        return {
            "schema_version": "0.1",
            "camera_id": f"{side.upper()}_WRIST",
            "frame_id": f"{side}-{seq}",
            "seq": seq,
            "capture_t_s": t_s,
            "target_id": f"box-{side}-grasp-target",
            "reference_id": f"{side}-reference-v1",
            "tracking_state": "VISIBLE",
            "center_error_uv": [error, 0.0],
            "scale_error": 0.02,
            "rotation_error_rad": 0.03,
            "perspective_error": 0.02,
            "quality_flags": [],
        }

    return parse_approach_sample(
        {
            "schema_version": "0.1",
            "run_id": "test-run",
            "data_origin": "SYNTHETIC",
            "source_id": "test:approach",
            "seq": seq,
            "t_s": t_s,
            "active_skill": "VLA_APPROACH",
            "left": wrist("left"),
            "right": wrist("right"),
            "torso": {
                "schema_version": "0.1",
                "frame_id": f"torso-{seq}",
                "seq": seq,
                "capture_t_s": t_s,
                "box_visible": True,
                "box_displaced_before_grasp": False,
                "scene_occluded": False,
                "quality_flags": [],
            },
            "vla_status": vla.value,
        }
    )


def success_samples() -> tuple[ApproachSample, ...]:
    return (
        sample(0, 0.0, ready=True),
        sample(1, 0.4, ready=True),
        sample(2, 0.5, ready=True, vla=VlaStatus.STOP_REQUESTED),
        sample(3, 0.6, ready=True, vla=VlaStatus.STOPPED),
        sample(4, 0.9, ready=True, vla=VlaStatus.STOPPED),
    )


def success_coordinator() -> ApproachCoordinator:
    return ApproachCoordinator(
        adapter=SimulatedVlaAdapter(
            (
                (0.0, VlaStatus.RUNNING),
                (0.5, VlaStatus.STOP_REQUESTED),
                (0.6, VlaStatus.STOPPED),
            )
        )
    )


def test_simulated_adapter_reuses_ticket_for_same_event() -> None:
    adapter = SimulatedVlaAdapter(((0.0, VlaStatus.RUNNING),))
    first = adapter.request_stop("run:1", 2.0)
    second = adapter.request_stop("run:1", 2.0)
    assert first == second
    assert first.ticket_id == "sim-stop:run:1"
    assert adapter.request_count == 1
    assert adapter.requested_event_ids == ("run:1",)
    with pytest.raises(ValueError, match="deadline"):
        adapter.request_stop("run:1", 3.0)


@pytest.mark.parametrize(
    "schedule",
    [(), ((0.0, VlaStatus.RUNNING), (0.0, VlaStatus.STOPPED))],
)
def test_simulated_adapter_rejects_invalid_schedule(schedule) -> None:
    with pytest.raises(ValueError, match="schedule"):
        SimulatedVlaAdapter(schedule)


def test_ready_event_requests_exactly_one_stop() -> None:
    adapter = SimulatedVlaAdapter(
        (
            (0.0, VlaStatus.RUNNING),
            (0.6, VlaStatus.STOP_REQUESTED),
            (0.7, VlaStatus.STOPPED),
        )
    )
    coordinator = ApproachCoordinator(adapter=adapter)
    coordinator.process(sample(0, 0.0, ready=True))
    ready = coordinator.process(sample(1, 0.4, ready=True))
    assert ready.phase is ApproachPhase.APPROACH_READY
    assert adapter.request_count == 1
    assert adapter.requested_event_ids == ("test-run:1",)
    repeated = coordinator.process(sample(2, 0.5, ready=True))
    assert repeated.event_id == ready.event_id
    assert adapter.request_count == 1


def test_stop_acknowledgement_requires_settle_before_transition() -> None:
    coordinator = success_coordinator()
    snapshots = tuple(coordinator.process(row) for row in success_samples())
    assert snapshots[-2].transition_allowed is False
    assert snapshots[-1].phase is ApproachPhase.READY_STABLE
    assert snapshots[-1].transition_allowed is True
    assert snapshots[-1].stop_ticket is not None


def test_timeout_at_deadline_never_allows_transition() -> None:
    adapter = SimulatedVlaAdapter(
        ((0.0, VlaStatus.RUNNING), (0.5, VlaStatus.STOP_REQUESTED))
    )
    coordinator = ApproachCoordinator(adapter=adapter)
    coordinator.process(sample(0, 0.0, ready=True))
    coordinator.process(sample(1, 0.4, ready=True))
    timed_out = coordinator.process(sample(2, 2.4, ready=True))
    assert timed_out.primary_reason is ApproachReason.VLA_STOP_TIMEOUT
    assert timed_out.status is ApproachStatus.FAILED
    assert timed_out.transition_allowed is False


def test_stopped_status_wins_when_acknowledged_at_exact_deadline() -> None:
    adapter = SimulatedVlaAdapter(
        ((0.0, VlaStatus.RUNNING), (2.4, VlaStatus.STOPPED))
    )
    coordinator = ApproachCoordinator(adapter=adapter)
    coordinator.process(sample(0, 0.0, ready=True))
    coordinator.process(sample(1, 0.4, ready=True))
    at_deadline = coordinator.process(sample(2, 2.4, ready=True))
    assert at_deadline.primary_reason is ApproachReason.VLA_STOP_REQUESTED
    assert at_deadline.status is ApproachStatus.RUNNING


def test_stop_failed_never_allows_transition() -> None:
    adapter = SimulatedVlaAdapter(
        ((0.0, VlaStatus.RUNNING), (0.5, VlaStatus.STOP_FAILED))
    )
    coordinator = ApproachCoordinator(adapter=adapter)
    coordinator.process(sample(0, 0.0, ready=True))
    coordinator.process(sample(1, 0.4, ready=True))
    failed = coordinator.process(sample(2, 0.5, ready=True))
    assert failed.primary_reason is ApproachReason.VLA_STOP_FAILED
    assert failed.status is ApproachStatus.FAILED
    assert failed.transition_allowed is False


def test_agent_queries_return_latest_snapshot_event_and_exact_evidence() -> None:
    coordinator = success_coordinator()
    assert coordinator.get_approach_snapshot() is None
    assert coordinator.wait_for_approach_event(0.0) is None
    for row in success_samples():
        coordinator.process(row)
    latest = coordinator.get_approach_snapshot()
    event = coordinator.wait_for_approach_event(0.0)
    assert latest is not None and latest.phase is ApproachPhase.READY_STABLE
    assert event is not None and event.event_id == "test-run:2"
    assert coordinator.get_approach_evidence("test-run:2") == event.evidence
    with pytest.raises(KeyError):
        coordinator.get_approach_evidence("test-run:999")


def test_agent_wait_rejects_negative_timeout() -> None:
    with pytest.raises(ValueError, match="timeout"):
        success_coordinator().wait_for_approach_event(-0.1)
