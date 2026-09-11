from dataclasses import replace

import pytest

from robot_agent_monitor.approach_contracts import (
    ApproachActiveSkill,
    ApproachPhase,
    ApproachReason,
    ApproachSample,
    ApproachStatus,
    CameraId,
    MarkerObservation,
    StopTicket,
    TorsoSceneObservation,
    TrackingState,
    VlaStatus,
)
from robot_agent_monitor.approach_monitor import ApproachMonitor


def marker(camera: CameraId, seq: int, t_s: float, ready: bool) -> MarkerObservation:
    side = "left" if camera is CameraId.LEFT_WRIST else "right"
    return MarkerObservation(
        schema_version="0.1",
        camera_id=camera,
        frame_id=f"{side}-{seq}",
        seq=seq,
        capture_t_s=t_s,
        target_id=f"box-{side}-grasp-target",
        reference_id=f"{side}-reference-v1",
        tracking_state=TrackingState.VISIBLE,
        center_error_uv=(0.01, -0.01) if ready else (0.20, 0.0),
        scale_error=0.02,
        rotation_error_rad=0.03,
        perspective_error=0.02,
        quality_flags=(),
    )


def sample(
    seq: int,
    t_s: float,
    *,
    ready: bool,
    vla: VlaStatus = VlaStatus.RUNNING,
) -> ApproachSample:
    return ApproachSample(
        schema_version="0.1",
        run_id="test-run",
        data_origin="SYNTHETIC",
        source_id="test:approach",
        seq=seq,
        t_s=t_s,
        active_skill=ApproachActiveSkill.VLA_APPROACH,
        left=marker(CameraId.LEFT_WRIST, seq, t_s, ready),
        right=marker(CameraId.RIGHT_WRIST, seq, t_s, ready),
        torso=TorsoSceneObservation(
            schema_version="0.1",
            frame_id=f"torso-{seq}",
            seq=seq,
            capture_t_s=t_s,
            box_visible=True,
            box_displaced_before_grasp=False,
            scene_occluded=False,
            quality_flags=(),
        ),
        vla_status=vla,
    )


def make_right_stale(row: ApproachSample) -> ApproachSample:
    assert row.right is not None
    return replace(row, right=replace(row.right, capture_t_s=row.t_s - 0.21))


def make_unsynced(row: ApproachSample) -> ApproachSample:
    assert row.right is not None
    return replace(row, right=replace(row.right, capture_t_s=row.t_s - 0.06))


def make_left_lost(row: ApproachSample) -> ApproachSample:
    assert row.left is not None
    return replace(
        row,
        left=replace(
            row.left,
            tracking_state=TrackingState.LOST,
            center_error_uv=None,
            scale_error=None,
            rotation_error_rad=None,
            perspective_error=None,
        ),
    )


def make_scene_occluded(row: ApproachSample) -> ApproachSample:
    assert row.torso is not None
    return replace(row, torso=replace(row.torso, scene_occluded=True))


def make_box_displaced(row: ApproachSample) -> ApproachSample:
    assert row.torso is not None
    return replace(row, torso=replace(row.torso, box_displaced_before_grasp=True))


def monitor_at_approach_ready() -> ApproachMonitor:
    monitor = ApproachMonitor()
    monitor.evaluate(sample(0, 0.0, ready=True))
    monitor.evaluate(sample(1, 0.4, ready=True))
    return monitor


def test_ready_dwell_is_inclusive_and_emits_one_event() -> None:
    monitor = ApproachMonitor()
    assert monitor.evaluate(sample(0, 0.00, ready=True)).phase is ApproachPhase.APPROACHING
    before = monitor.evaluate(sample(1, 0.399, ready=True))
    assert before.phase is ApproachPhase.APPROACHING
    boundary = monitor.evaluate(sample(2, 0.400, ready=True))
    assert boundary.phase is ApproachPhase.APPROACH_READY
    assert boundary.status is ApproachStatus.READY
    assert boundary.event_id == "test-run:1"
    assert boundary.transition_allowed is False
    repeated = monitor.evaluate(sample(3, 0.41, ready=True))
    assert repeated.event_id == boundary.event_id


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda row: replace(row, left=None), ApproachReason.MISSING_REQUIRED_OBSERVATION),
        (make_right_stale, ApproachReason.STALE),
        (make_unsynced, ApproachReason.OBSERVATION_UNSYNCED),
        (make_left_lost, ApproachReason.MARKER_NOT_VISIBLE),
        (make_scene_occluded, ApproachReason.SCENE_NOT_VISIBLE),
    ],
)
def test_unknown_precedence_resets_ready_dwell(mutate, reason) -> None:
    monitor = ApproachMonitor()
    monitor.evaluate(sample(0, 0.0, ready=True))
    unknown = monitor.evaluate(mutate(sample(1, 0.3, ready=True)))
    assert unknown.phase is ApproachPhase.UNKNOWN
    assert unknown.primary_reason is reason
    assert unknown.status is ApproachStatus.UNKNOWN
    assert unknown.uncertain is True
    assert unknown.evidence
    resumed = monitor.evaluate(sample(2, 0.4, ready=True))
    assert resumed.phase is ApproachPhase.APPROACHING


def test_stale_precedes_marker_loss() -> None:
    row = make_right_stale(make_left_lost(sample(0, 0.3, ready=True)))
    assert ApproachMonitor().evaluate(row).primary_reason is ApproachReason.STALE


def test_skew_precedes_marker_loss() -> None:
    row = make_unsynced(make_left_lost(sample(0, 0.3, ready=True)))
    assert (
        ApproachMonitor().evaluate(row).primary_reason
        is ApproachReason.OBSERVATION_UNSYNCED
    )


def test_box_displacement_precedes_reference_error_and_latches() -> None:
    monitor = ApproachMonitor()
    failed = monitor.evaluate(make_box_displaced(sample(0, 0.0, ready=False)))
    assert failed.phase is ApproachPhase.REAPPROACH_REQUIRED
    assert failed.status is ApproachStatus.FAILED
    assert failed.primary_reason is ApproachReason.BOX_DISPLACED
    assert failed.transition_allowed is False
    later = monitor.evaluate(sample(1, 1.0, ready=True))
    assert later.event_id == failed.event_id
    assert later.primary_reason is ApproachReason.BOX_DISPLACED


def test_reference_thresholds_are_absolute_and_inclusive() -> None:
    row = sample(0, 0.0, ready=True)
    assert row.left is not None
    boundary = replace(
        row,
        left=replace(
            row.left,
            center_error_uv=(-0.05, 0.05),
            scale_error=-0.08,
            rotation_error_rad=-0.10,
            perspective_error=-0.08,
        ),
    )
    monitor = ApproachMonitor()
    assert monitor.evaluate(boundary).phase is ApproachPhase.APPROACHING
    later = replace(boundary, seq=1, t_s=0.4)
    assert later.left is not None and later.right is not None and later.torso is not None
    later = replace(
        later,
        left=replace(later.left, seq=1, capture_t_s=0.4),
        right=replace(later.right, seq=1, capture_t_s=0.4),
        torso=replace(later.torso, seq=1, capture_t_s=0.4),
    )
    assert monitor.evaluate(later).phase is ApproachPhase.APPROACH_READY


def test_stopped_pose_must_remain_ready_for_inclusive_settle() -> None:
    monitor = monitor_at_approach_ready()
    ticket = StopTicket("sim-stop:test-run:1", "test-run:1", 2.4)
    first = monitor.evaluate(
        sample(3, 0.50, ready=True, vla=VlaStatus.STOPPED), ticket
    )
    assert first.phase is ApproachPhase.VLA_STOPPING
    before = monitor.evaluate(
        sample(4, 0.799, ready=True, vla=VlaStatus.STOPPED), ticket
    )
    assert before.phase is ApproachPhase.VLA_STOPPING
    stable = monitor.evaluate(
        sample(5, 0.800, ready=True, vla=VlaStatus.STOPPED), ticket
    )
    assert stable.phase is ApproachPhase.READY_STABLE
    assert stable.status is ApproachStatus.SUCCEEDED
    assert stable.event_id == "test-run:2"
    assert stable.transition_allowed is True
    assert stable.stop_ticket == ticket
    values = stable.evidence[0].values
    assert values["vla_acknowledged_t_s"] == 0.5
    assert values["stop_ticket"] == ticket.to_dict()


def test_pose_loss_after_stopped_latches_reapproach() -> None:
    monitor = monitor_at_approach_ready()
    ticket = StopTicket("sim-stop:test-run:1", "test-run:1", 2.4)
    monitor.evaluate(sample(2, 0.5, ready=True, vla=VlaStatus.STOPPED), ticket)
    failed = monitor.evaluate(
        sample(3, 0.6, ready=False, vla=VlaStatus.STOPPED), ticket
    )
    assert failed.primary_reason is ApproachReason.POSE_LOST_AFTER_STOP
    assert failed.phase is ApproachPhase.REAPPROACH_REQUIRED
    assert failed.status is ApproachStatus.FAILED


def test_inactive_skill_waits_and_resets_dwell() -> None:
    monitor = ApproachMonitor()
    monitor.evaluate(sample(0, 0.0, ready=True))
    inactive = replace(
        sample(1, 0.3, ready=True), active_skill=ApproachActiveSkill.NONE
    )
    assert monitor.evaluate(inactive).phase is ApproachPhase.WAITING
    assert monitor.evaluate(sample(2, 0.4, ready=True)).phase is ApproachPhase.APPROACHING


def test_nonrunning_evidence_contains_all_decision_operands() -> None:
    unknown = ApproachMonitor().evaluate(make_scene_occluded(sample(0, 0.0, ready=True)))
    values = unknown.evidence[0].values
    assert set(values["ages_s"]) == {"left", "right", "torso"}
    assert values["camera_skew_s"] == 0.0
    assert set(values["tracking_states"]) == {"left", "right"}
    assert set(values["visual_errors"]) == {"left", "right"}
    assert "thresholds" in values
    assert "dwell" in values
    assert values["torso"]["scene_occluded"] is True
    assert values["vla_status"] == "RUNNING"


def test_monitor_rejects_changed_run_id() -> None:
    monitor = ApproachMonitor()
    monitor.evaluate(sample(0, 0.0, ready=False))
    with pytest.raises(ValueError, match="run_id"):
        monitor.evaluate(replace(sample(1, 0.1, ready=False), run_id="other"))
