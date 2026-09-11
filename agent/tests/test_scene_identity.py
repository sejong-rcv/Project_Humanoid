from robot_agent_monitor.scene_contracts import (
    BoundingBox,
    BoxDetection,
    IdentityState,
    SceneFrame,
)
from robot_agent_monitor.scene_identity import SceneIdentityTracker


def _frame(seq: int, *boxes: tuple[float, float, float, float]) -> SceneFrame:
    return SceneFrame(
        run_id="similar-boxes",
        frame_id=f"frame-{seq}",
        seq=seq,
        capture_t_s=seq / 10,
        image_ref=f"replay://frame-{seq}.png",
        detections=tuple(
            BoxDetection(BoundingBox(*box), confidence=0.95) for box in boxes
        ),
    )


def test_detector_order_does_not_change_stable_box_numbers() -> None:
    tracker = SceneIdentityTracker(min_iou=0.2, max_missed_frames=2)

    first = tracker.update(_frame(0, (0, 0, 20, 20), (80, 0, 100, 20)))
    second = tracker.update(_frame(1, (78, 0, 98, 20), (2, 0, 22, 20)))

    assert [item.object_id for item in first.visible_objects] == ["box-001", "box-002"]
    by_id = {item.object_id: item for item in second.visible_objects}
    assert by_id["box-001"].bbox == BoundingBox(2, 0, 22, 20)
    assert by_id["box-002"].bbox == BoundingBox(78, 0, 98, 20)
    assert second.uncertain is False


def test_short_occlusion_recovers_the_existing_number() -> None:
    tracker = SceneIdentityTracker(min_iou=0.2, max_missed_frames=2)

    tracker.update(_frame(0, (10, 10, 30, 30)))
    hidden = tracker.update(_frame(1))
    recovered = tracker.update(_frame(2, (12, 10, 32, 30)))

    assert hidden.objects[0].object_id == "box-001"
    assert hidden.objects[0].state is IdentityState.LOST
    assert recovered.visible_objects[0].object_id == "box-001"


def test_ambiguous_association_is_reported_instead_of_silently_swapping_ids() -> None:
    tracker = SceneIdentityTracker(
        min_iou=0.1,
        ambiguity_margin=0.05,
        max_missed_frames=2,
    )
    tracker.update(_frame(0, (0, 0, 20, 20), (20, 0, 40, 20)))

    ambiguous = tracker.update(_frame(1, (10, 0, 30, 20)))

    assert ambiguous.uncertain is True
    assert ambiguous.uncertainty_reasons == ("AMBIGUOUS_IDENTITY_ASSOCIATION",)
    assert len(ambiguous.unassigned_detections) == 1
    assert all(item.state is IdentityState.IDENTITY_UNCERTAIN for item in ambiguous.objects)
    assert {item.object_id for item in ambiguous.objects} == {"box-001", "box-002"}
