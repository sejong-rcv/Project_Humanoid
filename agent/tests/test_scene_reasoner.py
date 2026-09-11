from robot_agent_monitor.scene_contracts import BoundingBox, BoxDetection, SceneFrame
from robot_agent_monitor.scene_identity import SceneIdentityTracker
from robot_agent_monitor.scene_reasoner import (
    JudgmentStatus,
    ReplayVlmAdapter,
    SceneReasoner,
)


def _scene():
    tracker = SceneIdentityTracker(min_iou=0.2)
    return tracker.update(
        SceneFrame(
            run_id="reasoner",
            frame_id="frame-0",
            seq=0,
            capture_t_s=0.0,
            image_ref="replay://numbered-frame-0.png",
            detections=(
                BoxDetection(BoundingBox(5, 5, 25, 25), 0.91),
                BoxDetection(BoundingBox(50, 5, 70, 25), 0.89),
            ),
        )
    )


def test_numbered_payload_keeps_identity_mapping_outside_the_vlm() -> None:
    scene = _scene()
    adapter = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "decision": "inspect box 2",
            "object_ids": ["box-002"],
            "rationale": "box 2 is offset from the group",
        }
    )

    judgment = SceneReasoner(adapter).judge(scene)

    assert adapter.last_payload == {
        "schema_version": "0.1",
        "frame": {
            "run_id": "reasoner",
            "frame_id": "frame-0",
            "seq": 0,
            "capture_t_s": 0.0,
            "image_ref": "replay://numbered-frame-0.png",
        },
        "objects": [
            {
                "object_id": "box-001",
                "display_number": 1,
                "label": "box",
                "bbox_xyxy": [5, 5, 25, 25],
                "confidence": 0.91,
                "state": "VISIBLE",
            },
            {
                "object_id": "box-002",
                "display_number": 2,
                "label": "box",
                "bbox_xyxy": [50, 5, 70, 25],
                "confidence": 0.89,
                "state": "VISIBLE",
            },
        ],
        "identity_uncertain": False,
        "uncertainty_reasons": [],
        "instruction": "Judge the task state using only the supplied object_id values.",
    }
    assert judgment.status is JudgmentStatus.CLEAR
    assert judgment.object_ids == ("box-002",)
    assert judgment.advisory_only is True


def test_unknown_vlm_object_reference_is_rejected() -> None:
    adapter = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "decision": "inspect box 9",
            "object_ids": ["box-009"],
            "rationale": "looks unusual",
        }
    )

    judgment = SceneReasoner(adapter).judge(_scene())

    assert judgment.status is JudgmentStatus.UNKNOWN
    assert judgment.reason == "INVALID_VLM_OBJECT_REFERENCE"
    assert judgment.object_ids == ()
    assert judgment.advisory_only is True


def test_identity_uncertainty_bypasses_vlm_judgment() -> None:
    tracker = SceneIdentityTracker(min_iou=0.1, ambiguity_margin=0.05)
    tracker.update(
        SceneFrame(
            "ambiguous",
            "frame-0",
            0,
            0.0,
            "replay://frame-0.png",
            (
                BoxDetection(BoundingBox(0, 0, 20, 20), 0.9),
                BoxDetection(BoundingBox(20, 0, 40, 20), 0.9),
            ),
        )
    )
    scene = tracker.update(
        SceneFrame(
            "ambiguous",
            "frame-1",
            1,
            0.1,
            "replay://frame-1.png",
            (BoxDetection(BoundingBox(10, 0, 30, 20), 0.9),),
        )
    )
    adapter = ReplayVlmAdapter(
        {"status": "CLEAR", "decision": "continue", "object_ids": []}
    )

    judgment = SceneReasoner(adapter).judge(scene)

    assert judgment.status is JudgmentStatus.UNKNOWN
    assert judgment.reason == "IDENTITY_UNCERTAIN"
    assert adapter.call_count == 0
