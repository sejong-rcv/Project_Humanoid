from robot_agent_monitor.scene_contracts import BoundingBox, BoxDetection, SceneFrame
from robot_agent_monitor.scene_identity import SceneIdentityTracker
from robot_agent_monitor.scene_pipeline import RealtimeScenePipeline
from robot_agent_monitor.scene_reasoner import ReplayVlmAdapter, SceneReasoner


def test_pipeline_accepts_one_frame_at_a_time_and_preserves_identity() -> None:
    vlm = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "decision": "keep observing box 1",
            "object_ids": ["box-001"],
            "rationale": "box 1 remains the selected target",
        }
    )
    pipeline = RealtimeScenePipeline(
        SceneIdentityTracker(min_iou=0.2),
        SceneReasoner(vlm),
    )

    first = pipeline.push(
        SceneFrame(
            "online",
            "f0",
            0,
            0.0,
            "replay://numbered-f0.png",
            (BoxDetection(BoundingBox(0, 0, 20, 20), 0.95),),
        )
    )
    second = pipeline.push(
        SceneFrame(
            "online",
            "f1",
            1,
            0.1,
            "replay://numbered-f1.png",
            (BoxDetection(BoundingBox(2, 0, 22, 20), 0.94),),
        )
    )

    assert first.scene.visible_objects[0].object_id == "box-001"
    assert second.scene.visible_objects[0].object_id == "box-001"
    assert second.judgment.object_ids == ("box-001",)
    assert pipeline.processed_frame_count == 2
    assert vlm.call_count == 2
