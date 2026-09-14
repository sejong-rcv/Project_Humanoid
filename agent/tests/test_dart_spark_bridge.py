from pathlib import Path

from PIL import Image

from robot_agent_monitor.dart_spark_bridge import DartSparkPlacementBridge
from robot_agent_monitor.pick_place_reasoner import DecisionStatus
from robot_agent_monitor.placement_proposal_reasoner import PlacementProposalReasoner
from robot_agent_monitor.scene_identity import SceneIdentityTracker
from robot_agent_monitor.scene_reasoner import ReplayVlmAdapter


def test_local_dart_result_becomes_numbered_spark_vlm_request(tmp_path: Path) -> None:
    source = tmp_path / "camera.jpg"
    Image.new("RGB", (200, 100), "white").save(source)
    vlm = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "placement_proposals": [
                {
                    "support_object_id": "box-001",
                    "keypoint_uv": [0.3, 0.22],
                    "reason_codes": ["TOP_VISIBLE"],
                    "confidence": 0.81,
                }
            ],
        }
    )
    bridge = DartSparkPlacementBridge(
        tracker=SceneIdentityTracker(),
        reasoner=PlacementProposalReasoner(vlm),
        artifact_root=tmp_path / "artifacts",
    )

    cycle = bridge.process(
        image_path=source,
        dart_result={
            "boxes": [[20, 10, 100, 80]],
            "scores": [0.92],
            "class_names": ["cardboard box"],
        },
        run_id="ego-run",
        frame_id="frame-0001",
        seq=1,
        capture_t_s=0.01,
        carried_object_id="source-box-007",
    )

    assert cycle.overlay_path.is_file()
    assert cycle.decision.status is DecisionStatus.CLEAR
    assert cycle.decision.proposals[0].slot_id == "slot-001"
    assert vlm.last_payload["image_ref"] == "artifact://frame-0001-numbered.jpg"
    assert vlm.last_payload["support_objects"] == [
        {
            "object_id": "box-001",
            "bbox_uv": [0.1, 0.1, 0.5, 0.8],
            "label": "cardboard box",
            "confidence": 0.92,
        }
    ]
