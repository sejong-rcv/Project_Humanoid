from robot_agent_monitor.pick_place_reasoner import DecisionStatus
from robot_agent_monitor.placement_proposal_reasoner import (
    PlacementProposalReasoner,
    PlacementProposalRequest,
    VisibleSupport,
)
from robot_agent_monitor.scene_reasoner import ReplayVlmAdapter


def _request() -> PlacementProposalRequest:
    return PlacementProposalRequest(
        run_id="photo-baseline",
        frame_id="rolltainer-frame",
        image_ref="artifact://rolltainer-boxes.jpg",
        carried_object_id="box-002",
        supports=(
            VisibleSupport("stack-005", (0.15, 0.41, 0.49, 0.67)),
            VisibleSupport("stack-006", (0.38, 0.40, 0.68, 0.64)),
        ),
        max_proposals=3,
    )


def test_vlm_finds_coordinates_then_system_assigns_slot_ids() -> None:
    adapter = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "placement_proposals": [
                {
                    "support_object_id": "stack-006",
                    "keypoint_uv": [0.53, 0.405],
                    "reason_codes": ["TOP_VISIBLE", "LOW_OBSTRUCTION"],
                    "confidence": 0.84,
                },
                {
                    "support_object_id": "stack-005",
                    "keypoint_uv": [0.32, 0.418],
                    "reason_codes": ["TOP_VISIBLE"],
                    "confidence": 0.78,
                },
            ],
        }
    )

    decision = PlacementProposalReasoner(adapter).propose(_request())

    assert decision.status is DecisionStatus.CLEAR
    assert [item.slot_id for item in decision.proposals] == ["slot-001", "slot-002"]
    assert decision.proposals[0].support_object_id == "stack-006"
    assert decision.proposals[0].keypoint_uv == (0.53, 0.405)
    assert "candidate_ids" not in adapter.last_payload
    assert adapter.last_payload["instruction"].startswith(
        "Find and rank placement points"
    )
    assert "Return fewer proposals than max_proposals" in adapter.last_payload["instruction"]
    assert adapter.last_payload["required_output"] == {
        "status": "CLEAR or UNKNOWN",
        "placement_proposals": [
            {
                "support_object_id": "one supplied support object_id",
                "keypoint_uv": ["u from 0 to 1", "v from 0 to 1"],
                "reason_codes": ["short symbolic reason"],
                "confidence": "number from 0 to 1",
            }
        ],
    }


def test_vlm_proposal_rejects_unknown_support_id() -> None:
    adapter = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "placement_proposals": [
                {
                    "support_object_id": "stack-999",
                    "keypoint_uv": [0.5, 0.5],
                    "reason_codes": ["TOP_VISIBLE"],
                    "confidence": 0.9,
                }
            ],
        }
    )

    decision = PlacementProposalReasoner(adapter).propose(_request())

    assert decision.status is DecisionStatus.UNKNOWN
    assert decision.reason == "INVALID_VLM_SUPPORT_REFERENCE"


def test_vlm_proposal_rejects_out_of_image_coordinate() -> None:
    adapter = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "placement_proposals": [
                {
                    "support_object_id": "stack-005",
                    "keypoint_uv": [1.2, 0.5],
                    "reason_codes": ["TOP_VISIBLE"],
                    "confidence": 0.9,
                }
            ],
        }
    )

    decision = PlacementProposalReasoner(adapter).propose(_request())

    assert decision.status is DecisionStatus.UNKNOWN
    assert decision.reason == "INVALID_VLM_PLACEMENT_PROPOSAL"


def test_vlm_proposal_rejects_point_on_box_front_instead_of_top_band() -> None:
    adapter = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "placement_proposals": [
                {
                    "support_object_id": "stack-005",
                    "keypoint_uv": [0.32, 0.6],
                    "reason_codes": ["TOP_VISIBLE"],
                    "confidence": 0.9,
                }
            ],
        }
    )

    decision = PlacementProposalReasoner(adapter).propose(_request())

    assert decision.status is DecisionStatus.UNKNOWN
    assert decision.reason == "VLM_POINT_OUTSIDE_SUPPORT_TOP_BAND"
