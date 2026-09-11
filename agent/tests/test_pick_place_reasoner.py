from robot_agent_monitor.pick_place_reasoner import (
    CandidateKind,
    DecisionCandidate,
    DecisionKind,
    DecisionRequest,
    DecisionStatus,
    PickPlaceReasoner,
)
from robot_agent_monitor.scene_reasoner import ReplayVlmAdapter
from robot_agent_monitor.vllm_adapter import VlmAdapterError


def _request(kind: DecisionKind) -> DecisionRequest:
    prefix = "box" if kind is DecisionKind.PICK else "slot"
    candidate_kind = (
        CandidateKind.BOX
        if kind is DecisionKind.PICK
        else CandidateKind.PLACEMENT_SLOT
    )
    return DecisionRequest(
        run_id="photo-baseline",
        frame_id=f"{kind.value.lower()}-frame",
        image_ref=f"artifact://{kind.value.lower()}-numbered.jpg",
        decision_kind=kind,
        candidates=(
            DecisionCandidate(f"{prefix}-001", candidate_kind, (0.25, 0.25)),
            DecisionCandidate(f"{prefix}-002", candidate_kind, (0.75, 0.25)),
        ),
        carried_object_id="box-001" if kind is DecisionKind.PLACE else None,
    )


def test_pick_reasoner_accepts_only_numbered_box_candidates() -> None:
    adapter = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "selected_id": "box-001",
            "ranked_candidates": ["box-001", "box-002"],
            "reason_codes": ["TOP_ACCESSIBLE"],
            "confidence": 0.82,
        }
    )

    decision = PickPlaceReasoner(adapter).decide(_request(DecisionKind.PICK))

    assert decision.status is DecisionStatus.CLEAR
    assert decision.selected_id == "box-001"
    assert adapter.last_payload["instruction"] == (
        "Select the next box to pick from the supplied candidate_id values."
    )


def test_place_reasoner_rejects_a_slot_not_present_in_the_overlay() -> None:
    adapter = ReplayVlmAdapter(
        {
            "status": "CLEAR",
            "selected_id": "slot-009",
            "ranked_candidates": ["slot-009"],
            "reason_codes": ["SUPPORTED_FROM_BELOW"],
            "confidence": 0.9,
        }
    )

    decision = PickPlaceReasoner(adapter).decide(_request(DecisionKind.PLACE))

    assert decision.status is DecisionStatus.UNKNOWN
    assert decision.reason == "INVALID_VLM_CANDIDATE_REFERENCE"


def test_candidate_points_are_normalized_for_future_depth_backprojection() -> None:
    candidate = DecisionCandidate(
        "slot-001",
        CandidateKind.PLACEMENT_SLOT,
        (0.42, 0.31),
    )

    assert candidate.to_dict() == {
        "candidate_id": "slot-001",
        "kind": "PLACEMENT_SLOT",
        "keypoint_uv": [0.42, 0.31],
    }


def test_transport_failure_becomes_unknown_instead_of_crashing() -> None:
    class FailingAdapter:
        def infer(self, _payload):
            raise VlmAdapterError("endpoint unavailable")

    decision = PickPlaceReasoner(FailingAdapter()).decide(_request(DecisionKind.PICK))

    assert decision.status is DecisionStatus.UNKNOWN
    assert decision.reason == "VLM_ADAPTER_ERROR"
