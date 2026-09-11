"""Validated candidate selection boundary for pick and place VLM calls."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .scene_reasoner import VlaSceneAdapter
from .vllm_adapter import VlmAdapterError


class CandidateKind(StrEnum):
    BOX = "BOX"
    PLACEMENT_SLOT = "PLACEMENT_SLOT"


class DecisionKind(StrEnum):
    PICK = "PICK"
    PLACE = "PLACE"


class DecisionStatus(StrEnum):
    CLEAR = "CLEAR"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class DecisionCandidate:
    candidate_id: str
    kind: CandidateKind
    keypoint_uv: tuple[float, float]

    def __post_init__(self) -> None:
        if not all(0.0 <= value <= 1.0 for value in self.keypoint_uv):
            raise ValueError("keypoint_uv values must be normalized to [0, 1]")

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "kind": self.kind.value,
            "keypoint_uv": list(self.keypoint_uv),
        }


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    run_id: str
    frame_id: str
    image_ref: str
    decision_kind: DecisionKind
    candidates: tuple[DecisionCandidate, ...]
    carried_object_id: str | None = None

    def __post_init__(self) -> None:
        expected_kind = (
            CandidateKind.BOX
            if self.decision_kind is DecisionKind.PICK
            else CandidateKind.PLACEMENT_SLOT
        )
        if not self.candidates:
            raise ValueError("at least one decision candidate is required")
        if any(item.kind is not expected_kind for item in self.candidates):
            raise ValueError("candidate kind does not match decision kind")
        if self.decision_kind is DecisionKind.PLACE and not self.carried_object_id:
            raise ValueError("place decisions require carried_object_id")

    def to_vlm_payload(self) -> dict[str, object]:
        instruction = (
            "Select the next box to pick from the supplied candidate_id values."
            if self.decision_kind is DecisionKind.PICK
            else "Select the placement slot from the supplied candidate_id values."
        )
        return {
            "schema_version": "0.1",
            "run_id": self.run_id,
            "frame_id": self.frame_id,
            "image_ref": self.image_ref,
            "decision_kind": self.decision_kind.value,
            "carried_object_id": self.carried_object_id,
            "candidates": [item.to_dict() for item in self.candidates],
            "instruction": instruction,
        }


@dataclass(frozen=True, slots=True)
class PickPlaceDecision:
    status: DecisionStatus
    selected_id: str | None
    ranked_candidates: tuple[str, ...]
    reason_codes: tuple[str, ...]
    confidence: float
    reason: str
    advisory_only: bool = True


class PickPlaceReasoner:
    def __init__(self, adapter: VlaSceneAdapter) -> None:
        self._adapter = adapter

    def decide(self, request: DecisionRequest) -> PickPlaceDecision:
        try:
            response = self._adapter.infer(request.to_vlm_payload())
        except VlmAdapterError:
            return self._unknown("VLM_ADAPTER_ERROR")
        status = response.get("status")
        selected_id = response.get("selected_id")
        ranked = response.get("ranked_candidates")
        reason_codes = response.get("reason_codes")
        confidence = response.get("confidence")
        if (
            status not in {item.value for item in DecisionStatus}
            or not isinstance(selected_id, str)
            or not isinstance(ranked, list)
            or not all(isinstance(item, str) for item in ranked)
            or not isinstance(reason_codes, list)
            or not all(isinstance(item, str) for item in reason_codes)
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0.0 <= confidence <= 1.0
        ):
            return self._unknown("INVALID_VLM_RESPONSE")

        valid_ids = {item.candidate_id for item in request.candidates}
        referenced_ids = {selected_id, *ranked}
        if not referenced_ids <= valid_ids:
            return self._unknown("INVALID_VLM_CANDIDATE_REFERENCE")

        return PickPlaceDecision(
            status=DecisionStatus(status),
            selected_id=selected_id,
            ranked_candidates=tuple(ranked),
            reason_codes=tuple(reason_codes),
            confidence=float(confidence),
            reason="VLM_ADVISORY",
        )

    @staticmethod
    def _unknown(reason: str) -> PickPlaceDecision:
        return PickPlaceDecision(
            status=DecisionStatus.UNKNOWN,
            selected_id=None,
            ranked_candidates=(),
            reason_codes=(),
            confidence=0.0,
            reason=reason,
        )
