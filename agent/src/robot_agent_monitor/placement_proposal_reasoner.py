"""Validated boundary for VLM-generated, free-coordinate placement proposals."""

from __future__ import annotations

from dataclasses import dataclass

from .pick_place_reasoner import DecisionStatus
from .scene_reasoner import VlaSceneAdapter
from .vllm_adapter import VlmAdapterError


@dataclass(frozen=True, slots=True)
class VisibleSupport:
    object_id: str
    bbox_uv: tuple[float, float, float, float]
    label: str | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.bbox_uv
        if not all(0.0 <= value <= 1.0 for value in self.bbox_uv):
            raise ValueError("bbox_uv values must be normalized to [0, 1]")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox_uv must have positive area")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "object_id": self.object_id,
            "bbox_uv": list(self.bbox_uv),
        }
        if self.label is not None:
            result["label"] = self.label
        if self.confidence is not None:
            result["confidence"] = self.confidence
        return result


@dataclass(frozen=True, slots=True)
class PlacementProposalRequest:
    run_id: str
    frame_id: str
    image_ref: str
    carried_object_id: str
    supports: tuple[VisibleSupport, ...]
    max_proposals: int = 3

    def __post_init__(self) -> None:
        if not self.carried_object_id:
            raise ValueError("carried_object_id is required")
        if not self.supports:
            raise ValueError("at least one visible support is required")
        if self.max_proposals <= 0:
            raise ValueError("max_proposals must be positive")
        object_ids = [item.object_id for item in self.supports]
        if len(set(object_ids)) != len(object_ids):
            raise ValueError("support object IDs must be unique")

    def to_vlm_payload(self) -> dict[str, object]:
        return {
            "schema_version": "0.1",
            "run_id": self.run_id,
            "frame_id": self.frame_id,
            "image_ref": self.image_ref,
            "decision_kind": "PLACE_PROPOSAL",
            "carried_object_id": self.carried_object_id,
            "support_objects": [item.to_dict() for item in self.supports],
            "max_proposals": self.max_proposals,
            "instruction": (
                "Find and rank placement points visible in the image. Return normalized "
                "keypoint_uv coordinates and reference only supplied support_object_id values. "
                "Each point must be near the center of a visible horizontal top face, inside "
                "the upper 30 percent of that support object's bbox_uv. Never select a front "
                "or side face. Prefer broad, clearly visible top faces with enough area for "
                "the carried object. Omit ambiguous supports. Return fewer proposals than "
                "max_proposals when there are not enough strong candidates. "
                "Use the exact required_output keys and enum values. Do not add proposal_id or "
                "rationale keys. Do not invent slot IDs. Return UNKNOWN when the image is "
                "insufficient."
            ),
            "required_output": {
                "status": "CLEAR or UNKNOWN",
                "placement_proposals": [
                    {
                        "support_object_id": "one supplied support object_id",
                        "keypoint_uv": ["u from 0 to 1", "v from 0 to 1"],
                        "reason_codes": ["short symbolic reason"],
                        "confidence": "number from 0 to 1",
                    }
                ],
            },
        }


@dataclass(frozen=True, slots=True)
class PlacementProposal:
    slot_id: str
    support_object_id: str
    keypoint_uv: tuple[float, float]
    reason_codes: tuple[str, ...]
    confidence: float


@dataclass(frozen=True, slots=True)
class PlacementProposalDecision:
    status: DecisionStatus
    proposals: tuple[PlacementProposal, ...]
    reason: str
    advisory_only: bool = True


class PlacementProposalReasoner:
    def __init__(self, adapter: VlaSceneAdapter) -> None:
        self._adapter = adapter

    def propose(self, request: PlacementProposalRequest) -> PlacementProposalDecision:
        try:
            response = self._adapter.infer(request.to_vlm_payload())
        except VlmAdapterError:
            return self._unknown("VLM_ADAPTER_ERROR")

        status = response.get("status")
        if status == DecisionStatus.UNKNOWN.value:
            return self._unknown("VLM_REPORTED_UNKNOWN")
        raw_proposals = response.get("placement_proposals")
        if status != DecisionStatus.CLEAR.value or not isinstance(raw_proposals, list):
            return self._unknown("INVALID_VLM_RESPONSE")
        if not 1 <= len(raw_proposals) <= request.max_proposals:
            return self._unknown("INVALID_VLM_PLACEMENT_PROPOSAL")

        valid_supports = {item.object_id: item for item in request.supports}
        proposals: list[PlacementProposal] = []
        seen_points: set[tuple[float, float]] = set()
        for index, raw in enumerate(raw_proposals, start=1):
            parsed = _parse_proposal(raw)
            if parsed is None:
                return self._unknown("INVALID_VLM_PLACEMENT_PROPOSAL")
            support_id, point, reason_codes, confidence = parsed
            if support_id not in valid_supports:
                return self._unknown("INVALID_VLM_SUPPORT_REFERENCE")
            if not _point_is_in_support_top_band(point, valid_supports[support_id]):
                return self._unknown("VLM_POINT_OUTSIDE_SUPPORT_TOP_BAND")
            if point in seen_points:
                return self._unknown("INVALID_VLM_PLACEMENT_PROPOSAL")
            seen_points.add(point)
            proposals.append(
                PlacementProposal(
                    slot_id=f"slot-{index:03d}",
                    support_object_id=support_id,
                    keypoint_uv=point,
                    reason_codes=reason_codes,
                    confidence=confidence,
                )
            )
        return PlacementProposalDecision(
            status=DecisionStatus.CLEAR,
            proposals=tuple(proposals),
            reason="VLM_ADVISORY",
        )

    @staticmethod
    def _unknown(reason: str) -> PlacementProposalDecision:
        return PlacementProposalDecision(
            status=DecisionStatus.UNKNOWN,
            proposals=(),
            reason=reason,
        )


def _point_is_in_support_top_band(
    point: tuple[float, float], support: VisibleSupport
) -> bool:
    """Apply a conservative 2D gate; this does not prove physical support."""
    u, v = point
    x1, y1, x2, y2 = support.bbox_uv
    top_band_bottom = y1 + 0.30 * (y2 - y1)
    return x1 <= u <= x2 and y1 <= v <= top_band_bottom


def _parse_proposal(
    raw: object,
) -> tuple[str, tuple[float, float], tuple[str, ...], float] | None:
    if not isinstance(raw, dict):
        return None
    support_id = raw.get("support_object_id")
    point = raw.get("keypoint_uv")
    reason_codes = raw.get("reason_codes")
    confidence = raw.get("confidence")
    if (
        not isinstance(support_id, str)
        or not isinstance(point, list)
        or len(point) != 2
        or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in point)
        or not all(0.0 <= value <= 1.0 for value in point)
        or not isinstance(reason_codes, list)
        or not all(isinstance(value, str) for value in reason_codes)
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0.0 <= confidence <= 1.0
    ):
        return None
    return (
        support_id,
        (float(point[0]), float(point[1])),
        tuple(reason_codes),
        float(confidence),
    )
