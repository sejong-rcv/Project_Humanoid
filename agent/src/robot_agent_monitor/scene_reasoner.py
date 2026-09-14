"""Validated advisory boundary between numbered scenes and a VLM."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from .scene_contracts import NumberedScene


class JudgmentStatus(StrEnum):
    CLEAR = "CLEAR"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class SceneJudgment:
    status: JudgmentStatus
    decision: str
    object_ids: tuple[str, ...]
    rationale: str
    reason: str
    advisory_only: bool = True


class VlaSceneAdapter(Protocol):
    def infer(self, payload: dict[str, object]) -> dict[str, object]: ...


class ReplayVlmAdapter:
    """Deterministic stand-in for a future vLLM HTTP adapter."""

    def __init__(self, response: dict[str, object]) -> None:
        self._response = response
        self.last_payload: dict[str, object] | None = None
        self.call_count = 0

    def infer(self, payload: dict[str, object]) -> dict[str, object]:
        self.last_payload = payload
        self.call_count += 1
        return dict(self._response)


class SceneReasoner:
    def __init__(self, adapter: VlaSceneAdapter) -> None:
        self._adapter = adapter

    def judge(self, scene: NumberedScene) -> SceneJudgment:
        if scene.uncertain:
            return self._unknown("IDENTITY_UNCERTAIN")

        response = self._adapter.infer(scene.to_vlm_payload())
        status = response.get("status")
        decision = response.get("decision")
        rationale = response.get("rationale", "")
        raw_object_ids = response.get("object_ids")
        if (
            status not in {item.value for item in JudgmentStatus}
            or not isinstance(decision, str)
            or not isinstance(rationale, str)
            or not isinstance(raw_object_ids, list)
            or not all(isinstance(item, str) for item in raw_object_ids)
        ):
            return self._unknown("INVALID_VLM_RESPONSE")

        object_ids = tuple(raw_object_ids)
        known_ids = {item.object_id for item in scene.visible_objects}
        if not set(object_ids) <= known_ids:
            return self._unknown("INVALID_VLM_OBJECT_REFERENCE")

        return SceneJudgment(
            status=JudgmentStatus(status),
            decision=decision,
            object_ids=object_ids,
            rationale=rationale,
            reason="VLM_ADVISORY",
        )

    @staticmethod
    def _unknown(reason: str) -> SceneJudgment:
        return SceneJudgment(
            status=JudgmentStatus.UNKNOWN,
            decision="hold",
            object_ids=(),
            rationale="",
            reason=reason,
        )
