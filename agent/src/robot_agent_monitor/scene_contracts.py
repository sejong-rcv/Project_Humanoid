"""Contracts for frame-at-a-time detection, identity, and scene reasoning."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class IdentityState(StrEnum):
    VISIBLE = "VISIBLE"
    LOST = "LOST"
    IDENTITY_UNCERTAIN = "IDENTITY_UNCERTAIN"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("bounding box must have positive area")

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def iou(self, other: "BoundingBox") -> float:
        intersection_width = max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1))
        intersection_height = max(
            0.0, min(self.y2, other.y2) - max(self.y1, other.y1)
        )
        intersection = intersection_width * intersection_height
        if intersection == 0:
            return 0.0
        return intersection / (self.area + other.area - intersection)

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(frozen=True, slots=True)
class BoxDetection:
    bbox: BoundingBox
    confidence: float
    label: str = "box"

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("detection confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class SceneFrame:
    run_id: str
    frame_id: str
    seq: int
    capture_t_s: float
    image_ref: str
    detections: tuple[BoxDetection, ...]


@dataclass(frozen=True, slots=True)
class TrackedObject:
    object_id: str
    display_number: int
    label: str
    bbox: BoundingBox
    confidence: float
    state: IdentityState
    last_seen_seq: int

    def to_vlm_dict(self) -> dict[str, object]:
        return {
            "object_id": self.object_id,
            "display_number": self.display_number,
            "label": self.label,
            "bbox_xyxy": self.bbox.to_list(),
            "confidence": self.confidence,
            "state": self.state.value,
        }


@dataclass(frozen=True, slots=True)
class NumberedScene:
    frame: SceneFrame
    objects: tuple[TrackedObject, ...]
    unassigned_detections: tuple[BoxDetection, ...] = ()
    uncertainty_reasons: tuple[str, ...] = ()

    @property
    def visible_objects(self) -> tuple[TrackedObject, ...]:
        return tuple(item for item in self.objects if item.state is IdentityState.VISIBLE)

    @property
    def uncertain(self) -> bool:
        return bool(self.uncertainty_reasons)

    def to_vlm_payload(self) -> dict[str, object]:
        return {
            "schema_version": "0.1",
            "frame": {
                "run_id": self.frame.run_id,
                "frame_id": self.frame.frame_id,
                "seq": self.frame.seq,
                "capture_t_s": self.frame.capture_t_s,
                "image_ref": self.frame.image_ref,
            },
            "objects": [item.to_vlm_dict() for item in self.visible_objects],
            "identity_uncertain": self.uncertain,
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "instruction": (
                "Judge the task state using only the supplied object_id values."
            ),
        }
