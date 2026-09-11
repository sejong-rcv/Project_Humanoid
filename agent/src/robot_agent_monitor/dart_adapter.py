"""Boundary adapter for the result dictionary returned by DART predictors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .scene_contracts import BoundingBox, BoxDetection


class DartResultError(ValueError):
    pass


def detections_from_dart(result: Mapping[str, Any]) -> tuple[BoxDetection, ...]:
    """Convert DART ``predict`` output without importing its GPU dependencies."""

    try:
        boxes = _tolist(result["boxes"])
        scores = _tolist(result["scores"])
        class_names = _tolist(result["class_names"])
    except (KeyError, TypeError) as error:
        raise DartResultError("DART result requires boxes, scores, and class_names") from error

    if not (len(boxes) == len(scores) == len(class_names)):
        raise DartResultError("DART detection arrays must have the same length")

    detections: list[BoxDetection] = []
    try:
        for box, score, class_name in zip(boxes, scores, class_names, strict=True):
            values = _tolist(box)
            if len(values) != 4:
                raise DartResultError("each DART box must contain four xyxy values")
            if not isinstance(class_name, str):
                raise DartResultError("each DART class_name must be a string")
            detections.append(
                BoxDetection(
                    bbox=BoundingBox(*(float(value) for value in values)),
                    confidence=float(_item(score)),
                    label=class_name,
                )
            )
    except (TypeError, ValueError) as error:
        if isinstance(error, DartResultError):
            raise
        raise DartResultError(f"invalid DART detection: {error}") from error
    return tuple(detections)


def _tolist(value: Any) -> list[Any]:
    converted = value.tolist() if hasattr(value, "tolist") else value
    if not isinstance(converted, (list, tuple)):
        raise TypeError("value is not an array")
    return list(converted)


def _item(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value
