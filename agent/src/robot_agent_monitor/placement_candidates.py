"""Generate conservative RGB-only placement hypotheses from detected boxes."""

from __future__ import annotations

from dataclasses import dataclass


BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class PlacementSupport:
    object_id: str
    bbox_xyxy: BBox


@dataclass(frozen=True)
class PlacementCandidateHypothesis:
    candidate_id: str
    support_object_id: str
    keypoint_xy: tuple[int, int]
    keypoint_uv: tuple[float, float]
    quality_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "kind": "PLACEMENT_SLOT",
            "support_object_id": self.support_object_id,
            "keypoint_xy": list(self.keypoint_xy),
            "keypoint_uv": list(self.keypoint_uv),
            "quality_flags": list(self.quality_flags),
            "validity": "RGB_2D_HYPOTHESIS_ONLY",
        }


def generate_top_surface_candidates(
    supports: tuple[PlacementSupport, ...],
    image_size: tuple[int, int],
) -> tuple[PlacementCandidateHypothesis, ...]:
    """Return top-center anchors not visibly covered by a higher box.

    This deliberately remains a 2-D image heuristic. It does not estimate a
    support plane, free volume, box depth, reachability, or physical stability.
    """

    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image_size dimensions must be positive")

    exposed: list[tuple[PlacementSupport, tuple[int, int]]] = []
    for support in supports:
        x1, y1, x2, _ = support.bbox_xyxy
        anchor = ((x1 + x2) // 2, y1)
        if not any(
            other.object_id != support.object_id
            and other.bbox_xyxy[1] < y1
            and _contains(other.bbox_xyxy, anchor)
            for other in supports
        ):
            exposed.append((support, anchor))

    exposed.sort(key=lambda item: (item[1][0], item[1][1], item[0].object_id))
    candidates: list[PlacementCandidateHypothesis] = []
    for index, (support, point) in enumerate(exposed, start=1):
        flags = ["RGB_ONLY_DEPTH_UNVERIFIED", "SUPPORT_EXTENT_UNVERIFIED"]
        if point[1] / height < 0.15:
            flags.append("HIGH_STACK")
        candidates.append(
            PlacementCandidateHypothesis(
                candidate_id=f"slot-{index:03d}",
                support_object_id=support.object_id,
                keypoint_xy=point,
                keypoint_uv=(round(point[0] / width, 4), round(point[1] / height, 4)),
                quality_flags=tuple(flags),
            )
        )
    return tuple(candidates)


def _contains(bbox: BBox, point: tuple[int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    x, y = point
    return x1 <= x <= x2 and y1 <= y <= y2
