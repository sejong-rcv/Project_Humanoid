"""Two-photo baseline for pick order and RGB placement hypotheses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .numbered_overlay import OverlayItem, render_numbered_overlay


_PALLET_BOXES = (
    ("box-001", (75, 340, 505, 670)),
    ("box-002", (475, 340, 870, 670)),
    ("box-003", (70, 635, 490, 925)),
    ("box-004", (475, 630, 875, 920)),
)

_ROLLTAINER_BOXES = (
    ("stack-001", (530, 45, 960, 325)),
    ("stack-002", (515, 270, 930, 505)),
    ("stack-003", (595, 450, 910, 655)),
    ("stack-004", (625, 620, 885, 815)),
    ("stack-005", (145, 535, 475, 855)),
    ("stack-006", (365, 520, 655, 810)),
    ("stack-007", (205, 810, 485, 1038)),
    ("stack-008", (430, 780, 680, 970)),
    ("stack-009", (625, 770, 855, 985)),
    ("stack-010", (260, 975, 510, 1165)),
    ("stack-011", (455, 925, 665, 1085)),
)

def build_photo_baseline(
    rolltainer_path: Path,
    pallet_path: Path,
    output_dir: Path,
) -> dict[str, object]:
    rolltainer_size = _image_size(rolltainer_path)
    pallet_size = _image_size(pallet_path)
    rolltainer_output = output_dir / "rolltainer-numbered.jpg"
    pallet_output = output_dir / "pallet-numbered.jpg"
    render_numbered_overlay(
        pallet_path,
        pallet_output,
        tuple(OverlayItem(object_id, bbox_xyxy=bbox) for object_id, bbox in _PALLET_BOXES),
    )
    render_numbered_overlay(
        rolltainer_path,
        rolltainer_output,
        tuple(
            OverlayItem(object_id, bbox_xyxy=bbox)
            for object_id, bbox in _ROLLTAINER_BOXES
        ),
    )

    manifest: dict[str, object] = {
        "schema_version": "0.1",
        "validity_boundary": "MANUAL_TWO_PHOTO_BASELINE_ONLY",
        "source": {
            "role": "PALLET_PICK_SOURCE",
            "image": pallet_output.name,
            "objects": [
                _object_entry(object_id, bbox, pallet_size)
                for object_id, bbox in _PALLET_BOXES
            ],
        },
        "destination": {
            "role": "ROLLTAINER_PLACE_DESTINATION",
            "image": rolltainer_output.name,
            "objects": [
                _object_entry(object_id, bbox, rolltainer_size)
                for object_id, bbox in _ROLLTAINER_BOXES
            ],
            "candidate_source": "VLM_FREE_COORDINATE_PROPOSAL",
            "placement_candidates": [],
        },
        "vlm_requests": {
            "pick": {
                "decision_kind": "PICK",
                "image": pallet_output.name,
                "candidate_ids": [object_id for object_id, _ in _PALLET_BOXES],
                "task_instruction": (
                    "Choose exactly one next box to pick. Prefer a top-accessible box "
                    "that does not visibly support another box and has low obstruction."
                ),
            },
            "place": {
                "decision_kind": "PLACE",
                "image": rolltainer_output.name,
                "carried_object_id": "box-001",
                "support_objects": [
                    {
                        "object_id": object_id,
                        "bbox_uv": _normalize_bbox(bbox, rolltainer_size),
                    }
                    for object_id, bbox in _ROLLTAINER_BOXES
                ],
                "max_proposals": 3,
                "task_instruction": (
                    "Find and rank placement points for the carried box. Return normalized "
                    "keypoint_uv coordinates, reference only supplied support_object_id values, "
                    "and do not invent slot IDs."
                ),
            },
            "required_output": {
                "status": "CLEAR or UNKNOWN",
                "placement_proposals": "ranked support_object_id and keypoint_uv objects",
                "reason_codes": "short symbolic reasons",
                "confidence": "number from 0 to 1",
            },
        },
        "limits": [
            "manual annotations are hypotheses, not detector output",
            "RGB keypoints do not establish depth, reachability, collision clearance, or load stability",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "baseline.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def _object_entry(
    object_id: str,
    bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> dict[str, object]:
    center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
    return {
        "object_id": object_id,
        "kind": "BOX",
        "bbox_xyxy": list(bbox),
        "keypoint_uv": _normalize_point(center, image_size),
    }


def _normalize_point(
    point: tuple[int, int],
    image_size: tuple[int, int],
) -> list[float]:
    return [round(point[0] / image_size[0], 4), round(point[1] / image_size[1], 4)]


def _normalize_bbox(
    bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> list[float]:
    width, height = image_size
    return [
        round(bbox[0] / width, 4),
        round(bbox[1] / height, 4),
        round(bbox[2] / width, 4),
        round(bbox[3] / height, 4),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rolltainer", type=Path, required=True)
    parser.add_argument("--pallet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_photo_baseline(args.rolltainer, args.pallet, args.output_dir)
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
