"""Local DART detection to tunneled Spark VLM placement bridge."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from .dart_adapter import detections_from_dart
from .numbered_overlay import OverlayItem, render_numbered_overlay
from .placement_proposal_reasoner import (
    PlacementProposalDecision,
    PlacementProposalReasoner,
    PlacementProposalRequest,
    VisibleSupport,
)
from .scene_contracts import NumberedScene, SceneFrame
from .scene_identity import SceneIdentityTracker


@dataclass(frozen=True, slots=True)
class DartSparkPlacementCycle:
    scene: NumberedScene
    decision: PlacementProposalDecision
    overlay_path: Path


class DartSparkPlacementBridge:
    """Keep detection/tracking local and send only an annotated VLM request."""

    def __init__(
        self,
        *,
        tracker: SceneIdentityTracker,
        reasoner: PlacementProposalReasoner,
        artifact_root: Path,
    ) -> None:
        self._tracker = tracker
        self._reasoner = reasoner
        self._artifact_root = artifact_root.resolve()

    def process(
        self,
        *,
        image_path: Path,
        dart_result: Mapping[str, Any],
        run_id: str,
        frame_id: str,
        seq: int,
        capture_t_s: float,
        carried_object_id: str,
        max_proposals: int = 3,
    ) -> DartSparkPlacementCycle:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", frame_id):
            raise ValueError("frame_id contains unsafe path characters")
        with Image.open(image_path) as image:
            width, height = image.size

        overlay_path = self._artifact_root / f"{frame_id}-numbered.jpg"
        image_ref = f"artifact://{overlay_path.name}"
        frame = SceneFrame(
            run_id=run_id,
            frame_id=frame_id,
            seq=seq,
            capture_t_s=capture_t_s,
            image_ref=image_ref,
            detections=detections_from_dart(dart_result),
        )
        scene = self._tracker.update(frame)
        render_numbered_overlay(
            image_path,
            overlay_path,
            tuple(
                OverlayItem(
                    item.object_id,
                    bbox_xyxy=tuple(round(value) for value in item.bbox.to_list()),
                )
                for item in scene.visible_objects
            ),
        )
        supports = tuple(
            VisibleSupport(
                object_id=item.object_id,
                bbox_uv=(
                    item.bbox.x1 / width,
                    item.bbox.y1 / height,
                    item.bbox.x2 / width,
                    item.bbox.y2 / height,
                ),
                label=item.label,
                confidence=item.confidence,
            )
            for item in scene.visible_objects
        )
        decision = self._reasoner.propose(
            PlacementProposalRequest(
                run_id=run_id,
                frame_id=frame_id,
                image_ref=image_ref,
                carried_object_id=carried_object_id,
                supports=supports,
                max_proposals=max_proposals,
            )
        )
        return DartSparkPlacementCycle(
            scene=scene,
            decision=decision,
            overlay_path=overlay_path,
        )
