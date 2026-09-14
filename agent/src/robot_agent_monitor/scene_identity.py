"""Small online identity mapper for frame-at-a-time box detections."""

from __future__ import annotations

from dataclasses import dataclass

from .scene_contracts import (
    BoundingBox,
    BoxDetection,
    IdentityState,
    NumberedScene,
    SceneFrame,
    TrackedObject,
)


@dataclass(slots=True)
class _Track:
    number: int
    label: str
    bbox: BoundingBox
    confidence: float
    last_seen_seq: int
    missed_frames: int = 0
    state: IdentityState = IdentityState.VISIBLE

    @property
    def object_id(self) -> str:
        return f"box-{self.number:03d}"

    def snapshot(self) -> TrackedObject:
        return TrackedObject(
            object_id=self.object_id,
            display_number=self.number,
            label=self.label,
            bbox=self.bbox,
            confidence=self.confidence,
            state=self.state,
            last_seen_seq=self.last_seen_seq,
        )


class SceneIdentityTracker:
    """Associate each incoming frame without requiring a video batch.

    This intentionally small baseline uses IoU and refuses close ties. It is an
    adapter boundary for a stronger ByteTrack/DART association implementation,
    not a claim of re-identification across long occlusions.
    """

    def __init__(
        self,
        *,
        min_iou: float = 0.2,
        ambiguity_margin: float = 0.05,
        max_missed_frames: int = 2,
    ) -> None:
        if not 0.0 <= min_iou <= 1.0:
            raise ValueError("min_iou must be between 0 and 1")
        if ambiguity_margin < 0.0:
            raise ValueError("ambiguity_margin must be non-negative")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames must be non-negative")
        self._min_iou = min_iou
        self._ambiguity_margin = ambiguity_margin
        self._max_missed_frames = max_missed_frames
        self._tracks: dict[int, _Track] = {}
        self._next_number = 1
        self._run_id: str | None = None
        self._last_seq: int | None = None

    def update(self, frame: SceneFrame) -> NumberedScene:
        self._validate_frame(frame)
        track_numbers = tuple(sorted(self._tracks))
        scores = {
            (number, detection_index): self._tracks[number].bbox.iou(detection.bbox)
            for number in track_numbers
            for detection_index, detection in enumerate(frame.detections)
        }

        ambiguous_tracks: set[int] = set()
        ambiguous_detections: set[int] = set()

        for detection_index in range(len(frame.detections)):
            ranked = sorted(
                (
                    (scores[number, detection_index], number)
                    for number in track_numbers
                    if scores[number, detection_index] >= self._min_iou
                ),
                reverse=True,
            )
            if len(ranked) >= 2 and ranked[0][0] - ranked[1][0] <= self._ambiguity_margin:
                ambiguous_detections.add(detection_index)
                ambiguous_tracks.update((ranked[0][1], ranked[1][1]))

        for number in track_numbers:
            ranked = sorted(
                (
                    (scores[number, detection_index], detection_index)
                    for detection_index in range(len(frame.detections))
                    if scores[number, detection_index] >= self._min_iou
                ),
                reverse=True,
            )
            if len(ranked) >= 2 and ranked[0][0] - ranked[1][0] <= self._ambiguity_margin:
                ambiguous_tracks.add(number)
                ambiguous_detections.update((ranked[0][1], ranked[1][1]))

        candidates = sorted(
            (
                (score, number, detection_index)
                for (number, detection_index), score in scores.items()
                if score >= self._min_iou
                and number not in ambiguous_tracks
                and detection_index not in ambiguous_detections
            ),
            reverse=True,
        )
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for _, number, detection_index in candidates:
            if number in matched_tracks or detection_index in matched_detections:
                continue
            detection = frame.detections[detection_index]
            track = self._tracks[number]
            track.bbox = detection.bbox
            track.confidence = detection.confidence
            track.label = detection.label
            track.last_seen_seq = frame.seq
            track.missed_frames = 0
            track.state = IdentityState.VISIBLE
            matched_tracks.add(number)
            matched_detections.add(detection_index)

        for number in track_numbers:
            if number in matched_tracks:
                continue
            track = self._tracks[number]
            track.missed_frames += 1
            track.state = (
                IdentityState.IDENTITY_UNCERTAIN
                if number in ambiguous_tracks
                else IdentityState.LOST
            )

        for detection_index, detection in enumerate(frame.detections):
            if detection_index in matched_detections or detection_index in ambiguous_detections:
                continue
            number = self._next_number
            self._next_number += 1
            self._tracks[number] = _Track(
                number=number,
                label=detection.label,
                bbox=detection.bbox,
                confidence=detection.confidence,
                last_seen_seq=frame.seq,
            )

        expired = [
            number
            for number, track in self._tracks.items()
            if track.missed_frames > self._max_missed_frames
        ]
        for number in expired:
            del self._tracks[number]

        self._last_seq = frame.seq
        reasons = (
            ("AMBIGUOUS_IDENTITY_ASSOCIATION",) if ambiguous_detections else ()
        )
        return NumberedScene(
            frame=frame,
            objects=tuple(
                self._tracks[number].snapshot() for number in sorted(self._tracks)
            ),
            unassigned_detections=tuple(
                frame.detections[index] for index in sorted(ambiguous_detections)
            ),
            uncertainty_reasons=reasons,
        )

    def _validate_frame(self, frame: SceneFrame) -> None:
        if self._run_id is None:
            self._run_id = frame.run_id
        elif frame.run_id != self._run_id:
            raise ValueError("frame run_id does not match active tracker run")
        if self._last_seq is not None and frame.seq <= self._last_seq:
            raise ValueError("frame seq must be strictly increasing")
