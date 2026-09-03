"""Time-bounded interpolation from solved wrists to box contact wrists."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki._rigid import slerp_wxyz


@dataclass(frozen=True)
class GraspAlignmentConfig:
    duration_s: float = 0.8
    pregrasp_standoff_m: float = 0.08

    def __post_init__(self) -> None:
        duration = float(self.duration_s)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        object.__setattr__(self, "duration_s", duration)
        standoff = float(self.pregrasp_standoff_m)
        if not math.isfinite(standoff) or standoff < 0.0:
            raise ValueError(
                "pregrasp_standoff_m must be finite and non-negative"
            )
        object.__setattr__(self, "pregrasp_standoff_m", standoff)


@dataclass(frozen=True)
class GraspAlignmentSample:
    targets: HandPoses
    progress: float
    complete: bool

    def __post_init__(self) -> None:
        if not isinstance(self.targets, HandPoses):
            raise ValueError("targets must be a HandPoses value")
        progress = float(self.progress)
        if not math.isfinite(progress) or not 0.0 <= progress <= 1.0:
            raise ValueError("progress must be finite and in [0, 1]")
        object.__setattr__(self, "progress", progress)
        if type(self.complete) is not bool:
            raise ValueError("complete must be bool")


class GraspAlignment:
    """Generate a minimum-jerk wrist path over a fixed duration."""

    def __init__(
        self,
        config: GraspAlignmentConfig = GraspAlignmentConfig(),
    ) -> None:
        if not isinstance(config, GraspAlignmentConfig):
            raise ValueError("config must be a GraspAlignmentConfig")
        self.config = config
        self._started_at_s: float | None = None
        self._start: HandPoses | None = None
        self._pregrasp: HandPoses | None = None
        self._contact: HandPoses | None = None

    @property
    def active(self) -> bool:
        return self._started_at_s is not None

    def start(
        self,
        started_at_s: float,
        start_wrists: HandPoses,
        contact_wrists: HandPoses,
        *,
        pregrasp_wrists: HandPoses | None = None,
    ) -> None:
        started = float(started_at_s)
        if not math.isfinite(started) or started < 0.0:
            raise ValueError("started_at_s must be finite and non-negative")
        if not isinstance(start_wrists, HandPoses):
            raise ValueError("start_wrists must be a HandPoses value")
        if not isinstance(contact_wrists, HandPoses):
            raise ValueError("contact_wrists must be a HandPoses value")
        if pregrasp_wrists is not None and not isinstance(
            pregrasp_wrists, HandPoses
        ):
            raise ValueError("pregrasp_wrists must be a HandPoses value or None")
        self._started_at_s = started
        self._start = start_wrists
        self._pregrasp = pregrasp_wrists
        self._contact = contact_wrists

    @staticmethod
    def _interpolate(start: Pose, contact: Pose, progress: float) -> Pose:
        return Pose(
            start.position + progress * (contact.position - start.position),
            slerp_wxyz(start.wxyz, contact.wxyz, progress),
        )

    def sample(self, timestamp_s: float) -> GraspAlignmentSample:
        if self._started_at_s is None or self._start is None or self._contact is None:
            raise ValueError("alignment_not_started")
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        raw = float(
            np.clip(
                (timestamp - self._started_at_s) / self.config.duration_s,
                0.0,
                1.0,
            )
        )
        progress = raw * raw * raw * (10.0 + raw * (-15.0 + 6.0 * raw))
        segment_start = self._start
        segment_contact = self._contact
        segment_progress = progress
        if self._pregrasp is not None:
            if raw <= 0.5:
                segment_contact = self._pregrasp
                phase = 2.0 * raw
            else:
                segment_start = self._pregrasp
                phase = 2.0 * raw - 1.0
            segment_progress = phase * phase * phase * (
                10.0 + phase * (-15.0 + 6.0 * phase)
            )
        targets = HandPoses(
            self._interpolate(
                segment_start.left, segment_contact.left, segment_progress
            ),
            self._interpolate(
                segment_start.right, segment_contact.right, segment_progress
            ),
        )
        return GraspAlignmentSample(targets, progress, raw >= 1.0)

    def clear(self) -> None:
        self._started_at_s = None
        self._start = None
        self._pregrasp = None
        self._contact = None
