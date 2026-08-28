"""Immutable values shared by realtime tracker producers and IK consumers."""

from __future__ import annotations

from dataclasses import dataclass
import math

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import UpperBodyPoses


@dataclass(frozen=True)
class TrackerSample:
    """One timestamped torso and bimanual tracker observation."""

    sequence: int
    captured_at_s: float
    motion_time_s: float
    targets: UpperBodyPoses
    reference: RobotConfiguration

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise ValueError("sequence must be a non-negative integer")
        if self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        for name in ("captured_at_s", "motion_time_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if not isinstance(self.targets, UpperBodyPoses):
            raise ValueError("targets must be an UpperBodyPoses")
        if not isinstance(self.reference, RobotConfiguration):
            raise ValueError("reference must be a RobotConfiguration")
