"""GMR motion replayed at tracker rate through interpolated 6D poses."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Protocol

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.gmr import GmrTrajectory
from igris_pyroki.realtime.types import TrackerSample


class _ForwardKinematics(Protocol):
    def forward(self, configuration: RobotConfiguration) -> UpperBodyPoses: ...


def _unit_wxyz(value: np.ndarray, label: str) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError(f"{label} must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        raise ValueError(f"{label} has zero norm")
    return quaternion / norm


def slerp_wxyz(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-path normalized quaternion interpolation."""
    amount = float(alpha)
    if not math.isfinite(amount) or not 0.0 <= amount <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    first = _unit_wxyz(left, "left")
    second = _unit_wxyz(right, "right")
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        result = first + amount * (second - first)
        return result / np.linalg.norm(result)
    angle = math.acos(dot)
    sin_angle = math.sin(angle)
    return (
        math.sin((1.0 - amount) * angle) / sin_angle * first
        + math.sin(amount * angle) / sin_angle * second
    )


def _interpolate_pose(left: Pose, right: Pose, alpha: float) -> Pose:
    return Pose(
        (1.0 - alpha) * left.position + alpha * right.position,
        slerp_wxyz(left.wxyz, right.wxyz, alpha),
    )


def _interpolate_targets(
    left: UpperBodyPoses,
    right: UpperBodyPoses,
    alpha: float,
) -> UpperBodyPoses:
    return UpperBodyPoses(
        torso=_interpolate_pose(left.torso, right.torso, alpha),
        left=_interpolate_pose(left.left, right.left, alpha),
        right=_interpolate_pose(left.right, right.right, alpha),
    )


class GmrTrackerSource:
    """Expose a finite GMR trajectory as interpolated tracker-rate samples."""

    def __init__(
        self,
        ik: _ForwardKinematics,
        trajectory: GmrTrajectory,
        tracker_hz: float = 90.0,
    ) -> None:
        if not callable(getattr(ik, "forward", None)):
            raise ValueError("ik must provide forward(configuration)")
        if not isinstance(trajectory, GmrTrajectory):
            raise ValueError("trajectory must be a GmrTrajectory")
        rate = float(tracker_hz)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("tracker_hz must be finite and positive")
        self.ik = ik
        self.trajectory = trajectory
        self.tracker_hz = rate

    @property
    def duration_s(self) -> float:
        return self.trajectory.duration_s

    @property
    def sample_count(self) -> int:
        return int(math.ceil(self.duration_s * self.tracker_hz))

    @lru_cache(maxsize=4)
    def _frame_targets(self, frame: int) -> UpperBodyPoses:
        return self.ik.forward(self.trajectory.configuration(frame))

    def sample(self, sequence: int, captured_at_s: float) -> TrackerSample:
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if sequence >= self.sample_count:
            raise IndexError(f"sequence must be in [0, {self.sample_count})")
        capture = float(captured_at_s)
        if not math.isfinite(capture) or capture < 0.0:
            raise ValueError("captured_at_s must be finite and non-negative")
        motion_time = sequence / self.tracker_hz
        source_position = motion_time * self.trajectory.fps
        last = self.trajectory.frame_count - 1
        lower = min(int(math.floor(source_position)), last)
        upper = min(lower + 1, last)
        alpha = 0.0 if lower == upper else source_position - lower
        q_sdk = (
            (1.0 - alpha) * self.trajectory.dof_pos[lower]
            + alpha * self.trajectory.dof_pos[upper]
        )
        return TrackerSample(
            sequence=sequence,
            captured_at_s=capture,
            motion_time_s=motion_time,
            targets=_interpolate_targets(
                self._frame_targets(lower), self._frame_targets(upper), alpha
            ),
            reference=RobotConfiguration.from_sdk(q_sdk),
        )
