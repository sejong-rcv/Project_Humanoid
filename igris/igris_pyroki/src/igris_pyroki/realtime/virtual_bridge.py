"""GMR-backed synthetic tracker packets and absolute-deadline playback."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import time
from typing import Callable, Protocol

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.gmr import GmrTrajectory
from igris_pyroki.realtime.source import slerp_wxyz
from igris_pyroki.realtime.tracker_packet import (
    TrackedPose,
    TrackerPacket,
    TrackerRole,
)


class _ForwardKinematics(Protocol):
    def forward(self, configuration: RobotConfiguration) -> UpperBodyPoses: ...


class _Publisher(Protocol):
    def send(self, packet: TrackerPacket) -> None: ...


def _interpolate_pose(left: Pose, right: Pose, alpha: float) -> Pose:
    return Pose(
        (1.0 - alpha) * left.position + alpha * right.position,
        slerp_wxyz(left.wxyz, right.wxyz, alpha),
    )


def _interpolate_upper_body(
    left: UpperBodyPoses,
    right: UpperBodyPoses,
    alpha: float,
) -> UpperBodyPoses:
    return UpperBodyPoses(
        torso=_interpolate_pose(left.torso, right.torso, alpha),
        left=_interpolate_pose(left.left, right.left, alpha),
        right=_interpolate_pose(left.right, right.right, alpha),
    )


class GmrVirtualTrackerSource:
    """Expose existing GMR FK as identity-mounted three-tracker packets."""

    def __init__(
        self,
        ik: _ForwardKinematics,
        trajectory: GmrTrajectory,
        *,
        tracker_hz: float = 90.0,
        session_id: str = "gmr-virtual",
    ) -> None:
        if not callable(getattr(ik, "forward", None)):
            raise ValueError("ik must provide forward(configuration)")
        if not isinstance(trajectory, GmrTrajectory):
            raise ValueError("trajectory must be a GmrTrajectory")
        rate = float(tracker_hz)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("tracker_hz must be finite and positive")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        self.ik = ik
        self.trajectory = trajectory
        self.tracker_hz = rate
        self.session_id = session_id

    @property
    def duration_s(self) -> float:
        return self.trajectory.duration_s

    @property
    def sample_count(self) -> int:
        return int(math.ceil(self.duration_s * self.tracker_hz))

    @lru_cache(maxsize=4)
    def _frame_targets(self, frame: int) -> UpperBodyPoses:
        return self.ik.forward(self.trajectory.configuration(frame))

    def _targets(self, sequence: int) -> UpperBodyPoses:
        motion_time_s = sequence / self.tracker_hz
        source_position = motion_time_s * self.trajectory.fps
        last = self.trajectory.frame_count - 1
        lower = min(int(math.floor(source_position)), last)
        upper = min(lower + 1, last)
        alpha = 0.0 if lower == upper else source_position - lower
        return _interpolate_upper_body(
            self._frame_targets(lower),
            self._frame_targets(upper),
            alpha,
        )

    def sample(self, sequence: int, source_timestamp_ns: int) -> TrackerPacket:
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if sequence >= self.sample_count:
            raise IndexError(f"sequence must be in [0, {self.sample_count})")
        if (
            isinstance(source_timestamp_ns, bool)
            or not isinstance(source_timestamp_ns, int)
            or source_timestamp_ns < 0
        ):
            raise ValueError("source timestamp must be a non-negative integer")
        targets = self._targets(sequence)
        return TrackerPacket(
            schema_version=1,
            sequence=sequence,
            source_timestamp_ns=source_timestamp_ns,
            sent_timestamp_ns=source_timestamp_ns,
            tracking_universe="standing",
            session_id=self.session_id,
            trackers=(
                TrackedPose(
                    TrackerRole.CHEST,
                    "virtual-chest",
                    True,
                    targets.torso,
                ),
                TrackedPose(
                    TrackerRole.LEFT_WRIST,
                    "virtual-left",
                    True,
                    targets.left,
                ),
                TrackedPose(
                    TrackerRole.RIGHT_WRIST,
                    "virtual-right",
                    True,
                    targets.right,
                ),
            ),
        )


@dataclass(frozen=True)
class VirtualBridgeStatus:
    sent_samples: int
    scheduled_samples: int
    skipped_samples: int


def run_virtual_tracker_bridge(
    source: GmrVirtualTrackerSource,
    publisher: _Publisher,
    *,
    playback_speed: float = 1.0,
    clock_ns: Callable[[], int] = time.monotonic_ns,
    sleep: Callable[[float], None] = time.sleep,
) -> VirtualBridgeStatus:
    """Publish once per absolute deadline and skip, never burst, when late."""

    if not isinstance(source, GmrVirtualTrackerSource):
        raise ValueError("source must be a GmrVirtualTrackerSource")
    if not callable(getattr(publisher, "send", None)):
        raise ValueError("publisher must provide send(packet)")
    speed = float(playback_speed)
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError("playback_speed must be finite and positive")
    period_ns = max(1, int(1_000_000_000 / source.tracker_hz / speed))
    started_ns = clock_ns()
    sequence = 0
    sent_samples = 0
    skipped_samples = 0
    while sequence < source.sample_count:
        deadline_ns = started_ns + sequence * period_ns
        now_ns = clock_ns()
        if now_ns < deadline_ns:
            sleep((deadline_ns - now_ns) / 1_000_000_000)
            now_ns = clock_ns()
        expired = min(
            source.sample_count - sequence,
            max(0, (now_ns - deadline_ns) // period_ns),
        )
        sequence += int(expired)
        skipped_samples += int(expired)
        if sequence >= source.sample_count:
            break
        publisher.send(source.sample(sequence, now_ns))
        sent_samples += 1
        sequence += 1
    return VirtualBridgeStatus(
        sent_samples=sent_samples,
        scheduled_samples=source.sample_count,
        skipped_samples=skipped_samples,
    )
