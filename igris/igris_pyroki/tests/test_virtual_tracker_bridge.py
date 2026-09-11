from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.gmr import GmrTrajectory
from igris_pyroki.realtime.tracker_packet import TrackerPacket, TrackerRole
from igris_pyroki.realtime.virtual_bridge import (
    GmrVirtualTrackerSource,
    run_virtual_tracker_bridge,
)


class FakeForwardKinematics:
    def forward(self, configuration: RobotConfiguration) -> UpperBodyPoses:
        value = float(configuration.q_sdk[0])
        return UpperBodyPoses(
            torso=Pose([value, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]),
            left=Pose([value, 0.3, 1.0], [1.0, 0.0, 0.0, 0.0]),
            right=Pose([value, -0.3, 1.0], [1.0, 0.0, 0.0, 0.0]),
        )


class RecordingPublisher:
    def __init__(self) -> None:
        self.packets: list[TrackerPacket] = []

    def send(self, packet: TrackerPacket) -> None:
        self.packets.append(packet)


def _trajectory(*, frames: int = 2, fps: float = 1.0) -> GmrTrajectory:
    q = np.zeros((frames, 31))
    q[:, 0] = np.arange(frames, dtype=np.float64)
    return GmrTrajectory(
        fps=fps,
        root_pos=np.zeros((frames, 3)),
        root_rot=np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)),
        dof_pos=q,
    )


class VirtualTrackerBridgeTest(unittest.TestCase):
    def test_virtual_source_emits_same_contract_with_interpolated_fk(self) -> None:
        source = GmrVirtualTrackerSource(
            FakeForwardKinematics(),
            _trajectory(),
            tracker_hz=2.0,
            session_id="gmr-session",
        )

        packet = source.sample(1, source_timestamp_ns=1_000_000_000)

        self.assertEqual(packet.sequence, 1)
        self.assertEqual(packet.session_id, "gmr-session")
        self.assertEqual(packet.tracking_universe, "standing")
        self.assertEqual(set(packet.by_role), set(TrackerRole))
        self.assertEqual(
            packet.by_role[TrackerRole.CHEST].serial, "virtual-chest"
        )
        self.assertAlmostEqual(
            packet.by_role[TrackerRole.CHEST].pose.position[0], 0.5
        )
        self.assertEqual(source.sample_count, math.ceil(source.duration_s * 2.0))
        self.assertEqual(packet.sent_timestamp_ns, 1_000_000_000)

    def test_source_rejects_invalid_sequence_and_timestamp(self) -> None:
        source = GmrVirtualTrackerSource(
            FakeForwardKinematics(), _trajectory(), tracker_hz=2.0
        )

        with self.assertRaisesRegex(ValueError, "sequence"):
            source.sample(True, 0)  # type: ignore[arg-type]
        with self.assertRaises(IndexError):
            source.sample(source.sample_count, 0)
        with self.assertRaisesRegex(ValueError, "timestamp"):
            source.sample(0, -1)

    def test_runner_uses_absolute_deadlines_and_skips_expired_slot(self) -> None:
        source = GmrVirtualTrackerSource(
            FakeForwardKinematics(),
            _trajectory(frames=4, fps=10.0),
            tracker_hz=10.0,
            session_id="paced",
        )
        publisher = RecordingPublisher()
        times = iter((0, 0, 250_000_000, 300_000_000))

        status = run_virtual_tracker_bridge(
            source,
            publisher,
            clock_ns=lambda: next(times),
            sleep=lambda seconds: self.fail(f"unexpected sleep {seconds}"),
        )

        self.assertEqual([packet.sequence for packet in publisher.packets], [0, 2, 3])
        self.assertEqual(status.sent_samples, 3)
        self.assertEqual(status.scheduled_samples, 4)
        self.assertEqual(status.skipped_samples, 1)

    def test_runner_sleeps_to_deadline_without_catch_up_burst(self) -> None:
        source = GmrVirtualTrackerSource(
            FakeForwardKinematics(),
            _trajectory(frames=2, fps=10.0),
            tracker_hz=10.0,
        )
        publisher = RecordingPublisher()
        times = iter((1_000_000_000, 1_000_000_000, 1_050_000_000, 1_100_000_000))
        sleeps: list[float] = []

        status = run_virtual_tracker_bridge(
            source,
            publisher,
            clock_ns=lambda: next(times),
            sleep=sleeps.append,
        )

        self.assertEqual(status.sent_samples, 2)
        self.assertEqual(sleeps, [0.05])
        self.assertEqual(
            [packet.source_timestamp_ns for packet in publisher.packets],
            [1_000_000_000, 1_100_000_000],
        )

    def test_runner_never_counts_more_skips_than_scheduled_samples(self) -> None:
        source = GmrVirtualTrackerSource(
            FakeForwardKinematics(),
            _trajectory(frames=4, fps=10.0),
            tracker_hz=10.0,
        )

        status = run_virtual_tracker_bridge(
            source,
            RecordingPublisher(),
            clock_ns=iter((0, 1_000_000_000)).__next__,
            sleep=lambda seconds: None,
        )

        self.assertEqual(status.sent_samples, 0)
        self.assertEqual(status.skipped_samples, 4)
        self.assertEqual(
            status.sent_samples + status.skipped_samples,
            status.scheduled_samples,
        )

    def test_runner_validates_playback_speed(self) -> None:
        source = GmrVirtualTrackerSource(FakeForwardKinematics(), _trajectory())

        with self.assertRaisesRegex(ValueError, "playback_speed"):
            run_virtual_tracker_bridge(source, RecordingPublisher(), playback_speed=0.0)


if __name__ == "__main__":
    unittest.main()
