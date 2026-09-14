from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.realtime.target_generator import GeneratedTarget
from igris_pyroki.realtime.teleop_log import VRTeleopRecorder
from igris_pyroki.realtime.tracker_packet import (
    TrackedPose,
    TrackerPacket,
    TrackerRole,
)
from igris_pyroki.realtime.types import TrackerSample
from igris_pyroki.realtime.zmq_transport import TrackerReceive
from igris_pyroki.result import UpperBodyDiagnostics, UpperBodyIKResult


def _receive() -> TrackerReceive:
    trackers = tuple(
        TrackedPose(
            role,
            role.value,
            True,
            Pose([index, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]),
        )
        for index, role in enumerate(TrackerRole)
    )
    return TrackerReceive(
        TrackerPacket(1, 3, 1_000, 1_100, "standing", "bridge-a", trackers),
        received_at_ns=2_000,
        bridge_age_ns=100,
        session_changed=False,
    )


def _ik_values() -> tuple[TrackerSample, UpperBodyIKResult]:
    pose = Pose([0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0])
    configuration = RobotConfiguration.from_sdk(np.zeros(31))
    sample = TrackerSample(3, 0.000002, 0.000001, UpperBodyPoses(pose, pose, pose), configuration)
    result = UpperBodyIKResult(
        configuration,
        True,
        True,
        (),
        UpperBodyDiagnostics(0.001, 0.0, 0.0, 0.001, 0.002, 0.01, 0.02, 0.03),
    )
    return sample, result


class VRTeleopRecorderTest(unittest.TestCase):
    def test_recorder_streams_part_file_and_atomically_finalizes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = VRTeleopRecorder(root, session_id="session-a")
            receive = _receive()
            sample, result = _ik_values()
            target = GeneratedTarget(
                result.configuration,
                np.zeros(31),
                source_sequence=3,
                received_at_ns=2_000,
                generated_at_ns=4_000,
                holding=False,
            )

            recorder.record_tracker(receive)
            recorder.record_ik(sample, result)
            recorder.record_generated(target)
            self.assertEqual(len(list(root.glob("*.part"))), 1)
            paths = recorder.close(
                {
                    "fault_reason": None,
                    "robot_neutral_q": np.zeros(31).tolist(),
                    "mount_version": "identity-v1",
                }
            )

            self.assertEqual(paths.metadata.suffix, ".json")
            self.assertEqual(paths.trace.suffix, ".npz")
            self.assertFalse(list(root.glob("*.part")))
            metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
            self.assertFalse(metadata["lowcmd_published"])
            self.assertEqual(metadata["cross_host_one_way_latency"], "unavailable")
            self.assertEqual(metadata["row_counts"], {"generated": 1, "ik": 1, "tracker": 1})
            with np.load(paths.trace, allow_pickle=False) as trace:
                self.assertEqual(trace["tracker_sequence"].tolist(), [3])
                self.assertEqual(trace["generated_q"].shape, (1, 31))
                self.assertEqual(trace["ik_q"].shape, (1, 31))

    def test_recorder_rejects_second_close_and_post_close_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = VRTeleopRecorder(directory, session_id="session-a")
            recorder.close({})

            with self.assertRaisesRegex(RuntimeError, "closed"):
                recorder.close({})
            with self.assertRaisesRegex(RuntimeError, "closed"):
                recorder.record_tracker(_receive())


if __name__ == "__main__":
    unittest.main()
