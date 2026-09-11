from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from igris_ik.geometry import HandPoses, Pose
from igris_ik.robot.experiment_log import ExperimentRecorder
from igris_ik.robot.trajectory import ProfileSpec, generate_profile
from igris_ik.robot.trajectory_executor import ExecutorStatus
from igris_ik.robot.trajectory_planner import (
    ArmJointTrajectory,
    PlannedArmTrajectory,
)


def planned() -> PlannedArmTrajectory:
    hands = HandPoses(
        Pose([0.4, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
        Pose([0.4, -0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
    )
    poses = generate_profile(
        hands,
        ProfileSpec.translation(
            left_delta_m=(0.01, 0.0, 0.0),
            right_delta_m=(0.01, 0.0, 0.0),
            duration_s=0.1,
            cycles=1,
        ),
    )
    command = ArmJointTrajectory(
        rate_hz=100.0,
        full_q=np.zeros((len(poses.samples), 31)),
        duration_s=0.1,
        max_joint_velocity_rad_s=0.1,
        max_joint_acceleration_rad_s2=0.2,
    )
    return PlannedArmTrajectory(poses, command, 0.001, 0.01, 1.0)


SESSION_STATE = "FOLLOWING"
TRIP = None
EXECUTOR = ExecutorStatus(True, False, False, 1, 0, 0.001, 100.0, None)


class ExperimentLogTest(unittest.TestCase):
    def test_finished_run_contains_metadata_and_aligned_npz_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            recorder = ExperimentRecorder(Path(root), clock=lambda: 1_800_000_000.0)
            recorder.start_run(
                "mirror_circle", planned(), metadata={"rate_hz": 100.0}
            )
            recorder.record_sample(
                1.0,
                np.arange(31),
                np.arange(31) + 0.1,
                SESSION_STATE,
                TRIP,
                EXECUTOR,
            )
            recorder.record_event("execute", 1.0, {"operator": "viser"})

            paths = recorder.finish("passed")

            metadata = json.loads(paths.metadata.read_text())
            arrays = np.load(paths.trace)
            self.assertEqual(metadata["result"], "passed")
            self.assertEqual(metadata["profile_name"], "mirror_circle")
            self.assertEqual(metadata["metadata"]["rate_hz"], 100.0)
            self.assertEqual(metadata["events"][0]["name"], "execute")
            self.assertEqual(arrays["command_q"].shape, (1, 31))
            self.assertEqual(arrays["measured_q"].shape, (1, 31))
            self.assertEqual(arrays["session_state"].tolist(), ["FOLLOWING"])
            self.assertEqual(arrays["trip"].tolist(), [""])
            self.assertFalse(paths.directory.name.startswith("."))
            self.assertFalse(any(Path(root).glob("*.partial")))

    def test_lifecycle_and_sample_validation(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            recorder = ExperimentRecorder(root)
            with self.assertRaisesRegex(RuntimeError, "start"):
                recorder.record_sample(1.0, np.zeros(31), np.zeros(31), SESSION_STATE, TRIP, EXECUTOR)
            recorder.start_run("profile", planned(), metadata={})
            with self.assertRaisesRegex(RuntimeError, "already"):
                recorder.start_run("profile", planned(), metadata={})
            for timestamp, command in (
                (float("nan"), np.zeros(31)),
                (1.0, np.zeros(30)),
                (1.0, np.full(31, np.nan)),
            ):
                with self.subTest(timestamp=timestamp, shape=command.shape), self.assertRaises(ValueError):
                    recorder.record_sample(timestamp, command, np.zeros(31), SESSION_STATE, TRIP, EXECUTOR)
            with self.assertRaisesRegex(ValueError, "serializable"):
                recorder.record_event("bad", 1.0, {"value": object()})
            paths = recorder.finish("aborted")
            self.assertEqual(json.loads(paths.metadata.read_text())["result"], "aborted")
            with self.assertRaisesRegex(RuntimeError, "finished"):
                recorder.finish("passed")

    def test_invalid_result_and_uncreatable_root_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            recorder = ExperimentRecorder(root)
            recorder.start_run("profile", planned(), metadata={})
            with self.assertRaisesRegex(ValueError, "result"):
                recorder.finish("unknown")  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as root:
            blocking_file = Path(root) / "not-a-directory"
            blocking_file.write_text("x")
            recorder = ExperimentRecorder(blocking_file)
            with self.assertRaises(OSError):
                recorder.start_run("profile", planned(), metadata={})


if __name__ == "__main__":
    unittest.main()
