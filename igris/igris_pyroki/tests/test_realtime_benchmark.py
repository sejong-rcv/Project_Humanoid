from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from igris_pyroki import GmrTrajectory, Pose, RobotConfiguration, UpperBodyPoses
from igris_pyroki.realtime.types import TrackerSample
from igris_pyroki.result import UpperBodyDiagnostics, UpperBodyIKResult


class _FastIK:
    @staticmethod
    def default_configuration() -> RobotConfiguration:
        return RobotConfiguration.from_sdk(np.zeros(31))

    def warmup(self, configuration: RobotConfiguration) -> None:
        pass

    def forward(self, configuration: RobotConfiguration) -> UpperBodyPoses:
        value = float(configuration.q_sdk[0])
        pose = Pose([value, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0])
        return UpperBodyPoses(pose, pose, pose)

    def solve(self, configuration, targets) -> UpperBodyIKResult:
        diagnostics = UpperBodyDiagnostics(
            solve_time_s=0.001,
            torso_position_error_m=0.0,
            torso_orientation_error_rad=0.0,
            left_position_error_m=0.0,
            right_position_error_m=0.0,
            left_orientation_error_rad=0.0,
            right_orientation_error_rad=0.0,
            min_collision_distance_m=0.01,
        )
        return UpperBodyIKResult(configuration, True, True, (), diagnostics)


def _trajectory(frame_count: int = 2, fps: float = 100.0) -> GmrTrajectory:
    return GmrTrajectory(
        fps=fps,
        root_pos=np.zeros((frame_count, 3)),
        root_rot=np.tile([1.0, 0.0, 0.0, 0.0], (frame_count, 1)),
        dof_pos=np.zeros((frame_count, 31)),
    )


def _sample() -> TrackerSample:
    pose = Pose([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0])
    return TrackerSample(
        sequence=0,
        captured_at_s=1.0,
        motion_time_s=0.0,
        targets=UpperBodyPoses(pose, pose, pose),
        reference=RobotConfiguration.from_sdk(np.zeros(31)),
    )


class RealtimeBenchmarkTest(unittest.TestCase):
    def test_short_runner_finishes_with_bounded_latest_only_accounting(self) -> None:
        from igris_pyroki.realtime.benchmark import (
            BenchmarkConfig,
            run_gmr_realtime_benchmark,
        )

        snapshot = run_gmr_realtime_benchmark(
            _trajectory(),
            BenchmarkConfig(tracker_hz=100.0, playback_speed=100.0),
            ik=_FastIK(),
        )

        self.assertEqual(snapshot.scheduled_samples, 2)
        self.assertEqual(snapshot.source_dropouts, 0)
        self.assertEqual(snapshot.produced_samples, 2)
        self.assertEqual(
            snapshot.consumed_samples + snapshot.dropped_samples,
            snapshot.produced_samples,
        )
        self.assertLessEqual(snapshot.pending_samples, 1)

    def test_impairment_is_seeded_and_zero_config_preserves_sample(self) -> None:
        from igris_pyroki.realtime.benchmark import BenchmarkConfig, impair_sample

        sample = _sample()
        self.assertIs(
            impair_sample(sample, BenchmarkConfig(), np.random.default_rng(0)),
            sample,
        )
        config = BenchmarkConfig(position_noise_mm=2.0, orientation_noise_deg=1.0)
        first = impair_sample(sample, config, np.random.default_rng(7))
        second = impair_sample(sample, config, np.random.default_rng(7))
        np.testing.assert_array_equal(
            first.targets.left.position, second.targets.left.position
        )
        np.testing.assert_array_equal(first.targets.left.wxyz, second.targets.left.wxyz)
        self.assertFalse(np.array_equal(first.targets.left.position, sample.targets.left.position))

    def test_config_rejects_invalid_values(self) -> None:
        from igris_pyroki.realtime.benchmark import BenchmarkConfig

        invalid = (
            {"tracker_hz": 0.0},
            {"ik_deadline_ms": -1.0},
            {"dropout_probability": 1.1},
            {"jitter_ms": -0.1},
            {"position_noise_mm": np.nan},
            {"playback_speed": 0.0},
            {"duration_s": 0.0},
            {"solver_mode": "unknown"},
        )
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    BenchmarkConfig(**values)

    def test_cli_accelerated_replay_writes_metrics_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            pickle_path = directory_path / "short.pkl"
            json_path = directory_path / "metrics.json"
            payload = {
                "fps": 30.0,
                "root_pos": np.zeros((1, 3)),
                "root_rot": np.asarray([[1.0, 0.0, 0.0, 0.0]]),
                "dof_pos": np.asarray([_FastIK.default_configuration().q_sdk]),
            }
            with pickle_path.open("wb") as stream:
                pickle.dump(payload, stream)
            code = "from igris_pyroki.cli import vr_realtime_benchmark; vr_realtime_benchmark()"
            environment = os.environ.copy()
            environment["PYTHONPATH"] = "src"
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    code,
                    str(pickle_path),
                    "--tracker-hz",
                    "30",
                    "--duration-s",
                    "0.01",
                    "--playback-speed",
                    "100",
                    "--json-output",
                    str(json_path),
                ],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            metrics = json.loads(json_path.read_text(encoding="utf-8"))
            required = {
                "produced_samples",
                "consumed_samples",
                "dropped_samples",
                "solve_ms_p99",
                "sample_age_ms_p99",
                "config",
            }
            self.assertLessEqual(required, metrics.keys())
            self.assertEqual(metrics["config"]["solver_mode"], "realtime")


if __name__ == "__main__":
    unittest.main()
