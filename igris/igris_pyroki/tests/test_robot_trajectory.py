from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.robot.trajectory import (
    BimanualPoseSample,
    BimanualPoseTrajectory,
    ProfileKind,
    ProfileSpec,
    TrajectoryLimits,
    generate_profile,
)


CAPTURE = HandPoses(
    left=Pose([0.4, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
    right=Pose([0.4, -0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
)


class TrajectoryValueTest(unittest.TestCase):
    def test_quintic_pose_trajectory_has_exact_endpoints(self) -> None:
        spec = ProfileSpec.translation(
            left_delta_m=(0.05, 0.0, 0.0),
            right_delta_m=(0.05, 0.0, 0.0),
            duration_s=2.0,
            cycles=1,
        )

        result = generate_profile(CAPTURE, spec, rate_hz=100.0)

        self.assertEqual(len(result.samples), 201)
        np.testing.assert_array_equal(
            result.samples[0].left.position, CAPTURE.left.position
        )
        np.testing.assert_array_equal(
            result.samples[-1].left.position, CAPTURE.left.position
        )
        np.testing.assert_allclose(
            result.samples[100].left.position,
            CAPTURE.left.position + np.asarray([0.05, 0.0, 0.0]),
        )
        self.assertEqual(result.samples[0].time_s, 0.0)
        self.assertEqual(result.samples[-1].time_s, 2.0)

    def test_non_100_rate_has_deterministic_sample_count(self) -> None:
        spec = ProfileSpec.translation(
            left_delta_m=(0.01, 0.0, 0.0),
            right_delta_m=(0.0, 0.01, 0.0),
            duration_s=1.25,
            cycles=1,
        )

        result = generate_profile(CAPTURE, spec, rate_hz=40.0)

        self.assertEqual(len(result.samples), 51)
        self.assertEqual(result.samples[-1].time_s, 1.25)

    def test_orientation_profile_uses_normalized_shortest_path(self) -> None:
        capture = HandPoses(
            left=Pose(CAPTURE.left.position, [-1.0, 0.0, 0.0, 0.0]),
            right=CAPTURE.right,
        )
        spec = ProfileSpec(
            kind=ProfileKind.ORIENTATION,
            duration_s=2.0,
            cycles=1,
            left_position_amplitude_m=np.zeros(3),
            right_position_amplitude_m=np.zeros(3),
            left_rpy_amplitude_rad=np.asarray([0.0, 0.0, math.pi / 2.0]),
            right_rpy_amplitude_rad=np.zeros(3),
        )

        result = generate_profile(capture, spec, rate_hz=2.0)

        halfway_out = result.samples[1].left.wxyz
        self.assertAlmostEqual(float(np.linalg.norm(halfway_out)), 1.0)
        self.assertGreater(abs(float(np.dot(halfway_out, capture.left.wxyz))), 0.9)
        self.assertGreater(
            abs(float(np.dot(result.samples[-1].left.wxyz, capture.left.wxyz))),
            1.0 - 1e-12,
        )

    def test_limits_reject_unsafe_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "velocity"):
            TrajectoryLimits(max_joint_velocity_rad_s=0.31)
        with self.assertRaisesRegex(ValueError, "acceleration"):
            TrajectoryLimits(max_joint_acceleration_rad_s2=0.51)

    def test_values_reject_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "cycles"):
            ProfileSpec.translation(
                left_delta_m=(0.0, 0.0, 0.0),
                right_delta_m=(0.0, 0.0, 0.0),
                duration_s=1.0,
                cycles=1.5,  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "duration"):
            ProfileSpec.translation(
                left_delta_m=(0.0, 0.0, 0.0),
                right_delta_m=(0.0, 0.0, 0.0),
                duration_s=float("nan"),
                cycles=1,
            )
        with self.assertRaisesRegex(ValueError, "rate_hz"):
            generate_profile(CAPTURE, self._spec(), rate_hz=0.0)
        with self.assertRaisesRegex(ValueError, "left"):
            BimanualPoseSample(0.0, "bad", CAPTURE.right)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "samples"):
            BimanualPoseTrajectory(100.0, ())

    def test_frozen_values_own_read_only_arrays(self) -> None:
        left_delta = np.asarray([0.02, 0.0, 0.0])
        spec = ProfileSpec.translation(
            left_delta_m=left_delta,
            right_delta_m=(0.0, 0.02, 0.0),
            duration_s=1.0,
            cycles=1,
        )
        left_delta[0] = 0.09
        trajectory = generate_profile(CAPTURE, spec, rate_hz=10.0)

        self.assertEqual(spec.left_position_amplitude_m[0], 0.02)
        with self.assertRaises(ValueError):
            spec.left_position_amplitude_m[0] = 0.03
        with self.assertRaises(ValueError):
            trajectory.samples[0].left.position[0] = 0.0

    @staticmethod
    def _spec() -> ProfileSpec:
        return ProfileSpec.translation(
            left_delta_m=(0.01, 0.0, 0.0),
            right_delta_m=(0.01, 0.0, 0.0),
            duration_s=1.0,
            cycles=1,
        )


if __name__ == "__main__":
    unittest.main()
