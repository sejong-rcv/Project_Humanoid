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


class AggressiveProfileTest(unittest.TestCase):
    def test_translation_constructors_encode_torso_axis_semantics(self) -> None:
        symmetric = ProfileSpec.symmetric_translation(
            axis="z", amplitude_m=0.05, duration_s=2.0, cycles=1
        )
        outward = ProfileSpec.outward_inward(
            amplitude_m=0.05, duration_s=2.0, cycles=1
        )
        opposed = ProfileSpec.opposed_translation(
            axis="x", amplitude_m=0.05, duration_s=2.0, cycles=1
        )

        np.testing.assert_array_equal(
            symmetric.left_position_amplitude_m, [0.0, 0.0, 0.05]
        )
        np.testing.assert_array_equal(
            symmetric.right_position_amplitude_m, [0.0, 0.0, 0.05]
        )
        np.testing.assert_array_equal(
            outward.left_position_amplitude_m, [0.0, 0.05, 0.0]
        )
        np.testing.assert_array_equal(
            outward.right_position_amplitude_m, [0.0, -0.05, 0.0]
        )
        np.testing.assert_array_equal(
            opposed.right_position_amplitude_m,
            -opposed.left_position_amplitude_m,
        )

    def test_orientation_constructors_encode_symmetric_and_opposed_axes(self) -> None:
        symmetric = ProfileSpec.symmetric_orientation(
            axis="yaw", amplitude_rad=math.radians(15), duration_s=2.0, cycles=1
        )
        opposed = ProfileSpec.opposed_orientation(
            axis="roll", amplitude_rad=math.radians(30), duration_s=2.0, cycles=1
        )

        np.testing.assert_array_equal(
            symmetric.left_rpy_amplitude_rad,
            symmetric.right_rpy_amplitude_rad,
        )
        np.testing.assert_array_equal(
            opposed.right_rpy_amplitude_rad,
            -opposed.left_rpy_amplitude_rad,
        )

    def test_mirror_and_phase_opposed_circles_are_distinct_and_closed(self) -> None:
        mirror = generate_profile(
            CAPTURE,
            ProfileSpec.mirror_circle(radius_m=0.04, duration_s=4.0, cycles=1),
        )
        opposed = generate_profile(
            CAPTURE,
            ProfileSpec.phase_opposed_circle(
                radius_m=0.04, duration_s=4.0, cycles=1
            ),
        )

        mirror_left = mirror.samples[100].left.position - CAPTURE.left.position
        mirror_right = mirror.samples[100].right.position - CAPTURE.right.position
        opposed_left = opposed.samples[100].left.position - CAPTURE.left.position
        opposed_right = opposed.samples[100].right.position - CAPTURE.right.position
        np.testing.assert_allclose(mirror_left, mirror_right, atol=1e-12)
        np.testing.assert_allclose(opposed_left, -opposed_right, atol=1e-12)
        self._assert_closed(mirror)
        self._assert_closed(opposed)

    def test_figure_eight_changes_two_translation_axes_and_one_rotation(self) -> None:
        trajectory = generate_profile(
            CAPTURE,
            ProfileSpec.figure_eight(
                amplitude_m=(0.05, 0.03),
                orientation_amplitude_rad=math.radians(15),
                duration_s=4.0,
                cycles=2,
            ),
        )

        positions = np.stack(
            [sample.left.position - CAPTURE.left.position for sample in trajectory.samples]
        )
        self.assertGreater(float(np.ptp(positions[:, 0])), 0.09)
        self.assertGreater(float(np.ptp(positions[:, 2])), 0.05)
        self.assertTrue(
            any(
                abs(float(np.dot(sample.left.wxyz, CAPTURE.left.wxyz))) < 0.999
                for sample in trajectory.samples
            )
        )
        self._assert_closed(trajectory)

    def test_lissajous_changes_all_six_components_and_returns_to_capture(self) -> None:
        trajectory = generate_profile(
            CAPTURE,
            ProfileSpec.lissajous_6dof(
                position_amplitude_m=(0.05, 0.03, 0.04),
                rpy_amplitude_rad=np.deg2rad((15.0, 10.0, 5.0)),
                duration_s=8.0,
                cycles=1,
            ),
        )

        positions = np.stack(
            [sample.left.position - CAPTURE.left.position for sample in trajectory.samples]
        )
        for axis, minimum_range in enumerate((0.09, 0.05, 0.07)):
            self.assertGreater(float(np.ptp(positions[:, axis])), minimum_range)
        varied_quaternions = np.stack([sample.left.wxyz for sample in trajectory.samples])
        self.assertGreater(float(np.ptp(varied_quaternions[:, 1])), 0.1)
        self.assertGreater(float(np.ptp(varied_quaternions[:, 2])), 0.05)
        self.assertGreater(float(np.ptp(varied_quaternions[:, 3])), 0.02)
        self._assert_closed(trajectory)

    def test_experiment_constructors_reject_out_of_scope_amplitudes_and_axes(self) -> None:
        with self.assertRaisesRegex(ValueError, "0.10"):
            ProfileSpec.symmetric_translation(
                axis="x", amplitude_m=0.101, duration_s=2.0, cycles=1
            )
        with self.assertRaisesRegex(ValueError, "30"):
            ProfileSpec.symmetric_orientation(
                axis="roll",
                amplitude_rad=math.radians(30.1),
                duration_s=2.0,
                cycles=1,
            )
        with self.assertRaisesRegex(ValueError, "axis"):
            ProfileSpec.symmetric_translation(
                axis="bad", amplitude_m=0.02, duration_s=2.0, cycles=1  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "radius"):
            ProfileSpec.mirror_circle(radius_m=-0.01, duration_s=2.0, cycles=1)

    def test_multiple_cycles_return_exactly_at_every_cycle_boundary(self) -> None:
        trajectory = generate_profile(
            CAPTURE,
            ProfileSpec.lissajous_6dof(
                position_amplitude_m=(0.02, 0.02, 0.02),
                rpy_amplitude_rad=(0.1, 0.1, 0.1),
                duration_s=3.0,
                cycles=3,
            ),
        )

        for index in (0, 100, 200, 300):
            np.testing.assert_allclose(
                trajectory.samples[index].left.position,
                CAPTURE.left.position,
                atol=1e-12,
            )
            self.assertGreater(
                abs(
                    float(
                        np.dot(trajectory.samples[index].left.wxyz, CAPTURE.left.wxyz)
                    )
                ),
                1.0 - 1e-12,
            )

    def _assert_closed(self, trajectory: BimanualPoseTrajectory) -> None:
        for hand in ("left", "right"):
            start = getattr(trajectory.samples[0], hand)
            end = getattr(trajectory.samples[-1], hand)
            capture = getattr(CAPTURE, hand)
            np.testing.assert_allclose(start.position, capture.position, atol=1e-12)
            np.testing.assert_allclose(end.position, capture.position, atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(end.wxyz)), 1.0)
            self.assertGreater(abs(float(np.dot(end.wxyz, capture.wxyz))), 1.0 - 1e-12)


if __name__ == "__main__":
    unittest.main()
