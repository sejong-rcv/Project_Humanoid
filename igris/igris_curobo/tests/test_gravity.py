"""Gravity-aligned frame G <-> pelvis frame P (no GPU, no transport)."""

from __future__ import annotations

import unittest

import numpy as np

from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.realtime.gravity import (
    IMU_MOUNT_WXYZ,
    _matrix,
    base_rotation_from_imu,
    gravity_in_base,
    pelvis_tilt_deg,
    targets_gravity_to_pelvis,
    targets_pelvis_to_gravity,
    tilt_rotation,
)
from igris_ik.realtime.robot_io import imu_quaternion

Z = np.asarray([0.0, 0.0, 1.0])


def _targets() -> UpperBodyTargets:
    half = np.radians(20.0) / 2.0
    return UpperBodyTargets(
        left=Pose([0.30, 0.20, 0.10], [np.cos(half), np.sin(half), 0.0, 0.0]),
        right=Pose([0.30, -0.20, 0.10], [1.0, 0.0, 0.0, 0.0]),
        torso=Pose([0.0, 0.0, 0.05], [np.cos(half), 0.0, 0.0, np.sin(half)]),
    )


class GravityTest(unittest.TestCase):
    def test_an_upright_base_publishes_the_mount_and_reads_back_as_no_tilt(self) -> None:
        q_imu = imu_quaternion((0.0, 0.0, 0.0))
        np.testing.assert_allclose(q_imu, IMU_MOUNT_WXYZ, atol=1e-12)
        np.testing.assert_allclose(base_rotation_from_imu(q_imu), np.eye(3), atol=1e-7)
        np.testing.assert_allclose(gravity_in_base(q_imu), [0.0, 0.0, -1.0], atol=1e-7)
        np.testing.assert_allclose(tilt_rotation(q_imu), np.eye(3), atol=1e-7)
        np.testing.assert_allclose(pelvis_tilt_deg(q_imu), [0.0, 0.0], atol=1e-7)

    def test_a_pitched_base_reads_back_as_pitch(self) -> None:
        q_imu = imu_quaternion((0.0, 5.0, 0.0))
        pitch, roll = pelvis_tilt_deg(q_imu)
        self.assertAlmostEqual(pitch, 5.0, places=6)
        self.assertAlmostEqual(roll, 0.0, places=6)
        # R_PG takes G's z onto "up" in pelvis coordinates
        rotation = tilt_rotation(q_imu)
        np.testing.assert_allclose(rotation @ Z, -gravity_in_base(q_imu), atol=1e-9)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)

    def test_a_rolled_base_reads_back_as_roll(self) -> None:
        pitch, roll = pelvis_tilt_deg(imu_quaternion((3.0, 0.0, 0.0)))
        self.assertAlmostEqual(pitch, 0.0, places=6)
        self.assertAlmostEqual(roll, 3.0, places=6)

    def test_yaw_alone_is_no_tilt(self) -> None:
        # G keeps the pelvis yaw, so turning on the spot must not move a target
        q_imu = imu_quaternion((0.0, 0.0, 40.0))
        np.testing.assert_allclose(tilt_rotation(q_imu), np.eye(3), atol=1e-7)

    def test_sim_measured_sample(self) -> None:
        # 2026-09-03 sim_local lowstate sample, cross-checked against base_odom
        q_imu = (-0.5373, 0.4878, -0.5226, -0.4475)
        np.testing.assert_allclose(
            gravity_in_base(q_imu), [0.022, 0.056, -0.998], atol=0.01
        )

    def test_targets_round_trip(self) -> None:
        q_imu = imu_quaternion((1.7, -4.0, 25.0))
        targets = _targets()
        pelvis = targets_gravity_to_pelvis(targets, q_imu)
        back = targets_pelvis_to_gravity(pelvis, q_imu)
        rotation = tilt_rotation(q_imu)
        for name in ("left", "right", "torso"):
            original, turned, returned = (
                getattr(value, name) for value in (targets, pelvis, back)
            )
            np.testing.assert_allclose(turned.position, rotation @ original.position, atol=1e-9)
            np.testing.assert_allclose(returned.position, original.position, atol=1e-9)
            # a quaternion and its negation are the same rotation, hence the matrix compare
            np.testing.assert_allclose(
                tilt_rotation(q_imu) @ _matrix(original.wxyz), _matrix(turned.wxyz), atol=1e-9
            )
            np.testing.assert_allclose(_matrix(returned.wxyz), _matrix(original.wxyz), atol=1e-9)
        self.assertIsNone(pelvis.head)

    def test_an_unusable_quaternion_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            gravity_in_base((0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
