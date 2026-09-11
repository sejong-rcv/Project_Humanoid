"""The body the MuJoCo view draws as "EE" is the frame the IK calls the tool frame."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

import mujoco

from igris_ik.assets import load_default_pose
from igris_ik.constants import ARM_SDK_INDICES, URDF_JOINT_NAMES
from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import conjugate_wxyz, multiply_wxyz
from igris_ik.gui.mujoco_view import (
    _CORNER_SIGNS,
    FOOT_BODIES,
    _place_on_floor,
    floor_ids,
    torso_in_pelvis_wxyz,
)
from igris_ik.realtime.gravity import (
    IMU_MOUNT_WXYZ,
    pelvis_tilt_deg,
    pelvis_tilt_deg_from_torso_imu,
    pelvis_wxyz_from_torso_imu,
)
from igris_ik.ik import UpperBodyIK
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.robot_io import imu_quaternion
from igris_ik.sim.mujoco_model import PELVIS_WORLD_Z, load_fixed_hand_model

HANDS = (("end_effector_left", "left"), ("end_effector_right", "right"))
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
# deeper than the (already crouched) default stance: hip back, knee up, ankle with it --
# the packaged default is hip -0.4 / knee +0.64 / ankle -0.34, so the ankle delta is negative
CROUCH = {
    "l_hip_pitch": -0.4, "l_knee_pitch": 0.8, "l_ankle_pitch": -0.4,
    "r_hip_pitch": -0.4, "r_knee_pitch": 0.8, "r_ankle_pitch": -0.4,
}


def _angle_between(a, b) -> float:
    """Rotation angle between two wxyz quaternions, taking q and -q as the same rotation."""
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


def _lowest_foot_z(model, data, foot_geom_ids) -> float:
    """The world z of the lowest AABB corner of any foot geom."""
    return min(
        float(
            (
                (model.geom_aabb[g, :3] + _CORNER_SIGNS * model.geom_aabb[g, 3:])
                @ data.geom_xmat[g].reshape(3, 3).T
                + data.geom_xpos[g]
            )[:, 2].min()
        )
        for g in foot_geom_ids
    )


class MujocoViewEeFrameTest(unittest.TestCase):
    def test_measured_ee_bodies_match_ik_forward(self) -> None:
        ik = UpperBodyIK(IKConfig(neck_mode="fixed", third_keypoint="torso"))
        bundle = load_fixed_hand_model()
        data = mujoco.MjData(bundle.model)
        addresses = np.asarray(bundle.qpos_addresses)
        body_ids = {
            name: mujoco.mj_name2id(bundle.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name, _ in HANDS
        }
        default = ik.default_configuration()
        moved = default.q_sdk.copy()
        moved[ARM_SDK_INDICES] += 0.3 * np.where(np.arange(ARM_SDK_INDICES.size) % 2, -1.0, 1.0)
        for configuration in (default, RobotConfiguration.from_sdk(moved)):
            data.qpos[addresses] = configuration.q_sdk
            mujoco.mj_kinematics(bundle.model, data)
            targets = ik.forward(configuration)
            for name, side in HANDS:
                pose = getattr(targets, side)
                measured = data.xpos[body_ids[name]] - np.asarray([0.0, 0.0, PELVIS_WORLD_Z])
                np.testing.assert_allclose(measured, pose.position, atol=1e-3)
                self.assertLess(
                    _angle_between(data.xquat[body_ids[name]], pose.wxyz), 1e-2, name
                )


class PlaceOnFloorTest(unittest.TestCase):
    def test_feet_rest_on_the_floor_and_a_crouch_lowers_the_base(self) -> None:
        bundle = load_fixed_hand_model()
        model = bundle.model
        data = mujoco.MjData(model)
        addresses = np.asarray(bundle.qpos_addresses)
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        foot_bodies = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in FOOT_BODIES
        }
        foot_geoms = tuple(
            g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in foot_bodies
        )
        # what a pelvis pitched 10 deg publishes; a bare R_y(10 deg) is not an IMU reading
        # (the site is mounted +90 deg about y) and would lean the base by 80 deg instead
        pitched = pelvis_wxyz_from_torso_imu(imu_quaternion((0.0, 10.0, 0.0)), UPRIGHT)
        default = load_default_pose().q_sdk
        crouched = default.copy()
        for name, delta in CROUCH.items():
            crouched[URDF_JOINT_NAMES.index(name)] += delta
        base_z = {}
        for label, q_sdk in (("default", default), ("crouched", crouched)):
            for base_wxyz in (UPRIGHT, pitched):
                data.qpos[addresses] = q_sdk
                _place_on_floor(model, data, base_id, foot_geoms, base_wxyz)
                self.assertAlmostEqual(
                    _lowest_foot_z(model, data, foot_geoms), 0.0, delta=1e-6, msg=label
                )
                base_z[label, base_wxyz is UPRIGHT] = float(data.xpos[base_id][2])
        for upright in (True, False):
            self.assertLess(base_z["crouched", upright] + 0.1, base_z["default", upright])


class PelvisTiltTest(unittest.TestCase):
    def test_the_waist_angle_comes_back_out_of_the_torso_imu(self) -> None:
        """The IMU site sits on the torso, so a bent waist is not pelvis lean."""
        bundle = load_fixed_hand_model()
        model, data = bundle.model, mujoco.MjData(bundle.model)
        base_id, torso_id, _ = floor_ids(model)
        q_sdk = load_default_pose().q_sdk.copy()
        q_sdk[URDF_JOINT_NAMES.index("waist_pitch")] = -0.5
        data.qpos[np.asarray(bundle.qpos_addresses)] = q_sdk
        torso = torso_in_pelvis_wxyz(model, data, torso_id, base_id)

        # what the torso IMU publishes with the pelvis pitched 10 deg and that waist:
        # q_imu = q_pelvis * torso_in_pelvis * mount
        pelvis = multiply_wxyz(imu_quaternion((0.0, 10.0, 0.0)), conjugate_wxyz(IMU_MOUNT_WXYZ))
        q_imu = multiply_wxyz(multiply_wxyz(pelvis, torso), IMU_MOUNT_WXYZ)

        pitch, roll = pelvis_tilt_deg_from_torso_imu(q_imu, torso)
        self.assertAlmostEqual(pitch, 10.0, places=5)
        self.assertAlmostEqual(roll, 0.0, places=5)
        # the uncorrected reading is the torso's, off by the whole waist angle
        self.assertAlmostEqual(
            pelvis_tilt_deg(q_imu)[0], 10.0 + math.degrees(0.5), delta=0.05
        )
        # identity waist is the old path exactly
        np.testing.assert_allclose(
            pelvis_tilt_deg_from_torso_imu(imu_quaternion((0.0, 10.0, 0.0)), UPRIGHT),
            pelvis_tilt_deg(imu_quaternion((0.0, 10.0, 0.0))),
            atol=1e-9,
        )


if __name__ == "__main__":
    unittest.main()
