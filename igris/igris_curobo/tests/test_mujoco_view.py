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
from igris_ik.gui.mujoco_view import _CORNER_SIGNS, FOOT_BODIES, _place_on_floor
from igris_ik.ik import UpperBodyIK
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.robot_io import imu_quaternion
from igris_ik.sim.mujoco_model import PELVIS_WORLD_Z, load_fixed_hand_model

HANDS = (("l_wrist_connector", "left"), ("r_wrist_connector", "right"))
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
        pitched = np.asarray(imu_quaternion((0.0, 10.0, 0.0)))
        default = load_default_pose().q_sdk
        crouched = default.copy()
        for name, delta in CROUCH.items():
            crouched[URDF_JOINT_NAMES.index(name)] += delta
        base_z = {}
        for label, q_sdk in (("default", default), ("crouched", crouched)):
            for imu_quat in (None, pitched):
                data.qpos[addresses] = q_sdk
                _place_on_floor(model, data, base_id, foot_geoms, imu_quat)
                self.assertAlmostEqual(
                    _lowest_foot_z(model, data, foot_geoms), 0.0, delta=1e-6, msg=label
                )
                base_z[label, imu_quat is None] = float(data.xpos[base_id][2])
        for upright in (True, False):
            self.assertLess(base_z["crouched", upright] + 0.1, base_z["default", upright])


if __name__ == "__main__":
    unittest.main()
