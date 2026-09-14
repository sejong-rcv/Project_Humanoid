from __future__ import annotations

import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from igris_ik.assets import load_default_pose
from igris_ik.ik_config import IKConfig
from igris_ik.model import RobotModel, build_robot_dict, write_patched_urdf

# cuRobo FK of the IK tool frames at the package default pose
LEFT_HAND_DEFAULT = np.array([-0.02298642322421074, 0.2206471562385559, -0.14782685041427612])
RIGHT_HAND_DEFAULT = np.array([-0.010679509490728378, -0.22137704491615295, -0.14801661670207977])
LEFT_HAND_WXYZ = np.array([0.9968551397323608, 0.03884653374552727, -0.06860339641571045, -0.00802469439804554])


class PatchedUrdfTest(unittest.TestCase):
    def test_waist_limits_and_velocities_written(self) -> None:
        cfg = IKConfig()
        with tempfile.TemporaryDirectory() as tmp:
            path = write_patched_urdf(cfg, Path(tmp) / "patched.urdf")
            root = ET.parse(path).getroot()
            joints = {j.get("name"): j.find("limit") for j in root.findall("joint") if j.find("limit") is not None}
            self.assertAlmostEqual(float(joints["waist_pitch"].get("lower")), math.radians(-48.0), places=6)
            self.assertAlmostEqual(float(joints["waist_pitch"].get("upper")), math.radians(14.5), places=6)
            self.assertAlmostEqual(float(joints["waist_yaw"].get("upper")), math.radians(88.0), places=6)
            self.assertAlmostEqual(float(joints["l_elbow_pitch"].get("velocity")), 4.0)
            self.assertAlmostEqual(float(joints["waist_roll"].get("velocity")), 1.5)
            self.assertAlmostEqual(float(joints["neck_yaw"].get("velocity")), 3.0)
            # Single-axis arm ROM stays at the URDF range; vendor coupling is separate.
            self.assertAlmostEqual(float(joints["l_elbow_pitch"].get("lower")), -2.0943951, places=5)


class RobotDictTest(unittest.TestCase):
    def test_paths_and_locks(self) -> None:
        cfg = IKConfig(neck_mode="ik", third_keypoint="head")
        with tempfile.TemporaryDirectory() as tmp:
            urdf = write_patched_urdf(cfg, Path(tmp) / "p.urdf")
            d = build_robot_dict(cfg, urdf)["kinematics"]
            self.assertEqual(d["urdf_path"], str(urdf.resolve()))
            self.assertTrue(Path(d["asset_root_path"], "igris_c_description", "package.xml").exists())
            self.assertNotIn("waist_yaw", d["lock_joints"])
            self.assertNotIn("neck_yaw", d["lock_joints"])
            self.assertEqual(len(d["lock_joints"]), 12)   # legs only; finger joints are baked into fixed URDF transforms
            self.assertEqual(set(d["self_collision_buffer"].values()), {0.0025})
            fixed = build_robot_dict(IKConfig(waist_mode="fixed", neck_mode="ik", third_keypoint="head"), urdf)["kinematics"]
            self.assertEqual(len(fixed["lock_joints"]), 15)
            self.assertAlmostEqual(fixed["lock_joints"]["waist_pitch"], -0.010685, places=6)
            # the default: legs + the two neck joints, pinned at the package default pose
            neck_fixed = build_robot_dict(IKConfig(), urdf)["kinematics"]["lock_joints"]
            self.assertEqual(len(neck_fixed), 14)
            self.assertAlmostEqual(neck_fixed["neck_pitch"], 0.024597, places=6)
            self.assertEqual(len(build_robot_dict(IKConfig(waist_mode="fixed"), urdf)["kinematics"]["lock_joints"]), 17)


class RobotModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = RobotModel(IKConfig(neck_mode="ik", third_keypoint="head"),
                               tool_frames=["l_wrist_connector", "r_wrist_connector", "head", "torso"])

    def test_active_joints_are_upper_body_19(self) -> None:
        names = set(self.model.active_joint_names)
        self.assertEqual(len(names), 19)
        self.assertIn("waist_yaw", names)
        self.assertIn("neck_pitch", names)
        self.assertNotIn("l_knee_pitch", names)
        self.assertNotIn("l_hand_dof_joint_dip", names)

    def test_default_joint_position_is_the_package_default_pose(self) -> None:
        # The builder wrote a generic retract posture (l_shoulder_roll 1.4835 rad) whose leg
        # values also disagreed with lock_joints by up to 1.02 rad; build_robot_dict replaces it
        # with the package default pose in cspace.joint_names order.
        expected = np.array(
            [load_default_pose().to_dict()[name] for name in self.model.active_joint_names]
        )
        actual = self.model._kinematics.default_joint_position.detach().cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_fk_matches_wrist_connector_reference(self) -> None:
        default = load_default_pose().to_dict()
        q = np.array([default[name] for name in self.model.active_joint_names])
        poses = self.model.forward(q)
        np.testing.assert_allclose(poses["l_wrist_connector"][0], LEFT_HAND_DEFAULT, atol=1e-4)
        np.testing.assert_allclose(poses["r_wrist_connector"][0], RIGHT_HAND_DEFAULT, atol=1e-4)
        wxyz = poses["l_wrist_connector"][1]
        self.assertGreater(abs(float(np.dot(wxyz, LEFT_HAND_WXYZ))), 0.9999)
        self.assertIn("head", poses)
        self.assertIn("torso", poses)

    def test_joint_limits_reflect_config(self) -> None:
        lower, upper = self.model.joint_limits()
        i = self.model.active_joint_names.index("waist_pitch")
        self.assertAlmostEqual(float(lower[i]), math.radians(-48.0), places=5)
        self.assertAlmostEqual(float(upper[i]), math.radians(14.5), places=5)

    def test_ik_solver_factory_applies_flags_and_joint_order(self) -> None:
        solver = self.model.make_ik_solver(
            num_seeds=8,
            optimizer_configs=["ik/particle_ik.yml", "ik/lbfgs_ik.yml"],
            optimization_dt=None,
            override_optimizer_num_iters={"lbfgs": 60},
            velocity_regularization_weight=None,
            use_lm_seed=False,
            exit_early=False,
        )
        # the solver reads these off its config, not off itself
        self.assertIs(solver.config.use_lm_seed, False)
        self.assertIs(solver.config.exit_early, False)
        self.assertEqual(tuple(solver.joint_names), self.model.active_joint_names)

    def test_fixed_waist_model_has_16_active_joints(self) -> None:
        model = RobotModel(IKConfig(waist_mode="fixed", neck_mode="ik", third_keypoint="head"))
        self.assertEqual(len(model.active_joint_names), 16)


class SubsetModelTest(unittest.TestCase):
    """A wrist-only model with hand tool frames: the shape HandIK needs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = RobotModel(
            IKConfig(),
            active_joints=("l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
                           "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch"),
            tool_frames=("l_hand_root", "r_hand_root"),
        )

    def test_active_and_tool_frames(self) -> None:
        self.assertEqual(self.model.active_joint_names, ("l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
                                                         "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch"))
        self.assertEqual(self.model.tool_frames, ("l_hand_root", "r_hand_root"))
        self.assertIn("l_elbow_pitch", self.model.locked_joint_values)
        self.assertNotIn("l_wrist_yaw", self.model.locked_joint_values)

    def test_relock_moves_fk_and_full_fk_is_lock_independent(self) -> None:
        q_sdk = load_default_pose().q_sdk.copy()
        q_active = np.zeros(6)
        before = self.model.forward(q_active)["l_hand_root"][0]
        q_sdk[18] = -1.0   # l_elbow_pitch
        self.model.relock({"l_elbow_pitch": -1.0})
        after = self.model.forward(q_active)["l_hand_root"][0]
        self.assertGreater(np.linalg.norm(after - before), 0.05)
        self.assertAlmostEqual(self.model.locked_joint_values["l_elbow_pitch"], -1.0)
        q_sdk[19:22] = 0.0   # the wrists forward() was given as q_active
        full = self.model.forward_full(q_sdk)["l_hand_root"][0]
        np.testing.assert_allclose(full, after, atol=1e-5)
        with self.assertRaises(ValueError):
            self.model.relock({"l_wrist_yaw": 0.1})

    def test_relock_is_fast(self) -> None:
        import time
        t0 = time.perf_counter()
        self.model.relock({"l_elbow_pitch": -0.5})
        self.assertLess(time.perf_counter() - t0, 0.5)


if __name__ == "__main__":
    unittest.main()


def test_output_offsets_preserve_motor_coordinates_and_solver_graph():
    from igris_ik import UpperBodyIK
    ik = UpperBodyIK(IKConfig(rest_weight=5./64, local_num_iters=40, local_joint_limit_weight=100000.))
    from igris_ik.configuration import RobotConfiguration
    q_sdk = ik.default_configuration().q_sdk.copy()
    q_sdk[15:29] = [-.65, .48, -.10, -1.84, .49, .11, .40,
                     -.65, -.48, .09, -1.85, -.48, -.11, .41]
    q = RobotConfiguration.from_sdk(q_sdk)
    ik.warmup(q)
    limits = ik.model.joint_limits()
    offsets = .01 * np.sin(np.arange(31))
    # Reference rigid FK at output angles, including the locked neck and legs.
    output_q = q.q_sdk + offsets
    ik.lock_to(output_q)
    expected = ik.forward(output_q)
    ik.lock_to(q, joint_offsets=offsets)
    actual = ik.forward(q)
    for name in ('left', 'right', 'head', 'torso'):
        np.testing.assert_allclose(getattr(actual, name).position, getattr(expected, name).position, atol=2e-6)
        assert abs(np.dot(getattr(actual, name).wxyz, getattr(expected, name).wxyz)) > .999999
    for a, b in zip(limits, ik.model.joint_limits()):
        np.testing.assert_array_equal(a, b)
    assert ik.check_configuration(q, actual, update_warm_start=True).success
    result = ik.solve(q, actual)
    assert result.success, result.reasons
    # Offset updates after captured solver warmup must reach every rollout.
    ik.lock_to(q, joint_offsets=-offsets, preserve_warm_start=True)
    target = ik.forward(q)
    for solver in (ik._global, ik._local):
        for rollout in solver.get_all_rollout_instances(include_optimizer_rollouts=True):
            torch.testing.assert_close(rollout.transition_model.robot_model.config.kinematics_config.joint_offset_map, ik.model._kinematics.config.kinematics_config.joint_offset_map)
    assert ik.check_configuration(q, target, update_warm_start=True).success
    result = ik.solve(q, target)
    assert result.success, result.reasons
    assert np.max(np.abs(result.q_sdk - q.q_sdk)) < .02
