from __future__ import annotations

import unittest
from importlib.resources import files

import yaml

BODY_COLLISION_LINKS = {
    "pelvis", "waist_follower", "waist_frame", "torso",
    "l_hip_frame", "l_hip_bracket", "l_upper_leg", "l_lower_leg", "l_ankle_frame", "l_foot_original",
    "r_hip_frame", "r_hip_bracket", "r_upper_leg", "r_lower_leg", "r_ankle_frame", "r_foot_original",
    "l_shoulder_frame", "l_shoulder_bracket", "l_upper_arm", "l_elbow_bracket", "l_forearm",
    "l_wrist_rod", "l_wrist_connector",
    "r_shoulder_frame", "r_shoulder_bracket", "r_upper_arm", "r_elbow_bracket", "r_forearm",
    "r_wrist_rod", "r_wrist_connector",
    "neck", "head",
}
LEG_JOINTS = [
    "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee_pitch", "l_ankle_pitch", "l_ankle_roll",
    "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee_pitch", "r_ankle_pitch", "r_ankle_roll",
]
UPPER_BODY_DOF = 19  # 3 waist + 7 per arm + 2 neck, with the 12 leg joints locked


def _load():
    path = files("igris_ik") / "data" / "curobo" / "igris_c_rcv_hand_pelvis.yml"
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["kinematics"]


def _kinematics_with_asset_paths():
    """The packaged model with its runtime-resolved URDF and mesh root, as cuRobo wants it."""
    data_root = files("igris_ik") / "data"
    k = _load()
    k["urdf_path"] = str(data_root / "igris_c_description" / "urdf" / "igris_c_rcv_hand_pelvis.urdf")
    k["asset_root_path"] = str(data_root)
    return k


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


class CuroboModelYamlTest(unittest.TestCase):
    def test_tool_frames_and_base(self) -> None:
        k = _load()
        self.assertEqual(k["base_link"], "base_link")
        self.assertEqual(k["tool_frames"], ["end_effector_left", "end_effector_right", "head", "torso"])

    def test_collision_links_cover_body_and_hands(self) -> None:
        k = _load()
        links = set(k["collision_link_names"])
        self.assertTrue(BODY_COLLISION_LINKS <= links, BODY_COLLISION_LINKS - links)
        self.assertIn("l_hand_root", links)
        self.assertIn("r_hand_root", links)
        spheres = k["collision_spheres"]
        for name in BODY_COLLISION_LINKS | {"l_hand_root", "r_hand_root"}:
            self.assertGreater(len(spheres[name]), 0, name)
        for name in ("l_hand_root", "r_hand_root"):
            self.assertLessEqual(len(spheres[name]), 8)
            self.assertTrue(all(s["radius"] <= 0.035 for s in spheres[name]))

    def test_sphere_budget(self) -> None:
        k = _load()
        total = sum(len(v) for v in k["collision_spheres"].values())
        self.assertLessEqual(total, 250, total)

    def test_spheres_are_in_metres(self) -> None:
        k = _load()
        for name, spheres in k["collision_spheres"].items():
            for sphere in spheres:
                self.assertLessEqual(sphere["radius"], 0.25, name)
                self.assertLessEqual(max(abs(v) for v in sphere["center"]), 0.6, name)

    def test_lock_joints_are_the_legs(self) -> None:
        k = _load()
        lock = k["lock_joints"]
        self.assertEqual(set(lock), set(LEG_JOINTS))
        self.assertAlmostEqual(lock["l_knee_pitch"], 0.641452, places=5)

    def test_self_collision_ignore_present(self) -> None:
        k = _load()
        self.assertGreater(len(k["self_collision_ignore"]), 10)
        self.assertEqual(k["self_collision_buffer"]["torso"], 0.005)

    @unittest.skipUnless(_cuda_available(), "cuRobo needs a CUDA device")
    def test_curobo_loads_the_model(self) -> None:
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

        # load_collision_spheres must stay on: without them cuRobo drops the leg links from
        # the chain (no tool frame is below them) and lock_joints then raises a KeyError.
        solver = InverseKinematics(
            InverseKinematicsCfg.create(
                robot={"kinematics": _kinematics_with_asset_paths()}, self_collision_check=True
            )
        )
        self.assertEqual(len(solver.joint_names), UPPER_BODY_DOF)

    @unittest.skipUnless(_cuda_available(), "cuRobo needs a CUDA device")
    def test_default_pose_is_self_collision_free(self) -> None:
        import torch
        from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
        from igris_ik.assets import load_default_pose

        checker = RobotCollisionChecker(
            RobotCollisionCheckerCfg.load_from_config(
                robot_config={"kinematics": _kinematics_with_asset_paths()}
            )
        )
        pose = load_default_pose().to_dict()
        joints = torch.tensor(
            [[[pose[name] for name in checker.kinematics.joint_names]]],
            dtype=torch.float32,
            device=torch.device("cuda:0"),
        )
        distance = checker.get_self_collision_distance(checker.get_kinematics(joints).robot_spheres)
        self.assertEqual(float(distance.max()), 0.0)


if __name__ == "__main__":
    unittest.main()
