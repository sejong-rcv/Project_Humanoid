"""Torso/upper-arm coverage and controller-only elbow posture regression."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml

from igris_ik import IKConfig, UpperBodyIK
from igris_ik.model import data_root, model_yaml


def test_torso_upper_arm_geometry_is_covered_and_checked():
    k = yaml.safe_load(model_yaml().read_text())["kinematics"]
    for name in ("torso", "l_upper_arm", "r_upper_arm"):
        mesh = trimesh.load(data_root() / f"igris_c_description/meshes/igris_c_v2/{name}.stl", force="mesh")
        mesh.apply_scale(.01)
        points = np.concatenate((mesh.vertices, trimesh.sample.sample_surface(mesh, 20000, seed=19)[0]))
        balls = k["collision_spheres"][name]
        c, r = np.array([v["center"] for v in balls]), np.array([v["radius"] for v in balls])
        assert np.min(np.linalg.norm(points[:, None] - c, axis=-1) - r, axis=1).max() < 1e-5, name
    for side in ("l", "r"):
        arm = side + "_upper_arm"
        assert arm not in k["self_collision_ignore"]["torso"]
        assert "torso" not in k["self_collision_ignore"][arm]
    vendor = Path(__file__).resolve().parents[2] / "sim_local/igris_c_v2_rcv_hand.xml"
    root = ET.parse(vendor).getroot()
    for side in ("l", "r"):
        assert root.find(f'.//geom[@name="{side}_upper_arm_collision"]').get("class") == "collision"


def test_elbow_out_preserves_wrist_targets_and_rotates_with_torso():
    ik = UpperBodyIK(IKConfig(elbow_out_weight=.2, local_num_iters=40, null_space_weight={**IKConfig().null_space_weight, "arm": .016},
                             local_acceleration_weight=.001, local_joint_limit_weight=100000.,
                             self_collision_cost_margin_m=.001, torso_axes_weight=(0, 0, 0, 5, 5, 5),
                             recovery_after_frames=0))
    q = ik.default_configuration().q_sdk.copy()
    q[[15, 22]] = -.5
    q[[16, 23]] = [.4, -.4]
    q[[18, 25]] = -1.7
    ik.lock_to(q)
    targets = ik.forward(q)
    original = np.array([targets.left.position, targets.right.position])
    assert ik.check_configuration(q, targets, update_warm_start=True).success
    for _ in range(45):
        result = ik.solve(q, targets)
        assert result.success, result.reasons
        assert ik.check_motion(q, result.q_sdk, targets).success
        q = result.q_sdk.copy()
    np.testing.assert_equal(original, [targets.left.position, targets.right.position])
    assert result.diagnostics.max_hand_position_error_m <= .008
    from scipy.spatial.transform import Rotation
    torso = ik.forward(q).torso
    lateral = Rotation.from_quat(torso.wxyz[[1, 2, 3, 0]]).as_matrix()[:, 1]
    arm = ik.arm_landmarks(q)
    assert np.min((arm[:, 1] - arm[:, 0]) @ lateral * [1., -1.]) > .045
    # The hint follows torso yaw; it must never use the world's fixed left/right axis.
    q[0] = .6
    q[[16, 23]] = [.15, -.15]
    poses = ik.model.forward(ik.joint_map.sdk_to_active(q))
    outward = ik._outward_elbows(ik.joint_map.sdk_to_active(q))
    lateral = Rotation.from_quat(np.asarray(poses["torso"][1])[[1, 2, 3, 0]]).as_matrix()[:, 1]
    for i, side in enumerate(("l", "r")):
        delta = outward[i] - poses[f"{side}_elbow_bracket"][0]
        np.testing.assert_allclose(np.cross(delta, lateral), 0., atol=1e-8)
        assert delta @ lateral * (1 if i == 0 else -1) > 0


def test_recorded_upper_arm_penetration_is_rejected():
    # 20260910_200527 at 40 s: measured CAD overlap was about 10 mm.
    q = np.array([.68035048, -.00166408, -.00192324, -.41300666, .02860407, -.01775012,
                  .66603667, -.29053175, -.03596589, -.54397941, -.11789376, .06066270,
                  .66567767, -.17276385, .07770690, -.03274558, -.02290780, .11393993,
                  -1.33812022, .04550460, .28019297, -.30788851, -.54331923, .14136109,
                  .68253481, -.73581910, -.44195816, -.53190839, -.46476382, .00077980, -.03573430])
    ik = UpperBodyIK(IKConfig())
    ik.lock_to(q)
    result = ik.check_configuration(q, ik.forward(q))
    assert not result.collision_free
    assert "self_collision" in result.reasons
