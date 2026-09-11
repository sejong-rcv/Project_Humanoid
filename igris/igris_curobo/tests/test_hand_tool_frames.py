import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from igris_ik.assets import HAND_TOOL_FRAMES, WRIST_FRAMES, hand_tool_transforms, load_visual_urdf, urdf_configuration
from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose
from igris_ik.realtime.retarget import clamp_bimanual_reach


def test_packaged_description_matches_updated_project_source():
    """Do not let IK/Vuer silently keep a different TCP from the supplied URDF."""
    from pathlib import Path
    import xml.etree.ElementTree as ET
    from igris_ik.assets import PACKAGE_PREFIX
    from igris_ik.model import source_urdf
    project = Path(__file__).resolve().parents[2] / 'igris_c_description'
    source = project / 'urdf' / source_urdf().name
    if not source.exists():
        pytest.skip('standalone installation has no project description to compare')
    assert source.read_bytes() == source_urdf().read_bytes(), 'packaged URDF is stale'
    for mesh in ET.parse(source).findall('.//mesh'):
        relative = mesh.get('filename').removeprefix(PACKAGE_PREFIX)
        assert (project / relative).read_bytes() == (source_urdf().parent.parent / relative).read_bytes(), relative


@pytest.mark.parametrize("preserve", [False, True])
def test_reach_uses_wrist_but_preserves_tool_separation(preserve):
    transforms = hand_tool_transforms()
    offsets = np.array([-t[:3, :3].T @ t[:3, 3] for t in transforms])
    rotations = [Rotation.from_euler('xyz', angles) for angles in ([.3, .7, -.4], [-.2, -.6, .5])]
    shoulders = np.array([[0, .2, 0], [0, -.2, 0]])
    poses = [Pose(s + [.48, 0, 0] - r.apply(o), r.as_quat()[[3, 0, 1, 2]])
             for s, r, o in zip(shoulders, rotations, offsets)]
    left, right, hit = clamp_bimanual_reach(*poses, *shoulders, .485,
                                           preserve_relative=preserve, wrist_offsets=offsets)
    assert not hit
    np.testing.assert_allclose(left.position, poses[0].position)
    moved = [p.translated([.1, 0, 0]) for p in poses]
    left, right, hit = clamp_bimanual_reach(*moved, *shoulders, .485,
                                           preserve_relative=preserve, wrist_offsets=offsets)
    assert hit
    for p, r, o, s in zip((left, right), rotations, offsets, shoulders):
        assert np.linalg.norm(p.position + r.apply(o) - s) <= .485001
    if preserve:
        np.testing.assert_allclose(left.position-right.position, moved[0].position-moved[1].position)


def test_ik_tool_fk_matches_source_urdf_and_mujoco():
    from tests.cuda import CUDA_AVAILABLE
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA required')
    import mujoco
    from igris_ik import UpperBodyIK, IKConfig
    from igris_ik.sim.mujoco_model import load_fixed_hand_model

    ik = UpperBodyIK(IKConfig(elbow_out_weight=.2))
    urdf = load_visual_urdf()
    bundle = load_fixed_hand_model(); model = bundle.model; data = mujoco.MjData(model)
    transforms = hand_tool_transforms()
    for phase in (0., .3, -.3):
        q = ik.default_configuration().q_sdk.copy()
        q[[15, 22]] = -1.1; q[[18, 25]] = -.6; q[0] = phase
        q[[19, 26]] = phase; q[[21, 28]] = phase / 2
        urdf.update_cfg(urdf_configuration(urdf, RobotConfiguration.from_sdk(q)))
        data.qpos[list(bundle.qpos_addresses)] = q; mujoco.mj_forward(model, data)
        target = ik.forward(q)
        for ee, wrist, fixed, actual in zip(HAND_TOOL_FRAMES, WRIST_FRAMES, transforms, (target.left, target.right)):
            expected = urdf.get_transform(ee, 'pelvis')
            np.testing.assert_allclose(actual.position, expected[:3, 3], atol=2e-6)
            np.testing.assert_allclose(Rotation.from_quat(actual.wxyz[[1, 2, 3, 0]]).as_matrix(), expected[:3, :3], atol=2e-6)
            np.testing.assert_allclose(urdf.get_transform(ee, wrist), fixed, atol=1e-9)
            body = model.body(ee).id; pelvis = model.body('pelvis').id
            np.testing.assert_allclose(data.xpos[body]-data.xpos[pelvis], expected[:3, 3], atol=2e-6)
            np.testing.assert_allclose(data.xmat[body].reshape(3, 3), expected[:3, :3], atol=2e-6)
        assert ik.arm_landmarks(q).shape == (2, 3, 3)
