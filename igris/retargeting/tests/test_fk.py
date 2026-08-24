import numpy as np
import pytest

import motion_common as mc


@pytest.fixture(scope="module")
def md():
    return mc.load_model()


def test_names_and_maps(md):
    model, _ = md
    jn, bn = mc.mjcf_joint_names(model), mc.mjcf_body_names(model)
    assert len(jn) == 29 and len(bn) == 34
    assert set(mc.POLICY_JOINT_NAMES) <= set(jn)
    assert set(mc.NPZ_BODY_NAMES) == set(bn)
    jm = mc.index_map(jn, mc.POLICY_JOINT_NAMES)
    assert [jn[i] for i in jm] == list(mc.POLICY_JOINT_NAMES)
    with pytest.raises(KeyError):
        mc.index_map(jn, ["Joint_Nope"])


def test_fk_keyframe_stands_on_ground(md):
    model, data = md
    rp, rq, dof = mc.keyframe_pose(model)
    xpos, xquat = mc.fk_traj(model, data, rp[None], rq[None], dof[None])
    assert xpos.shape == (1, 34, 3) and xquat.shape == (1, 34, 4)
    bn = mc.mjcf_body_names(model)
    assert np.allclose(xpos[0, bn.index("base_link")], rp)
    sup = mc.foot_support(model)
    h = mc.foot_heights(model, data, sup, rp[None], rq[None], dof[None])
    assert h.shape == (1, 2) and np.all(np.abs(h) < 0.02)      # 키프레임은 접지 자세


def test_foot_heights_follow_root_z(md):
    model, data = md
    rp, rq, dof = mc.keyframe_pose(model)
    sup = mc.foot_support(model)
    h0 = mc.foot_heights(model, data, sup, rp[None], rq[None], dof[None])
    h1 = mc.foot_heights(model, data, sup, (rp + [0, 0, 0.1])[None], rq[None], dof[None])
    assert np.allclose(h1 - h0, 0.1)
