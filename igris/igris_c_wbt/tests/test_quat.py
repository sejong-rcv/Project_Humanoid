import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as R

from igris_c_wbt.motion import quat as Q


def rand_xyzw(n, seed):
    return torch.tensor(R.random(n, random_state=seed).as_quat(), dtype=torch.float64)   # scipy = xyzw


def test_mul_apply_match_scipy():
    a, b = rand_xyzw(6, 1), rand_xyzw(6, 2)
    v = torch.tensor(np.random.default_rng(0).normal(size=(6, 3)))
    exp = (R.from_quat(a.numpy()) * R.from_quat(b.numpy())).as_quat()
    got = Q.quat_mul(a, b).numpy()
    assert np.allclose(np.abs((got * exp).sum(1)), 1, atol=1e-9)
    assert np.allclose(Q.quat_apply(a, v).numpy(), R.from_quat(a.numpy()).apply(v.numpy()), atol=1e-9)
    assert np.allclose(Q.quat_apply_inverse(a, v).numpy(), R.from_quat(a.numpy()).inv().apply(v.numpy()), atol=1e-9)
    assert np.allclose(Q.quat_apply(a[:, None].expand(6, 3, 4), v[:, None].expand(6, 3, 3)).numpy()[:, 0],
                       R.from_quat(a.numpy()).apply(v.numpy()), atol=1e-9)      # 배치 (N,B,·)


def test_yaw_and_matrix():
    q = rand_xyzw(5, 3)
    yaw = R.from_quat(q.numpy()).as_euler("ZYX")[:, 0]
    yq = Q.yaw_quat(q).numpy()
    assert np.allclose(R.from_quat(yq).as_euler("ZYX")[:, 0], yaw, atol=1e-9)
    assert np.allclose(Q.matrix_from_quat(q).numpy(), R.from_quat(q.numpy()).as_matrix(), atol=1e-9)
    r, p, y = torch.tensor([0.1, -0.2]), torch.tensor([0.3, 0.0]), torch.tensor([-1.0, 2.0])
    exp = R.from_euler("xyz", np.stack([r, p, y], 1)).as_quat()
    got = Q.quat_from_euler_xyz(r, p, y).numpy()
    assert np.allclose(np.abs((got * exp).sum(1)), 1, atol=1e-9)


def test_convert_roundtrip():
    q = rand_xyzw(4, 4)
    assert torch.allclose(Q.wxyz_to_xyzw(Q.xyzw_to_wxyz(q)), q)
    assert torch.allclose(Q.xyzw_to_wxyz(q)[:, 0], q[:, 3])


def test_rot6d_order_and_relative():
    q = rand_xyzw(3, 5)
    Rm = Q.matrix_from_quat(q)
    six = Q.rot6d(Rm)
    assert torch.allclose(six, torch.stack([Rm[:, 0, 0], Rm[:, 0, 1], Rm[:, 1, 0], Rm[:, 1, 1], Rm[:, 2, 0], Rm[:, 2, 1]], 1))
    a, b = rand_xyzw(3, 6), rand_xyzw(3, 7)
    rel = (R.from_quat(a.numpy()).inv() * R.from_quat(b.numpy())).as_matrix()
    assert np.allclose(Q.relative_ori_6d(a, b).numpy(), rel[:, :, :2].reshape(3, 6), atol=1e-9)


def test_anchor_ori_yawfree_matches_vendor_formula():
    """로브로스 reference_observations.motion_anchor_ori_b (wxyz, Isaac Lab 2.x) 를 scipy 로 재구현해 비교."""
    q_ref, q_rob = rand_xyzw(100, 8), rand_xyzw(100, 9)

    def no_yaw(q):                                   # yaw_quat(q)^-1 * q
        yaw = R.from_quat(q).as_euler("ZYX")[:, 0]
        return R.from_euler("z", yaw[:, None]).inv() * R.from_quat(q)
    rel = no_yaw(q_rob.numpy()).inv() * no_yaw(q_ref.numpy())
    exp = rel.as_matrix()[:, :, :2].reshape(100, 6)
    got = Q.anchor_ori_yawfree_6d(q_ref, q_rob).numpy()
    assert np.allclose(got, exp, atol=1e-7)
    same = Q.anchor_ori_yawfree_6d(q_ref, q_ref)
    assert torch.allclose(same, torch.tensor([1.0, 0, 0, 1, 0, 0], dtype=same.dtype).expand(100, 6), atol=1e-9)
    yawed = Q.quat_mul(Q.quat_from_euler_xyz(torch.zeros(100, dtype=torch.float64), torch.zeros(100, dtype=torch.float64), torch.rand(100, dtype=torch.float64) * 6 - 3), q_ref)
    assert torch.allclose(Q.anchor_ori_yawfree_6d(q_ref, yawed), same, atol=1e-7)
