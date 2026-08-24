import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import motion_common as mc


def rand_quat(n, seed=0):
    r = Rotation.random(n, random_state=seed).as_quat()   # xyzw
    return r[:, [3, 0, 1, 2]]


def test_quat_mul_matches_scipy():
    a, b = rand_quat(5, 1), rand_quat(5, 2)
    got = mc.quat_mul(a, b)
    exp = (Rotation.from_quat(a[:, [1, 2, 3, 0]]) * Rotation.from_quat(b[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    sign = np.sign((got * exp).sum(1))[:, None]
    assert np.allclose(got, exp * sign, atol=1e-9)


def test_rotate_and_inverse_roundtrip():
    q, v = rand_quat(4, 3), np.random.default_rng(0).normal(size=(4, 3))
    w = mc.quat_rotate(q, v)
    assert np.allclose(mc.quat_rotate_inverse(q, w), v, atol=1e-9)
    assert np.allclose(w, np.einsum("nij,nj->ni", mc.quat_to_mat(q), v), atol=1e-9)


def test_quat_continuous_flips_sign():
    q = np.tile([1.0, 0, 0, 0], (5, 1))
    q[2] *= -1
    q[3] *= -1
    out = mc.quat_continuous(q)
    assert np.all((out[1:] * out[:-1]).sum(1) > 0)


def test_yaw_roundtrip():
    yaw = np.array([0.0, 0.5, -2.0, 3.0])
    assert np.allclose(mc.yaw_from_quat(mc.quat_from_yaw(yaw)), yaw)


def test_angvel_world_constant_yaw_rate():
    fps, w = 50.0, 0.8
    t = np.arange(100) / fps
    q = mc.quat_from_yaw(w * t)
    av = mc.quat_angvel_world(q, 1.0 / fps)
    assert np.allclose(av[:, 2], w, atol=1e-6)
    assert np.allclose(av[:, :2], 0, atol=1e-9)


def test_resample_times_and_linear():
    t_dst = mc.resample_times(n_src=186, fps_src=92.5, fps_dst=30.0)
    assert t_dst[0] == 0 and len(t_dst) == 61 and np.isclose(t_dst[-1], 2.0)
    t_src = np.arange(186) / 92.5
    x = np.stack([t_src, 2 * t_src], 1)
    assert np.allclose(mc.linear_resample(x, t_src, t_dst), np.stack([t_dst, 2 * t_dst], 1))


def test_slerp_resample_constant_rate():
    fps_src, fps_dst, w = 92.5, 30.0, 1.0
    t_src = np.arange(186) / fps_src
    q = mc.quat_from_yaw(w * t_src)
    q[10:] *= -1                                  # 부호 뒤집힘이 있어도
    t_dst = mc.resample_times(186, fps_src, fps_dst)
    out = mc.slerp_resample(q, t_src, t_dst)
    assert np.allclose(mc.yaw_from_quat(out), w * t_dst, atol=1e-6)
    assert np.all((out[1:] * out[:-1]).sum(1) > 0)
