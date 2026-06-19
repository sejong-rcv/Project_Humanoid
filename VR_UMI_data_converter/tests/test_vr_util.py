# %%
import sys
import os
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import numpy as np
import pytest
import scipy.spatial.transform as st
from umi.common.vr_util import load_vr_trajectory

_FIXTURE = os.path.join(ROOT_DIR, 'vr_dataset', 'recording_000')


@pytest.mark.skipif(not os.path.isdir(_FIXTURE), reason='vr_dataset/recording_000 fixture not available')
def test_load_vr_trajectory():
    data = load_vr_trajectory('vr_dataset/recording_000')
    N = 54
    assert data['left_pos'].shape == (N, 3)
    assert data['left_quat'].shape == (N, 4)
    assert data['right_pos'].shape == (N, 3)
    assert data['right_quat'].shape == (N, 4)
    assert data['left_t'].shape == (N,)
    assert data['right_t'].shape == (N,)
    assert data['img_t'].shape == (N,)
    assert len(data['img_paths']) == N
    # controller timestamps strictly increasing
    assert np.all(np.diff(data['left_t']) > 0)
    # quaternions are roughly unit norm
    assert np.allclose(np.linalg.norm(data['left_quat'], axis=-1), 1.0, atol=1e-3)
    # every referenced image file exists
    assert all(os.path.isfile(p) for p in data['img_paths'])


def test_unity_pose_to_base_identity():
    from umi.common.vr_util import unity_pose_to_base
    pos = np.array([[1.0, 2.0, 3.0]])
    quat = np.array([[0.0, 0.0, 0.0, 1.0]])  # identity, xyzw
    pose = unity_pose_to_base(pos, quat)
    assert pose.shape == (1, 6)
    assert np.allclose(pose[0, :3], [1.0, 2.0, -3.0])   # z negated
    assert np.allclose(pose[0, 3:], [0.0, 0.0, 0.0])    # identity rotation


def test_unity_pose_to_base_consistency():
    from umi.common.vr_util import unity_pose_to_base
    rng = np.random.default_rng(0)
    quat = st.Rotation.random(5, random_state=0).as_quat()  # xyzw
    pos = rng.normal(size=(5, 3))
    pose = unity_pose_to_base(pos, quat)
    S = np.diag([1.0, 1.0, -1.0])
    v = rng.normal(size=3)
    R_u = st.Rotation.from_quat(quat).as_matrix()             # (5,3,3)
    R_rh = st.Rotation.from_rotvec(pose[:, 3:]).as_matrix()   # (5,3,3)
    lhs = np.einsum('nij,j->ni', R_u, v) @ S.T               # S @ (R_u v)
    rhs = np.einsum('nij,j->ni', R_rh, S @ v)                # R_rh @ (S v)
    assert np.allclose(lhs, rhs)
    assert np.allclose(pose[:, :3], pos @ S.T)


def test_unity_pose_to_base_tx():
    from umi.common.vr_util import unity_pose_to_base
    pos = np.array([[1.0, 2.0, 3.0]])
    quat = np.array([[0.0, 0.0, 0.0, 1.0]])
    tx = np.eye(4)
    tx[:3, 3] = [10.0, 0.0, 0.0]  # pure translation
    pose = unity_pose_to_base(pos, quat, tx_base_unity=tx)
    assert np.allclose(pose[0, :3], [11.0, 2.0, -3.0])


def test_build_output_clock():
    from umi.common.vr_util import build_output_clock
    t = build_output_clock(0.0, 1.0, 10.0)
    assert len(t) == 11
    assert np.isclose(t[0], 0.0) and np.isclose(t[-1], 1.0)
    assert np.allclose(np.diff(t), 0.1)


def test_match_nearest_image():
    from umi.common.vr_util import match_nearest_image
    img_t = np.array([0.0, 0.2, 0.4])
    out_t = np.array([0.0, 0.05, 0.15, 0.21, 0.39, 0.5])
    idx = match_nearest_image(img_t, out_t)
    assert list(idx) == [0, 0, 1, 1, 2, 2]   # held/copied to nearest


def test_resample_poses_aligns_to_query_time():
    from umi.common.vr_util import resample_poses
    # linear-in-time trajectory: x(t) = t
    t = np.linspace(0.0, 10.0, 51)
    pos = np.stack([t, np.zeros_like(t), np.zeros_like(t)], axis=-1)
    poses = np.concatenate([pos, np.zeros((len(t), 3))], axis=-1)
    out_t = np.array([3.15])  # a time between samples (the image time)
    out = resample_poses(t, poses, out_t)
    assert out.shape == (1, 6)
    assert np.isclose(out[0, 0], 3.15, atol=1e-6)  # sampled at the query time


if __name__ == "__main__":
    test_load_vr_trajectory()
    test_unity_pose_to_base_identity()
    test_unity_pose_to_base_consistency()
    test_unity_pose_to_base_tx()
    test_build_output_clock()
    test_match_nearest_image()
    test_resample_poses_aligns_to_query_time()
    print("ok")
