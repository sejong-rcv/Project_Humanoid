import numpy as np
from umi_verifier.geometry import quat_wxyz_to_matrix, tilt_angle_rad, quat_angle_diff

def test_identity_quat_no_tilt():
    assert tilt_angle_rad([1, 0, 0, 0]) < 1e-9

def test_90deg_roll_tilt():
    # x축 90도 회전: 박스 z축이 수평으로 눕는다
    q = [np.cos(np.pi/4), np.sin(np.pi/4), 0, 0]
    assert abs(tilt_angle_rad(q) - np.pi/2) < 1e-6

def test_quat_angle_diff_zero():
    assert quat_angle_diff([1,0,0,0], [1,0,0,0]) < 1e-9

def test_rotation_matrix_orthonormal():
    q = np.array([0.5, 0.5, 0.5, 0.5])
    R = quat_wxyz_to_matrix(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
