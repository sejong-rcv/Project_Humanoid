import numpy as np

def quat_wxyz_to_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = w*w + x*x + y*y + z*z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    wx, wy, wz = s*w*x, s*w*y, s*w*z
    xx, xy, xz = s*x*x, s*x*y, s*x*z
    yy, yz, zz = s*y*y, s*y*z, s*z*z
    return np.array([
        [1 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1 - (xx + yy)],
    ])

def tilt_angle_rad(quat_wxyz) -> float:
    """박스 로컬 z축과 월드 z축 사이 각."""
    R = quat_wxyz_to_matrix(quat_wxyz)
    cos_t = np.clip(R[2, 2], -1.0, 1.0)
    return float(np.arccos(cos_t))

def quat_angle_diff(q1, q2) -> float:
    d = abs(float(np.dot(np.asarray(q1), np.asarray(q2))))
    return 2.0 * float(np.arccos(np.clip(d, -1.0, 1.0)))
