import numpy as np
from scipy.spatial.transform import Rotation as R

from sonic_to_gmr import SMPL_PARENTS, fix_twists


def fk(pose, rest):
    g, p = [None] * 24, np.zeros(pose.shape)
    for j in range(24):
        r = R.from_rotvec(pose[:, j])
        pj = SMPL_PARENTS[j]
        if pj < 0:
            g[j], p[:, j] = r, rest[j]
        else:
            g[j] = g[pj] * r
            p[:, j] = p[:, pj] + g[pj].apply(rest[j] - rest[pj])
    return p


def test_twist_flip_removed_positions_kept():
    rest = np.random.default_rng(0).normal(size=(24, 3))
    T, knee, ankle = 60, 4, 7
    pose = np.zeros((T, 24, 3))
    pose[:, knee, 0] = 0.6 * np.sin(np.linspace(0, 4, T))          # 무릎 굽힘
    b = rest[ankle] - rest[knee]
    b /= np.linalg.norm(b)
    flip = R.from_rotvec(b * np.pi)
    for t in (20, 21, 22, 40):                                       # 무릎 π twist + 발목 보상 (위치 불변)
        pose[t, knee] = (R.from_rotvec(pose[t, knee]) * flip).as_rotvec()
        pose[t, ankle] = (flip.inv() * R.from_rotvec(pose[t, ankle])).as_rotvec()
    before = pose.copy()
    jump = lambda p: (R.from_rotvec(p[1:, knee]) * R.from_rotvec(p[:-1, knee]).inv()).magnitude().max()
    assert jump(before) > 3.0

    fix_twists(pose, rest)

    assert jump(pose) < 0.1
    assert np.allclose(fk(pose, rest), fk(before, rest), atol=1e-6)   # 관절 위치 보존
    assert np.allclose(pose[:15], before[:15])                       # 멀쩡한 프레임은 손대지 않음
