import numpy as np
from scipy.spatial.transform import Rotation as R

import soma_to_gmr as sg

IK_NAMES = ["pelvis", "spine3", "head", "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle",
            "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist"]


def rest_points(T=3):
    rest = sg.smplx_rest()                       # {name: (3,)} Y-up T-pose
    return {k: np.tile(v, (T, 1)) for k, v in rest.items() if k != "_floor"}


def test_tpose_gives_identity_frames():
    frames = sg.build_frames(rest_points())
    for f in frames:
        for n in IK_NAMES:
            pos, q = f[n]
            assert R.from_quat(q[[1, 2, 3, 0]]).magnitude() < 1e-6, n     # wxyz → 회전 없음
            assert np.allclose(pos, sg.smplx_rest()[n])


def test_global_rotation_and_bent_knee():
    P = rest_points()
    rot = R.from_euler("y", 90, degrees=True)                              # 전체를 yaw 90°
    frames = sg.build_frames({k: rot.apply(v) for k, v in P.items()})
    for n in IK_NAMES:
        q = frames[0][n][1]
        assert (R.from_quat(q[[1, 2, 3, 0]]) * rot.inv()).magnitude() < 1e-6, n
    # 다리 전체를 엉덩이 기준으로 강체 회전(허벅지에 수직인 가로축, 40°): 허벅지·정강이 프레임 = 그 회전 (정확히)
    P = rest_points()
    hip = P["left_hip"][0].copy()
    thigh = P["left_knee"][0] - hip
    axis = np.cross([0, 0, 1.0], thigh); axis /= np.linalg.norm(axis)
    rot = R.from_rotvec(axis * np.radians(40))
    for n in ("left_knee", "left_ankle", "left_foot"):
        P[n][:] = hip + rot.apply(P[n][0] - hip)
    f = sg.build_frames(P)[0]
    for n in ("left_hip", "left_knee"):
        assert (R.from_quat(f[n][1][[1, 2, 3, 0]]) * rot.inv()).magnitude() < 1e-6, n
    # 무릎만 뒤로 60° 굽힘: 허벅지는 거의 그대로, 정강이는 굴곡 회전에 근접 (rest 허벅지·정강이가 14° 비공선이라 수 도 남음)
    P = rest_points()
    knee, ankle, foot = P["left_knee"][0], P["left_ankle"][0], P["left_foot"][0]
    shin = ankle - knee
    axis = np.cross([0, 0, 1.0], shin); axis /= np.linalg.norm(axis)
    bend = R.from_rotvec(axis * np.radians(60))
    for n, p in (("left_ankle", ankle), ("left_foot", foot)):
        P[n][:] = knee + bend.apply(p - knee)
    f = sg.build_frames(P)[0]
    assert R.from_quat(f["left_hip"][1][[1, 2, 3, 0]]).magnitude() < 0.15
    assert (R.from_quat(f["left_knee"][1][[1, 2, 3, 0]]) * bend.inv()).magnitude() < 0.15
