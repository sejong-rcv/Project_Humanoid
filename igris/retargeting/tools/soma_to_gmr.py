"""SONIC soma_filtered pkl(26 키포인트) → IGRIS-C 리타게팅 pkl (AMASS 파이프라인 재사용).

SOMA 는 강체 모캡 스켈레톤의 관절 **위치**만 있다(관절 회전 없음). SMPL-X 규약(T-pose 에서
모든 관절 프레임 = 단위행렬, Y-up)의 프레임을 위치에서 구성해 AMASS 와 같은 IK config 와
`retarget_frames` 를 그대로 쓴다.
  - 골반·몸통·손: 3점 강체 클러스터(primary / secondary 축)  · 발: 발 방향 + 월드 up (roll 0)
  - 허벅지·위팔: 뼈 방향 + 굴곡면(정강이/아래팔의 수직 성분; 곧게 펴지면 부모 프레임으로 정규화)
  - 정강이·아래팔·머리: 뼈 방향 + 부모 대비 twist 0  (IGRIS 링크 의미와 일치: 무릎 힌지, 손목 yaw 이전 아래팔)
twist 가 위치에서 미관측인 건 SMPL 피팅과 같지만 여기서는 규칙으로 정하므로 정의상 연속이다.

    python tools/soma_to_gmr.py --pkl SONIC_dataset/sample_data/soma_filtered/210531/x.pkl --out retargeted/SONIC_soma/x.pkl
    python tools/soma_to_gmr.py --pkl <soma.pkl> --calibrate <smpl_filtered.pkl>   # 클러스터 프레임 상수 오프셋 산출
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation as R
from smplx.joint_names import JOINT_NAMES

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "GMR" / "scripts"))
from smplx_to_robot_dataset import retarget_frames  # noqa: E402

SMPLX_FOLDER = ROOT / "GMR" / "assets" / "body_models"
Y_UP_TO_Z_UP = R.from_euler("x", 90, degrees=True)
SOMA_TO_SMPLX = {
    "Hips": "pelvis", "Spine1": "spine1", "Spine2": "spine2", "Chest": "spine3", "Neck1": "neck", "Head": "head",
    "LeftShoulder": "left_collar", "LeftArm": "left_shoulder", "LeftForeArm": "left_elbow", "LeftHand": "left_wrist",
    "LeftHandThumb1": "left_thumb1", "LeftHandMiddle1": "left_middle1",
    "RightShoulder": "right_collar", "RightArm": "right_shoulder", "RightForeArm": "right_elbow", "RightHand": "right_wrist",
    "RightHandThumb1": "right_thumb1", "RightHandMiddle1": "right_middle1",
    "LeftLeg": "left_hip", "LeftShin": "left_knee", "LeftFoot": "left_ankle", "LeftToeBase": "left_foot",
    "RightLeg": "right_hip", "RightShin": "right_knee", "RightFoot": "right_ankle", "RightToeBase": "right_foot",
}
UP, FWD = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
LAMBDA = 0.25           # 굴곡면 정규화: sin(굴곡각) 이 이 값일 때 부모 기준 twist 0 과 반반
# 클러스터 프레임의 SMPL-X 규약 정렬 상수 (wxyz). --calibrate 로 A001 clip 의 SMPL 피팅(twist 수정본)과 대조해
# 산출: 잔차 중앙 골반 2.2° · 몸통 0.8° · 머리 5.1° · 발목 4~5° · 손목 0.7~0.8° (SOMA 리그와 SMPL-X 의 클러스터 형상 차이
# = 상수). 사지(허벅지·정강이·위팔·아래팔)는 규칙으로 정한 twist 를 그대로 쓴다 — 피팅과의 차이(잔차 7~10°)는 피팅의 twist 잡음.
OFFSETS = {
    "pelvis": [0.991, -0.1242, 0.0116, 0.0477],
    "spine3": [-0.9996, 0.0228, 0.0143, 0.0044],
    "head": [0.9621, -0.1237, -0.2259, -0.0898],
    "left_ankle": [-0.9783, -0.0517, -0.188, 0.0704],
    "right_ankle": [-0.9851, -0.0701, 0.1417, -0.0683],
    "left_wrist": [-0.9614, -0.1405, -0.1996, 0.1269],
    "right_wrist": [0.9499, 0.1541, -0.238, 0.1316],
}


def smplx_rest():
    """SMPL-X 중립 T-pose 관절 위치 {이름: (3,)} 와 발바닥(최저 정점) 높이."""
    bm = smplx.create(str(SMPLX_FOLDER), "smplx", gender="neutral", use_pca=False)
    with torch.no_grad():
        out = bm()
    j = out.joints[0].numpy()
    rest = {n: j[i] for i, n in enumerate(JOINT_NAMES[: len(j)])}
    rest["_floor"] = float(out.vertices[0, :, 1].min())
    return rest


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _frame(primary, secondary):
    """(T,3),(T,3) → (T,3,3): x=primary, y=secondary 의 수직 성분, z=x×y."""
    x = _unit(primary)
    y = _unit(secondary - np.sum(secondary * x, -1, keepdims=True) * x)
    return np.stack([x, y, np.cross(x, y)], -1)


def _swing(a, b):
    """(T,3),(T,3) → (T,3,3): a 를 b 로 보내는 최단 회전."""
    a, b = _unit(a), _unit(b)
    return R.from_quat(np.concatenate([np.cross(a, b), 1 + np.sum(a * b, -1, keepdims=True)], -1)).as_matrix()


def _perp(v, axis):
    """단위 v 의 axis 수직 성분 (크기 = sin 각)."""
    v, axis = _unit(v), _unit(axis)
    return v - np.sum(v * axis, -1, keepdims=True) * axis


def build_frames(P, offsets=None):
    """P: {smplx 관절명: (T,3)} Y-up 월드 위치 → [ {관절명: (pos, quat_wxyz)} ] (IK 가 쓰는 15관절).

    각 관절은 rule(P) 와 rule(rest) 로 프레임을 만들고 R = F_cur · F_restᵀ → T-pose 에서 단위행렬.
    """
    rest = {k: v[None] for k, v in smplx_rest().items() if k != "_floor"}
    T = len(P["pelvis"])
    Rg = {}

    def rule(name, fn):
        Rg[name] = _frame(*fn(P, Rg)) @ np.swapaxes(_frame(*fn(rest, _REST_ID)), -1, -2)

    rule("pelvis", lambda X, G: (X["left_hip"] - X["right_hip"], X["spine1"] - X["pelvis"]))
    rule("spine3", lambda X, G: (X["left_collar"] - X["right_collar"], X["neck"] - X["spine3"]))
    def swing_rule(name, bone, parent):
        """뼈 방향만으로: 부모 프레임이 옮긴 rest 뼈 방향 → 현재 뼈 방향의 최단 회전 (부모 대비 twist 0)."""
        b = P[bone[1]] - P[bone[0]]
        rb = np.broadcast_to(rest[bone[1]] - rest[bone[0]], b.shape)
        Rg[name] = _swing(np.einsum("tij,tj->ti", Rg[parent], rb), b) @ Rg[parent]

    def limb(name, bone, child, parent, flex):
        """swing_rule 위에 굴곡면 twist: 자식 뼈의 수직 성분(rest 성분 제외)이 부모의 flex 축과 나란하도록
        뼈 축 둘레로 돌린다. 곧게 펴지면 λ 정규화로 twist 0 에 수렴."""
        swing_rule(name, bone, parent)
        R0 = Rg[name]
        b, c = P[bone[1]] - P[bone[0]], P[child[1]] - P[child[0]]
        rb, rc = rest[bone[1]] - rest[bone[0]], rest[child[1]] - rest[child[0]]
        axis = _unit(b)
        p = _perp(c, b) - np.einsum("tij,tj->ti", R0, np.broadcast_to(_perp(rc, rb), b.shape))
        r = _perp(np.einsum("tij,j->ti", Rg[parent], flex), b)
        s = p + LAMBDA * _unit(r)
        theta = np.arctan2(np.sum(np.cross(r, s) * axis, -1), np.sum(r * s, -1))
        Rg[name] = R.from_rotvec(axis * theta[:, None]).as_matrix() @ R0

    swing_rule("head", ("neck", "head"), "spine3")
    for s in ("left", "right"):
        # 허벅지: 굴곡면(뒤쪽 −z) / 정강이: 허벅지 대비 twist 0 / 발: 발 방향 + 월드 up
        limb(f"{s}_hip", (f"{s}_hip", f"{s}_knee"), (f"{s}_knee", f"{s}_ankle"), "pelvis", -FWD)
        swing_rule(f"{s}_knee", (f"{s}_knee", f"{s}_ankle"), f"{s}_hip")
        rule(f"{s}_ankle", lambda X, G, s=s: (X[f"{s}_foot"] - X[f"{s}_ankle"], np.broadcast_to(UP, X[f"{s}_ankle"].shape)))
        # 위팔: 굴곡면(앞쪽 +z) / 아래팔: 위팔 대비 twist 0 / 손: 3점 강체
        limb(f"{s}_shoulder", (f"{s}_shoulder", f"{s}_elbow"), (f"{s}_elbow", f"{s}_wrist"), "spine3", FWD)
        swing_rule(f"{s}_elbow", (f"{s}_elbow", f"{s}_wrist"), f"{s}_shoulder")
        rule(f"{s}_wrist", lambda X, G, s=s: (X[f"{s}_middle1"] - X[f"{s}_wrist"], X[f"{s}_thumb1"] - X[f"{s}_wrist"]))

    for name, off in (offsets or {}).items():
        Rg[name] = Rg[name] @ R.from_quat(np.asarray(off, dtype=float)[[1, 2, 3, 0]]).as_matrix()   # from_quat 이 정규화
    for s in ("left", "right"):          # 발끝(SMPL-X foot) — G1 config 가 발 타깃으로 씀. 방향은 발목과 동일(발 강체)
        Rg[f"{s}_foot"] = Rg[f"{s}_ankle"]
    quats = {n: R.from_matrix(m).as_quat(scalar_first=True) for n, m in Rg.items()}
    return [{n: (P[n][t], quats[n][t]) for n in Rg} for t in range(T)]


class _RestIdentity(dict):
    """rest 규칙 평가용: 부모 프레임은 단위행렬."""

    def __getitem__(self, k):
        return np.eye(3)[None]


_REST_ID = _RestIdentity()


def load_soma(pkl):
    """SONIC soma pkl → ({smplx 관절명: (T,3)} Y-up 월드, fps).

    `soma_joints` 는 루트 상대 위치지만 이미 월드 yaw 정렬된 **Z-up** 좌표(복귀 구간에서 엉덩이 선이
    부호 반전, 머리 = +0.6 z)이고 `soma_transl` 은 Y-up 월드다. 축만 바꿔 더하면 된다 — `soma_root_quat` 을
    곱하면 yaw 가 상쇄돼 사람이 돌지 않는다(골반 방향은 어차피 엉덩이 선·척추로 다시 만든다).
    """
    d = joblib.load(pkl)
    d = next(iter(d.values()))
    J, t = d["soma_joints"].astype(np.float64), d["soma_transl"].astype(np.float64)
    world = J[..., [0, 2, 1]] * np.array([1.0, 1.0, -1.0]) + t[:, None]      # (x,y,z)_Zup → (x, z, −y)_Yup
    P = {SOMA_TO_SMPLX[n]: world[:, i] for i, n in enumerate(d["joint_names"])}
    return P, float(d["fps"])


def human_height(P, rest):
    """GMR 의 키 프록시(betas 0 → 1.66 m)를 SOMA 스켈레톤에 맞춰 환산: 머리 관절 높이 비례."""
    floor = min(P[k][:, 1].min() for k in ("left_ankle", "right_ankle", "left_foot", "right_foot"))
    h = np.percentile(P["head"][:, 1] - floor, 95)
    return 1.66 * h / (rest["head"][1] - rest["_floor"])


def to_z_up(frames):
    M = Y_UP_TO_Z_UP
    return [{n: (M.apply(p), (M * R.from_quat(q[[1, 2, 3, 0]])).as_quat(scalar_first=True)) for n, (p, q) in f.items()}
            for f in frames]


def calibrate(P, smpl_pkl):
    """구성한 클러스터 프레임과 같은 clip 의 SMPL 피팅(30 fps 원본, twist 수정) 전역 회전을 대조해 상수 오프셋을 구한다."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sonic_to_gmr import SMPL_PARENTS, fix_twists, smplx_rest_joints
    d = joblib.load(smpl_pkl)
    pose = d["original_pose_aa"].astype(np.float64).reshape(-1, 24, 3)
    fix_twists(pose, smplx_rest_joints())
    Rl = [R.from_rotvec(pose[:, j]) for j in range(22)]
    Rg = [Rl[0]] + [None] * 21
    for j in range(1, 22):
        Rg[j] = Rg[SMPL_PARENTS[j]] * Rl[j]
    fit = {n: Rg[JOINT_NAMES.index(n)] for n in
           ("pelvis", "spine3", "head", "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle",
            "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist")}
    frames = build_frames(P)
    T = min(len(frames), len(pose))
    out = {}
    for n, rf in fit.items():
        built = R.from_quat(np.array([frames[t][n][1] for t in range(T)])[:, [1, 2, 3, 0]])
        rel = built.inv() * rf[:T]
        ang = rel.magnitude()
        keep = ang < np.percentile(ang, 80)                    # 피팅이 튄 프레임 제외
        off = rel[keep].mean()
        resid = (built * off).inv() * rf[:T]
        out[n] = off
        print(f"{n:15s} offset {np.degrees(off.magnitude()):5.1f}°  잔차 중앙 {np.degrees(np.median(resid.magnitude())):5.1f}°  "
              f"p90 {np.degrees(np.percentile(resid.magnitude(), 90)):5.1f}°   wxyz {np.round(off.as_quat(scalar_first=True), 4).tolist()}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out")
    ap.add_argument("--robot", default="robros_igris_c_v2_pelvis")
    ap.add_argument("--calibrate", metavar="SMPL_PKL", help="같은 clip 의 smpl_filtered pkl 과 대조해 오프셋 출력")
    ap.add_argument("--restarts", type=int, default=0, help="첫 프레임 IK 무작위 재시작 수 (G1 처럼 첫 프레임에서 잘못된 분기에 갇히면 16)")
    a = ap.parse_args()
    P, fps = load_soma(a.pkl)
    if a.calibrate:
        calibrate(P, a.calibrate)
        return
    out = Path(a.out).resolve()
    frames = to_z_up(build_frames(P, OFFSETS))
    retarget_frames(frames, fps, human_height(P, smplx_rest()), str(out), a.robot, str(out.parent), 1,
                    first_frame_restarts=a.restarts)
    if not out.exists():
        sys.exit(f"retarget failed: {out} not written (see log above)")


if __name__ == "__main__":
    main()
