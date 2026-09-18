"""SONIC smpl_filtered pkl → IGRIS-C 리타게팅 pkl (AMASS 파이프라인 재사용).

SONIC pkl 은 joblib, SMPL 24관절 axis-angle `pose_aa (T,72)` + `transl (T,3)`, **Y-up**,
betas/gender 없음. AMASS 스키마(SMPL-X npz, Z-up, 중립 체형)로 옮긴 뒤
smplx_to_robot_dataset.process_file 에 그대로 넣는다 → retargeted/ 와 같은 pkl 포맷.

    python tools/sonic_to_gmr.py --pkl SONIC_dataset/sample_data/smpl_filtered/x.pkl --out retargeted/SONIC/x.pkl
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import smplx
import torch
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation as R
from smplx.joint_names import JOINT_NAMES

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "GMR" / "scripts"))
from smplx_to_robot_dataset import process_file  # noqa: E402

SMPLX_FOLDER = ROOT / "GMR" / "assets" / "body_models"
Y_UP_TO_Z_UP = R.from_euler("x", 90, degrees=True)   # AMASS root_orient 가 품고 있는 회전
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


def smplx_rest_joints():
    """SMPL 24관절 순서의 휴식 자세 위치. 22/23(손)은 SMPL-X 의 middle1 로 대신한다."""
    bm = smplx.create(str(SMPLX_FOLDER), "smplx", gender="neutral", use_pca=False)
    with torch.no_grad():
        j = bm().joints[0].numpy()
    return j[list(range(22)) + [JOINT_NAMES.index("left_middle1"), JOINT_NAMES.index("right_middle1")]]


def fix_twists(pose, rest, win=21, tol=0.35):
    """뼈 축 twist 이상치를 이웃 보간으로 바꾸고 자식에 역회전을 보상한다 (in-place, (T,24,3) rotvec).

    SONIC 의 SMPL 피팅은 관절 위치만 맞춘 것이라 자식이 하나뿐인 뼈의 자기 축 twist 는
    미관측 → 프레임마다 임의로 뛴다(≈π 반전, 1~8 프레임 스파이크). 위치엔 안 보이지만
    GMR 은 무릎·팔꿈치 링크 방향도 IK 타깃으로 쓰므로 루트가 요동친다. 여기서는
    R_j = swing·twist(θ) 로 분해해 θ 이상치만 고치고 자식에 twist(θ-θ') 를 곱해
    R_j·R_c 를 보존한다 → 모든 관절 위치와 하위 링크 방향은 그대로.
    """
    for j in range(1, 24):
        kids = [c for c in range(24) if SMPL_PARENTS[c] == j]
        if len(kids) != 1:                          # 골반·spine3(자식 여럿)·말단은 twist 가 위치에 보인다
            continue
        c = kids[0]
        b = rest[c] - rest[j]
        b /= np.linalg.norm(b)
        r = R.from_rotvec(pose[:, j])
        q = r.as_quat()
        th = 2 * np.arctan2(q[:, :3] @ b, q[:, 3])   # R = swing * rot(b, th)
        s, co = np.sin(th), np.cos(th)
        ref = np.arctan2(median_filter(s, win, mode="nearest"), median_filter(co, win, mode="nearest"))
        bad = np.abs((th - ref + np.pi) % (2 * np.pi) - np.pi) > tol
        ok = ~bad
        if not bad.any() or ok.sum() < 2:
            continue
        t = np.arange(len(th))
        th_f = th.copy()
        th_f[bad] = np.arctan2(np.interp(t[bad], t[ok], s[ok]), np.interp(t[bad], t[ok], co[ok]))
        tw = R.from_rotvec(np.outer(th_f - th, b))
        pose[:, j] = (r * tw).as_rotvec()
        pose[:, c] = (tw.inv() * R.from_rotvec(pose[:, c])).as_rotvec()


def sonic_to_smplx_npz(pkl, npz):
    d = joblib.load(pkl)
    poses = d["pose_aa"].astype(np.float64).reshape(-1, 24, 3)
    fix_twists(poses, smplx_rest_joints())
    poses = poses.reshape(-1, 72)
    trans = Y_UP_TO_Z_UP.apply(d["transl"].astype(np.float64))
    np.savez(
        npz,
        gender=np.array("neutral"),
        betas=np.zeros(16),                          # SONIC 은 체형 없음 → 1.66 m 중립
        mocap_frame_rate=np.array(float(d["fps"])),
        root_orient=(Y_UP_TO_Z_UP * R.from_rotvec(poses[:, :3])).as_rotvec(),
        pose_body=poses[:, 3:66],                    # SMPL 관절 1..21 = SMPL-X body (손 2관절 버림)
        trans=trans,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--robot", default="robros_igris_c_v2_pelvis")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    with tempfile.TemporaryDirectory() as td:
        npz = os.path.join(td, Path(a.pkl).stem + ".npz")
        sonic_to_smplx_npz(a.pkl, npz)
        process_file(npz, str(out), a.robot, SMPLX_FOLDER, str(out.parent), 1, False)
    if not out.exists():
        sys.exit(f"retarget failed: {out} not written (see log above)")


if __name__ == "__main__":
    main()
