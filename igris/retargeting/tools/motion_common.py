"""텔레옵/AMASS 모션 도구 공용 유틸.

쿼터니언은 전부 wxyz(MuJoCo 규약). AMASS 스키마 pkl 의 root_rot 만 xyzw 이며, 읽고 쓰는
경계에서만 재배열한다. FK 기준 모델은 sync_mjcf_from_isaaclab.py 가 만든 GMR MJCF.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MJCF_PATH = ROOT / "GMR" / "assets" / "robros_igris_c_v2_pelvis" / "igris_c_v2_pelvis.xml"   # pelvis 루트 (2026-08-25 전환)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from qc_scan import ground_support_points  # noqa: E402  (QC 와 같은 지지점 정의)

# 학생 정책 23 관절 정식 순서 (robros_lab student_contract.py / recorded_arms.npz joint_names)
POLICY_JOINT_NAMES = (
    "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Pitch_Right", "Joint_Waist_Yaw",
    "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Roll_Right", "Joint_Waist_Roll",
    "Joint_Shoulder_Yaw_Left", "Joint_Shoulder_Yaw_Right", "Joint_Waist_Pitch",
    "Joint_Elbow_Pitch_Left", "Joint_Elbow_Pitch_Right",
    "Joint_Hip_Pitch_Left", "Joint_Hip_Pitch_Right", "Joint_Hip_Roll_Left", "Joint_Hip_Roll_Right",
    "Joint_Hip_Yaw_Left", "Joint_Hip_Yaw_Right", "Joint_Knee_Pitch_Left", "Joint_Knee_Pitch_Right",
    "Joint_Ankle_Pitch_Left", "Joint_Ankle_Pitch_Right", "Joint_Ankle_Roll_Left", "Joint_Ankle_Roll_Right",
)
# 학습 NPZ 바디 34 순서 (Isaac Lab articulation 순서, recorded_arms.npz body_names)
NPZ_BODY_NAMES = (
    "base_link", "Link_Neck_Yaw", "Link_Shoulder_Pitch_Left", "Link_Shoulder_Pitch_Right",
    "Link_Waist_Yaw", "Link_Neck_Pitch", "Link_Shoulder_Roll_Left", "Link_Shoulder_Roll_Right",
    "Link_Waist_Roll", "Link_Shoulder_Yaw_Left", "Link_Shoulder_Yaw_Right", "Link_Waist_Pitch",
    "Link_Elbow_Pitch_Left", "Link_Elbow_Pitch_Right", "Link_Hip_Pitch_Left", "Link_Hip_Pitch_Right",
    "Link_Wrist_Yaw_Left", "Link_Wrist_Yaw_Right", "Link_Hip_Roll_Left", "Link_Hip_Roll_Right",
    "Link_Wrist_Roll_Left", "Link_Wrist_Roll_Right", "Link_Hip_Yaw_Left", "Link_Hip_Yaw_Right",
    "Link_Wrist_Pitch_Left", "Link_Wrist_Pitch_Right", "Link_Knee_Pitch_Left", "Link_Knee_Pitch_Right",
    "Left_Hand", "Right_Hand", "Link_Ankle_Pitch_Left", "Link_Ankle_Pitch_Right",
    "Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right",
)
FOOT_BODY_NAMES = ("Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right")
ANCHOR_BODY_NAME = "base_link"


# ---------------------------------------------------------------- quaternion (wxyz)
def quat_normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_conj(q):
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., 1:] *= -1.0
    return out


def quat_mul(a, b):
    aw, ax, ay, az = (a[..., i] for i in range(4))
    bw, bx, by, bz = (b[..., i] for i in range(4))
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def _to_scipy(q):
    return Rotation.from_quat(np.asarray(q, dtype=np.float64)[..., [1, 2, 3, 0]].reshape(-1, 4))


def quat_to_mat(q):
    q = np.asarray(q, dtype=np.float64)
    return _to_scipy(q).as_matrix().reshape(q.shape[:-1] + (3, 3))


def quat_rotate(q, v):
    return np.einsum("...ij,...j->...i", quat_to_mat(q), v)


def quat_rotate_inverse(q, v):
    return np.einsum("...ji,...j->...i", quat_to_mat(q), v)


def quat_continuous(q):
    """시간축(0) 을 따라 이웃과 내적이 음수면 부호를 뒤집는다 (slerp/차분 전 필수)."""
    out = np.array(q, dtype=np.float64, copy=True)
    for t in range(1, out.shape[0]):
        flip = (out[t] * out[t - 1]).sum(-1) < 0
        out[t][flip] *= -1.0
    return out


def yaw_from_quat(q):
    w, x, y, z = (q[..., i] for i in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw):
    yaw = np.asarray(yaw, dtype=np.float64)
    return np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], axis=-1)


def quat_angvel_world(q, dt):
    """world 프레임 각속도. 내부는 중앙차분(q_{t+1} ⊗ q_{t-1}^-1 의 회전벡터 / 2dt), 양 끝은 전/후진."""
    r = _to_scipy(quat_continuous(q))
    n = len(r)
    out = np.zeros((n, 3))
    if n < 2:
        return out
    out[1:-1] = (r[2:] * r[:-2].inv()).as_rotvec() / (2.0 * dt)
    out[0] = (r[1] * r[0].inv()).as_rotvec() / dt
    out[-1] = (r[-1] * r[-2].inv()).as_rotvec() / dt
    return out


# ---------------------------------------------------------------- resampling
def resample_times(n_src, fps_src, fps_dst):
    t_end = (n_src - 1) / fps_src
    n = int(np.floor(t_end * fps_dst + 1e-9)) + 1
    return np.arange(n) / fps_dst


def linear_resample(x, t_src, t_dst):
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(len(t_src), -1)
    out = np.stack([np.interp(t_dst, t_src, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape((len(t_dst),) + x.shape[1:])


def slerp_resample(q, t_src, t_dst):
    q = quat_continuous(q)
    t_dst = np.clip(t_dst, t_src[0], t_src[-1])
    out = Slerp(t_src, _to_scipy(q))(t_dst).as_quat()[:, [3, 0, 1, 2]]
    return quat_continuous(out)


# ---------------------------------------------------------------- MJCF / FK
from dataclasses import dataclass  # noqa: E402


def load_model(xml=MJCF_PATH):
    model = mujoco.MjModel.from_xml_path(str(xml))
    return model, mujoco.MjData(model)


def mjcf_joint_names(model):
    return [model.joint(i).name for i in range(1, model.njnt)]      # 0 = floating_base


def mjcf_body_names(model):
    return [model.body(i).name for i in range(1, model.nbody)]      # 0 = world


def index_map(src_names, dst_names):
    src = list(src_names)
    missing = [n for n in dst_names if n not in src]
    if missing:
        raise KeyError(f"이름 없음: {missing}")
    return np.array([src.index(n) for n in dst_names], dtype=np.int64)


def keyframe_pose(model):
    q = model.key_qpos[0].copy()
    return q[:3], q[3:7], q[7:]


def _set_qpos(data, root_pos, root_quat, dof):
    data.qpos[:3] = root_pos
    data.qpos[3:7] = root_quat
    data.qpos[7:] = dof


def fk_traj(model, data, root_pos, root_quat, dof):
    T = len(root_pos)
    xpos = np.empty((T, model.nbody - 1, 3))
    xquat = np.empty((T, model.nbody - 1, 4))
    for t in range(T):
        _set_qpos(data, root_pos[t], root_quat[t], dof[t])
        mujoco.mj_forward(model, data)
        xpos[t] = data.xpos[1:]
        xquat[t] = data.xquat[1:]
    return xpos, xquat


@dataclass
class FootSupport:
    pts: np.ndarray       # (K,3) 바디 로컬
    bodies: np.ndarray    # (K,) 바디 id
    foot_ids: np.ndarray  # (2,) Link_Ankle_Roll_{Left,Right}


def foot_support(model):
    pts, bodies = ground_support_points(model)
    foot_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODY_NAMES])
    keep = np.isin(bodies, foot_ids)
    return FootSupport(pts[keep], bodies[keep], foot_ids)


def foot_heights(model, data, support, root_pos, root_quat, dof):
    T = len(root_pos)
    h = np.empty((T, 2))
    for t in range(T):
        _set_qpos(data, root_pos[t], root_quat[t], dof[t])
        mujoco.mj_forward(model, data)
        rows = data.xmat.reshape(-1, 3, 3)[support.bodies, 2, :]
        z = data.xpos[support.bodies, 2] + np.einsum("kj,kj->k", rows, support.pts)
        for k, fid in enumerate(support.foot_ids):
            h[t, k] = z[support.bodies == fid].min()
    return h
