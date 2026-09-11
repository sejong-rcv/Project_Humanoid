"""G1 → IGRIS-C 출력 코덱 Φ_dec 와 torso 규약 페이로드 (S0 spec 2026-08-26 §4).

플래너는 G1 공간(qpos 36, MuJoCo 트리 순서)에서 돌고, 서빙 프레임만 여기서 IGRIS-C 로 바뀐다.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import motion_common as mc  # noqa: E402

# G1 29 관절, MuJoCo 트리 순서 (g1_29dof_rev_1_0.xml) = 플래너 qpos[7:36]
G1_MJ29 = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
G1_IDX = {n: i for i, n in enumerate(G1_MJ29)}
G1_DEFAULT_HEIGHT = 0.78874          # 상류 PlannerConfig.default_height
G1_DEFAULT29 = np.zeros(29)
for _n, _v in (("hip_pitch", -0.1), ("knee", 0.3), ("ankle_pitch", -0.2)):   # g1_29dof_sonic_model12.yaml
    for _side in ("left", "right"):
        G1_DEFAULT29[G1_IDX[f"{_side}_{_n}_joint"]] = _v


# 정책 23 관절(IGRIS 이름) → G1 관절
def _g1(side, part):
    return f"{side}_{part}_joint"


G1_OF = {}
for _s, _S in (("left", "Left"), ("right", "Right")):
    G1_OF.update({
        f"Joint_Hip_Pitch_{_S}": _g1(_s, "hip_pitch"), f"Joint_Hip_Roll_{_S}": _g1(_s, "hip_roll"),
        f"Joint_Hip_Yaw_{_S}": _g1(_s, "hip_yaw"), f"Joint_Knee_Pitch_{_S}": _g1(_s, "knee"),
        f"Joint_Ankle_Pitch_{_S}": _g1(_s, "ankle_pitch"), f"Joint_Ankle_Roll_{_S}": _g1(_s, "ankle_roll"),
        f"Joint_Shoulder_Pitch_{_S}": _g1(_s, "shoulder_pitch"), f"Joint_Shoulder_Roll_{_S}": _g1(_s, "shoulder_roll"),
        f"Joint_Shoulder_Yaw_{_S}": _g1(_s, "shoulder_yaw"), f"Joint_Elbow_Pitch_{_S}": _g1(_s, "elbow"),
    })
G1_OF.update({"Joint_Waist_Yaw": "waist_yaw_joint", "Joint_Waist_Roll": "waist_roll_joint",
              "Joint_Waist_Pitch": "waist_pitch_joint"})
assert set(G1_OF) == set(mc.POLICY_JOINT_NAMES)
WAIST = ("Joint_Waist_Pitch", "Joint_Waist_Roll", "Joint_Waist_Yaw")

# SDK 31 모터 순서 (igris_c_gmt_public/include/core/types.hpp) — 페이로드 dof_pos
SDK31 = (
    "Joint_Waist_Yaw", "Joint_Waist_Roll", "Joint_Waist_Pitch",
    "Joint_Hip_Pitch_Left", "Joint_Hip_Roll_Left", "Joint_Hip_Yaw_Left", "Joint_Knee_Pitch_Left",
    "Joint_Ankle_Pitch_Left", "Joint_Ankle_Roll_Left",
    "Joint_Hip_Pitch_Right", "Joint_Hip_Roll_Right", "Joint_Hip_Yaw_Right", "Joint_Knee_Pitch_Right",
    "Joint_Ankle_Pitch_Right", "Joint_Ankle_Roll_Right",
    "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Yaw_Left", "Joint_Elbow_Pitch_Left",
    "Joint_Wrist_Yaw_Left", "Joint_Wrist_Roll_Left", "Joint_Wrist_Pitch_Left",
    "Joint_Shoulder_Pitch_Right", "Joint_Shoulder_Roll_Right", "Joint_Shoulder_Yaw_Right", "Joint_Elbow_Pitch_Right",
    "Joint_Wrist_Yaw_Right", "Joint_Wrist_Roll_Right", "Joint_Wrist_Pitch_Right",
    "Joint_Neck_Yaw", "Joint_Neck_Pitch",
)
# 트래커(student_130, torso 모델)가 관측하는 14 바디 — 옛 이름. base_link(옛 몸통) ← 새 Link_Waist_Yaw
KEYBODY14 = (
    "base_link", "Left_Hand", "Right_Hand", "Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right",
    "Link_Elbow_Pitch_Left", "Link_Elbow_Pitch_Right", "Link_Shoulder_Pitch_Left", "Link_Shoulder_Pitch_Right",
    "Link_Knee_Pitch_Left", "Link_Knee_Pitch_Right", "Link_Hip_Pitch_Left", "Link_Hip_Pitch_Right", "Link_Neck_Pitch",
)
ANCHOR = "Link_Waist_Yaw"
TORSO_OF = {"base_link": ANCHOR}


def _unfold_yxz(ang):
    """as_euler("YXZ") 는 roll(중간축) |b| > 90° 를 pitch·yaw ±π 로 접는다. 접힌 프레임만 등가 분기로 되편다.
    항등식: Ry(a)Rx(b)Rz(c) = Ry(a−sgn(a)π)Rx(±π−b)Rz(c−sgn(c)π)."""
    a, b, c = np.moveaxis(ang, -1, 0)
    fold = (np.abs(a) > np.pi / 2) & (np.abs(c) > np.pi / 2)
    a2, c2 = (np.mod(v - np.sign(v) * np.pi + np.pi, 2 * np.pi) - np.pi for v in (a, c))
    b2 = np.where(b >= 0, np.pi - b, -np.pi - b)
    return np.where(fold, a2, a), np.where(fold, b2, b), np.where(fold, c2, c)


def waist_g1_to_igris(wy, wr, wp):
    """같은 골반→몸통 회전: G1 R = Rz(wy)Rx(wr)Ry(wp), IGRIS R = Ry(−p)Rx(−r)Rz(−y). (pitch, roll, yaw) 반환."""
    ang = np.stack([np.asarray(wy), np.asarray(wr), np.asarray(wp)], -1)
    Rm = R.from_euler("ZXY", ang)
    a, b, c = _unfold_yxz(Rm.as_euler("YXZ"))             # R = Ry(a)Rx(b)Rz(c)
    return -a, -b, -c


# G1 어깨 pitch 링크 quat="0.990264 0.139201 …" → x 축 기울기 θ (roll 링크가 −θ 로 되돌린다)
G1_SHOULDER_TILT = 2.0 * float(np.arctan2(0.139201, 0.990264))
GROUPS = {
    "waist": WAIST,
    "shoulder_Left": ("Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Yaw_Left"),
    "shoulder_Right": ("Joint_Shoulder_Pitch_Right", "Joint_Shoulder_Roll_Right", "Joint_Shoulder_Yaw_Right"),
}


def shoulder_g1_to_igris(p, r, y, side):
    """G1 어깨: 몸통→상완 R = Rx(sθ)·Ry(p)·Rx(−sθ)·Rx(r)·Rz(y) (s=+1 Left, −1 Right). IGRIS: Ry(p')Rx(r')Rz(y')."""
    s = 1.0 if side == "Left" else -1.0
    p, r, y = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (p, r, y))
    t = s * G1_SHOULDER_TILT
    Rm = R.from_euler("x", np.full(len(p), t)) * R.from_euler("y", p) * R.from_euler("x", r - t) * R.from_euler("z", y)
    return _unfold_yxz(Rm.as_euler("YXZ"))


def waist_igris_to_g1(p, r, y):
    """waist_g1_to_igris 의 정확한 역: IGRIS (pitch, roll, yaw) → G1 (wy, wr, wp).
    IGRIS 규약 R = Ry(−p)Rx(−r)Rz(−y) 로 같은 물리 회전을 재구성해 G1 규약 ZXY 로 분해."""
    ang = np.stack([-np.asarray(p, np.float64), -np.asarray(r, np.float64), -np.asarray(y, np.float64)], -1)
    e = np.atleast_2d(R.from_euler("YXZ", ang).as_euler("ZXY"))       # [wy, wr, wp]
    return e[..., 0], e[..., 1], e[..., 2]


def shoulder_igris_to_g1(p, r, y, side):
    """shoulder_g1_to_igris 의 정확한 역: IGRIS (p, r, y) → G1 (pitch, roll, yaw).
    R = Ry(p)Rx(r)Rz(y) 재구성 후 M = Rx(−t)·R = Ry(pg)·Rx(rg−t)·Rz(yg) 를 YXZ 로 분해(±90° roll 접힘은
    forward 와 동일한 _unfold_yxz 로 되편다). rg = 중간축 + t."""
    s = 1.0 if side == "Left" else -1.0
    p, r, y = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (p, r, y))
    t = s * G1_SHOULDER_TILT
    M = R.from_euler("x", np.full(len(p), -t)) * R.from_euler("YXZ", np.stack([p, r, y], -1))
    pg, mid, yg = _unfold_yxz(M.as_euler("YXZ"))
    return pg, mid + t, yg


# 닫힌형 대상 IGRIS 관절 9 = 허리 3 + 어깨 6 (역변환·Φ_enc 마킹용)
CF_JOINTS = WAIST + GROUPS["shoulder_Left"] + GROUPS["shoulder_Right"]


@lru_cache(maxsize=4)
def _forward_post(phi_dec_path=None):
    """forward 코덱(phi_igris_29dof.json)의 closed_form.<group>.post 사후아핀 (a,b) per IGRIS 관절.
    실시간 루프에서 매 틱 호출되므로 경로별 캐시 (파일은 배포 중 불변)."""
    p = Path(phi_dec_path) if phi_dec_path else HERE.parent / "phi" / "phi_igris_29dof.json"
    cf = json.loads(p.read_text())["closed_form"]
    return {e["igris"]: (float(e["a"]), float(e["b"])) for blk in cf.values() for e in blk["post"]}


def closed_form_invert(q_igris, post=None):
    """IGRIS 허리3+어깨6 관절값 → G1 관절값 (Φ_dec 의 정확한 역). 먼저 forward 사후아핀을 역산
    (g1_pred = (igris − b)/a) 한 뒤 기하 역변환을 적용한다. PhiDecoder.joints 의 (closed_form_predict→사후아핀)
    을 거꾸로 밟는다.  q_igris: {IGRIS 관절명: scalar or (T,)}.  반환: {G1 관절명: (T,)}."""
    if post is None:
        post = _forward_post()

    def strip(name):
        a, b = post[name]
        return (np.atleast_1d(np.asarray(q_igris[name], np.float64)) - b) / a

    out = {}
    wy, wr, wp = waist_igris_to_g1(strip("Joint_Waist_Pitch"), strip("Joint_Waist_Roll"), strip("Joint_Waist_Yaw"))
    out["waist_yaw_joint"], out["waist_roll_joint"], out["waist_pitch_joint"] = wy, wr, wp
    for side, s in (("Left", "left"), ("Right", "right")):
        pg, rg, yg = shoulder_igris_to_g1(strip(f"Joint_Shoulder_Pitch_{side}"),
                                          strip(f"Joint_Shoulder_Roll_{side}"),
                                          strip(f"Joint_Shoulder_Yaw_{side}"), side)
        out[f"{s}_shoulder_pitch_joint"] = pg
        out[f"{s}_shoulder_roll_joint"] = rg
        out[f"{s}_shoulder_yaw_joint"] = yg
    return out


def closed_form_predict(q_g1):
    """허리 3 + 어깨 6 의 닫힌형 예측 ((T,29) G1 MuJoCo 순서 → {IGRIS 관절명: (T,)})."""
    q_g1 = np.atleast_2d(q_g1)
    out = {}
    p, r, y = waist_g1_to_igris(q_g1[:, G1_IDX["waist_yaw_joint"]], q_g1[:, G1_IDX["waist_roll_joint"]],
                                q_g1[:, G1_IDX["waist_pitch_joint"]])
    out["Joint_Waist_Pitch"], out["Joint_Waist_Roll"], out["Joint_Waist_Yaw"] = p, r, y
    for side, s in (("Left", "left"), ("Right", "right")):
        pp, rr, yy = shoulder_g1_to_igris(q_g1[:, G1_IDX[f"{s}_shoulder_pitch_joint"]],
                                          q_g1[:, G1_IDX[f"{s}_shoulder_roll_joint"]],
                                          q_g1[:, G1_IDX[f"{s}_shoulder_yaw_joint"]], side)
        out[f"Joint_Shoulder_Pitch_{side}"], out[f"Joint_Shoulder_Roll_{side}"], out[f"Joint_Shoulder_Yaw_{side}"] = pp, rr, yy
    return out


class PhiDecoder:
    def __init__(self, phi_path):
        self.d = json.loads(Path(phi_path).read_text())
        self._init_from_dict()

    @classmethod
    def from_dict(cls, d):
        """파일 없이 계수 dict 로 디코더를 만든다 (보정 루프용)."""
        self = cls.__new__(cls)
        self.d = d
        self._init_from_dict()
        return self

    def _init_from_dict(self):
        self.a = {j["igris"]: float(j["a"]) for j in self.d["joints"]}
        self.b = {j["igris"]: float(j["b"]) for j in self.d["joints"]}
        self.waist_affine = self.d.get("waist", {}).get("mode") == "affine"
        self.v2 = self.d.get("format") == "igris-phi/2"
        self.post = {e["igris"]: (float(e["a"]), float(e["b"]))
                     for blk in self.d.get("closed_form", {}).values() for e in blk["post"]} if self.v2 else {}
        # 정책 23관절(G1_OF) 밖의 여분 관절 = 손목 등 (29-dof 배포 코덱). 각 항목이 자기 g1 소스를 담아
        # G1_IDX 로 인덱싱한다. 23-dof json 은 여분이 없어 no-op.
        self.extra = [(j["igris"], j["g1"], float(j["a"]), float(j["b"]))
                      for j in self.d["joints"] if j["igris"] not in G1_OF and j["g1"] in G1_IDX]
        r = self.d["root"]
        self.s, self.za, self.zb = float(r["s_xy"]), float(r["z_a"]), float(r["z_b"])

    def joints(self, q_g1):
        q_g1 = np.atleast_2d(q_g1)
        if self.v2:      # 허리·어깨는 닫힌형 예측 → 관절별 사후 아핀, 나머지는 v1 과 같은 스칼라 아핀
            pred = closed_form_predict(q_g1)
            out = {ig: (self.post[ig][0] * pred[ig] + self.post[ig][1] if ig in self.post
                        else self.a[ig] * q_g1[:, G1_IDX[g1]] + self.b[ig]) for ig, g1 in G1_OF.items()}
            for ig, g1, a, b in self.extra:      # 손목 등 여분 관절 (29-dof 배포 코덱)
                out[ig] = a * q_g1[:, G1_IDX[g1]] + b
            return out
        out = {}
        for ig, g1 in G1_OF.items():
            if ig in WAIST and not self.waist_affine:
                continue
            out[ig] = self.a[ig] * q_g1[:, G1_IDX[g1]] + self.b[ig]
        if not self.waist_affine:
            p, r, y = waist_g1_to_igris(q_g1[:, G1_IDX["waist_yaw_joint"]], q_g1[:, G1_IDX["waist_roll_joint"]],
                                        q_g1[:, G1_IDX["waist_pitch_joint"]])
            out["Joint_Waist_Pitch"], out["Joint_Waist_Roll"], out["Joint_Waist_Yaw"] = p, r, y
        return out

    def root(self, root_pos, root_quat):
        p = np.array(root_pos, dtype=np.float64, copy=True)
        p[..., :2] *= self.s
        p[..., 2] = self.za * p[..., 2] + self.zb
        return p, np.asarray(root_quat, dtype=np.float64)

    def decode(self, qpos36):
        q = np.atleast_2d(np.asarray(qpos36, dtype=np.float64))
        pos, quat = self.root(q[:, :3], q[:, 3:7])
        return pos, quat, self.joints(q[:, 7:])


class PayloadBuilder:
    """IGRIS-C 관절 dict + 골반 루트 → pelvis MJCF FK → torso 규약 GMR 페이로드."""

    def __init__(self, xml=mc.MJCF_PATH, fps=50.0):
        self.model, self.data = mc.load_model(xml)
        self.joint_names = mc.mjcf_joint_names(self.model)
        self.mj_idx = {n: i for i, n in enumerate(self.joint_names)}
        _, _, self.key_dof = mc.keyframe_pose(self.model)
        self.body_id = {n: self.model.body(TORSO_OF.get(n, n)).id for n in KEYBODY14}
        self.anchor_id = self.model.body(ANCHOR).id
        self.fps = float(fps)
        self.reset()

    def reset(self):
        self.prev = None

    def _dof29(self, joints):
        dof = self.key_dof.copy()
        for n, v in joints.items():
            dof[self.mj_idx[n]] = float(v)
        return dof

    def frame(self, root_pos, root_quat, joints):
        dof = self._dof29(joints)
        qpos = np.concatenate([np.asarray(root_pos, float), np.asarray(root_quat, float), dof])
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        pa = self.data.xpos[self.anchor_id].copy()
        qa = self.data.xquat[self.anchor_id].copy()
        Ra = self.data.xmat[self.anchor_id].reshape(3, 3)
        kb = np.stack([Ra.T @ (self.data.xpos[self.body_id[n]] - pa) for n in KEYBODY14])
        dof31 = np.array([joints[n] if n in joints else (dof[self.mj_idx[n]] if n in self.mj_idx else 0.0)
                          for n in SDK31], dtype=np.float64)
        dt = 1.0 / self.fps
        if self.prev is None:
            dof_vel, root_vel, root_angvel = np.zeros(31), np.zeros(3), np.zeros(3)
        else:
            p_dof, p_pa, p_qa = self.prev
            dof_vel = (dof31 - p_dof) / dt
            root_vel = (pa - p_pa) / dt
            root_angvel = (R.from_quat(qa[[1, 2, 3, 0]]) * R.from_quat(p_qa[[1, 2, 3, 0]]).inv()).as_rotvec() / dt
        self.prev = (dof31, pa, qa)
        payload = {
            "fps": self.fps,
            "dof_pos": [dof31.tolist()], "dof_vel": [dof_vel.tolist()],
            "link_body_list": list(KEYBODY14), "keybody_pos_local": [kb.reshape(-1).tolist()],
            "root_pos": [pa.tolist()], "root_rot": [qa.tolist()], "root_height": float(pa[2]),
            "root_vel": [root_vel.tolist()], "root_angvel": [root_angvel.tolist()],
            "record_meta": {"source": "planner_bridge", "unix_ms": 0, "default": False},
        }
        return payload, dof31, qpos
