# S0 Planner Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 얼린 G1 MotionBricks 플래너(`planner_sonic.onnx`)의 출력을 계수표 Φ 로 IGRIS-C 관절·루트로 바꾸고 FK 로 GMR 페이로드를 만들어, sim_local 의 기존 트래커(`student_130`)를 키보드/스크립트로 걷게 한다. 학습 0.

**Architecture:** 플래너 루프(컨텍스트·재계획·30→50 Hz·블렌드)는 끝까지 G1 공간에서 돌고, 50 Hz 서빙 프레임만 `PhiDecoder`(관절 아핀 + 허리 닫힌형 + 루트 스케일) → `PayloadBuilder`(pelvis MJCF FK → torso 규약 페이로드) → Redis 로 나간다. 컨테이너의 `redis_to_ros2_bridge.py` 와 트래커는 무수정. 계수표는 같은 AMASS clip 을 G1·IGRIS-C(pelvis) 양쪽에 리타게팅한 페어에서 최소제곱으로 만든다.

**Tech Stack:** Python 3 (`gmr` conda env: mujoco 3.11, numpy 2.2, scipy, redis 8.1, natsort) + `onnxruntime-gpu`(신규 설치), GMR 리타게팅 샤드(`retargeting/retarget_shard.py`), 기존 `motion_common.py` FK/리샘플 헬퍼.

**Spec:** `docs/superpowers/specs/2026-08-26-s0-planner-bridge-design.md` (근거·계약은 spec §1, 구조 §2, 계수표 §3, 브릿지 §4, 게이트 §6). 상위 전략 `docs/superpowers/specs/2026-08-25-sonic-codec-transfer-igris-c-strategy.md`.

## Global Constraints

- 실행 env: 모든 파이썬은 `conda run -n gmr` (numpy 는 `~/.local` user-site 에서 옴 — `PYTHONNOUSERSITE` 켜지 말 것). 테스트는 `cd retargeting && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest tests -q` (README 규약).
- 기준 모델: `retargeting/GMR/assets/robros_igris_c_v2_pelvis/igris_c_v2_pelvis.xml` (`motion_common.MJCF_PATH` 기본값). 루트 `base_link` = 골반, 29 힌지 = 정책 23 + 손목 6.
- 트래커 규약(torso): 페이로드 앵커 = `Link_Waist_Yaw` 의 포즈, `link_body_list` 는 정확히 14 개 옛 이름 `base_link, Left_Hand, Right_Hand, Link_Ankle_Roll_Left/Right, Link_Elbow_Pitch_Left/Right, Link_Shoulder_Pitch_Left/Right, Link_Knee_Pitch_Left/Right, Link_Hip_Pitch_Left/Right, Link_Neck_Pitch`, `dof_pos` 31 = SDK 순서(아래 `SDK31`), `root_rot` wxyz, `root_vel/root_angvel` 월드.
- G1 플래너 qpos 36 = `[x y z, qw qx qy qz, 29 관절(G1 MuJoCo 트리 순서 = 아래 G1_MJ29)]`, 월드 프레임, 30 fps 출력.
- 페어 코퍼스의 관절 접근은 **항상 이름으로**(IGRIS pkl `dof_pos` 는 pelvis MJCF 순서 29, G1 pkl `dof_pos` 는 `g1_29dof_with_hand.xml` 순서 43 — 왼손 7 이 오른팔 앞에 온다).
- 스크립트 파일 형식은 JSON(PyYAML 미설치). 새 의존성은 `onnxruntime-gpu` 하나.
- 커밋 메시지는 기존 규약(`feat(s0): …`, `docs(s0): …`) 한국어 요약.

---

### Task 1: 리타게팅 샤드에 첫 프레임 재시작 인자 추가

**Files:**
- Modify: `retargeting/GMR/scripts/smplx_to_robot_dataset.py:224` (`process_file` 시그니처) 및 `:263` (`retarget_frames` 호출)
- Modify: `retargeting/retarget_shard.py:84-101`

**Interfaces:**
- Produces: `process_file(..., verbose=False, first_frame_restarts=0)`; CLI `retarget_shard.py --restarts N`.

- [ ] **Step 1: `process_file` 에 kwarg 통과 추가**

`retargeting/GMR/scripts/smplx_to_robot_dataset.py` 224행 시그니처를 다음으로 바꾼다:

```python
def process_file(smplx_file_path, tgt_file_path, tgt_robot, SMPLX_FOLDER, tgt_folder, total_files, verbose=False,
                 first_frame_restarts=0):
```

263행의 `retarget_frames(smplx_frame_data_list, aligned_fps, actual_human_height, tgt_file_path, tgt_robot,` 호출 끝에 `first_frame_restarts=first_frame_restarts` 키워드를 추가한다(기존 `log_memory=log_memory` 뒤).

- [ ] **Step 2: 샤드 CLI 인자**

`retargeting/retarget_shard.py` `main()` 에:

```python
    ap.add_argument("--restarts", type=int, default=0, help="첫 프레임 IK 무작위 재시작 수 (G1 은 16)")
```

그리고 `process_file(s, t, a.robot, SMPLX_FOLDER, a.tgt_folder, len(mine), False)` 를
`process_file(s, t, a.robot, SMPLX_FOLDER, a.tgt_folder, len(mine), False, first_frame_restarts=a.restarts)` 로.

- [ ] **Step 3: 동작 확인 (clip 1개, G1)**

```bash
cd retargeting && mkdir -p /tmp/claude-1000/s0_smoke/src/ACCAD/Female1Walking_c3d && \
ln -sf "$PWD/AMASS_dataset/ACCAD/Female1Walking_c3d/B10_-_walk_turn_left_(45)_stageii.npz" /tmp/claude-1000/s0_smoke/src/ACCAD/Female1Walking_c3d/ && \
conda run -n gmr python retarget_shard.py --robot g1_29dof_with_hand --restarts 16 \
  --src_folder /tmp/claude-1000/s0_smoke/src --tgt_folder /tmp/claude-1000/s0_smoke/g1
conda run -n gmr python -c "import pickle;d=pickle.load(open('/tmp/claude-1000/s0_smoke/g1/ACCAD/Female1Walking_c3d/B10_-_walk_turn_left_(45)_stageii.pkl','rb'));print(d['dof_pos'].shape, d['fps'])"
```
Expected: `(T, 43) 29.9…`(AMASS 경로 목표 fps 30) 출력, `[shard 0] done 1 clips`.

- [ ] **Step 4: Commit**

```bash
git add retargeting/retarget_shard.py retargeting/GMR/scripts/smplx_to_robot_dataset.py
git commit -m "feat(s0): retarget_shard --restarts (G1 첫 프레임 재시작 통과)"
```

---

### Task 2: 코덱 모듈 `igris_codec.py` (Φ_dec + FK 페이로드)

**Files:**
- Create: `retargeting/tools/igris_codec.py`
- Test: `retargeting/tests/test_igris_codec.py`

**Interfaces:**
- Produces:
  - 상수 `G1_MJ29: tuple[str,29]`, `G1_OF: dict[igris_name → g1_name]`(23), `WAIST = ("Joint_Waist_Pitch","Joint_Waist_Roll","Joint_Waist_Yaw")`, `SDK31: tuple[str,31]`, `KEYBODY14: tuple[str,14]`, `ANCHOR = "Link_Waist_Yaw"`, `G1_DEFAULT29: np.ndarray(29)`, `G1_DEFAULT_HEIGHT = 0.78874`
  - `waist_g1_to_igris(wy, wr, wp) -> (pitch, roll, yaw)` (벡터화)
  - `class PhiDecoder(phi_path)`: `.s, .za, .zb`, `.joints(q_g1: (T,29)) -> dict[name, (T,)]`, `.root(pos:(T,3), quat:(T,4)) -> (pos, quat)`, `.decode(qpos36:(T,36)) -> (root_pos, root_quat, joints)`
  - `class PayloadBuilder(xml=mc.MJCF_PATH, fps=50.0)`: `.frame(root_pos:(3,), root_quat:(4,) wxyz, joints: dict[name,float]) -> (payload: dict, dof31: np.ndarray, igris_qpos: np.ndarray(36))`, `.reset()`

- [ ] **Step 1: 실패하는 테스트**

`retargeting/tests/test_igris_codec.py`:

```python
import json
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

import motion_common as mc
import igris_codec as ic


def _phi_identity(tmp_path):
    joints = []
    for ig, g1 in ic.G1_OF.items():
        a = -1.0 if "Elbow" in ig else 1.0
        joints.append({"igris": ig, "g1": g1, "a": a, "b": 0.0, "r2": 1.0})
    phi = {"format": "igris-phi/1", "joints": joints, "waist": {"mode": "closed_form"},
           "root": {"s_xy": 1.1, "z_a": 1.127, "z_b": 0.0}, "intent": {"v_scale": 1 / 1.1},
           "wrists": "keyframe_default"}
    p = tmp_path / "phi.json"
    p.write_text(json.dumps(phi))
    return p


def test_waist_closed_form_roundtrip():
    rng = np.random.default_rng(0)
    wy, wr, wp = (rng.uniform(-0.3, 0.3, 50) for _ in range(3))
    p, r, y = ic.waist_g1_to_igris(wy, wr, wp)
    Rg = R.from_euler("ZXY", np.stack([wy, wr, wp], -1)).as_matrix()
    Ri = R.from_euler("YXZ", np.stack([-p, -r, -y], -1)).as_matrix()
    assert np.abs(Rg - Ri).max() < 1e-9
    # 소각에서 부호 반전 근사
    assert np.allclose(p, -wp, atol=0.05) and np.allclose(r, -wr, atol=0.05) and np.allclose(y, -wy, atol=0.05)


def test_decoder_and_payload(tmp_path):
    phi = ic.PhiDecoder(_phi_identity(tmp_path))
    q = np.zeros((3, 36)); q[:, 2] = ic.G1_DEFAULT_HEIGHT; q[:, 3] = 1.0; q[:, 7:] = ic.G1_DEFAULT29
    q[1, 0] = 0.5                                  # 1 프레임 전진
    root_pos, root_quat, joints = phi.decode(q)
    assert abs(root_pos[1, 0] - 0.55) < 1e-9 and abs(root_pos[0, 2] - 1.127 * ic.G1_DEFAULT_HEIGHT) < 1e-9
    assert set(joints) == set(mc.POLICY_JOINT_NAMES)
    assert abs(joints["Joint_Knee_Pitch_Left"][0] - 0.3) < 1e-9 and abs(joints["Joint_Elbow_Pitch_Left"][0]) < 1e-9

    pb = ic.PayloadBuilder()
    payload, dof31, qpos = pb.frame(root_pos[0], root_quat[0], {k: v[0] for k, v in joints.items()})
    assert payload["link_body_list"] == list(ic.KEYBODY14) and len(payload["dof_pos"][0]) == 31
    kb = np.asarray(payload["keybody_pos_local"][0]).reshape(14, 3)
    assert np.abs(kb[0]).max() < 1e-9                     # base_link(=Link_Waist_Yaw) 는 앵커 자신
    # 앵커 = Link_Waist_Yaw 월드 포즈 (FK 로 직접 확인)
    model, data = mc.load_model()
    data.qpos[:] = qpos; mujoco.mj_kinematics(model, data)
    tid = model.body(ic.ANCHOR).id
    assert np.allclose(payload["root_pos"][0], data.xpos[tid]) and np.allclose(payload["root_rot"][0], data.xquat[tid])
    # 손목 = keyframe 기본, 목 = 0
    _, _, key = mc.keyframe_pose(model)
    names = mc.mjcf_joint_names(model)
    assert dof31[ic.SDK31.index("Joint_Wrist_Roll_Left")] == key[names.index("Joint_Wrist_Roll_Left")]
    assert dof31[ic.SDK31.index("Joint_Neck_Yaw")] == 0.0
    # 두 번째 프레임에서 속도 유한차분
    payload2, _, _ = pb.frame(root_pos[1], root_quat[1], {k: v[1] for k, v in joints.items()})
    assert abs(payload2["root_vel"][0][0] - 0.55 * 50.0) < 1e-6
```

- [ ] **Step 2: 실패 확인**

Run: `cd retargeting && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest tests/test_igris_codec.py -q`
Expected: `ModuleNotFoundError: No module named 'igris_codec'`

- [ ] **Step 3: 구현**

`retargeting/tools/igris_codec.py`:

```python
"""G1 → IGRIS-C 출력 코덱 Φ_dec 와 torso 규약 페이로드 (S0 spec 2026-08-26 §4).

플래너는 G1 공간(qpos 36, MuJoCo 트리 순서)에서 돌고, 서빙 프레임만 여기서 IGRIS-C 로 바뀐다.
"""
from __future__ import annotations

import json
import sys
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


def waist_g1_to_igris(wy, wr, wp):
    """같은 골반→몸통 회전: G1 R = Rz(wy)Rx(wr)Ry(wp), IGRIS R = Ry(−p)Rx(−r)Rz(−y). (pitch, roll, yaw) 반환."""
    ang = np.stack([np.asarray(wy), np.asarray(wr), np.asarray(wp)], -1)
    Rm = R.from_euler("ZXY", ang)
    a, b, c = np.moveaxis(Rm.as_euler("YXZ"), -1, 0)      # R = Ry(a)Rx(b)Rz(c)
    return -a, -b, -c


class PhiDecoder:
    def __init__(self, phi_path):
        self.d = json.loads(Path(phi_path).read_text())
        self.a = {j["igris"]: float(j["a"]) for j in self.d["joints"]}
        self.b = {j["igris"]: float(j["b"]) for j in self.d["joints"]}
        self.waist_affine = self.d.get("waist", {}).get("mode") == "affine"
        r = self.d["root"]
        self.s, self.za, self.zb = float(r["s_xy"]), float(r["z_a"]), float(r["z_b"])

    def joints(self, q_g1):
        q_g1 = np.atleast_2d(q_g1)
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
```

- [ ] **Step 4: 통과 확인**

Run: `cd retargeting && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest tests/test_igris_codec.py -q`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add retargeting/tools/igris_codec.py retargeting/tests/test_igris_codec.py
git commit -m "feat(s0): igris_codec — Φ_dec(관절 아핀+허리 닫힌형+루트 스케일) 와 torso 규약 페이로드 FK"
```

---

### Task 3: 계수표 적합 `phi_fit.py`

**Files:**
- Create: `retargeting/tools/phi_fit.py`
- Test: `retargeting/tests/test_phi_fit.py`

**Interfaces:**
- Consumes: `igris_codec.G1_OF, WAIST, waist_g1_to_igris`, `motion_common.index_map, mjcf_joint_names, load_model, POLICY_JOINT_NAMES`.
- Produces: `fit_affine(x, y) -> (a, b, r2)`, `path_len_xy(p) -> float`, `fit_pairs(pairs: list[dict(igris=..., g1=...)], igris_names, g1_names, min_corr=0.9) -> (phi: dict, report: dict)`, CLI `phi_fit.py --pairs retargeting/phi/pairs.json --out retargeting/phi/phi_igris.json`. `phi_igris.json` 형식은 spec §3.2.
- pairs.json 형식(Task 4 가 생성): `{"pairs": [{"name": "ACCAD/…/X_stageii", "igris": "<abs pkl>", "g1": "<abs pkl>"}], "excluded": [...]}`.

- [ ] **Step 1: 실패하는 테스트**

`retargeting/tests/test_phi_fit.py`:

```python
import numpy as np
import pickle

import motion_common as mc
import igris_codec as ic
import phi_fit as pf


def _synthetic_pair(tmp_path, k, T=300, seed=0):
    """G1 관절을 무작위로 만들고 IGRIS 는 알려진 a,b 와 허리 닫힌형으로 생성한 페어 pkl 2개."""
    rng = np.random.default_rng(seed + k)
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    t = np.linspace(0, 6, T)
    qg = np.zeros((T, len(g1_names)))
    for j, n in enumerate(g1_names[:29]):
        qg[:, j] = 0.4 * np.sin(t * (1 + 0.3 * j) + rng.uniform(0, 6))
    qi = np.zeros((T, len(ig_names)))
    for ig, g in ic.G1_OF.items():
        if ig in ic.WAIST:
            continue
        a = -1.0 if "Elbow" in ig else 1.0
        qi[:, ig_names.index(ig)] = a * qg[:, g1_names.index(g)] + 0.1
    p, r, y = ic.waist_g1_to_igris(qg[:, g1_names.index("waist_yaw_joint")], qg[:, g1_names.index("waist_roll_joint")],
                                   qg[:, g1_names.index("waist_pitch_joint")])
    qi[:, ig_names.index("Joint_Waist_Pitch")], qi[:, ig_names.index("Joint_Waist_Roll")], qi[:, ig_names.index("Joint_Waist_Yaw")] = p, r, y
    root_g = np.stack([t * 0.5, np.zeros(T), 0.79 + 0.02 * np.sin(t)], 1)
    root_i = root_g.copy(); root_i[:, :2] *= 1.1; root_i[:, 2] = 1.127 * root_g[:, 2] + 0.0
    pi, pg = tmp_path / f"i{k}.pkl", tmp_path / f"g{k}.pkl"
    pickle.dump({"fps": 50.0, "root_pos": root_i, "dof_pos": qi}, open(pi, "wb"))
    pickle.dump({"fps": 50.0, "root_pos": root_g, "dof_pos": qg}, open(pg, "wb"))
    return {"name": f"clip{k}", "igris": str(pi), "g1": str(pg)}


def test_fit_recovers_known_phi(tmp_path):
    pairs = [_synthetic_pair(tmp_path, k) for k in range(3)]
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    phi, report = pf.fit_pairs(pairs, ig_names, g1_names)
    by = {j["igris"]: j for j in phi["joints"]}
    assert abs(by["Joint_Knee_Pitch_Left"]["a"] - 1.0) < 1e-6 and abs(by["Joint_Knee_Pitch_Left"]["b"] - 0.1) < 1e-6
    assert abs(by["Joint_Elbow_Pitch_Right"]["a"] + 1.0) < 1e-6 and by["Joint_Elbow_Pitch_Right"]["r2"] > 0.999
    assert phi["waist"]["mode"] == "closed_form" and report["waist"]["closed_form_rms_rad"] < 1e-9
    assert abs(phi["root"]["s_xy"] - 1.1) < 1e-6 and abs(phi["root"]["z_a"] - 1.127) < 1e-6
    assert abs(phi["intent"]["v_scale"] - 1 / 1.1) < 1e-6 and report["excluded"] == []


def test_branch_flip_clip_excluded(tmp_path):
    pairs = [_synthetic_pair(tmp_path, k) for k in range(3)]
    bad = pickle.load(open(pairs[2]["igris"], "rb"))
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    bad["dof_pos"][:, ig_names.index("Joint_Knee_Pitch_Left")] *= -1.0      # 무릎 분기 플립 흉내
    pickle.dump(bad, open(pairs[2]["igris"], "wb"))
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    phi, report = pf.fit_pairs(pairs, ig_names, g1_names)
    assert [e["name"] for e in report["excluded"]] == ["clip2"]
```

- [ ] **Step 2: 실패 확인**

Run: `cd retargeting && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest tests/test_phi_fit.py -q`
Expected: `ModuleNotFoundError: No module named 'phi_fit'`

- [ ] **Step 3: 구현**

`retargeting/tools/phi_fit.py`:

```python
"""페어 코퍼스(같은 clip 의 IGRIS-C pelvis / G1 리타게팅) → phi_igris.json (S0 spec §3.2).

    conda run -n gmr python tools/phi_fit.py --pairs phi/pairs.json --out phi/phi_igris.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import motion_common as mc  # noqa: E402
import igris_codec as ic  # noqa: E402

G1_XML = mc.ROOT / "g1_urdf" / "g1_29dof_with_hand.xml"
LIMB_GATE = tuple(n for n in mc.POLICY_JOINT_NAMES if any(k in n for k in ("Hip_Pitch", "Knee", "Shoulder_Pitch", "Elbow")))


def fit_affine(x, y):
    A = np.stack([x, np.ones_like(x)], 1)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - (a * x + b)
    r2 = 1.0 - resid.var() / max(y.var(), 1e-12)
    return float(a), float(b), float(r2)


def path_len_xy(p):
    return float(np.linalg.norm(np.diff(np.asarray(p)[:, :2], axis=0), axis=1).sum())


def _corr(x, y):
    if x.std() < 0.05 or y.std() < 0.05:      # 거의 안 움직인 관절은 판정 제외
        return 1.0
    return float(np.corrcoef(x, y)[0, 1])


def fit_pairs(pairs, igris_names, g1_names, min_corr=0.9, min_path=1.0):
    ig_cols = mc.index_map(igris_names, mc.POLICY_JOINT_NAMES)
    g1_cols = mc.index_map(g1_names, [ic.G1_OF[n] for n in mc.POLICY_JOINT_NAMES])
    loaded = []
    for pr in pairs:
        di, dg = pickle.load(open(pr["igris"], "rb")), pickle.load(open(pr["g1"], "rb"))
        qi, qg = np.asarray(di["dof_pos"])[:, ig_cols], np.asarray(dg["dof_pos"])[:, g1_cols]
        assert len(qi) == len(qg), pr["name"]
        loaded.append((pr["name"], qi, qg, np.asarray(di["root_pos"]), np.asarray(dg["root_pos"])))
    # 관절별 전역 부호 = 전체 프레임 상관의 부호 (팔꿈치처럼 규약이 반대인 관절을 가정 없이 흡수)
    allI, allG = np.concatenate([x[1] for x in loaded]), np.concatenate([x[2] for x in loaded])
    sign = {n: (1.0 if _corr(allG[:, j], allI[:, j]) >= 0 else -1.0) for j, n in enumerate(mc.POLICY_JOINT_NAMES)}
    kept, excluded, QI, QG, ZI, ZG, ratios = [], [], [], [], [], [], []
    for name, qi, qg, ri, rg in loaded:
        bad = {}
        for j, n in enumerate(mc.POLICY_JOINT_NAMES):
            if n in LIMB_GATE:
                c = _corr(sign[n] * qg[:, j], qi[:, j])      # clip 안에서 전역 부호와 어긋나면 분기 플립
                if c < min_corr:
                    bad[n] = round(c, 3)
        if bad:
            excluded.append({"name": name, "low_corr": bad})
            continue
        kept.append(name); QI.append(qi); QG.append(qg)
        ZI.append(ri[:, 2]); ZG.append(rg[:, 2])
        if path_len_xy(rg) >= min_path:
            ratios.append(path_len_xy(ri) / path_len_xy(rg))
    QI, QG = np.concatenate(QI), np.concatenate(QG)
    joints = []
    for j, n in enumerate(mc.POLICY_JOINT_NAMES):
        a, b, r2 = fit_affine(QG[:, j], QI[:, j])
        joints.append({"igris": n, "g1": ic.G1_OF[n], "a": a, "b": b, "r2": r2})
    # 허리: 닫힌형 예측 vs 실제
    jw = {n: mc.POLICY_JOINT_NAMES.index(n) for n in ic.WAIST}
    p, r, y = ic.waist_g1_to_igris(QG[:, mc.POLICY_JOINT_NAMES.index("Joint_Waist_Yaw")],
                                   QG[:, mc.POLICY_JOINT_NAMES.index("Joint_Waist_Roll")],
                                   QG[:, mc.POLICY_JOINT_NAMES.index("Joint_Waist_Pitch")])
    pred = {"Joint_Waist_Pitch": p, "Joint_Waist_Roll": r, "Joint_Waist_Yaw": y}
    cf_rms = float(np.sqrt(np.mean([(pred[n] - QI[:, jw[n]]) ** 2 for n in ic.WAIST])))
    af_rms = float(np.sqrt(np.mean([(joints[jw[n]]["a"] * QG[:, jw[n]] + joints[jw[n]]["b"] - QI[:, jw[n]]) ** 2 for n in ic.WAIST])))
    s_xy = float(np.median(ratios)) if ratios else 1.0
    za, zb, zr2 = fit_affine(np.concatenate(ZG), np.concatenate(ZI))
    phi = {
        "format": "igris-phi/1",
        "joints": joints,
        "waist": {"mode": "closed_form", "affine_ref": [joints[jw[n]] for n in ic.WAIST]},
        "root": {"s_xy": s_xy, "z_a": za, "z_b": zb},
        "intent": {"v_scale": 1.0 / s_xy},
        "wrists": "keyframe_default",
    }
    phi["sha256_of_tables"] = hashlib.sha256(json.dumps({k: phi[k] for k in ("joints", "waist", "root")}, sort_keys=True).encode()).hexdigest()
    report = {
        "kept": kept, "excluded": excluded, "frames": int(len(QI)), "n_ratio_clips": len(ratios),
        "waist": {"closed_form_rms_rad": cf_rms, "affine_rms_rad": af_rms},
        "root": {"s_xy": s_xy, "z_a": za, "z_b": zb, "z_r2": zr2},
        "arm_r2": {j["igris"]: j["r2"] for j in joints if "Shoulder" in j["igris"] or "Elbow" in j["igris"]},
    }
    return phi, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_corr", type=float, default=0.9)
    ap.add_argument("--min_r2_arm", type=float, default=0.95)
    a = ap.parse_args()
    pairs = json.loads(Path(a.pairs).read_text())["pairs"]
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    g1_names = mc.mjcf_joint_names(mc.load_model(G1_XML)[0])
    phi, report = fit_pairs(pairs, ig_names, g1_names, a.min_corr)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(phi, indent=1))
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    low = {k: v for k, v in report["arm_r2"].items() if v < a.min_r2_arm}
    print(json.dumps({"root": report["root"], "waist": report["waist"], "excluded": len(report["excluded"]),
                      "arm_r2_below_gate": low}, indent=1))
    if low:
        print("GATE FAIL: 팔 R² 미달", file=sys.stderr); sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 통과 확인**

Run: `cd retargeting && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest tests/test_phi_fit.py tests/test_igris_codec.py -q`
Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add retargeting/tools/phi_fit.py retargeting/tests/test_phi_fit.py
git commit -m "feat(s0): phi_fit — 페어 코퍼스 최소제곱 계수표 + 분기 플립 게이트 + 허리 닫힌형 검증"
```

---

### Task 4: 페어 코퍼스 생성 `pair_corpus.py` 와 실제 계수표

**Files:**
- Create: `retargeting/tools/pair_corpus.py`
- Create (산출): `retargeting/phi/pair_clips.txt`, `retargeting/phi/pairs.json`, `retargeting/phi/phi_igris.json`, `retargeting/phi/phi_igris.report.json`
- Modify: `retargeting/.gitignore` (또는 최상위 `.gitignore`) — `retargeting/phi/src/`, `retargeting/phi/igris/`, `retargeting/phi/g1/` 제외

**Interfaces:**
- Consumes: Task 1 의 `retarget_shard.py --restarts`, `phi_fit.path_len_xy`.
- Produces: `pairs.json`(Task 3 형식), `phi_igris.json`(Task 2 `PhiDecoder` 입력).

- [ ] **Step 1: 스크립트 작성**

`retargeting/tools/pair_corpus.py`:

```python
"""S0 페어 코퍼스: AMASS clip 선정 → npz 심링크 → IGRIS-C(pelvis)·G1 리타게팅 → 정합 검사 → phi/pairs.json.

    conda run -n gmr python tools/pair_corpus.py --n 60 --nshards 6        # 전체
    conda run -n gmr python tools/pair_corpus.py --skip_retarget            # 검사·pairs.json 만
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import motion_common as mc  # noqa: E402
from phi_fit import path_len_xy  # noqa: E402

ROOT = mc.ROOT
AMASS, SEG, OLD, PHI = ROOT / "AMASS_dataset", ROOT / "qc" / "segments.jsonl", ROOT / "retargeted", ROOT / "phi"
SUBSETS, KEYWORDS = ("CMU", "ACCAD"), ("walk", "turn", "run")
ROBOTS = {"igris": ("robros_igris_c_v2_pelvis", 0), "g1": ("g1_29dof_with_hand", 16)}


def select(n, per_folder=4):
    cands = []
    for line in open(SEG):
        p = json.loads(line)["path"]                      # 예: ACCAD/Female1Walking_c3d/B10_-_walk_turn_left_(45)_stageii.pkl
        if p.split("/")[0] not in SUBSETS or not any(k in p.lower() for k in KEYWORDS):
            continue
        old = OLD / p
        if not old.exists() or not (AMASS / p.replace(".pkl", ".npz")).exists():
            continue
        d = pickle.load(open(old, "rb"))
        L, T = path_len_xy(d["root_pos"]), len(d["root_pos"])
        if L >= 1.0 and T >= 100:
            cands.append((L, p))
    cands.sort(reverse=True)
    out, count = [], {}
    for L, p in cands:
        folder = p.rsplit("/", 1)[0]
        if count.get(folder, 0) >= per_folder:
            continue
        count[folder] = count.get(folder, 0) + 1
        out.append(p)
        if len(out) == n:
            break
    return sorted(out)


def link(clips):
    for p in clips:
        src = AMASS / p.replace(".pkl", ".npz")
        dst = PHI / "src" / p.replace(".pkl", ".npz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(src, dst)


def run_shards(key, nshards, passes=3):
    robot, restarts = ROBOTS[key]
    tgt = PHI / key
    for _ in range(passes):
        procs = [subprocess.Popen([sys.executable, str(ROOT / "retarget_shard.py"), "--robot", robot,
                                   "--src_folder", str(PHI / "src"), "--tgt_folder", str(tgt),
                                   "--shard", str(i), "--nshards", str(nshards), "--restarts", str(restarts)],
                                  env={**os.environ, "OMP_NUM_THREADS": "1", "GMR_MEM_THRESHOLD_GB": "8"}) for i in range(nshards)]
        for pr in procs:
            pr.wait()
        pending = subprocess.run([sys.executable, str(ROOT / "retarget_shard.py"), "--robot", robot, "--src_folder",
                                  str(PHI / "src"), "--tgt_folder", str(tgt), "--count_only"],
                                 capture_output=True, text=True).stdout
        if "PENDING 0" in pending:
            return
    raise SystemExit(f"{key}: 리타게팅 미완 — {pending.strip().splitlines()[-1]}")


def verify(clips):
    pairs, excluded = [], []
    for p in clips:
        pi, pg = PHI / "igris" / p, PHI / "g1" / p
        why = None
        if not (pi.exists() and pg.exists()):
            why = "missing"
        else:
            di, dg = pickle.load(open(pi, "rb")), pickle.load(open(pg, "rb"))
            if len(di["root_pos"]) != len(dg["root_pos"]):
                why = f"frames {len(di['root_pos'])} vs {len(dg['root_pos'])}"
            elif abs(float(di["fps"]) - float(dg["fps"])) > 1e-6:      # AMASS 경로는 ≈29.9 (50 아님); 양쪽 일치만 요구
                why = f"fps {di['fps']} vs {dg['fps']}"
            elif di["dof_pos"].shape[1] != 29 or dg["dof_pos"].shape[1] != 43:
                why = f"dof {di['dof_pos'].shape[1]}/{dg['dof_pos'].shape[1]}"
            else:
                jump = max(np.linalg.norm(np.diff(np.asarray(d["root_pos"]), axis=0), axis=1).max() for d in (di, dg))
                if jump > 0.2:
                    why = f"root jump {jump:.2f} m"
        (excluded if why else pairs).append({"name": p[:-4], "igris": str(pi), "g1": str(pg), **({"why": why} if why else {})})
    return pairs, excluded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--nshards", type=int, default=6)
    ap.add_argument("--skip_retarget", action="store_true")
    a = ap.parse_args()
    PHI.mkdir(exist_ok=True)
    lst = PHI / "pair_clips.txt"
    clips = lst.read_text().split() if lst.exists() else select(a.n)
    lst.write_text("\n".join(clips) + "\n")
    link(clips)
    if not a.skip_retarget:
        for key in ("igris", "g1"):
            run_shards(key, a.nshards)
    pairs, excluded = verify(clips)
    (PHI / "pairs.json").write_text(json.dumps({"pairs": pairs, "excluded": excluded}, indent=1))
    print(f"pairs {len(pairs)}  excluded {len(excluded)}  ->  {PHI / 'pairs.json'}")
    for e in excluded:
        print("  excluded", e["name"], e["why"])


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 선정만 먼저 확인**

Run: `cd retargeting && conda run -n gmr python -c "import sys; sys.path.insert(0,'tools'); import pair_corpus as pc; c=pc.select(60); print(len(c)); print('\n'.join(c[:5]))"`
Expected: `60` 과 CMU/ACCAD 보행 clip 경로 5줄.

- [ ] **Step 3: 리타게팅 실행 (백그라운드, 수십 분)**

```bash
cd retargeting && nohup setsid conda run -n gmr python tools/pair_corpus.py --n 60 --nshards 6 > phi/pair_corpus.log 2>&1 &
```
진행 확인: `find retargeting/phi/igris retargeting/phi/g1 -name '*.pkl' | wc -l` (목표 120). 완료 시 로그 마지막 줄 `pairs N  excluded M`. N ≥ 50 이어야 한다; 미달이면 `pair_clips.txt` 를 지우고 `--n 80` 으로 재실행.

- [ ] **Step 4: 계수표 생성**

Run: `cd retargeting && conda run -n gmr python tools/phi_fit.py --pairs phi/pairs.json --out phi/phi_igris.json`
Expected: JSON 요약 출력(`root.s_xy` 1.0~1.2 범위, `z_a` ≈ 1.0~1.2, `waist.closed_form_rms_rad` < `affine_rms_rad` 또는 둘 다 < 0.05, `arm_r2_below_gate: {}`), 종료 코드 0. 팔꿈치 `a` 가 음수인지 `phi_igris.json` 에서 확인:
`conda run -n gmr python -c "import json;d=json.load(open('phi/phi_igris.json'));print([(j['igris'],round(j['a'],3),round(j['b'],3),round(j['r2'],3)) for j in d['joints']])"`.
게이트 실패(종료 1) 시: `phi_igris.report.json` 의 `excluded`·`arm_r2` 를 보고 clip 을 늘리거나(`--n 80`) 문제 관절을 spec §7(d) 대로 기록한다 — 팔꿈치 부호가 +로 나오면 IGRIS 팔꿈치 규약 가정이 틀린 것이므로 계수표를 그대로 쓴다(닫힌 가정 없음).

- [ ] **Step 5: gitignore + Commit**

`.gitignore` 에 추가:
```
retargeting/phi/src/
retargeting/phi/igris/
retargeting/phi/g1/
retargeting/phi/*.log
```

```bash
git add .gitignore retargeting/tools/pair_corpus.py retargeting/phi/pair_clips.txt retargeting/phi/pairs.json retargeting/phi/phi_igris.json retargeting/phi/phi_igris.report.json
git commit -m "feat(s0): 페어 코퍼스(AMASS 60 clip × IGRIS-C pelvis/G1) 와 phi_igris.json"
```

---

### Task 5: 플래너 자산 확보 + ONNX 스모크

**Files:**
- Modify: 없음 (다운로드·설치만). 산출: `GR00T-WholeBodyControl/gear_sonic_deploy/policy/planner/target_vel/V2/planner_sonic.onnx` (경로는 다운로드 스크립트가 정함 — Step 2 에서 확인)

- [ ] **Step 1: onnxruntime-gpu 설치**

Run: `conda run -n gmr pip install onnxruntime-gpu`
Expected: 설치 성공. 확인: `conda run -n gmr python -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())"` → `CUDAExecutionProvider` 포함.

- [ ] **Step 2: 다운로드**

Run: `cd GR00T-WholeBodyControl && conda run -n gmr pip install huggingface_hub && conda run -n gmr python download_from_hf.py`
Expected: `model_encoder.onnx`, `model_decoder.onnx`, `observation_config.yaml`, `planner_sonic.onnx`(774 MB) 다운로드. 경로 확인: `find . -name planner_sonic.onnx -size +100M`.

- [ ] **Step 3: 스모크 (계약 확인 + 지연)**

```bash
cd /home/rcv/workspace/Project_Humanoid/igris && conda run -n gmr python - <<'EOF'
import time, numpy as np, onnxruntime as ort, sys
sys.path.insert(0, "retargeting/tools"); import igris_codec as ic
p = next(__import__("pathlib").Path("GR00T-WholeBodyControl").rglob("planner_sonic.onnx"))
s = ort.InferenceSession(str(p), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
ins = {i.name: (i.shape, i.type) for i in s.get_inputs()}; print(len(ins), ins)
ctx = np.tile(np.concatenate([[0, 0, ic.G1_DEFAULT_HEIGHT, 1, 0, 0, 0], ic.G1_DEFAULT29]).astype(np.float32), (1, 4, 1))
feed = {"context_mujoco_qpos": ctx, "target_vel": np.array([-1.0], np.float32), "mode": np.array([2], np.int64),
        "movement_direction": np.array([[1, 0, 0]], np.float32), "facing_direction": np.array([[1, 0, 0]], np.float32),
        "height": np.array([-1.0], np.float32), "random_seed": np.array([1234], np.int64),
        "has_specific_target": np.zeros((1, 1), np.int64), "specific_target_positions": np.zeros((1, 4, 3), np.float32),
        "specific_target_headings": np.zeros((1, 4), np.float32), "allowed_pred_num_tokens": np.ones((1, 11), np.int64)}
for k in range(3):
    t = time.perf_counter(); q, n = s.run(None, feed); dt = time.perf_counter() - t
    print(f"run {k}: {dt*1000:.1f} ms  num_pred_frames={int(n)}  qpos {q.shape}  root0 {q[0,0,:3]}  rootN {q[0,int(n)-1,:3]}")
EOF
```
Expected: 입력 11개(V2), `num_pred_frames` 24~64, `rootN.x > root0.x`(걷기 모드 전진), 두 번째 실행부터 지연 < 100 ms(CUDA). CPU 만 잡히면 지연을 기록하고 Task 6 의 `--provider cpu` 로 진행(10 Hz 재계획이 안 되면 재계획 주기를 늘린다).

- [ ] **Step 4: 기록**

`sim_local/README.md` 끝에 "S0 플래너 브릿지" 절을 만들고 플래너 파일 경로·지연 측정치를 한 줄 적는다(Task 7 에서 실행법과 함께 마저 채움). 커밋은 Task 7 에서.

---

### Task 6: 브릿지 코어 `planner_bridge.py` (재계획·리샘플·블렌드·감사, ONNX 없이 테스트)

**Files:**
- Create: `sim_local/tools/planner_bridge.py`
- Test: `sim_local/tools/test_planner_bridge.py`

**Interfaces:**
- Consumes: `igris_codec.PhiDecoder/PayloadBuilder/G1_DEFAULT29/G1_DEFAULT_HEIGHT`, `motion_common.resample_times/linear_resample/slerp_resample/foot_support/foot_heights/load_model/mjcf_joint_names`.
- Produces:
  - `Intent` (dataclass: `mode:int=0, speed:float|None=None, move:np.ndarray(2)=0, face:np.ndarray(2)=(1,0), height:float|None=None`)
  - `MODE_SETS`, `STATIC_MODES`, `replan_interval(mode)->float`
  - `resample_30_to_50(q30:(N,36))->(M,36)`, `blend(old:(L,36), cur:int, new:(K,36), offset:int, nb=8)->(L',36)`
  - `class Serving`: `.frame()->(36,)`, `.context(gen_frame)->(4,36)`, `.apply(new50, gen_frame)`, `.current`
  - `class Planner(Protocol)`: `.plan(ctx4x36, intent_g1: dict, seed:int) -> (N,36)`; `OnnxPlanner(path, provider)`, `StubPlanner()`
  - `class Bridge(planner, phi, pb, sink, input_source, fps=50)`: `.step_planner(now)`, `.step_serve()`, `.run(realtime: bool, duration: float|None)`
  - `class AuditSink`: 수집 후 `.stats()->dict`; `class RedisSink(host, port)`; `class ScriptInput(path)`; `class KeyboardInput()`

- [ ] **Step 1: 실패하는 테스트**

`sim_local/tools/test_planner_bridge.py`:

```python
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import planner_bridge as pb  # noqa: E402
import igris_codec as ic  # noqa: E402


def _phi(tmp_path):
    joints = [{"igris": ig, "g1": g1, "a": -1.0 if "Elbow" in ig else 1.0, "b": 0.0, "r2": 1.0} for ig, g1 in ic.G1_OF.items()]
    p = tmp_path / "phi.json"
    p.write_text(json.dumps({"format": "igris-phi/1", "joints": joints, "waist": {"mode": "closed_form"},
                             "root": {"s_xy": 1.1, "z_a": 1.127, "z_b": 0.0}, "intent": {"v_scale": 1 / 1.1}}))
    return p


def test_resample_and_blend_continuity():
    q30 = np.zeros((48, 36)); q30[:, 3] = 1.0; q30[:, 0] = np.arange(48) / 30 * 0.5     # 0.5 m/s 전진
    q50 = pb.resample_30_to_50(q30)
    assert q50.shape[0] == int(np.floor(47 / 30 * 50 + 1e-9)) + 1 and abs(q50[-1, 0] - 0.5 * 78 / 50) < 1e-9
    old = q50.copy(); new = q50.copy() + np.array([0.3] + [0] * 35)                    # 30 cm 점프하는 새 플랜
    out = pb.blend(old, cur=10, new=new, offset=2, nb=8)
    step = np.abs(np.diff(out[:, 0]))
    assert step.max() < 0.3 / 8 + 0.02 and abs(out[-1, 0] - new[-1, 0]) < 1e-9


def test_replan_rules():
    assert pb.replan_interval(3) == 0.1 and pb.replan_interval(8) == 0.2 and pb.replan_interval(2) == 1.0
    b = pb.Bridge(pb.StubPlanner(), None, None, None, None)
    b.intent = pb.Intent(mode=0); b.mark_replanned(now=0.0)
    assert b.need_replan(now=5.0) is False                       # 정적 모드: 타이머 없음
    b.intent = pb.Intent(mode=2, speed=0.5, move=np.array([1.0, 0.0]))
    assert b.need_replan(now=5.0) is True                        # 의도 변경
    b.mark_replanned(now=5.0)
    assert b.need_replan(now=5.5) is False and b.need_replan(now=6.05) is True   # 1.0 s 주기


def test_audit_run(tmp_path):
    phi = ic.PhiDecoder(_phi(tmp_path))
    script = tmp_path / "s.json"
    script.write_text(json.dumps([{"t": 0, "mode": 0}, {"t": 1.0, "mode": 2, "speed": 0.5, "move": [1, 0]}]))
    sink = pb.AuditSink()
    b = pb.Bridge(pb.StubPlanner(), phi, ic.PayloadBuilder(), sink, pb.ScriptInput(script))
    b.run(realtime=False, duration=3.0)
    st = sink.stats()
    assert st["frames"] == 150 and st["limit_violations"] == 0 and st["seam_step_max_rad"] < 0.2
    assert st["foot_min_z_m"] > -0.02 and "realized_speed" in st
```

- [ ] **Step 2: 실패 확인**

Run: `cd sim_local/tools && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest test_planner_bridge.py -q`
Expected: `ModuleNotFoundError: No module named 'planner_bridge'`

- [ ] **Step 3: 구현**

`sim_local/tools/planner_bridge.py`:

```python
#!/usr/bin/env python3
"""S0 플래너 브릿지 (docs/superpowers/specs/2026-08-26-s0-planner-bridge-design.md).

얼린 G1 MotionBricks(planner_sonic.onnx) 를 G1 공간에서 돌리고(컨텍스트 = 자기 서빙 플랜),
50 Hz 서빙 프레임만 Φ_dec → pelvis MJCF FK → torso 규약 GMR 페이로드 → Redis 로 보낸다.

    ./start_planner.sh --script tools/scripts/s0_walk.json          # 스크립트 시퀀스
    ./start_planner.sh --keyboard                                    # 키보드 (상류 바인딩)
    ./start_planner.sh --audit --script ... --out /tmp/audit.npz     # 발행 없이 G-K 통계
"""
from __future__ import annotations

import argparse
import json
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RET = HERE.parent.parent / "retargeting"
for p in (RET / "tools", RET / "GMR"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import motion_common as mc  # noqa: E402
import igris_codec as ic  # noqa: E402

FPS, PLANNER_HZ, LOOK_AHEAD, BLEND = 50.0, 10.0, 2, 8
MODE_SETS = [[0, 1, 2, 3], [4, 5, 6, 7, 8, 14], [9, 10, 11, 12, 13, 15, 16], list(range(17, 27))]
STATIC_MODES = {0, 4, 5, 6, 7, 9}


def replan_interval(mode):
    return 0.1 if mode == 3 else 0.2 if mode in (8, 14) else 1.0


@dataclass
class Intent:
    mode: int = 0
    speed: float | None = None                       # m/s, IGRIS-C 기준; None = 모드 기본
    move: np.ndarray = field(default_factory=lambda: np.zeros(2))
    face: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    height: float | None = None                      # m, IGRIS-C 골반 높이

    def key(self):
        return (self.mode, self.speed, tuple(np.round(self.move, 4)), tuple(np.round(self.face, 4)), self.height)


# ------------------------------------------------------------------ 플래너
class StubPlanner:
    """테스트용: 컨텍스트 마지막 프레임을 48 프레임 복제하고 move 방향으로 0.5 m/s 전진."""

    def plan(self, ctx, intent_g1, seed):
        q = np.repeat(ctx[-1:], 48, axis=0)
        v = np.array(intent_g1["move"] + [0.0]) * (intent_g1["target_vel"] if intent_g1["target_vel"] > 0 else 0.0)
        q[:, :3] += np.arange(48)[:, None] / 30.0 * v
        return q


class OnnxPlanner:
    def __init__(self, path, provider="cuda"):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
        self.s = ort.InferenceSession(str(path), so, providers=prov)
        assert len(self.s.get_inputs()) == 11, "V1/V2 플래너(11 입력)만 지원"
        used = self.s.get_providers()
        print(f"[planner] providers={used}", flush=True)
        if provider == "cuda" and "CUDAExecutionProvider" not in used:
            print("[planner] WARNING: CUDA EP 미로드 → CPU 실행(57~77 ms). start_planner.sh 의 LD_LIBRARY_PATH 확인", flush=True)

    def plan(self, ctx, intent_g1, seed):
        feed = {
            "context_mujoco_qpos": ctx[None].astype(np.float32),
            "target_vel": np.array([intent_g1["target_vel"]], np.float32),
            "mode": np.array([intent_g1["mode"]], np.int64),
            "movement_direction": np.array([intent_g1["move"] + [0.0]], np.float32),
            "facing_direction": np.array([intent_g1["face"] + [0.0]], np.float32),
            "height": np.array([intent_g1["height"]], np.float32),
            "random_seed": np.array([seed], np.int64),
            "has_specific_target": np.zeros((1, 1), np.int64),
            "specific_target_positions": np.zeros((1, 4, 3), np.float32),
            "specific_target_headings": np.zeros((1, 4), np.float32),
            "allowed_pred_num_tokens": np.ones((1, 11), np.int64),
        }
        q, n = self.s.run(None, feed)
        return q[0, : int(n)].astype(np.float64)


# ------------------------------------------------------------------ 시간축
def _interp(q, t_src, t_dst):
    pos = mc.linear_resample(q[:, :3], t_src, t_dst)
    quat = mc.slerp_resample(q[:, 3:7], t_src, t_dst)
    jnt = mc.linear_resample(q[:, 7:], t_src, t_dst)
    return np.concatenate([pos, quat, jnt], 1)


def resample_30_to_50(q30):
    t_src = np.arange(len(q30)) / 30.0
    return _interp(q30, t_src, mc.resample_times(len(q30), 30.0, FPS))


def _lerp_frame(a, b, w):
    out = (1 - w) * a + w * b
    out[3:7] = mc.slerp_resample(np.stack([a[3:7], b[3:7]]), np.array([0.0, 1.0]), np.array([w]))[0]
    return out


def blend(old, cur, new, offset, nb=BLEND):
    tail = old[cur:] if cur < len(old) else old[-1:]
    L = max(len(tail), offset + len(new))
    out = np.empty((L, 36))
    for i in range(L):
        o = tail[min(i, len(tail) - 1)]
        if i < offset:
            out[i] = o
        else:
            j = i - offset
            out[i] = _lerp_frame(o, new[min(j, len(new) - 1)], min(1.0, (j + 1) / nb))
    return out


class Serving:
    def __init__(self, q50):
        self.lock = threading.Lock()
        self.buf, self.current = q50, 0
        self.seam_steps = []                      # 감사용: 플랜 교체 직후 관절 스텝

    def frame(self):
        with self.lock:
            f = self.buf[min(self.current, len(self.buf) - 1)].copy()
            self.current += 1
        return f

    def context(self, gen_frame):
        with self.lock:
            t_src = np.arange(len(self.buf)) / FPS
            t = np.clip(gen_frame / FPS + np.arange(4) / 30.0, 0.0, t_src[-1])
            return _interp(self.buf, t_src, t)

    def apply(self, new50, gen_frame):
        with self.lock:
            offset = max(0, gen_frame - self.current)
            before = self.buf[min(self.current, len(self.buf) - 1), 7:]
            self.buf = blend(self.buf, self.current, new50, offset)
            self.current = 0
            self.seam_steps.append(float(np.abs(self.buf[0, 7:] - before).max()))


# ------------------------------------------------------------------ 입력
class ScriptInput:
    """JSON 리스트 [{"t":초, "mode":int, "speed":float|null, "move":[x,y]|null, "face":[x,y]|null, "height":float|null}]"""

    def __init__(self, path):
        self.events = sorted(json.loads(Path(path).read_text()), key=lambda e: e["t"])
        self.i = 0

    def poll(self, intent, now):
        while self.i < len(self.events) and self.events[self.i]["t"] <= now:
            e = self.events[self.i]; self.i += 1
            intent.mode = int(e.get("mode", intent.mode))
            if "speed" in e:
                intent.speed = e["speed"]
            if "move" in e:
                intent.move = np.array(e["move"] or [0.0, 0.0], float)
            if "face" in e:
                intent.face = np.array(e["face"], float)
            if "height" in e:
                intent.height = e["height"]
        return False                                  # 종료 요청 없음


def _rot(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class KeyboardInput:
    """상류 keyboard.md 바인딩 부분집합. 모멘텀 없음(키 = 즉시 설정, R = 정지)."""
    HELP = "(플래너는 idle 로 이미 가동) 1/2/3 slowWalk/walk/run | N/P 모션세트 | W/S 전후 | A/D 헤딩±15° | ,/. 스트레이프 | Q/E 제자리회전±30° | 9/0 속도 | -/= 높이 | R 정지 | O 종료"

    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.set = 0
        print(self.HELP, flush=True)

    def close(self):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self, intent, now):
        while select.select([sys.stdin], [], [], 0)[0]:
            k = sys.stdin.read(1)
            if k == "o":
                return True
            elif k in "12345678":
                modes = MODE_SETS[self.set]
                if int(k) - 1 < len(modes):
                    intent.mode = modes[int(k) - 1]
            elif k == "n":
                self.set = (self.set + 1) % len(MODE_SETS); intent.mode = MODE_SETS[self.set][0]
            elif k == "p":
                self.set = (self.set - 1) % len(MODE_SETS); intent.mode = MODE_SETS[self.set][0]
            elif k == "w":
                intent.move = intent.face.copy()
            elif k == "s":
                intent.move = -intent.face
            elif k == ",":
                intent.move = _rot(intent.face, np.pi / 2)
            elif k == ".":
                intent.move = _rot(intent.face, -np.pi / 2)
            elif k in "ad":
                ang = np.pi / 12 * (1 if k == "a" else -1)
                intent.face = _rot(intent.face, ang); intent.move = _rot(intent.move, ang)
            elif k in "qe":
                intent.face = _rot(intent.face, np.pi / 6 * (1 if k == "q" else -1))
            elif k in "90":
                base = intent.speed if intent.speed else 0.5
                intent.speed = float(np.clip(base + (0.1 if k == "0" else -0.1), 0.1, 3.0))
            elif k in "-=":
                base = intent.height if intent.height else 0.89
                intent.height = float(np.clip(base + (0.05 if k == "=" else -0.05), 0.2, 1.0))
            elif k == "r":
                intent.move = np.zeros(2); intent.speed = None
            print(f"\rmode={intent.mode} speed={intent.speed} move={np.round(intent.move,2)} face={np.round(intent.face,2)} h={intent.height}   ", end="", flush=True)
        return False


# ------------------------------------------------------------------ 출력
class RedisSink:
    def __init__(self, host="127.0.0.1", port=6379):
        from general_motion_retargeting.utils.twist2_redis import Twist2RedisPublisher
        self.pub = Twist2RedisPublisher(host, "robros_igris_c_v2", port)
        self.empty = np.zeros(0)

    def push(self, payload, dof31, igris_qpos):
        qpos = np.concatenate([np.asarray(payload["root_pos"][0]), np.asarray(payload["root_rot"][0]), dof31])
        self.pub.publish_action(self.empty, self.empty, self.empty, None, qpos=qpos, retarget_frame=payload)


class AuditSink:
    def __init__(self, out=None):
        self.out, self.qpos, self.cmd = out, [], []

    def push(self, payload, dof31, igris_qpos):
        self.qpos.append(igris_qpos)

    def note_intent(self, intent):
        self.cmd.append((intent.mode, intent.speed if intent.speed else 0.0))

    def stats(self, seam_steps=()):
        q = np.asarray(self.qpos)
        model, data = mc.load_model()
        lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
        dof = q[:, 7:]
        viol = int(((dof < lo - 1e-6) | (dof > hi + 1e-6)).sum())
        h = mc.foot_heights(model, data, mc.foot_support(model), q[:, :3], q[:, 3:7], dof)
        v = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) * FPS
        jerk = np.abs(np.diff(dof, n=3, axis=0)) * FPS ** 3
        st = {"frames": int(len(q)), "limit_violations": viol, "foot_min_z_m": float(h.min()),
              "foot_stance_float_m": float(np.percentile(h.min(1), 10)),
              "jerk_p95": float(np.percentile(jerk, 95)) if len(jerk) else 0.0,
              "seam_step_max_rad": float(max(seam_steps)) if len(seam_steps) else 0.0,
              "realized_speed": {}}
        for mode, spd in sorted(set(self.cmd)):
            idx = [i for i, c in enumerate(self.cmd) if c == (mode, spd)]
            seg = v[max(idx[0] + 50, 1): idx[-1]] if len(idx) > 100 else v[idx[0]: idx[-1]]
            st["realized_speed"][f"mode{mode}_cmd{spd}"] = float(seg.mean()) if len(seg) else 0.0
        if self.out:
            np.savez(self.out, qpos=q, **{k: v for k, v in st.items() if not isinstance(v, dict)})
        return st


# ------------------------------------------------------------------ 브릿지
class Bridge:
    def __init__(self, planner, phi, pb, sink, inp, seed=1234):
        self.planner, self.phi, self.pb, self.sink, self.inp, self.seed = planner, phi, pb, sink, inp, seed
        self.intent = Intent()
        self.last_key, self.last_replan_t = None, -1e9
        self.serving = None

    # --- 의도 → G1 입력
    def intent_g1(self):
        it = self.intent
        s, za, zb = (self.phi.s, self.phi.za, self.phi.zb) if self.phi else (1.0, 1.0, 0.0)
        return {"mode": it.mode, "target_vel": (it.speed / s) if it.speed else -1.0,
                "move": list(map(float, it.move)), "face": list(map(float, it.face)),
                "height": ((it.height - zb) / za) if it.height is not None else -1.0}

    def need_replan(self, now):
        key = self.intent.key()
        if key != self.last_key:
            return True
        if self.intent.mode in STATIC_MODES or not self.intent.speed or not np.any(self.intent.move):
            return False
        return now - self.last_replan_t >= replan_interval(self.intent.mode)

    def mark_replanned(self, now):
        self.last_key, self.last_replan_t = self.intent.key(), now

    def initialize(self):
        ctx = np.tile(np.concatenate([[0, 0, ic.G1_DEFAULT_HEIGHT, 1, 0, 0, 0], ic.G1_DEFAULT29]), (4, 1))
        self.intent = Intent(mode=0)
        self.serving = Serving(resample_30_to_50(self.planner.plan(ctx, self.intent_g1(), self.seed)))
        self.mark_replanned(0.0)

    def step_planner(self, now):
        if not self.need_replan(now):
            return
        gen = self.serving.current + LOOK_AHEAD
        ctx = self.serving.context(gen)
        q30 = self.planner.plan(ctx, self.intent_g1(), self.seed)
        self.serving.apply(resample_30_to_50(q30), gen)
        self.mark_replanned(now)

    def step_serve(self):
        f = self.serving.frame()
        root_pos, root_quat, joints = self.phi.decode(f)
        payload, dof31, qpos = self.pb.frame(root_pos[0], root_quat[0], {k: v[0] for k, v in joints.items()})
        self.sink.push(payload, dof31, qpos)
        if hasattr(self.sink, "note_intent"):
            self.sink.note_intent(self.intent)

    def run(self, realtime=True, duration=None):
        self.initialize()
        n, per = 0, int(FPS / PLANNER_HZ)
        t0 = time.perf_counter()
        stop = False
        while not stop and (duration is None or n / FPS < duration):
            now = n / FPS
            stop = self.inp.poll(self.intent, now) if self.inp else False
            if n % per == 0:
                self.step_planner(now)
            self.step_serve()
            n += 1
            if realtime:
                time.sleep(max(0.0, t0 + n / FPS - time.perf_counter()))
        return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="planner_sonic.onnx (생략 시 StubPlanner)")
    ap.add_argument("--phi", required=True)
    ap.add_argument("--provider", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--script"); ap.add_argument("--keyboard", action="store_true")
    ap.add_argument("--audit", action="store_true"); ap.add_argument("--out", default=None)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--redis_host", default="127.0.0.1"); ap.add_argument("--redis_port", type=int, default=6379)
    a = ap.parse_args()
    planner = OnnxPlanner(a.model, a.provider) if a.model else StubPlanner()
    inp = KeyboardInput() if a.keyboard else (ScriptInput(a.script) if a.script else None)
    sink = AuditSink(a.out) if a.audit else RedisSink(a.redis_host, a.redis_port)
    b = Bridge(planner, ic.PhiDecoder(a.phi), ic.PayloadBuilder(), sink, inp)
    try:
        b.run(realtime=not a.audit, duration=a.duration)
    finally:
        if a.keyboard:
            inp.close()
    if a.audit:
        print(json.dumps(sink.stats(b.serving.seam_steps), indent=1))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 통과 확인**

Run: `cd sim_local/tools && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest test_planner_bridge.py -q`
Expected: `3 passed`. (`test_audit_run` 의 `seam_step_max_rad`: StubPlanner 는 컨텍스트를 복제하므로 이음새 스텝 ≈ 0.)

- [ ] **Step 5: 실제 플래너로 감사 (G-K)**

`sim_local/tools/scripts/s0_walk.json`:

```json
[
  {"t": 0, "mode": 0},
  {"t": 10, "mode": 1, "speed": 0.3, "move": [1, 0], "face": [1, 0]},
  {"t": 40, "mode": 2, "speed": 0.5, "move": [1, 0], "face": [1, 0]},
  {"t": 70, "mode": 2, "speed": null, "move": [0, 0], "face": [0, 1]},
  {"t": 85, "mode": 0, "speed": null, "move": [0, 0]}
]
```

Run: `cd sim_local && conda run -n gmr python tools/planner_bridge.py --model <planner_sonic.onnx 경로> --phi ../retargeting/phi/phi_igris.json --audit --script tools/scripts/s0_walk.json --duration 100 --out /tmp/claude-1000/s0_audit.npz`
Expected: `limit_violations` 0, `foot_min_z_m` > −0.01, `foot_stance_float_m` 0.00~0.03, `seam_step_max_rad` ≤ 0.13, `realized_speed.mode1_cmd0.3` ≥ 0.24, `mode2_cmd0.5` ≥ 0.40. 위반이 있으면 어느 관절인지 `s0_audit.npz` 의 `qpos` 로 확인해 계수표(b 오프셋) 또는 URDF 한계 대비 여유를 spec §7(d) 규칙으로 기록.

- [ ] **Step 6: Commit**

```bash
git add sim_local/tools/planner_bridge.py sim_local/tools/test_planner_bridge.py sim_local/tools/scripts/s0_walk.json
git commit -m "feat(s0): planner_bridge — G1 공간 플래너 루프(재계획·30→50Hz·블렌드) + Φ_dec/FK 페이로드 + 감사·스크립트·키보드"
```

---

### Task 7: sim_local 폐루프 (G-C) 와 키보드 운전

**Files:**
- Create: `sim_local/start_planner.sh`
- Modify: `sim_local/README.md` (S0 절)

- [ ] **Step 1: 실행 래퍼**

`sim_local/start_planner.sh`:

```bash
#!/usr/bin/env bash
# [호스트] S0 플래너 브릿지. 컨테이너 쪽은 ./start_sim.sh, ./start_policy.sh, ./start_gmr_bridge.sh, ./bringup.sh 순으로 떠 있어야 한다.
#   ./start_planner.sh --script tools/scripts/s0_walk.json
#   ./start_planner.sh --keyboard
cd "$(dirname "$0")"
MODEL=${MODEL:-$(find ../GR00T-WholeBodyControl -name planner_sonic.onnx -size +100M | head -1)}
PHI=${PHI:-../retargeting/phi/phi_igris.json}
[ -f "$MODEL" ] || { echo "planner_sonic.onnx 없음 — GR00T-WholeBodyControl/download_from_hf.py" >&2; exit 1; }
# onnxruntime-gpu 1.23(CUDA 12) 용 라이브러리: gmr env 는 CUDA 13 pip 패키지라 CUDA EP 가 조용히 CPU 로 떨어진다.
# env_isaaclab_2.3.2 의 CUDA-12 pip 라이브러리 + gmr 의 cudnn 9 를 빌려 쓴다(Task 5 에서 검증). 없으면 CPU 로 동작(57~77 ms).
NV=/home/rcv/miniconda3/envs/env_isaaclab_2.3.2/lib/python3.11/site-packages/nvidia
CUDNN=/home/rcv/miniconda3/envs/gmr/lib/python3.10/site-packages/nvidia/cudnn/lib
if [ -d "$NV/cublas/lib" ]; then
  export LD_LIBRARY_PATH="$CUDNN:$NV/cublas/lib:$NV/cuda_runtime/lib:$NV/cufft/lib:$NV/curand/lib:$NV/cusolver/lib:$NV/cusparse/lib:$NV/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec conda run --no-capture-output -n gmr python tools/planner_bridge.py --model "$MODEL" --phi "$PHI" "$@"
```
`chmod +x sim_local/start_planner.sh`.

- [ ] **Step 2: 전제 검증 (게이트 0, 병행)**

컨테이너 4 터미널(`start_sim.sh`, `start_policy.sh`, `start_frame_pub.sh` 대신 아래, `bringup.sh`) 기동 후, 페어 코퍼스의 보행 clip 하나를 `gmr_pkl_pub.py` 로 재생:

```bash
docker exec -it igris-sim bash -lc 'source /opt/ros/jazzy/setup.bash && python3 /igris/sim_local/tools/gmr_pkl_pub.py --pkl /igris/retargeting/phi/igris/ACCAD/Female1Walking_c3d/B10_-_walk_turn_left_\(45\)_stageii.pkl --no-loop'
```
Expected: 터미널 2 `action_hz=50`, 로봇이 실제로 발을 떼며 전진(골반 z 0.85 이상 유지). **주의**: 이 pkl 은 pelvis 모델(앵커 = 골반)이라 torso 규약 트래커에 그대로 주면 앵커 의미가 다르다 — 결과가 나쁘면 `retargeting/retargeted/`(torso 모델)의 같은 clip 으로 재생해 비교한다. 못 걸으면 게이트 4 는 보류하고 결과를 README 에 기록.

- [ ] **Step 3: 폐루프 스크립트 (게이트 4)**

터미널 3 을 `./start_gmr_bridge.sh` 로 바꾼 뒤 `bringup.sh` 까지 완료(정책 `motion_mode=live`). 호스트에서:

```bash
cd sim_local && docker exec igris-sim bash -lc 'source /opt/ros/jazzy/setup.bash && python3 /igris/sim_local/tools/state_recorder.py --out /igris/sim_local/logs/s0_walk.npz --duration 100' &
./start_planner.sh --script tools/scripts/s0_walk.json --duration 100
```
Expected: idle 10 s 동안 기립 유지 → slowWalk 에서 스텝 시작 → walk 0.5 → 회전 → idle. 판정(녹화 npz 로): 100 s 생존(골반 z > 0.7), 구간별 실현 속도 ≥ 0.8×명령, 넘어짐 0. 넘어지면 시각(어느 명령 구간)과 골반 z 곡선을 README 에 기록하고 spec §7 리스크 (a)(c) 순으로 원인 분리: 브릿지 `--audit` 통계는 정상인데 폐루프만 실패 → 트래커/지연 문제(속도를 0.3 으로 낮춰 재시도); 감사부터 이상 → 계수표.

- [ ] **Step 4: 키보드 (게이트 5)**

`./start_planner.sh --keyboard` → `1` → `W` 로 전진, `A/D` 회전, `R` 정지, `O` 종료. 5 분 운전, `state_recorder.py --duration 300` 으로 녹화.

- [ ] **Step 5: README 기록 + Commit**

`sim_local/README.md` 의 "S0 플래너 브릿지" 절에: 실행 순서(컨테이너 4 터미널 + `start_planner.sh`), 플래너 경로·지연, 계수표 요약(s, α, β, 팔꿈치 a), 게이트 0/3/4/5 결과(수치), 알려진 한계(제자리 회전 미끄러짐, 고속 모드 밖, 목·손목 고정).

```bash
git add sim_local/start_planner.sh sim_local/README.md
git commit -m "docs(s0): 플래너 브릿지 실행법·게이트 결과"
```

---

### Task 8: 어깨·허리 닫힌형 + 사후 아핀 (Task 4 실측 결과에 따른 계수표 v2) — Task 4 직후, Task 5 전에 실행

**배경(Task 4 실측):** 스칼라 아핀으로는 어깨 3관절 R² 0.56–0.95, 33/80 clip 이 어깨 pitch 상관 게이트에서 제외됐다. 원인은 G1 어깨 pitch 관절 프레임이 몸통 대비 x축으로 **θ = 0.2793 rad(16°) 기울어져 있고**(`g1_29dof_rev_1_0.xml` `left_shoulder_pitch_link quat="0.990264 0.139201 …"`, 오른쪽은 −θ) roll 링크가 이를 되돌리는 구조라 관절별 스칼라 사상이 성립하지 않는 것. IGRIS-C 어깨는 세 축 원점 일치·기울기 0. 허리는 닫힌형이 맞되 pitch 에 상수 편차 +0.163 rad 가 남는다(두 로봇의 영자세 규약 차). 해법: 허리·어깨 모두 **닫힌형 회전 재분해 → 관절별 사후 아핀 `q = a·pred + b`**.

**Files:**
- Modify: `retargeting/tools/igris_codec.py` (`shoulder_g1_to_igris`, `PhiDecoder` 그룹 사후 아핀)
- Modify: `retargeting/tools/phi_fit.py` (그룹 예측·사후 아핀·게이트)
- Modify: `retargeting/tests/test_igris_codec.py`, `retargeting/tests/test_phi_fit.py`
- Regenerate: `retargeting/phi/phi_igris.json`, `retargeting/phi/phi_igris.report.json` (기존 `phi/pairs.json` 재사용, 리타게팅 재실행 없음)

**Interfaces:**
- Consumes: Task 2/3 모듈, `retargeting/phi/pairs.json`.
- Produces: `igris_codec.G1_SHOULDER_TILT = 0.2793`, `shoulder_g1_to_igris(p, r, y, side) -> (p', r', y')` (`side` ∈ {"Left","Right"}), `igris_codec.GROUPS = {"waist": WAIST, "shoulder_Left": (...), "shoulder_Right": (...)}`, `closed_form_predict(q_g1: (T,29)) -> dict[name,(T,)]` (허리 3 + 어깨 6), `PhiDecoder` 가 `format "igris-phi/2"` 의 `closed_form.<group>.post[{igris,a,b,r2}]` 를 적용; `phi_fit.fit_pairs` 가 v2 JSON 을 내고 게이트는 사후 아핀 R² 로 판정.

- [ ] **Step 1: 실패하는 테스트 추가**

`retargeting/tests/test_igris_codec.py` 에 추가:

```python
def test_shoulder_closed_form_matches_g1_frames():
    """G1: Rx(±θ)·Ry(p)·Rx(∓θ)·Rx(r)·Rz(y) == IGRIS: Ry(p')·Rx(r')·Rz(y')"""
    rng = np.random.default_rng(1)
    p, r, y = (rng.uniform(-0.8, 0.8, 40) for _ in range(3))
    for side, s in (("Left", 1.0), ("Right", -1.0)):
        pp, rr, yy = ic.shoulder_g1_to_igris(p, r, y, side)
        t = s * ic.G1_SHOULDER_TILT
        Rg = (R.from_euler("x", np.full(40, t)) * R.from_euler("y", p) * R.from_euler("x", r - t) * R.from_euler("z", y)).as_matrix()
        Ri = R.from_euler("YXZ", np.stack([pp, rr, yy], -1)).as_matrix()
        assert np.abs(Rg - Ri).max() < 1e-9


def test_decoder_v2_post_affine(tmp_path):
    joints = [{"igris": ig, "g1": g1, "a": 1.0, "b": 0.0, "r2": 1.0} for ig, g1 in ic.G1_OF.items()]
    post_w = [{"igris": n, "a": 1.0, "b": 0.163 if n == "Joint_Waist_Pitch" else 0.0, "r2": 1.0} for n in ic.WAIST]
    post_s = {side: [{"igris": n, "a": 1.0, "b": 0.0, "r2": 1.0} for n in ic.GROUPS[f"shoulder_{side}"]] for side in ("Left", "Right")}
    phi = {"format": "igris-phi/2", "joints": joints,
           "closed_form": {"waist": {"post": post_w}, "shoulder_Left": {"post": post_s["Left"]}, "shoulder_Right": {"post": post_s["Right"]}},
           "root": {"s_xy": 1.0, "z_a": 1.0, "z_b": 0.0}, "intent": {"v_scale": 1.0}, "wrists": "keyframe_default"}
    pth = tmp_path / "phi2.json"; pth.write_text(json.dumps(phi))
    dec = ic.PhiDecoder(pth)
    q = np.zeros((1, 29)); q[0, ic.G1_IDX["waist_pitch_joint"]] = 0.2; q[0, ic.G1_IDX["left_shoulder_roll_joint"]] = 0.5
    out = dec.joints(q)
    assert abs(out["Joint_Waist_Pitch"][0] - (-0.2 + 0.163)) < 1e-9          # 닫힌형(−0.2) + 사후 오프셋
    pp, rr, yy = ic.shoulder_g1_to_igris(np.zeros(1), np.array([0.5]), np.zeros(1), "Left")
    assert abs(out["Joint_Shoulder_Roll_Left"][0] - rr[0]) < 1e-9 and abs(out["Joint_Shoulder_Pitch_Left"][0] - pp[0]) < 1e-9
```

`retargeting/tests/test_phi_fit.py` 의 `_synthetic_pair` 를 다음 규칙으로 바꾼다: 허리·어깨의 IGRIS 값은 `ic.closed_form_predict(qg29)` 결과에 알려진 사후 오프셋(허리 pitch +0.163, 왼 어깨 roll ×0.9)을 적용해 만든다. 그리고 `test_fit_recovers_known_phi` 에 다음 assert 를 추가:

```python
    cf = phi["closed_form"]
    wp = {e["igris"]: e for e in cf["waist"]["post"]}["Joint_Waist_Pitch"]
    assert abs(wp["a"] - 1.0) < 1e-6 and abs(wp["b"] - 0.163) < 1e-6
    sr = {e["igris"]: e for e in cf["shoulder_Left"]["post"]}["Joint_Shoulder_Roll_Left"]
    assert abs(sr["a"] - 0.9) < 1e-6 and sr["r2"] > 0.999 and phi["format"] == "igris-phi/2"
```

- [ ] **Step 2: 실패 확인**

Run: `cd retargeting && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest tests/test_igris_codec.py tests/test_phi_fit.py -q`
Expected: `AttributeError: … has no attribute 'shoulder_g1_to_igris'` 등 실패.

- [ ] **Step 3: 구현**

`igris_codec.py` 에 추가/변경:

```python
G1_SHOULDER_TILT = 2.0 * float(np.arctan2(0.139201, 0.990264))    # 0.2793 rad; G1 shoulder_pitch_link quat (x 축)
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
    a, b, c = np.moveaxis(Rm.as_euler("YXZ"), -1, 0)
    return a, b, c


def closed_form_predict(q_g1):
    """허리 3 + 어깨 6 의 닫힌형 예측 (T,29 G1 MuJoCo 순서 → dict)."""
    q_g1 = np.atleast_2d(q_g1)
    out = {}
    p, r, y = waist_g1_to_igris(q_g1[:, G1_IDX["waist_yaw_joint"]], q_g1[:, G1_IDX["waist_roll_joint"]], q_g1[:, G1_IDX["waist_pitch_joint"]])
    out["Joint_Waist_Pitch"], out["Joint_Waist_Roll"], out["Joint_Waist_Yaw"] = p, r, y
    for side, s in (("Left", "left"), ("Right", "right")):
        pp, rr, yy = shoulder_g1_to_igris(q_g1[:, G1_IDX[f"{s}_shoulder_pitch_joint"]], q_g1[:, G1_IDX[f"{s}_shoulder_roll_joint"]],
                                          q_g1[:, G1_IDX[f"{s}_shoulder_yaw_joint"]], side)
        out[f"Joint_Shoulder_Pitch_{side}"], out[f"Joint_Shoulder_Roll_{side}"], out[f"Joint_Shoulder_Yaw_{side}"] = pp, rr, yy
    return out
```

`PhiDecoder.__init__`: `self.post = {}`; `if self.d.get("format") == "igris-phi/2": for g, blk in self.d["closed_form"].items(): for e in blk["post"]: self.post[e["igris"]] = (float(e["a"]), float(e["b"]))`. `PhiDecoder.joints`: v2 이면 `pred = closed_form_predict(q_g1)`; 모든 23 관절에 대해 `ig in self.post` 이면 `a·pred[ig] + b`, 아니면 기존 아핀 `self.a[ig]·q_g1[:, G1_IDX[g1]] + self.b[ig]`. v1 동작(허리 닫힌형/아핀)은 그대로 유지.

`phi_fit.fit_pairs`: 기존 흐름 뒤에 `pred = ic.closed_form_predict(QG_full)` 를 위해 G1 29 열 전체가 필요하므로 `g1_cols29 = mc.index_map(g1_names, ic.G1_MJ29)` 로 `QG29` 도 모은다(제외 판정 전 `loaded` 단계에서 clip 별로 보관). 게이트: `LIMB_GATE` 의 어깨 pitch 는 원시 상관 대신 **닫힌형 예측 vs 실제** 상관으로 판정(전역 부호 불필요, 예측이 곧 기준). 사후 아핀: 그룹 9 관절 각각 `fit_affine(pred[n], QI[:, j])`. 출력:

```python
    phi = {"format": "igris-phi/2", "joints": joints,
           "closed_form": {g: {"post": [ {"igris": n, **dict(zip(("a", "b", "r2"), fit_affine(pred[n], QI[:, jidx[n]])))} for n in names]}
                           for g, names in ic.GROUPS.items()},
           "root": {...}, "intent": {...}, "wrists": "keyframe_default"}
```
`closed_form.shoulder_*` 에 `"tilt_rad": ic.G1_SHOULDER_TILT` 도 기록. 리포트 `waist`/`shoulders` 에 닫힌형 잔차 RMS(사후 아핀 전/후)와 원시 아핀 RMS 를 함께 기록. 팔 R² 게이트(`main`)는 어깨 6 = 사후 아핀 R², 팔꿈치 2 = 원시 아핀 R² 로 평가(임계 0.95 유지).

- [ ] **Step 4: 통과 확인 + 계수표 재생성**

Run: `cd retargeting && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest tests/test_igris_codec.py tests/test_phi_fit.py -q` → 전부 통과.
Run: `conda run -n gmr python tools/phi_fit.py --pairs phi/pairs.json --out phi/phi_igris.json` → 요약 출력. 기대: 제외 clip 수가 33 보다 크게 줄고, 어깨 사후 아핀 R² 가 원시 아핀(0.56–0.95)보다 높으며, 허리 pitch 사후 `b ≈ +0.16`. 종료 코드가 1 이면(어깨 R² 여전히 < 0.95) 수치를 리포트에 남기고 DONE_WITH_CONCERNS — 임계를 낮추지 말 것.

- [ ] **Step 5: Commit**

```bash
git add -f retargeting/tools/igris_codec.py retargeting/tools/phi_fit.py retargeting/tests/test_igris_codec.py retargeting/tests/test_phi_fit.py retargeting/phi/phi_igris.json retargeting/phi/phi_igris.report.json
git commit -m "feat(s0): 계수표 v2 — 어깨(G1 16° 기울기)·허리 닫힌형 + 사후 아핀, 게이트를 예측 기준으로"
```

---

### Task 9: 루트 높이 발 접지 보정 (`z_b` 재보정, Task 6 감사 결과 반영) — Task 6 완료 후, Task 7 전에 실행

**배경(Task 6 실측):** 실제 플래너 + 계수표 v2 로 감사하니 보행 중 발 최저 z −1.56 cm, 스탠스 부유 p10 −0.97 cm(관통), 기립은 +2~3 mm. 원인: 다리 관절 아핀(a≈0.8–0.92)이 굴곡을 줄여 다리가 곧아지는데 루트 z 는 골반 z 끼리의 독립 아핀이라 발 높이가 맞지 않는다. 해법(Ruling R8): **디코드된 프레임의 FK 발 높이**로 `z_b` 를 재보정해 스탠스 발 최저점이 +1 cm(부유 규약, `--float`)에 오도록 한다. `z_a` 와 관절 계수는 그대로.

**Files:**
- Modify: `retargeting/tools/igris_codec.py` (`PhiDecoder.from_dict(d)` classmethod 1개)
- Modify: `retargeting/tools/phi_fit.py` (`calibrate_root_z(phi, pairs_frames, float_target, model) -> (phi, info)` + `--float` 플래그)
- Modify: `retargeting/tests/test_phi_fit.py`
- Regenerate: `retargeting/phi/phi_igris.json`, `retargeting/phi/phi_igris.report.json`

**Interfaces:**
- `igris_codec.PhiDecoder.from_dict(d: dict) -> PhiDecoder` (파일 없이 dict 로 생성; `__init__` 은 내부적으로 이를 호출하도록 정리해도 됨).
- `phi_fit.calibrate_root_z(phi: dict, g1_frames: np.ndarray (T,36) 또는 (T,29)+root, float_target=0.01) -> (phi, info)`: `phi` 로 디코드 → pelvis MJCF FK(`mc.foot_support/foot_heights`) → 프레임별 두 발 최저 z 의 **10 백분위** `p10` → `phi["root"]["z_b"] += float_target − p10`, `info = {"p10_before", "p10_after", "float_target", "z_b_shift"}`. 결과는 `report["foot_calib"]` 에 기록.
- CLI: `phi_fit.py … --float 0.01` (기본), `--no_foot_calib` 로 끌 수 있음.

- [ ] **Step 1: 실패하는 테스트**

`retargeting/tests/test_phi_fit.py` 에 추가:

```python
def test_calibrate_root_z_puts_stance_feet_at_float(tmp_path):
    pairs = [_synthetic_pair(tmp_path, k) for k in range(2)]
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    phi, report = pf.fit_pairs(pairs, ig_names, g1_names)
    # G1 기립 기본자세 프레임 50개를 디코드 → 발 높이 p10 이 정확히 float_target 에 오도록 z_b 이동
    q = np.zeros((50, 36)); q[:, 2] = ic.G1_DEFAULT_HEIGHT; q[:, 3] = 1.0; q[:, 7:] = ic.G1_DEFAULT29
    phi2, info = pf.calibrate_root_z(dict(phi, root=dict(phi["root"])), q, float_target=0.01)
    assert abs(info["p10_after"] - 0.01) < 1e-6
    assert abs(phi2["root"]["z_b"] - phi["root"]["z_b"] - info["z_b_shift"]) < 1e-9
    assert abs(info["z_b_shift"] - (0.01 - info["p10_before"])) < 1e-9
```

- [ ] **Step 2: 실패 확인** — `cd retargeting && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n gmr python -m pytest tests/test_phi_fit.py -q` → `AttributeError: … calibrate_root_z`.

- [ ] **Step 3: 구현**

`igris_codec.py`:

```python
    @classmethod
    def from_dict(cls, d):
        self = cls.__new__(cls)
        self.d = d
        self._init_from_dict()          # 기존 __init__ 본문을 이 메서드로 옮기고 __init__ 은 json 로드 후 호출
        return self
```

`phi_fit.py`:

```python
def decoded_foot_min_z(phi, q_g1_36):
    """phi 로 디코드한 프레임의 두 발 최저 z (T,) — pelvis MJCF FK."""
    dec = ic.PhiDecoder.from_dict(phi)
    model, data = mc.load_model()
    names = mc.mjcf_joint_names(model)
    root_pos, root_quat, joints = dec.decode(q_g1_36)
    _, _, key = mc.keyframe_pose(model)
    dof = np.tile(key, (len(root_pos), 1))
    for n, v in joints.items():
        dof[:, names.index(n)] = v
    h = mc.foot_heights(model, data, mc.foot_support(model), root_pos, root_quat, dof)
    return h.min(axis=1)


def calibrate_root_z(phi, q_g1_36, float_target=0.01):
    p10 = float(np.percentile(decoded_foot_min_z(phi, q_g1_36), 10))
    shift = float_target - p10
    phi["root"]["z_b"] = float(phi["root"]["z_b"] + shift)
    p10_after = float(np.percentile(decoded_foot_min_z(phi, q_g1_36), 10))
    return phi, {"p10_before": p10, "p10_after": p10_after, "float_target": float_target, "z_b_shift": shift}
```

`main()`: `fit_pairs` 뒤, 게이트 전에 — kept 클립의 G1 프레임을 `(T,36)` 으로 모은다(G1 pkl 의 `root_pos`, `root_rot`(xyzw→wxyz 주의: AMASS 경로 pkl 은 **xyzw**), `dof_pos` 29 열을 `ic.G1_MJ29` 이름으로 골라 이어붙임; 프레임 수가 많으면 `[::5]` 서브샘플) → `calibrate_root_z(phi, q, a.float)` → `report["foot_calib"] = info`, `phi["intent"]` 는 불변. `--no_foot_calib` 이면 건너뜀. 요약 출력에 `foot_calib` 포함. `sha256_of_tables` 는 보정 후 계산.

- [ ] **Step 4: 통과 확인 + 재생성 + 감사 재실행**

`pytest tests/test_phi_fit.py tests/test_igris_codec.py -q` 통과 → `conda run -n gmr python tools/phi_fit.py --pairs phi/pairs.json --out phi/phi_igris.json` (exit 0, `foot_calib.p10_after ≈ 0.01`) → Task 6 감사 재실행:
`cd ../sim_local && conda run --no-capture-output -n gmr python tools/planner_bridge.py --model ../GR00T-WholeBodyControl/gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx --phi ../retargeting/phi/phi_igris.json --audit --script tools/scripts/s0_walk.json --duration 100 --out /tmp/claude-1000/s0_audit_v3.npz`
기대: `foot_min_z_m > −0.01`, `foot_stance_float_m` 0.00~0.03, 실현 속도 이전과 동일(루트 xy 불변), `limit_violations` 이전과 동일(관절 불변).

- [ ] **Step 5: Commit**

```bash
git add -f retargeting/tools/igris_codec.py retargeting/tools/phi_fit.py retargeting/tests/test_phi_fit.py retargeting/phi/phi_igris.json retargeting/phi/phi_igris.report.json
git commit -m "feat(s0): 루트 z 발 접지 보정 — 디코드 FK 스탠스 발 p10 을 +1 cm 부유로"
```
