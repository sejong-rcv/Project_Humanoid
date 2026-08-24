# 텔레옵 모션 → 학습 NPZ 파이프라인 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** PICO 텔레옵 녹화 pkl(`box_pickup.pkl`)을 AMASS 스키마로 정규화하고, 발 부유·미끄러짐을 루트 보정으로 제거한 뒤, 로브로스 학습 NPZ 계약 그대로 변환하는 도구 3개(+공용 모듈)와 검증을 만든다.

**Architecture:** `igris/retargeting/tools/` 에 `motion_common.py`(쿼터니언·리샘플·MJCF FK·지지점 공용) 위에 `teleop_pkl_to_gmr.py`(A 정규화) → `clean_motion.py`(B 정제) → `pkl_to_npz.py`(C 변환 + `--check` + `--render`) 파이프라인. A 단계에서 AMASS 스키마로 통일해 기존 `qc_scan.py`·`gmr_pkl_pub.py`·`render_motion.py`를 무수정 재사용한다. 정제는 관절각을 건드리지 않고 루트에 누적 강체 변환(z축 회전+병진)만 적용한다.

**Tech Stack:** Python 3.10 (`~/miniconda3/envs/gmr`), numpy 2.2, scipy 1.15 (`Rotation`/`Slerp`), mujoco 3.11 (FK), imageio(렌더), pytest. 실행 루트 `igris/retargeting/`.

**Spec:** `igris/docs/superpowers/specs/2026-08-25-teleop-motion-to-training-npz-design.md`

## Global Constraints

- 쿼터니언은 내부적으로 전부 **wxyz**(MuJoCo). pkl 의 `root_rot` 만 **xyzw**(AMASS 규약), 텔레옵 청크 pkl 의 `root_rot` 는 wxyz.
- FK 기준 모델: `igris/retargeting/GMR/assets/robros_igris_c_v2/igris_c_v2.xml` (qpos 36 = 루트 7 + 관절 29, 바디 35 = world + 34). **손으로 고치지 않는다**(`sync_mjcf_from_isaaclab.py` 산출).
- 관절 23 정식 순서(`POLICY_JOINT_NAMES`)와 NPZ 바디 34 순서(`NPZ_BODY_NAMES`)는 `igris_c_isaacsim_public/motion/recorded_arms.npz` 와 문자 그대로 일치해야 한다.
- NPZ: `fps = 50.0`, 수치 배열 float32, `local_frame_body_name = "base_link"`, `clip_weights = 프레임 수 × 배율`.
- 정제 임계 기본값: 지지발 `h < 0.03 m ∧ v < 0.25 m/s`, 5프레임 중앙값 필터, 지면 오프셋 = 발 높이 최솟값의 10퍼센타일.
- `igris_c_isaacsim_public` 은 수정하지 않는다. 데이터 산출물(`retargeting/teleop/*.pkl`, `retargeting/npz/*.npz`, `*.mp4`)은 커밋하지 않고 코드·리포트 JSON·문서만 커밋한다.
- 모든 명령은 `cd /home/rcv/workspace/Project_Humanoid/igris/retargeting` 에서, 파이썬은 `~/miniconda3/envs/gmr/bin/python` (이하 `$PY`).
- 커밋 메시지 끝에 `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>` 를 붙인다.

---

## 파일 구조

| 파일 | 책임 |
|---|---|
| `tools/motion_common.py` | 상수(경로·이름표), 쿼터니언 유틸(wxyz), 리샘플(선형/slerp), MJCF 로드·FK·이름 매핑, 발 지지점 높이 |
| `tools/teleop_pkl_to_gmr.py` | A: 텔레옵 청크 pkl → AMASS 스키마 pkl (+ FK 라운드트립 검증) |
| `tools/clean_motion.py` | B: 지면 정렬 + 지지발 잠금 루트 보정 + 리포트 JSON |
| `tools/pkl_to_npz.py` | C: AMASS pkl(들) → 학습 NPZ, `--check`, `--render` |
| `sim_local/tools/replay_metrics.py` | sim 재생 녹화 npz 의 yaw 추종·발 들림 지표 (정제 A/B) |
| `tests/conftest.py`, `tests/test_*.py` | pytest (합성 데이터는 MJCF 키프레임에서 생성) |

---

### Task 1: 테스트 환경 + `motion_common` 쿼터니언·리샘플 유틸

**Files:**
- Create: `tools/motion_common.py`
- Create: `tests/conftest.py`
- Test: `tests/test_quat_resample.py`

**Interfaces:**
- Produces (모두 numpy, 쿼터니언 wxyz, 배치 차원 `...` 허용):
  - `quat_normalize(q)`, `quat_conj(q)`, `quat_mul(a, b)`, `quat_to_mat(q) -> (...,3,3)`, `quat_rotate(q, v)`, `quat_rotate_inverse(q, v)`
  - `quat_continuous(q) -> q` (시간축 0 기준 부호 연속화), `yaw_from_quat(q) -> (...)`, `quat_from_yaw(yaw) -> (...,4)`
  - `quat_angvel_world(q (T,4), dt) -> (T,3)` 중앙차분 world 각속도
  - `resample_times(n_src, fps_src, fps_dst) -> t_dst (N,)`, `linear_resample(x (T,...), t_src, t_dst)`, `slerp_resample(q (T,4), t_src, t_dst)`

- [ ] **Step 1: gmr env 에 pytest 설치, conftest 작성**

```bash
~/miniconda3/envs/gmr/bin/python -m pip install -q pytest
mkdir -p tests
cat > tests/conftest.py <<'EOF'
"""tools/ 를 import 경로에 올린다 (도구는 패키지가 아니라 스크립트다)."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
EOF
```

- [ ] **Step 2: 실패하는 테스트 작성**

```python
# tests/test_quat_resample.py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import motion_common as mc


def rand_quat(n, seed=0):
    r = Rotation.random(n, random_state=seed).as_quat()   # xyzw
    return r[:, [3, 0, 1, 2]]


def test_quat_mul_matches_scipy():
    a, b = rand_quat(5, 1), rand_quat(5, 2)
    got = mc.quat_mul(a, b)
    exp = (Rotation.from_quat(a[:, [1, 2, 3, 0]]) * Rotation.from_quat(b[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    sign = np.sign((got * exp).sum(1))[:, None]
    assert np.allclose(got, exp * sign, atol=1e-9)


def test_rotate_and_inverse_roundtrip():
    q, v = rand_quat(4, 3), np.random.default_rng(0).normal(size=(4, 3))
    w = mc.quat_rotate(q, v)
    assert np.allclose(mc.quat_rotate_inverse(q, w), v, atol=1e-9)
    assert np.allclose(w, np.einsum("nij,nj->ni", mc.quat_to_mat(q), v), atol=1e-9)


def test_quat_continuous_flips_sign():
    q = np.tile([1.0, 0, 0, 0], (5, 1))
    q[2] *= -1
    q[3] *= -1
    out = mc.quat_continuous(q)
    assert np.all((out[1:] * out[:-1]).sum(1) > 0)


def test_yaw_roundtrip():
    yaw = np.array([0.0, 0.5, -2.0, 3.0])
    assert np.allclose(mc.yaw_from_quat(mc.quat_from_yaw(yaw)), yaw)


def test_angvel_world_constant_yaw_rate():
    fps, w = 50.0, 0.8
    t = np.arange(100) / fps
    q = mc.quat_from_yaw(w * t)
    av = mc.quat_angvel_world(q, 1.0 / fps)
    assert np.allclose(av[:, 2], w, atol=1e-6)
    assert np.allclose(av[:, :2], 0, atol=1e-9)


def test_resample_times_and_linear():
    t_dst = mc.resample_times(n_src=186, fps_src=92.5, fps_dst=30.0)
    assert t_dst[0] == 0 and len(t_dst) == 61 and np.isclose(t_dst[-1], 2.0)
    t_src = np.arange(186) / 92.5
    x = np.stack([t_src, 2 * t_src], 1)
    assert np.allclose(mc.linear_resample(x, t_src, t_dst), np.stack([t_dst, 2 * t_dst], 1))


def test_slerp_resample_constant_rate():
    fps_src, fps_dst, w = 92.5, 30.0, 1.0
    t_src = np.arange(186) / fps_src
    q = mc.quat_from_yaw(w * t_src)
    q[10:] *= -1                                  # 부호 뒤집힘이 있어도
    t_dst = mc.resample_times(186, fps_src, fps_dst)
    out = mc.slerp_resample(q, t_src, t_dst)
    assert np.allclose(mc.yaw_from_quat(out), w * t_dst, atol=1e-6)
    assert np.all((out[1:] * out[:-1]).sum(1) > 0)
```

- [ ] **Step 3: 실패 확인**

Run: `$PY -m pytest tests/test_quat_resample.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'motion_common'`

- [ ] **Step 4: 구현**

```python
# tools/motion_common.py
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
MJCF_PATH = ROOT / "GMR" / "assets" / "robros_igris_c_v2" / "igris_c_v2.xml"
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
```

- [ ] **Step 5: 통과 확인**

Run: `$PY -m pytest tests/test_quat_resample.py -q`
Expected: 7 passed

- [ ] **Step 6: 커밋**

```bash
git add tools/motion_common.py tests/conftest.py tests/test_quat_resample.py
git commit -m "feat(retargeting): motion_common 쿼터니언·리샘플 유틸 + pytest 골격

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: `motion_common` MJCF FK · 이름 매핑 · 발 지지점 높이

**Files:**
- Modify: `tools/motion_common.py` (끝에 추가)
- Test: `tests/test_fk.py`

**Interfaces:**
- Produces:
  - `load_model(xml=MJCF_PATH) -> (model, data)`
  - `mjcf_joint_names(model) -> list[str]` (29, 자유관절 제외), `mjcf_body_names(model) -> list[str]` (34, world 제외)
  - `index_map(src_names, dst_names) -> np.ndarray[int]` (dst 순서로 src 인덱스; 없으면 `KeyError`)
  - `fk_traj(model, data, root_pos (T,3), root_quat_wxyz (T,4), dof (T,29)) -> (xpos (T,34,3), xquat (T,34,4))` (world 제외 바디, MJCF 순서)
  - `FootSupport` (`pts (K,3)`, `bodies (K,)`, `foot_ids (2,)`), `foot_support(model) -> FootSupport`
  - `foot_heights(model, data, support, root_pos, root_quat, dof) -> (T,2)` 발별 지지점 최저 z
  - `keyframe_pose(model) -> (root_pos (3,), root_quat (4,), dof (29,))` 'initial' 키프레임

- [ ] **Step 1: 실패하는 테스트**

```python
# tests/test_fk.py
import numpy as np
import pytest

import motion_common as mc


@pytest.fixture(scope="module")
def md():
    return mc.load_model()


def test_names_and_maps(md):
    model, _ = md
    jn, bn = mc.mjcf_joint_names(model), mc.mjcf_body_names(model)
    assert len(jn) == 29 and len(bn) == 34
    assert set(mc.POLICY_JOINT_NAMES) <= set(jn)
    assert set(mc.NPZ_BODY_NAMES) == set(bn)
    jm = mc.index_map(jn, mc.POLICY_JOINT_NAMES)
    assert [jn[i] for i in jm] == list(mc.POLICY_JOINT_NAMES)
    with pytest.raises(KeyError):
        mc.index_map(jn, ["Joint_Nope"])


def test_fk_keyframe_stands_on_ground(md):
    model, data = md
    rp, rq, dof = mc.keyframe_pose(model)
    xpos, xquat = mc.fk_traj(model, data, rp[None], rq[None], dof[None])
    assert xpos.shape == (1, 34, 3) and xquat.shape == (1, 34, 4)
    bn = mc.mjcf_body_names(model)
    assert np.allclose(xpos[0, bn.index("base_link")], rp)
    sup = mc.foot_support(model)
    h = mc.foot_heights(model, data, sup, rp[None], rq[None], dof[None])
    assert h.shape == (1, 2) and np.all(np.abs(h) < 0.02)      # 키프레임은 접지 자세


def test_foot_heights_follow_root_z(md):
    model, data = md
    rp, rq, dof = mc.keyframe_pose(model)
    sup = mc.foot_support(model)
    h0 = mc.foot_heights(model, data, sup, rp[None], rq[None], dof[None])
    h1 = mc.foot_heights(model, data, sup, (rp + [0, 0, 0.1])[None], rq[None], dof[None])
    assert np.allclose(h1 - h0, 0.1)
```

- [ ] **Step 2: 실패 확인**

Run: `$PY -m pytest tests/test_fk.py -q`
Expected: FAIL — `AttributeError: module 'motion_common' has no attribute 'load_model'`

- [ ] **Step 3: 구현 (motion_common.py 끝에 추가)**

```python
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
    pts: np.ndarray      # (K,3) 바디 로컬
    bodies: np.ndarray   # (K,) 바디 id
    foot_ids: np.ndarray # (2,) Link_Ankle_Roll_{Left,Right}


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
```

- [ ] **Step 4: 통과 확인**

Run: `$PY -m pytest tests -q`
Expected: 10 passed

- [ ] **Step 5: 커밋**

```bash
git add tools/motion_common.py tests/test_fk.py
git commit -m "feat(retargeting): motion_common MJCF FK·이름 매핑·발 지지점 높이

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: A 정규화 `teleop_pkl_to_gmr.py`

**Files:**
- Create: `tools/teleop_pkl_to_gmr.py`
- Test: `tests/test_teleop_pkl_to_gmr.py`

**Interfaces:**
- Consumes: `motion_common` (Task 1·2 전부)
- Produces: `normalize_teleop(d: dict, model, data, fps_dst=30.0) -> (out: dict, max_err_m: float)`; CLI `--pkl --out [--fps 30]`
  - `out` 키: `fps, root_pos (T,3), root_rot (T,4 xyzw), dof_pos (T,29), local_body_pos (T,34,3), link_body_list (34), record_meta`

- [ ] **Step 1: 실패하는 테스트**

```python
# tests/test_teleop_pkl_to_gmr.py
import pickle

import numpy as np
import pytest

import motion_common as mc
import teleop_pkl_to_gmr as tp


def make_teleop_chunk(model, data, n=186, fps_real=92.5, yaw_rate=0.5):
    """키프레임 자세로 루트만 등속 회전·이동하는 합성 청크 (xrobot_teleop_to_robot_w_hand 저장 스키마)."""
    rp0, rq0, dof0 = mc.keyframe_pose(model)
    t = np.arange(n) / fps_real
    root_pos = rp0[None] + np.stack([0.1 * t, np.zeros(n), np.zeros(n)], 1)
    root_rot = mc.quat_mul(mc.quat_from_yaw(yaw_rate * t), np.tile(rq0, (n, 1)))   # wxyz
    dof31 = np.concatenate([np.tile(dof0, (n, 1)), np.zeros((n, 2))], 1)
    xpos, _ = mc.fk_traj(model, data, root_pos, root_rot, dof31[:, :29])
    names = mc.mjcf_body_names(model)
    keybody = [b for b in names if b != "base_link"]                 # 텔레옵은 base_link 없이 33
    kb = xpos[:, [names.index(b) for b in keybody]]
    return {
        "fps": 30.0, "root_pos": root_pos, "root_rot": root_rot, "dof_pos": dof31,
        "keybody_pos_world": kb, "link_body_list": keybody, "local_body_pos": None,
        "record_meta": {"source": "xrobot_teleop_to_robot_w_hand", "num_frames": n,
                        "record_start_unix": 1000.0, "record_end_unix": 1000.0 + (n - 1) / fps_real,
                        "target_fps": 100.0, "saved_fps": 30.0},
    }


@pytest.fixture(scope="module")
def md():
    return mc.load_model()


def test_normalize_schema_and_timing(md):
    model, data = md
    d = make_teleop_chunk(model, data)
    out, err = tp.normalize_teleop(d, model, data)
    assert out["fps"] == 30.0 and out["dof_pos"].shape == (61, 29)
    assert out["root_rot"].shape == (61, 4) and out["local_body_pos"].shape == (61, 34, 3)
    assert list(out["link_body_list"]) == mc.mjcf_body_names(model)
    assert np.allclose(out["local_body_pos"][:, 0], 0)                 # base_link 는 루트
    assert err < 1e-3
    # xyzw: 마지막 프레임 yaw = 0.5 rad/s × 2 s
    q_wxyz = out["root_rot"][:, [3, 0, 1, 2]]
    assert np.isclose(mc.yaw_from_quat(q_wxyz)[-1], 1.0, atol=1e-3)
    assert np.isclose(out["record_meta"]["fps_real"], 92.5)


def test_normalize_rejects_non_teleop(md):
    model, data = md
    with pytest.raises(ValueError):
        tp.normalize_teleop({"record_meta": {"source": "other"}}, model, data)


def test_cli_roundtrip(md, tmp_path):
    model, data = md
    src = tmp_path / "chunk.pkl"
    with open(src, "wb") as f:
        pickle.dump(make_teleop_chunk(model, data), f)
    dst = tmp_path / "out.pkl"
    tp.main(["--pkl", str(src), "--out", str(dst)])
    with open(dst, "rb") as f:
        out = pickle.load(f)
    assert out["dof_pos"].shape == (61, 29) and out["record_meta"]["normalized_by"] == "teleop_pkl_to_gmr.py"
```

- [ ] **Step 2: 실패 확인**

Run: `$PY -m pytest tests/test_teleop_pkl_to_gmr.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'teleop_pkl_to_gmr'`

- [ ] **Step 3: 구현**

```python
#!/usr/bin/env python3
"""A. 텔레옵 녹화 청크 pkl → AMASS 스키마 pkl (정규화).

xrobot_teleop_to_robot_w_hand.py --save_pkl_* 청크는 dof 31(목 포함)·root_rot wxyz·fps 라벨(30)이며
프레임은 매 스텝 저장돼 실제 프레임률은 record_meta 로만 복원된다. 이를 AMASS 리타게팅 pkl 과
같은 스키마(dof 29, root_rot xyzw, 30 Hz, local_body_pos 34)로 바꿔 qc_scan/gmr_pkl_pub/
pkl_to_npz 가 구분 없이 먹게 한다.
    python tools/teleop_pkl_to_gmr.py --pkl ../sim_local/box_pickup.pkl --out teleop/box_pickup.pkl
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

import motion_common as mc

TELEOP_SOURCE = "xrobot_teleop_to_robot_w_hand"
NECK_DOF = 2


def normalize_teleop(d, model, data, fps_dst=30.0, src_path=""):
    meta = dict(d.get("record_meta") or {})
    if meta.get("source") != TELEOP_SOURCE:
        raise ValueError(f"텔레옵 청크가 아님: record_meta.source={meta.get('source')!r}")
    root_pos = np.asarray(d["root_pos"], dtype=np.float64)
    root_rot = mc.quat_continuous(np.asarray(d["root_rot"], dtype=np.float64))     # wxyz
    dof = np.asarray(d["dof_pos"], dtype=np.float64)
    n = len(root_pos)
    if dof.shape[1] != 29 + NECK_DOF:
        raise ValueError(f"dof_pos 열 수 {dof.shape[1]} ≠ {29 + NECK_DOF}")
    dof29 = dof[:, :29]
    span = float(meta["record_end_unix"]) - float(meta["record_start_unix"])
    fps_real = (n - 1) / span if (n > 1 and span > 0) else float(meta.get("target_fps", 100.0))

    # FK 라운드트립 (리샘플 전, 목 바디 제외): 관절 순서/루트 규약이 맞는지 증명
    names = mc.mjcf_body_names(model)
    xpos, _ = mc.fk_traj(model, data, root_pos, root_rot, dof29)
    max_err = 0.0
    kb = d.get("keybody_pos_world")
    if kb is not None:
        kb = np.asarray(kb, dtype=np.float64)
        for j, b in enumerate(d["link_body_list"]):
            if b.startswith("Link_Neck") or b not in names:
                continue
            max_err = max(max_err, float(np.abs(xpos[:, names.index(b)] - kb[:, j]).max()))

    t_src = np.arange(n) / fps_real
    t_dst = mc.resample_times(n, fps_real, fps_dst)
    rp = mc.linear_resample(root_pos, t_src, t_dst)
    rq = mc.slerp_resample(root_rot, t_src, t_dst)
    dq = mc.linear_resample(dof29, t_src, t_dst)
    xpos_r, _ = mc.fk_traj(model, data, rp, rq, dq)
    local = mc.quat_rotate_inverse(rq[:, None, :], xpos_r - rp[:, None, :])

    meta.update({"source_chunk": str(src_path), "fps_real": float(fps_real),
                 "normalized_by": "teleop_pkl_to_gmr.py", "roundtrip_max_err_m": max_err})
    out = {"fps": float(fps_dst), "root_pos": rp, "root_rot": rq[:, [1, 2, 3, 0]], "dof_pos": dq,
           "local_body_pos": local, "link_body_list": list(names), "record_meta": meta}
    return out, max_err


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--xml", default=str(mc.MJCF_PATH))
    args = ap.parse_args(argv)
    model, data = mc.load_model(args.xml)
    with open(args.pkl, "rb") as f:
        d = pickle.load(f)
    out, err = normalize_teleop(d, model, data, args.fps, args.pkl)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    n = len(out["root_pos"])
    print(f"{args.out}: {n} frames @ {args.fps:.0f} Hz ({(n - 1) / args.fps:.1f}s), "
          f"fps_real={out['record_meta']['fps_real']:.2f}, FK roundtrip max err={err * 1000:.2f} mm")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 통과 확인**

Run: `$PY -m pytest tests -q`
Expected: 13 passed

- [ ] **Step 5: 실데이터 실행 + QC 스캔**

```bash
$PY tools/teleop_pkl_to_gmr.py --pkl ../sim_local/box_pickup.pkl --out teleop/box_pickup.pkl
# 기대: 454 frames @ 30 Hz (15.1s), fps_real=92.52, FK roundtrip max err < 1.00 mm
$PY tools/qc_scan.py --src teleop --out teleop/qc_raw
cat teleop/qc_raw/clips.jsonl; cat teleop/qc_raw/segments.jsonl
```
Expected: 리젝 없음. `float`(>5 cm) 위반 프레임 비율과 skate 지표를 기록해 둔다 (정제 전 기준선).

- [ ] **Step 6: 커밋**

```bash
git add tools/teleop_pkl_to_gmr.py tests/test_teleop_pkl_to_gmr.py teleop/qc_raw/clips.jsonl teleop/qc_raw/segments.jsonl
git commit -m "feat(retargeting): 텔레옵 청크 pkl → AMASS 스키마 정규화 도구 + box_pickup 기준선 QC

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: B 정제 `clean_motion.py` — 지지발 판정 · 지면 정렬 · 루트 보정

**Files:**
- Create: `tools/clean_motion.py`
- Test: `tests/test_clean_motion.py`

**Interfaces:**
- Consumes: `motion_common` 전부
- Produces:
  - `foot_state(model, data, support, root_pos, root_quat, dof, fps) -> dict(h (T,2), xy (T,2,2), yaw (T,2), v (T,2))`
  - `stance_mask(h, v, h_max=0.03, v_max=0.25, k=5) -> (T,2) bool`
  - `ground_offset(h) -> float`
  - `skate_fix(root_pos, root_quat, foot_xy, foot_yaw, foot_h, stance) -> (root_pos', root_quat')` 누적 강체 변환
  - `clean(d, model, data, skate=True, h_max=0.03, v_max=0.25) -> (out: dict, report: dict)`
  - `stance_speed_stats(v, stance) -> dict(median, p90, max)`
  - CLI `--pkl --out [--no-skate-fix] [--h_max] [--v_max]` → out pkl + `<out stem>.json`

- [ ] **Step 1: 실패하는 테스트**

```python
# tests/test_clean_motion.py
import json
import pickle

import numpy as np
import pytest

import clean_motion as cm
import motion_common as mc


@pytest.fixture(scope="module")
def md():
    return mc.load_model()


def synth(model, data, n=90, fps=30.0, vx=0.2, yaw_rate=0.0, z_off=0.0):
    """키프레임(접지) 자세를 고정한 채 루트만 움직인다 → 두 발이 통째로 미끄러지는 합성 clip."""
    rp0, rq0, dof0 = mc.keyframe_pose(model)
    t = np.arange(n) / fps
    rp = rp0[None] + np.stack([vx * t, np.zeros(n), np.full(n, z_off)], 1)
    rq = mc.quat_mul(mc.quat_from_yaw(yaw_rate * t), np.tile(rq0, (n, 1)))
    dof = np.tile(dof0, (n, 1))
    xpos, _ = mc.fk_traj(model, data, rp, rq, dof)
    local = mc.quat_rotate_inverse(rq[:, None], xpos - rp[:, None])
    return {"fps": fps, "root_pos": rp, "root_rot": rq[:, [1, 2, 3, 0]], "dof_pos": dof,
            "local_body_pos": local, "link_body_list": mc.mjcf_body_names(model), "record_meta": {}}


def test_stance_mask_median_filter():
    h = np.zeros((10, 2)); v = np.zeros((10, 2))
    h[4, 0] = 0.2                                   # 1프레임 튐은 걸러진다
    m = cm.stance_mask(h, v, k=5)
    assert m.all()
    h[:, 1] = 0.2                                   # 오른발은 내내 공중
    assert not cm.stance_mask(h, v, k=5)[:, 1].any()


def test_ground_offset_and_translation_skate(md):
    model, data = md
    d = synth(model, data, vx=0.2, z_off=0.05)
    out, rep = cm.clean(d, model, data)
    assert abs(rep["z_offset"] - 0.05) < 0.005
    assert rep["stance_speed"]["before"]["median"] > 0.15
    assert rep["stance_speed"]["after"]["median"] < 0.01
    assert rep["foot_height"]["after"]["min"] > -0.005
    assert np.allclose(out["dof_pos"], d["dof_pos"])                   # 관절각 불변
    assert np.linalg.norm(out["root_pos"][-1, :2] - out["root_pos"][0, :2]) < 0.01   # 루트가 제자리


def test_yaw_skate_removed(md):
    model, data = md
    d = synth(model, data, vx=0.0, yaw_rate=0.5)
    out, rep = cm.clean(d, model, data)
    q = mc.quat_continuous(out["root_rot"][:, [3, 0, 1, 2]])
    yaw = np.unwrap(mc.yaw_from_quat(q))
    assert abs(yaw[-1] - yaw[0]) < 0.02                                  # 발이 붙었으니 몸도 안 돈다
    assert rep["stance_speed"]["after"]["median"] < 0.01


def test_no_skate_fix_keeps_sliding(md):
    model, data = md
    d = synth(model, data, vx=0.2)
    _, rep = cm.clean(d, model, data, skate=False)
    assert rep["stance_speed"]["after"]["median"] > 0.15


def test_cli_writes_report(md, tmp_path):
    model, data = md
    src = tmp_path / "s.pkl"
    with open(src, "wb") as f:
        pickle.dump(synth(model, data), f)
    out = tmp_path / "s.clean.pkl"
    cm.main(["--pkl", str(src), "--out", str(out)])
    rep = json.loads((tmp_path / "s.clean.json").read_text())
    assert "stance_speed" in rep and out.exists()
```

- [ ] **Step 2: 실패 확인**

Run: `$PY -m pytest tests/test_clean_motion.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'clean_motion'`

- [ ] **Step 3: 구현**

```python
#!/usr/bin/env python3
"""B. 모션 정제: 지면 정렬 + 지지발 잠금(루트 보정). 관절각은 건드리지 않는다.

텔레옵 리타게팅은 발이 4~5 cm 떠 있고 지지발이 0.05~0.35 m/s 로 미끄러진다(정책이 스텝을 못 내는
원인). 지면은 발 지지점(qc_scan 과 동일 정의) 최저 높이의 10퍼센타일로 맞추고, 지지 중인 발의
xy·yaw 드리프트를 매 프레임 루트의 누적 강체 변환(z축 회전+병진)으로 상쇄한다. 결과는
"지지발 중심 피벗". 비행 프레임은 직전 변환을 유지해 궤적이 끊기지 않는다.
    python tools/clean_motion.py --pkl teleop/box_pickup.pkl --out teleop/box_pickup.clean.pkl
    python tools/clean_motion.py ... --no-skate-fix     # 지면 정렬만 (sim A/B 기준선)
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

import motion_common as mc


def _central_diff(x, fps):
    v = np.zeros_like(x)
    if len(x) < 2:
        return v
    v[1:-1] = (x[2:] - x[:-2]) * fps / 2.0
    v[0] = (x[1] - x[0]) * fps
    v[-1] = (x[-1] - x[-2]) * fps
    return v


def foot_state(model, data, support, root_pos, root_quat, dof, fps):
    names = mc.mjcf_body_names(model)
    fidx = [names.index(n) for n in mc.FOOT_BODY_NAMES]
    xpos, xquat = mc.fk_traj(model, data, root_pos, root_quat, dof)
    xy = xpos[:, fidx, :2]
    yaw = np.stack([np.unwrap(mc.yaw_from_quat(mc.quat_continuous(xquat[:, i]))) for i in fidx], 1)
    h = mc.foot_heights(model, data, support, root_pos, root_quat, dof)
    v = np.linalg.norm(_central_diff(xy, fps), axis=-1)
    return {"h": h, "xy": xy, "yaw": yaw, "v": v}


def stance_mask(h, v, h_max=0.03, v_max=0.25, k=5):
    raw = ((h < h_max) & (v < v_max)).astype(np.int8)
    return median_filter(raw, size=(k, 1), mode="nearest") > 0


def ground_offset(h):
    return float(np.percentile(h.min(axis=1), 10))


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def skate_fix(root_pos, root_quat, foot_xy, foot_yaw, foot_h, stance):
    """누적 변환 (psi, t): p' = Rz(psi) p + t, q' = q_yaw(psi) ⊗ q. 지지발 드리프트를 매 프레임 상쇄."""
    T = len(root_pos)
    psi, tr = 0.0, np.zeros(3)
    locks = [None, None]                      # (xy_lock, yaw_lock) 보정된 world 기준
    rp_out, rq_out = np.empty_like(root_pos), np.empty_like(root_quat)
    for t in range(T):
        for f in range(2):
            if not stance[t, f]:
                locks[f] = None
        locked = [f for f in range(2) if stance[t, f] and locks[f] is not None]
        if locked:
            # 1) yaw: 잠금점 중심으로 -dyaw 회전
            cur_yaw = np.array([foot_yaw[t, f] + psi for f in locked])
            dyaw = float(np.mean([_wrap(cur_yaw[i] - locks[f][1]) for i, f in enumerate(locked)]))
            pivot = np.mean([locks[f][0] for f in locked], axis=0)
            psi -= dyaw
            tr[:2] = _rotz(-dyaw) @ (tr[:2] - pivot) + pivot
            # 2) xy: 잔여 드리프트 병진
            cur_xy = np.array([_rotz(psi) @ foot_xy[t, f] + tr[:2] for f in locked])
            tr[:2] -= np.mean([cur_xy[i] - locks[f][0] for i, f in enumerate(locked)], axis=0)
        st = [f for f in range(2) if stance[t, f]]
        if st:
            # 3) z: 지지발 바닥을 0 에
            tr[2] -= float(np.mean([foot_h[t, f] + tr[2] for f in st]))
        for f in st:
            if locks[f] is None:
                locks[f] = (_rotz(psi) @ foot_xy[t, f] + tr[:2], foot_yaw[t, f] + psi)
        rp_out[t] = np.concatenate([_rotz(psi) @ root_pos[t, :2] + tr[:2], [root_pos[t, 2] + tr[2]]])
        rq_out[t] = mc.quat_mul(mc.quat_from_yaw(psi), root_quat[t])
    return rp_out, rq_out


def stance_speed_stats(v, stance):
    s = v[stance] if stance.any() else np.zeros(1)
    return {"median": float(np.median(s)), "p90": float(np.percentile(s, 90)), "max": float(s.max())}


def _height_stats(h):
    return {"min": float(h.min()), "median": float(np.median(h)), "max": float(h.max())}


def _segments(mask):
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append([start, i]); start = None
    return out


def clean(d, model, data, skate=True, h_max=0.03, v_max=0.25):
    fps = float(d["fps"])
    rp = np.asarray(d["root_pos"], dtype=np.float64).copy()
    rq = mc.quat_continuous(np.asarray(d["root_rot"], dtype=np.float64)[:, [3, 0, 1, 2]])
    dof = np.asarray(d["dof_pos"], dtype=np.float64)
    support = mc.foot_support(model)

    before = foot_state(model, data, support, rp, rq, dof, fps)
    z_off = ground_offset(before["h"])
    rp[:, 2] -= z_off
    h = before["h"] - z_off
    stance = stance_mask(h, before["v"], h_max, v_max)
    if skate:
        rp, rq = skate_fix(rp, rq, before["xy"], before["yaw"], h, stance)
    after = foot_state(model, data, support, rp, rq, dof, fps)
    stance_after = stance_mask(after["h"], after["v"], h_max, v_max)

    xpos, _ = mc.fk_traj(model, data, rp, rq, dof)
    local = mc.quat_rotate_inverse(rq[:, None, :], xpos - rp[:, None, :])
    out = dict(d)
    out.update({"root_pos": rp, "root_rot": rq[:, [1, 2, 3, 0]], "local_body_pos": local,
                "record_meta": dict(d.get("record_meta") or {}, cleaned_by="clean_motion.py",
                                    skate_fix=bool(skate), z_offset=z_off)})
    path_len = lambda p: float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum())  # noqa: E731
    report = {
        "z_offset": z_off, "skate_fix": bool(skate), "h_max": h_max, "v_max": v_max,
        "stance_speed": {"before": stance_speed_stats(before["v"], stance),
                         "after": stance_speed_stats(after["v"], stance_after)},
        "foot_height": {"before": _height_stats(before["h"]), "after": _height_stats(after["h"])},
        "root_path_len": {"before": path_len(np.asarray(d["root_pos"])), "after": path_len(rp)},
        "stance_segments": {"left": _segments(stance_after[:, 0]), "right": _segments(stance_after[:, 1])},
        "frames": int(len(rp)), "fps": fps,
    }
    return out, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-skate-fix", dest="skate", action="store_false")
    ap.add_argument("--h_max", type=float, default=0.03)
    ap.add_argument("--v_max", type=float, default=0.25)
    ap.add_argument("--xml", default=str(mc.MJCF_PATH))
    args = ap.parse_args(argv)
    model, data = mc.load_model(args.xml)
    with open(args.pkl, "rb") as f:
        d = pickle.load(f)
    out, rep = clean(d, model, data, args.skate, args.h_max, args.v_max)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    rep_path = Path(args.out).with_suffix(".json")
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    ss = rep["stance_speed"]
    print(f"{args.out}: z_off={rep['z_offset']:+.3f} m, 지지발 속도 중앙값 {ss['before']['median']:.3f} → "
          f"{ss['after']['median']:.3f} m/s (p90 {ss['before']['p90']:.3f} → {ss['after']['p90']:.3f}), 리포트 {rep_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 통과 확인**

Run: `$PY -m pytest tests -q`
Expected: 18 passed

- [ ] **Step 5: 커밋**

```bash
git add tools/clean_motion.py tests/test_clean_motion.py
git commit -m "feat(retargeting): 모션 정제 도구 (지면 정렬 + 지지발 잠금 루트 보정)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: box_pickup 정제 실행 · QC · 기준 충족 확인

**Files:**
- Create: `teleop/box_pickup.clean.json`, `teleop/box_pickup.base.json` (리포트, 커밋), pkl 2개(미커밋)

- [ ] **Step 1: 정제본과 기준선 생성**

```bash
$PY tools/clean_motion.py --pkl teleop/box_pickup.pkl --out teleop/box_pickup.clean.pkl
$PY tools/clean_motion.py --pkl teleop/box_pickup.pkl --out teleop/box_pickup.base.pkl --no-skate-fix
$PY -c "
import json; r=json.load(open('teleop/box_pickup.clean.json'))
print('after median', r['stance_speed']['after']['median'], 'p90', r['stance_speed']['after']['p90'])
print('foot h after', r['foot_height']['after']); print('stance L', r['stance_segments']['left'][:8]); print('stance R', r['stance_segments']['right'][:8])"
```
Expected(스펙 §4): after median < 0.02 m/s, p90 < 0.15; foot_height.after.min > −0.02. 미달이면 `--h_max/--v_max` 를 조정하되(예: `--h_max 0.04`) 리포트에 값이 남으므로 최종 사용값을 아래 커밋 메시지에 적는다.

- [ ] **Step 2: QC 스캔**

```bash
mkdir -p teleop/qc_clean && cp teleop/box_pickup.clean.pkl teleop/qc_clean/ && $PY tools/qc_scan.py --src teleop/qc_clean --out teleop/qc_clean_out
cat teleop/qc_clean_out/clips.jsonl; cat teleop/qc_clean_out/segments.jsonl
```
Expected: 리젝 없음, float/pen 위반 0 또는 segment 가 전체 프레임의 ≥ 90 % 를 덮는다.

- [ ] **Step 3: 육안 확인 영상**

```bash
MUJOCO_GL=egl $PY tools/render_motion.py --robot_xml GMR/assets/robros_igris_c_v2/igris_c_v2.xml --motion teleop/box_pickup.clean.pkl --out videos/teleop/box_pickup_clean.mp4
```
프레임 몇 장을 뽑아 발이 바닥에 붙고 회전 구간에서 골반이 지지발 주위를 도는지 본다.

- [ ] **Step 4: 커밋**

```bash
git add teleop/box_pickup.clean.json teleop/box_pickup.base.json teleop/qc_clean_out/clips.jsonl teleop/qc_clean_out/segments.jsonl
git commit -m "data(retargeting): box_pickup 정제 리포트 + QC (지지발 속도 중앙값 X.XXX→Y.YYY m/s)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: C 변환기 `pkl_to_npz.py` — 단일 clip 변환 + `--check`

**Files:**
- Create: `tools/pkl_to_npz.py`
- Test: `tests/test_pkl_to_npz.py`

**Interfaces:**
- Consumes: `motion_common` 전부
- Produces:
  - `load_amass_pkl(path) -> dict(fps, root_pos, root_quat (wxyz 연속), dof (T,29))`
  - `resample_clip(clip, fps_dst=50.0, start=0, end=None) -> (root_pos, root_quat, dof)`
  - `build_arrays(model, data, root_pos, root_quat, dof, fps) -> dict` (NPZ 시계열 키 전부, float32)
  - `pack_clips(clips: list[tuple[str, dict, float]], sources: list[str]) -> dict` (`np.savez` 인자)
  - `check_npz(path) -> list[str]` (빈 리스트 = 통과)
  - `main(argv)`; CLI: `pkls... --out X.npz [--fps 50] [--check] [--check-only X.npz]`

- [ ] **Step 1: 실패하는 테스트**

```python
# tests/test_pkl_to_npz.py
import pickle
from pathlib import Path

import numpy as np
import pytest

import motion_common as mc
import pkl_to_npz as pn

SAMPLES = Path("/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/motion")


@pytest.fixture(scope="module")
def md():
    return mc.load_model()


def synth_pkl(model, data, path, n=61, fps=30.0):
    rp0, rq0, dof0 = mc.keyframe_pose(model)
    t = np.arange(n) / fps
    rp = rp0[None] + np.stack([0.1 * t, np.zeros(n), np.zeros(n)], 1)
    rq = mc.quat_mul(mc.quat_from_yaw(0.3 * t), np.tile(rq0, (n, 1)))
    dof = np.tile(dof0, (n, 1)); dof[:, 3] += 0.2 * np.sin(2 * np.pi * t)    # Joint_Hip_Pitch_Left
    with open(path, "wb") as f:
        pickle.dump({"fps": fps, "root_pos": rp, "root_rot": rq[:, [1, 2, 3, 0]], "dof_pos": dof,
                     "local_body_pos": np.zeros((n, 34, 3)), "link_body_list": mc.mjcf_body_names(model)}, f)
    return path


@pytest.mark.parametrize("name", ["recorded_arms.npz", "recorded_walk_2.npz", "right_arm_finger_sequence.npz"])
def test_check_passes_on_robros_samples(name):
    assert pn.check_npz(SAMPLES / name) == []


def test_single_clip_contract(md, tmp_path):
    model, data = md
    src = synth_pkl(model, data, tmp_path / "a.pkl")
    out = tmp_path / "a.npz"
    pn.main([str(src), "--out", str(out)])
    assert pn.check_npz(out) == []
    d = np.load(out, allow_pickle=False)
    T = d["joint_pos"].shape[0]
    assert float(d["fps"]) == 50.0 and T == 101                               # 2.0 s → 101 프레임
    assert d["joint_pos"].shape == (T, 23) and d["body_pos_w"].shape == (T, 34, 3)
    assert d["joint_pos"].dtype == np.float32 and d["clip_offsets"].dtype == np.int64
    assert d["joint_names"].tolist() == list(mc.POLICY_JOINT_NAMES)
    assert d["body_names"].tolist() == list(mc.NPZ_BODY_NAMES)
    assert str(d["local_frame_body_name"]) == "base_link"
    assert d["clip_offsets"].tolist() == [0, T] and d["clip_names"].tolist() == ["a"] and d["clip_weights"][0] == T
    # base 프레임 정의: pos_b = R_bᵀ(p − p_b), quat_b[base] = identity, quat 부호 연속
    b = 0
    R = mc.quat_to_mat(d["body_quat_w"][:, b].astype(np.float64))
    est = np.einsum("tji,tkj->tki", R, d["body_pos_w"] - d["body_pos_w"][:, b:b + 1])
    assert np.allclose(est, d["body_pos_b"], atol=1e-4)
    assert np.allclose(np.abs(d["body_quat_b"][:, b, 0]), 1, atol=1e-5)
    assert np.all((d["body_quat_w"][1:] * d["body_quat_w"][:-1]).sum(-1) > 0)
    # 속도: 중앙차분과 일치, 각속도 z ≈ 0.3 rad/s
    dt = 1 / 50.0
    fd = (d["body_pos_w"][2:, b] - d["body_pos_w"][:-2, b]) / (2 * dt)
    assert np.allclose(d["body_lin_vel_w"][1:-1, b], fd, atol=1e-3)
    assert np.allclose(d["body_ang_vel_w"][5:-5, b, 2], 0.3, atol=0.02)
    # 관절 매핑: Joint_Hip_Pitch_Left 는 정식 순서 11번
    jp = d["joint_pos"][:, 11]
    assert jp.max() - jp.min() > 0.3


def test_check_reports_errors(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, fps=np.float32(50.0), joint_pos=np.zeros((5, 23), np.float32))
    errs = pn.check_npz(bad)
    assert errs and any("body_pos_w" in e for e in errs)
```

- [ ] **Step 2: 실패 확인**

Run: `$PY -m pytest tests/test_pkl_to_npz.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'pkl_to_npz'`

- [ ] **Step 3: 구현**

```python
#!/usr/bin/env python3
"""C. AMASS 스키마 pkl(들) → 로브로스 학습 NPZ (robros_lab NpzMotionReferenceSource 계약).

계약은 igris_c_isaacsim_public/motion/recorded_arms.npz 에서 실측: 쿼터니언 wxyz, 50 Hz,
body_pos_b = R_baseᵀ(p − p_base), lin_vel_w ≈ 중앙차분, clip_weights = 프레임 수, 바디 34 = Isaac Lab 순서.
    python tools/pkl_to_npz.py teleop/box_pickup.clean.pkl --out npz/box_pickup_clean.npz --check
    python tools/pkl_to_npz.py --check-only npz/box_pickup_clean.npz
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

import motion_common as mc

REQUIRED = ("fps", "joint_pos", "joint_vel", "joint_names", "body_names", "body_pos_w", "body_quat_w",
            "body_lin_vel_w", "body_ang_vel_w", "body_pos_b", "body_quat_b", "body_lin_vel_b",
            "body_ang_vel_b", "local_frame_body_name", "clip_offsets", "clip_names", "clip_weights")
AUX = ("wrist_hand_joint_names", "wrist_hand_joint_pos", "wrist_hand_joint_vel")


def load_amass_pkl(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    rq = mc.quat_continuous(np.asarray(d["root_rot"], dtype=np.float64)[:, [3, 0, 1, 2]])
    return {"fps": float(d["fps"]), "root_pos": np.asarray(d["root_pos"], dtype=np.float64),
            "root_quat": rq, "dof": np.asarray(d["dof_pos"], dtype=np.float64)}


def resample_clip(clip, fps_dst=50.0, start=0, end=None):
    end = len(clip["root_pos"]) if end is None else end
    rp, rq, dof = clip["root_pos"][start:end], clip["root_quat"][start:end], clip["dof"][start:end]
    t_src = np.arange(len(rp)) / clip["fps"]
    t_dst = mc.resample_times(len(rp), clip["fps"], fps_dst)
    return mc.linear_resample(rp, t_src, t_dst), mc.slerp_resample(rq, t_src, t_dst), mc.linear_resample(dof, t_src, t_dst)


def _central_diff(x, dt):
    v = np.zeros_like(x)
    v[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    v[0] = (x[1] - x[0]) / dt
    v[-1] = (x[-1] - x[-2]) / dt
    return v


def build_arrays(model, data, root_pos, root_quat, dof, fps):
    dt = 1.0 / fps
    jmap = mc.index_map(mc.mjcf_joint_names(model), mc.POLICY_JOINT_NAMES)
    bmap = mc.index_map(mc.mjcf_body_names(model), mc.NPZ_BODY_NAMES)
    xpos, xquat = mc.fk_traj(model, data, root_pos, root_quat, dof)
    pos_w = xpos[:, bmap]
    quat_w = np.stack([mc.quat_continuous(xquat[:, i]) for i in bmap], axis=1)
    lin_w = _central_diff(pos_w, dt)
    ang_w = np.stack([mc.quat_angvel_world(quat_w[:, k], dt) for k in range(quat_w.shape[1])], axis=1)
    b = mc.NPZ_BODY_NAMES.index(mc.ANCHOR_BODY_NAME)
    qb, pb = quat_w[:, b:b + 1], pos_w[:, b:b + 1]
    quat_b = np.stack([mc.quat_continuous(q) for q in np.moveaxis(mc.quat_mul(mc.quat_conj(qb), quat_w), 1, 0)], axis=1)
    joint_pos = dof[:, jmap]
    f32 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    return {
        "joint_pos": f32(joint_pos), "joint_vel": f32(_central_diff(joint_pos, dt)),
        "body_pos_w": f32(pos_w), "body_quat_w": f32(quat_w), "body_lin_vel_w": f32(lin_w), "body_ang_vel_w": f32(ang_w),
        "body_pos_b": f32(mc.quat_rotate_inverse(qb, pos_w - pb)), "body_quat_b": f32(quat_b),
        "body_lin_vel_b": f32(mc.quat_rotate_inverse(qb, lin_w)), "body_ang_vel_b": f32(mc.quat_rotate_inverse(qb, ang_w)),
    }


def pack_clips(clips, sources, fps=50.0):
    """clips: [(name, arrays, weight_mult)]. 시계열은 프레임 축으로 이어 붙이고 오프셋을 기록한다."""
    keys = list(clips[0][1].keys())
    out = {k: np.concatenate([c[1][k] for c in clips], axis=0) for k in keys}
    lengths = [len(c[1]["joint_pos"]) for c in clips]
    out.update({
        "fps": np.float32(fps),
        "joint_names": np.array(mc.POLICY_JOINT_NAMES), "body_names": np.array(mc.NPZ_BODY_NAMES),
        "clip_offsets": np.array([0] + list(np.cumsum(lengths)), dtype=np.int64),
        "clip_names": np.array([c[0] for c in clips]),
        "clip_weights": np.array([n * c[2] for n, c in zip(lengths, clips)], dtype=np.float32),
        "local_frame_body_name": np.array(mc.ANCHOR_BODY_NAME),
        "source_motion_library": np.array(";".join(str(s) for s in sources)),
    })
    return out


def check_npz(path):
    errs = []
    try:
        d = np.load(path, allow_pickle=False)
    except Exception as e:  # noqa: BLE001
        return [f"load: {e}"]
    missing = [k for k in REQUIRED if k not in d.files]
    if missing:
        return [f"missing keys: {missing}"]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    if not np.isfinite(fps) or fps <= 0:
        errs.append(f"fps {fps}")
    T = d["joint_pos"].shape[0]
    series = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w",
              "body_pos_b", "body_quat_b", "body_lin_vel_b", "body_ang_vel_b"]
    for k in series:
        a = d[k]
        if a.shape[0] != T:
            errs.append(f"{k} frames {a.shape[0]} != {T}")
        if not np.isfinite(a).all():
            errs.append(f"{k} non-finite")
    J, B = len(d["joint_names"]), len(d["body_names"])
    for k in ("joint_pos", "joint_vel"):
        if d[k].ndim != 2 or d[k].shape[1] != J:
            errs.append(f"{k} shape {d[k].shape} vs joints {J}")
    for k, w in (("body_pos_w", 3), ("body_quat_w", 4), ("body_lin_vel_w", 3), ("body_ang_vel_w", 3),
                 ("body_pos_b", 3), ("body_quat_b", 4), ("body_lin_vel_b", 3), ("body_ang_vel_b", 3)):
        if d[k].ndim != 3 or d[k].shape[1:] != (B, w):
            errs.append(f"{k} shape {d[k].shape} vs (T,{B},{w})")
    anchor = str(np.asarray(d["local_frame_body_name"]).reshape(-1)[0])
    names = [str(n) for n in d["body_names"]]
    if anchor not in names:
        errs.append(f"anchor {anchor!r} not in body_names")
    elif d["body_quat_w"].ndim == 3 and d["body_quat_w"].shape[1] == B:
        n = np.linalg.norm(d["body_quat_w"][:, names.index(anchor)], axis=-1)
        if np.any(n <= np.finfo(np.float32).eps):
            errs.append("zero-norm anchor quaternion")
    if [str(n) for n in d["joint_names"]] != list(mc.POLICY_JOINT_NAMES):
        errs.append("joint_names != POLICY_JOINT_NAMES")
    off = d["clip_offsets"]
    if off[0] != 0 or off[-1] != T or np.any(np.diff(off) <= 0):
        errs.append(f"clip_offsets {off.tolist()} vs T={T}")
    if not (len(d["clip_names"]) == len(d["clip_weights"]) == len(off) - 1):
        errs.append("clip_names/clip_weights/clip_offsets length mismatch")
    have_aux = [k for k in AUX if k in d.files]
    if have_aux and len(have_aux) != len(AUX):
        errs.append(f"auxiliary keys partial: {have_aux}")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pkls", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--check", action="store_true", help="쓰고 나서 검증")
    ap.add_argument("--check-only", help="기존 NPZ 검증만")
    ap.add_argument("--xml", default=str(mc.MJCF_PATH))
    args = ap.parse_args(argv)
    if args.check_only:
        errs = check_npz(args.check_only)
        print("OK" if not errs else "\n".join(errs))
        return 0 if not errs else 1
    if not args.pkls or not args.out:
        ap.error("pkl 경로와 --out 이 필요하다")
    model, data = mc.load_model(args.xml)
    clips = []
    for p in args.pkls:
        rp, rq, dof = resample_clip(load_amass_pkl(p), args.fps)
        clips.append((Path(p).stem, build_arrays(model, data, rp, rq, dof, args.fps), 1.0))
    packed = pack_clips(clips, [str(Path(p).resolve()) for p in args.pkls], args.fps)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **packed)
    T = int(packed["clip_offsets"][-1])
    print(f"{args.out}: {len(clips)} clip(s), {T} frames @ {args.fps:.0f} Hz ({T / args.fps:.1f}s)")
    if args.check:
        errs = check_npz(args.out)
        print("check: OK" if not errs else "check FAILED:\n" + "\n".join(errs))
        return 0 if not errs else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: 통과 확인**

Run: `$PY -m pytest tests -q`
Expected: 23 passed

- [ ] **Step 5: 실데이터 변환**

```bash
$PY tools/pkl_to_npz.py teleop/box_pickup.clean.pkl --out npz/box_pickup_clean.npz --check
# 기대: 1 clip, 755 frames @ 50 Hz (15.1s), check: OK
```

- [ ] **Step 6: 커밋**

```bash
git add tools/pkl_to_npz.py tests/test_pkl_to_npz.py
git commit -m "feat(retargeting): AMASS pkl → 학습 NPZ 변환기 + 로더 계약 검증(--check)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: 다중 clip · segments · 가중 배율 · `--render`

**Files:**
- Modify: `tools/pkl_to_npz.py` (`main` 확장 + `render_npz` 추가)
- Test: `tests/test_pkl_to_npz.py` (테스트 추가)

**Interfaces:**
- Produces:
  - `iter_inputs(pkls, segments_path, segments_root, weights: dict[str, float]) -> list[tuple[name, path, start, end, mult]]`
  - `render_npz(npz_path, out_mp4, model, width=960, height=640, max_seconds=0.0)`
  - CLI 추가: `--segments <jsonl> --segments-root <dir> --weight <name>=<mult> (반복) --max-clips N --render <mp4>`

- [ ] **Step 1: 실패하는 테스트 (test_pkl_to_npz.py 에 추가)**

```python
def test_multi_clip_segments_and_weights(md, tmp_path):
    model, data = md
    a = synth_pkl(model, data, tmp_path / "a.pkl", n=61)
    b = synth_pkl(model, data, tmp_path / "b.pkl", n=91)
    seg = tmp_path / "segments.jsonl"
    seg.write_text('{"path": "b.pkl", "fps": 30.0, "segments": [[0, 31], [30, 91]]}\n')
    out = tmp_path / "m.npz"
    pn.main([str(a), "--segments", str(seg), "--segments-root", str(tmp_path), "--weight", "a=5",
             "--out", str(out), "--check"])
    d = np.load(out, allow_pickle=False)
    assert d["clip_names"].tolist() == ["a", "b_seg0", "b_seg1"]
    n_a, n_b0, n_b1 = 101, 51, 101                            # 2.0 s, 1.0 s, 2.0 s @ 50 Hz
    assert d["clip_offsets"].tolist() == [0, n_a, n_a + n_b0, n_a + n_b0 + n_b1]
    assert np.allclose(d["clip_weights"], [5 * n_a, n_b0, n_b1])
    assert ";" in str(d["source_motion_library"])


def test_render_writes_video(md, tmp_path):
    model, data = md
    src = synth_pkl(model, data, tmp_path / "a.pkl", n=31)
    out = tmp_path / "a.npz"
    pn.main([str(src), "--out", str(out), "--render", str(tmp_path / "a.mp4")])
    assert (tmp_path / "a.mp4").stat().st_size > 1000
```

- [ ] **Step 2: 실패 확인**

Run: `$PY -m pytest tests/test_pkl_to_npz.py -q`
Expected: 2 failed (`unrecognized arguments: --segments` / `--render`)

- [ ] **Step 3: 구현 — `pkl_to_npz.py` 에 추가하고 `main` 교체**

```python
import json  # 상단 import 에 추가
import os


def iter_inputs(pkls, segments_path=None, segments_root=None, weights=None):
    weights = weights or {}
    items = [(Path(p).stem, str(p), 0, None) for p in pkls]
    if segments_path:
        root = Path(segments_root) if segments_root else Path(segments_path).resolve().parents[1] / "retargeted"
        for line in Path(segments_path).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            stem = Path(rec["path"]).stem
            for i, (s, e) in enumerate(rec["segments"]):
                items.append((f"{stem}_seg{i}", str(root / rec["path"]), int(s), int(e)))
    return [(name, path, s, e, float(weights.get(name, weights.get(name.split("_seg")[0], 1.0))))
            for name, path, s, e in items]


def render_npz(npz_path, out_mp4, model, width=960, height=640, max_seconds=0.0):
    """NPZ 의 base_link 포즈 + joint_pos(23, 손목 0) 로 FK 렌더 → 관절 순서 매핑 육안 검증."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio.v2 as imageio
    import mujoco
    import render_motion
    d = np.load(npz_path, allow_pickle=False)
    scene = render_motion.build_scene_xml(str(mc.MJCF_PATH), width, height)
    tmp = _scene_to_tmp(scene)                          # 상대 meshdir 유지를 위해 원본 옆 임시 파일
    try:
        m = mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.remove(tmp)
    data = mujoco.MjData(m)
    jmap = mc.index_map(mc.mjcf_joint_names(m), mc.POLICY_JOINT_NAMES)
    b = [str(n) for n in d["body_names"]].index(mc.ANCHOR_BODY_NAME)
    fps = float(d["fps"])
    T = d["joint_pos"].shape[0]
    if max_seconds:
        T = min(T, int(max_seconds * fps))
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[0] = 1; opt.geomgroup[1] = 1
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 2.5, 135.0, -12.0
    renderer = mujoco.Renderer(m, height=height, width=width)
    with imageio.get_writer(out_mp4, fps=fps, macro_block_size=1) as w:
        for t in range(T):
            dof = np.zeros(29); dof[jmap] = d["joint_pos"][t]
            data.qpos[:3] = d["body_pos_w"][t, b]; data.qpos[3:7] = d["body_quat_w"][t, b]; data.qpos[7:] = dof
            mujoco.mj_forward(m, data)
            cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.85]
            renderer.update_scene(data, cam, opt)
            w.append_data(renderer.render())
    renderer.close()


def _scene_to_tmp(scene_xml):
    """render_motion.build_scene_xml 은 원본 옆 임시 파일로 써야 상대 meshdir 이 산다."""
    import tempfile
    holder = mc.MJCF_PATH.parent
    with tempfile.NamedTemporaryFile("w", suffix=".xml", dir=holder, delete=False) as fh:
        fh.write(scene_xml)
    return fh.name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pkls", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--segments", help="qc/segments.jsonl — 경로별 [start,end) 구간")
    ap.add_argument("--segments-root", help="segments 의 path 기준 디렉터리 (기본 retargeting/retargeted)")
    ap.add_argument("--weight", action="append", default=[], help="name=mult (clip 이름 또는 원본 stem)")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="쓰고 나서 검증")
    ap.add_argument("--check-only", help="기존 NPZ 검증만")
    ap.add_argument("--render", help="산출 NPZ 를 FK 렌더한 mp4 경로")
    ap.add_argument("--xml", default=str(mc.MJCF_PATH))
    args = ap.parse_args(argv)
    if args.check_only:
        errs = check_npz(args.check_only)
        print("OK" if not errs else "\n".join(errs))
        return 0 if not errs else 1
    weights = {k: float(v) for k, v in (w.split("=") for w in args.weight)}
    items = iter_inputs(args.pkls, args.segments, args.segments_root, weights)
    if args.max_clips:
        items = items[: args.max_clips]
    if not items or not args.out:
        ap.error("입력 pkl/segments 와 --out 이 필요하다")
    model, data = mc.load_model(args.xml)
    clips, cache = [], {}
    for name, path, s, e, mult in items:
        if path not in cache:
            cache[path] = load_amass_pkl(path)
        rp, rq, dof = resample_clip(cache[path], args.fps, s, e)
        clips.append((name, build_arrays(model, data, rp, rq, dof, args.fps), mult))
    packed = pack_clips(clips, sorted({str(Path(p).resolve()) for _, p, _, _, _ in items}), args.fps)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **packed)
    T = int(packed["clip_offsets"][-1])
    print(f"{args.out}: {len(clips)} clip(s), {T} frames @ {args.fps:.0f} Hz ({T / args.fps:.1f}s)")
    rc = 0
    if args.check:
        errs = check_npz(args.out)
        print("check: OK" if not errs else "check FAILED:\n" + "\n".join(errs))
        rc = 0 if not errs else 1
    if args.render:
        render_npz(args.out, args.render, model)
        print(f"render: {args.render}")
    return rc
```

- [ ] **Step 4: 통과 확인**

Run: `$PY -m pytest tests -q`
Expected: 25 passed

- [ ] **Step 5: 실데이터 — box_pickup 렌더 + AMASS 20 clip 다중 팩**

```bash
$PY tools/pkl_to_npz.py teleop/box_pickup.clean.pkl --out npz/box_pickup_clean.npz --check --render npz/box_pickup_clean.mp4
$PY tools/pkl_to_npz.py --segments qc/segments.jsonl --segments-root retargeted --max-clips 20 --out npz/amass_qc20.npz --check
ffmpeg -y -loglevel error -i npz/box_pickup_clean.mp4 -vf "select='eq(n,50)+eq(n,300)+eq(n,420)+eq(n,600)',scale=480:-1,tile=4x1" -frames:v 1 -update 1 npz/box_pickup_clean_sheet.png
```
Expected: 두 파일 모두 `check: OK`. 시트에서 팔·다리가 pkl 렌더(Task 5 Step 3)와 같은 자세면 관절 순서 매핑이 맞다(어긋나면 팔다리가 뒤틀려 보인다).

- [ ] **Step 6: 커밋**

```bash
git add tools/pkl_to_npz.py tests/test_pkl_to_npz.py
git commit -m "feat(retargeting): NPZ 변환기 다중 clip/segments/가중 배율 + --render

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 8: sim 재생 A/B — 정제본 vs 기준선을 현 정책으로 재생

**Files:**
- Create: `sim_local/tools/replay_metrics.py`
- Create: `sim_local/videos/box_pickup_clean.npz`, `sim_local/videos/box_pickup_base.npz` (녹화, 미커밋), 지표 출력은 README 에 기록

**Interfaces:**
- `replay_metrics.py --npz <state_recorder npz> --ref_pkl <AMASS pkl> --t0 <s>` → yaw 변화(sim/ref), 발 들림 이벤트(2 cm 이상) 수·최대 높이(GMR MJCF FK, 정책 29관절 = 시스템 순서 앞 29)

- [ ] **Step 1: 지표 스크립트 작성**

```python
#!/usr/bin/env python3
"""sim 재생 녹화(state_recorder.py npz)의 yaw 추종·발 들림 지표. 정제 전/후 A/B 용.

발 높이는 GMR MJCF FK 로 잰다(녹화 q 의 앞 29 = GMR 관절 순서). 시뮬 베이스 프레임과
GMR 루트 프레임은 높이 오프셋이 있으므로 절대 높이가 아니라 발별 최솟값 대비 들림만 본다.
    python tools/replay_metrics.py --npz videos/box_pickup_clean.npz --ref_pkl ../retargeting/teleop/box_pickup.clean.pkl --t0 2.6
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "retargeting" / "tools"))
import motion_common as mc  # noqa: E402


def yaw_span(q_wxyz):
    y = np.unwrap(mc.yaw_from_quat(mc.quat_continuous(q_wxyz)))
    return float(np.degrees(y[-1] - y[0])), float(np.degrees(y.max() - y.min()))


def lift_events(h, thresh=0.02):
    rel = h - h.min(axis=0)
    ev, mx = [], []
    for k in range(2):
        up = rel[:, k] > thresh
        n = int(np.sum(up[1:] & ~up[:-1]))
        ev.append(n); mx.append(float(rel[:, k].max()))
    return ev, mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--ref_pkl", required=True)
    ap.add_argument("--t0", type=float, required=True, help="녹화 기준 재생 시작 시각(s)")
    args = ap.parse_args()
    d = np.load(args.npz)
    t, base, q = d["t"], d["base"], d["q"]
    with open(args.ref_pkl, "rb") as f:
        ref = pickle.load(f)
    n_ref = len(ref["root_pos"]); dur = (n_ref - 1) / float(ref["fps"])
    m = (t >= args.t0) & (t <= args.t0 + dur)
    model, data = mc.load_model()
    sup = mc.foot_support(model)
    h = mc.foot_heights(model, data, sup, base[m, :3], base[m, 3:7], q[m, :29])
    ev, mx = lift_events(h)
    sim_span, sim_range = yaw_span(base[m, 3:7])
    ref_span, ref_range = yaw_span(np.asarray(ref["root_rot"])[:, [3, 0, 1, 2]])
    print(f"재생 구간 {t[m][0]:.1f}~{t[m][-1]:.1f}s ({m.sum()} 샘플)")
    print(f"yaw 변화  sim {sim_span:+.0f}° (범위 {sim_range:.0f}°)  |  ref {ref_span:+.0f}° (범위 {ref_range:.0f}°)  → 추종률 {sim_span / ref_span * 100 if abs(ref_span) > 1 else float('nan'):.0f}%")
    print(f"발 들림(>2cm) 이벤트 L/R = {ev[0]}/{ev[1]}, 최대 들림 L/R = {mx[0] * 100:.1f}/{mx[1] * 100:.1f} cm")
    print(f"base z 최소 {base[m, 2].min():.3f} m (낙상 판정 < 0.5)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 시뮬 스택 기동 (sim_local/README "텔레옵 녹화 pkl 재생" 절과 동일)**

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/sim_local
docker ps --filter name=igris-sim --format '{{.Status}}' | grep -q Up || ./up.sh
docker exec igris-sim bash -c 'rm -f /tmp/play.trigger /tmp/sim.log /tmp/policy.log /tmp/pub.log'
docker exec -d igris-sim bash -lc 'source /opt/ros/jazzy/setup.bash; source /igris/ws/install/setup.bash; cd /tmp; exec ros2 launch igris_c_controller simulation.launch.py config_file:=/robros/configs/robot.yaml > /tmp/sim.log 2>&1'
sleep 6
docker exec -d igris-sim bash -lc 'source /opt/ros/jazzy/setup.bash; source /igris/ws/install/setup.bash; source /igris/gmt_ws/install/setup.bash; export CYCLONEDDS_URI=file:///robros/configs/cyclonedds/cyclonedds_local.xml; N=$(nproc); exec taskset -c $((N-4))-$((N-1)) ros2 run igris_c_gmt_public igris_c_gmt_public_node --config /igris/sim_local/params_teleop_wristhold.yaml --namespace igris_c_001 > /tmp/policy.log 2>&1'
```

- [ ] **Step 3: 정제본 재생·녹화 (AMASS 경로 퍼블리셔, 첫 프레임 홀드 → bringup → 녹화 → 트리거)**

```bash
docker exec -d igris-sim bash -lc 'source /opt/ros/jazzy/setup.bash; export CYCLONEDDS_URI=file:///robros/configs/cyclonedds/cyclonedds_local.xml; exec python3 /igris/sim_local/tools/gmr_pkl_pub.py --pkl /igris/retargeting/teleop/box_pickup.clean.pkl --start_file /tmp/play.trigger --no-loop > /tmp/pub.log 2>&1'
sleep 5; ./bringup.sh
docker exec -d igris-sim bash -lc 'source /opt/ros/jazzy/setup.bash; source /igris/ws/install/setup.bash; export CYCLONEDDS_URI=file:///robros/configs/cyclonedds/cyclonedds_local.xml; exec python3 /igris/sim_local/tools/state_recorder.py --out /igris/sim_local/videos/box_pickup_clean.npz --duration 22 --rate 30 > /tmp/rec.log 2>&1'
sleep 3; docker exec igris-sim touch /tmp/play.trigger; sleep 26
docker exec igris-sim bash -c "grep -E '녹화 시작|트리거 감지|저장' /tmp/rec.log /tmp/pub.log | grep -v 'Failed to parse'"
# t0 = 트리거 감지 시각 − 녹화 시작 시각 (로그의 [초.나노초] 차이)
~/miniconda3/envs/gmr/bin/python tools/replay_metrics.py --npz videos/box_pickup_clean.npz --ref_pkl ../retargeting/teleop/box_pickup.clean.pkl --t0 <계산값>
```

- [ ] **Step 4: 기준선(지면 정렬만) 재생 — 퍼블리셔·녹화 파일만 바꿔 Step 3 반복**

퍼블리셔를 `pkill -INT -f "[g]mr_pkl_pub"` 로 끝낸 뒤 `--pkl /igris/retargeting/teleop/box_pickup.base.pkl`, 녹화 `--out .../box_pickup_base.npz` 로 Step 3 을 다시 실행한다(`rm -f /tmp/play.trigger` 먼저). 로봇이 이미 LOW 모드면 `bringup.sh` 는 생략하고 `./ctl.sh mode low` 상태를 유지한다(넘어졌으면 `./bringup.sh` 재실행).

- [ ] **Step 5: 정리 + 결과 기록**

```bash
docker exec igris-sim bash -c 'for pat in "[g]mr_pkl_pub" "[g]mt_public_node" "[i]gris_c_mujoco" "[i]gris_c_controller" "[s]imulation.launch"; do pids=$(ps -eo pid,cmd | grep -E "$pat" | awk "{print \$1}"); [ -n "$pids" ] && kill -INT $pids; done; sleep 3; rm -f /tmp/play.trigger'
```
`sim_local/README.md` 끝에 "정제 A/B (2026-08-25)" 절을 추가: 표(정제본/기준선 × yaw 추종률·발 들림 이벤트·최대 들림·base z 최소). 결론 한 줄(정제만으로 스텝 회전이 나오는지 여부 — ③의 데이터 가중치 근거).

- [ ] **Step 6: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/sim_local/tools/replay_metrics.py igris/sim_local/README.md
git commit -m "feat(sim_local): 재생 지표 스크립트 + box_pickup 정제 A/B 결과

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 9: 마무리 — 전체 테스트·문서·메모리

**Files:**
- Modify: `igris/retargeting/README.md` (없으면 생성, 파이프라인 사용법 10줄)
- Modify: 메모리 `retarget-qc-segments.md` 의 "남은 것: GMR pkl → robros_lab NPZ 변환기" 문구를 완료로 갱신

- [ ] **Step 1: 전체 테스트**

Run: `cd /home/rcv/workspace/Project_Humanoid/igris/retargeting && $PY -m pytest tests -q`
Expected: 25 passed

- [ ] **Step 2: README 작성**

```markdown
# retargeting — 모션 파이프라인

AMASS → GMR 리타게팅(`run_full_retarget.sh`, `retarget_shard.py`) · QC(`tools/qc_scan.py`) · 텔레옵 정규화/정제 · 학습 NPZ 변환.
설계: `../docs/superpowers/specs/2026-08-25-teleop-motion-to-training-npz-design.md`. 실행은 `conda activate gmr`.

    python tools/teleop_pkl_to_gmr.py --pkl ../sim_local/box_pickup.pkl --out teleop/box_pickup.pkl   # 텔레옵 청크 → AMASS 스키마
    python tools/clean_motion.py --pkl teleop/box_pickup.pkl --out teleop/box_pickup.clean.pkl        # 지면 정렬 + 지지발 잠금 (--no-skate-fix 기준선)
    python tools/qc_scan.py --src teleop/qc_clean --out teleop/qc_clean_out                            # QC 게이트
    python tools/pkl_to_npz.py teleop/box_pickup.clean.pkl --out npz/box_pickup_clean.npz --check --render npz/box_pickup_clean.mp4
    python tools/pkl_to_npz.py --segments qc/segments.jsonl --segments-root retargeted --weight box_pickup.clean=10 --out npz/mix.npz --check
    python -m pytest tests -q
```

- [ ] **Step 3: 메모리 갱신**

`~/.claude/projects/-home-rcv-workspace-Project-Humanoid/memory/retarget-qc-segments.md` 의 "남은 것: GMR pkl → robros_lab NPZ 변환기 …" 문단을 "완료(2026-08-25): `tools/pkl_to_npz.py` — 50 Hz 리샘플·slerp·중앙차분, `--segments`/`--weight`/`--check`/`--render`. 텔레옵 청크는 `teleop_pkl_to_gmr.py` → `clean_motion.py` 선행" 으로 바꾼다. `MEMORY.md` 의 해당 줄 요약도 맞춘다.

- [ ] **Step 4: 커밋**

```bash
git add igris/retargeting/README.md
git commit -m "docs(retargeting): 모션 파이프라인 README

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```
