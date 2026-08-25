# IGRIS-C 전신 트래킹 학습 env + 교사/학생 학습 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Isaac Lab 3.0 확장 `igris/igris_c_wbt/` 를 만들어 BeyondMimic 식 교사 PPO → 로브로스 배포 계약(1601/23/ONNX `obs`→`actions`) 학생 DAgger 증류 → ONNX → `sim_local` MuJoCo 재생 검증까지 돌리고, `box_pickup_clean.npz` 단일 clip 학습·증류 결과(ONNX + 영상)를 낸다.

**Architecture:** `motion/`(sim 비의존 torch: NPZ 다중 clip 로더·적응 샘플러·xyzw 쿼터니언) 위에 `tasks/tracking/mdp/`(MotionCommand·관측·LPF·보상·종료·이벤트) 와 `tracking_env_cfg.py`(관측 그룹 policy 130 / critic 256 / student 1601), `config/igris_c/`(env·PPO·증류 cfg, gym 등록), `utils/exporter.py`(학생 ONNX+메타데이터), `scripts/`(smoke/replay/train/play/export/tail_tb). 자산은 배포 USD(56 바디/51 관절) + 암시 PD 액추에이터(teleop cfg 복제).

**Tech Stack:** Isaac Lab 3.0.0 (`~/IsaacLab/isaaclab.sh -p`, isaaclab 6.1.5, PhysX), rsl-rl-lib 5.0.1, torch 2.10+cu128, tensordict, onnx 1.21, pytest 9(isaac python), numpy/scipy. 데이터 `igris/retargeting/npz/*.npz`(50 Hz, wxyz).

**Spec:** `igris/docs/superpowers/specs/2026-08-25-igris-c-wbt-training-design.md`

## Global Constraints

- 파이썬은 항상 `~/IsaacLab/isaaclab.sh -p`(이하 `$IL`). 콜드 스타트 20~40 s. sim 이 필요한 스크립트는 `--headless`.
- **쿼터니언: Isaac Lab 3.0 내부는 xyzw**, NPZ/C++ 계약은 wxyz. `motion/quat.py` 헬퍼는 전부 xyzw. NPZ 로드 시 1회 변환(`q[..., [1,2,3,0]]`).
- **`asset.data.*`, `sensor.data.*` 는 `ProxyArray` → 반드시 `.torch`.** 쓰기 API 는 키워드 전용 `*_index` (`write_root_pose_to_sim_index(root_pose=…, env_ids=…)`, `write_joint_position_to_sim_index(position=…)`, `write_joint_velocity_to_sim_index(velocity=…)`, `write_root_link_velocity_to_sim_index(root_velocity=…)`).
- 바디 상태는 **link 프레임**(`body_link_pos_w/quat_w/lin_vel_w/ang_vel_w`)을 쓴다(`body_lin_vel_w` 는 COM 별칭).
- 관절 23 정식 순서 `STUDENT_JOINT_NAMES`, 14 추적 바디 순서 `TRACK_BODY_NAMES`(스펙 §1), 액션 `scale=0.25, use_default_offset=True, preserve_order=True`, 정책 50 Hz(`sim.dt=0.005, decimation=4`).
- rsl_rl 5.0.1: 모델 cfg 는 `RslRlMLPModelCfg`(+`GaussianDistributionCfg`), `obs_groups` 필수, `handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))` 를 `to_dict()` 전에 호출. `MLPModel.forward(obs_tensordict, stochastic_output=False)`, `model.obs_normalizer`(EmpiricalNormalization: `_mean/_std/eps=1e-2` 또는 Identity), `model.mlp`.
- 로그 태그: `Train/mean_reward`, `Train/mean_episode_length`, `Loss/*`, `Episode_Reward/*`, `Episode_Termination/*`, `Metrics/motion/*`.
- `igris_c_isaacsim_public`, `igris_c_teleop` 무수정. 체크포인트(`logs/`)·ONNX(`exports/`)·mp4 는 커밋하지 않는다. 커밋 메시지 끝 `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.
- 학습은 `nohup setsid … &` 백그라운드, 진행은 `scripts/tail_tb.py` 로 확인. GPU 는 학습이 독점(동시에 sim_local 재생을 돌리지 않는다).

---

## 파일 구조

| 파일 | 책임 |
|---|---|
| `setup.py`, `igris_c_wbt/__init__.py` | 패키지·경로 상수 |
| `igris_c_wbt/assets/igris_c.py` | `IGRIS_C_WBT_CFG`, `STUDENT_JOINT_NAMES`, `TRACK_BODY_NAMES`, `ANCHOR_BODY_NAME`, `CONTACT_ALLOWED_REGEX` |
| `igris_c_wbt/motion/quat.py` | xyzw 쿼터니언 torch 헬퍼 + 6D 회전 표현(교사/학생 공식) |
| `igris_c_wbt/motion/npz_motion.py` | `MultiClipMotion` |
| `igris_c_wbt/motion/sampler.py` | `AdaptiveClipSampler` |
| `igris_c_wbt/tasks/tracking/mdp/commands.py` | `MotionCommand`, `MotionCommandCfg` |
| `igris_c_wbt/tasks/tracking/mdp/observations.py` | 교사·학생 관측 함수 |
| `igris_c_wbt/tasks/tracking/mdp/filters.py` | 1차 LPF 관측 항(클래스) |
| `igris_c_wbt/tasks/tracking/mdp/{rewards,terminations,events}.py` | BeyondMimic 이식 |
| `igris_c_wbt/tasks/tracking/tracking_env_cfg.py` | `TrackingEnvCfg` |
| `igris_c_wbt/tasks/tracking/config/igris_c/{__init__,flat_env_cfg}.py`, `agents/{rsl_rl_ppo_cfg,rsl_rl_distillation_cfg}.py` | env·에이전트 cfg, gym 등록 |
| `igris_c_wbt/utils/exporter.py` | 학생 ONNX + 메타데이터 |
| `scripts/{smoke_env,replay_npz,train,play,export_student,tail_tb}.py` | 실행 |
| `tests/{test_quat,test_npz_motion,test_sampler,test_exporter}.py` | sim 비의존 pytest |

---

### Task 1: 패키지 골격 · 자산 cfg · 설치

**Files:**
- Create: `igris/igris_c_wbt/setup.py`, `igris_c_wbt/__init__.py`, `igris_c_wbt/assets/__init__.py`, `igris_c_wbt/assets/igris_c.py`, `igris_c_wbt/motion/__init__.py`, `igris_c_wbt/tasks/__init__.py`, `igris_c_wbt/tasks/tracking/__init__.py`, `igris_c_wbt/tasks/tracking/mdp/__init__.py`, `igris_c_wbt/tasks/tracking/config/__init__.py`, `igris_c_wbt/tasks/tracking/config/igris_c/agents/__init__.py`, `igris_c_wbt/utils/__init__.py`, `tests/conftest.py`, `.gitignore`

**Interfaces:**
- Produces: `igris_c_wbt.assets.igris_c.{IGRIS_C_USD, STUDENT_JOINT_NAMES, TRACK_BODY_NAMES, ANCHOR_BODY_NAME, CONTACT_ALLOWED_REGEX, IGRIS_C_WBT_ACTUATORS, IGRIS_C_WBT_CFG}`; `igris_c_wbt.{PKG_ROOT, REPO_ROOT, EXPORT_DIR, LOG_ROOT}`

- [ ] **Step 1: 골격 파일**

```bash
mkdir -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt && cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt
mkdir -p igris_c_wbt/assets igris_c_wbt/motion igris_c_wbt/tasks/tracking/mdp igris_c_wbt/tasks/tracking/config/igris_c/agents igris_c_wbt/utils scripts tests exports logs
cat > setup.py <<'EOF'
from setuptools import find_packages, setup

setup(
    name="igris_c_wbt",
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    description="IGRIS-C whole-body motion tracking: teacher PPO + student distillation (Isaac Lab 3.0)",
)
EOF
cat > igris_c_wbt/__init__.py <<'EOF'
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
EXT_ROOT = PKG_ROOT.parent                       # igris/igris_c_wbt
REPO_ROOT = EXT_ROOT.parents[1]                  # Project_Humanoid
EXPORT_DIR = EXT_ROOT / "exports"
LOG_ROOT = EXT_ROOT / "logs" / "rsl_rl"
EOF
for d in igris_c_wbt/assets igris_c_wbt/motion igris_c_wbt/tasks/tracking igris_c_wbt/tasks/tracking/mdp igris_c_wbt/tasks/tracking/config igris_c_wbt/tasks/tracking/config/igris_c/agents igris_c_wbt/utils; do : > $d/__init__.py; done
cat > igris_c_wbt/tasks/__init__.py <<'EOF'
"""gym 태스크 등록: config 패키지를 import 하면 gym.register 가 실행된다."""
from .tracking.config.igris_c import *  # noqa: F401,F403
EOF
cat > .gitignore <<'EOF'
logs/
exports/
*.mp4
__pycache__/
*.egg-info/
EOF
cat > tests/conftest.py <<'EOF'
"""sim 비의존 테스트. 실행: ~/IsaacLab/isaaclab.sh -p -m pytest tests -q"""
import sys
from pathlib import Path

EXT = Path(__file__).resolve().parents[1]
if str(EXT) not in sys.path:
    sys.path.insert(0, str(EXT))
EOF
```

- [ ] **Step 2: 자산 cfg (`igris_c_teleop/igris_c_teleop/assets/igris_c.py` 의 액추에이터·init_state 복제, `activate_contact_sensors=True`)**

```python
# igris_c_wbt/assets/igris_c.py
"""IGRIS-C 배포 자산(wrist_hand_independent USD) + 암시 PD 액추에이터 (MVP).

액추에이터 게인은 igris_c_teleop/assets/igris_c.py 와 동일(= robros_lab IGRISC_EXPLICIT_ACTUATOR 의
stiffness/damping/armature/limit, 지연·슬랙·점성마찰 제외). 로브로스 배포 모델은 DelayedDCMotorWithSlack
으로 학습됐으므로 실기 전에는 별도 포팅이 필요하다(스펙 §2 범위 밖).
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

IGRIS_C_USD = (
    "/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab/robros_lab/assets/robots/"
    "robros/igris_c/from_urdf/usd/extras/wrist_hand_independent/igris_c.usd"
)

# 학생 정책 관절 23 정식 순서 (robros_lab student_contract.py / student_130.onnx joint_names)
STUDENT_JOINT_NAMES = (
    "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Pitch_Right", "Joint_Waist_Yaw",
    "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Roll_Right", "Joint_Waist_Roll",
    "Joint_Shoulder_Yaw_Left", "Joint_Shoulder_Yaw_Right", "Joint_Waist_Pitch",
    "Joint_Elbow_Pitch_Left", "Joint_Elbow_Pitch_Right",
    "Joint_Hip_Pitch_Left", "Joint_Hip_Pitch_Right", "Joint_Hip_Roll_Left", "Joint_Hip_Roll_Right",
    "Joint_Hip_Yaw_Left", "Joint_Hip_Yaw_Right", "Joint_Knee_Pitch_Left", "Joint_Knee_Pitch_Right",
    "Joint_Ankle_Pitch_Left", "Joint_Ankle_Pitch_Right", "Joint_Ankle_Roll_Left", "Joint_Ankle_Roll_Right",
)
# 추적 바디 14 (C++ kMotionBodyNames / ONNX resolved_body_names 순서). [0] 은 articulation root = 앵커.
TRACK_BODY_NAMES = (
    "base_link", "Left_Hand", "Right_Hand",
    "Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right",
    "Link_Elbow_Pitch_Left", "Link_Elbow_Pitch_Right",
    "Link_Shoulder_Pitch_Left", "Link_Shoulder_Pitch_Right",
    "Link_Knee_Pitch_Left", "Link_Knee_Pitch_Right",
    "Link_Hip_Pitch_Left", "Link_Hip_Pitch_Right",
    "Link_Neck_Pitch",
)
BODY_NAME_PATTERNS = (".*base_link.*", ".*Hand.*", ".*Ankle_Roll.*", ".*Elbow.*",
                      ".*Shoulder_Pitch.*", ".*Knee.*", ".*Hip_Pitch.*", ".*Neck_Pitch.*")
ANCHOR_BODY_NAME = "base_link"
# 접촉 허용 바디(발·손·손가락) 외 전부 undesired: 부정 전방탐색 정규식
CONTACT_ALLOWED_REGEX = r"^(?!Link_Ankle_Roll_(Left|Right)$)(?!(Left|Right)_Hand$)(?![lr]_(thumb|index|middle|ring|little)_).+$"
EE_BODY_NAMES = ("Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right", "Left_Hand", "Right_Hand")

IGRIS_C_WBT_ACTUATORS = {
    "hip_knee": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Pitch.*", ".*Knee.*"],
        stiffness=118.435253, damping=15.079645,
        armature={".*Hip_Pitch.*": 0.3, ".*Knee.*": 0.18},
        effort_limit_sim=150.0, velocity_limit_sim=10.4720,
    ),
    "hip_roll": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Roll.*"],
        stiffness=122.136354, damping=10.367256, armature=0.06,
        effort_limit_sim=120.0, velocity_limit_sim=13.2994,
    ),
    "yaw_shoulder_elbow": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Yaw.*", ".*Waist_Yaw.*", ".*_Shoulder_.*", ".*_Elbow_.*"],
        stiffness=121.514570, damping=6.077864, armature=0.02,
        effort_limit_sim=60.0, velocity_limit_sim=16.0221,
    ),
    "pla": ImplicitActuatorCfg(
        joint_names_expr=[".*Ankle.*", ".*Waist_Roll.*", ".*Waist_Pitch.*"],
        stiffness={".*Waist_Roll.*": 660.634418, ".*Waist_Pitch.*": 230.579719,
                   ".*Ankle_Pitch.*": 93.373568, ".*Ankle_Roll.*": 77.634366},
        damping={".*Waist_Roll.*": 34.67, ".*Waist_Pitch.*": 12.10,
                 ".*Ankle_Pitch.*": 14.863025, ".*Ankle_Roll.*": 12.355893},
        armature={".*Waist_Roll.*": 0.114, ".*Waist_Pitch.*": 0.047,
                  ".*Ankle_Pitch.*": 0.14, ".*Ankle_Roll.*": 0.12},
        effort_limit_sim={".*Waist_Roll.*": 217.0253, ".*Waist_Pitch.*": 120.0,
                          ".*Ankle_Pitch.*": 163.1163, ".*Ankle_Roll.*": 148.7251},
        velocity_limit_sim={".*Waist_Roll.*": 8.6608, ".*Waist_Pitch.*": 15.6655,
                            ".*Ankle_Pitch.*": 18.1383, ".*Ankle_Roll.*": 19.8934},
    ),
    # 손목·손가락: USD 저작 드라이브 게인 사용(액션 없음 → default 유지)
    "wrist": ImplicitActuatorCfg(joint_names_expr=["Joint_Wrist_.*"], stiffness=None, damping=None),
    "hands": ImplicitActuatorCfg(joint_names_expr=["[lr]_[0-9]+_joint_.*"], stiffness=None, damping=None),
}

IGRIS_C_WBT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=IGRIS_C_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, retain_accelerations=False, linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.961),
        joint_pos={
            ".*Hip_Pitch.*": -0.2, ".*Hip_Roll.*": 0.0, ".*Hip_Yaw.*": 0.0, ".*Knee_Pitch.*": 0.3,
            ".*Ankle_Pitch.*": -0.1, ".*Ankle_Roll.*": 0.0, ".*Waist.*": 0.0,
            "Joint_Shoulder_Pitch_.*": 0.13, "Joint_Shoulder_Roll_Left": 0.13, "Joint_Shoulder_Roll_Right": -0.13,
            "Joint_Shoulder_Yaw_.*": 0.0, "Joint_Elbow_Pitch_.*": -0.3,
            "Joint_Wrist_Yaw_.*": 0.0, "Joint_Wrist_Pitch_.*": 0.0,
            "Joint_Wrist_Roll_Left": 0.523598776, "Joint_Wrist_Roll_Right": -0.523598776,
            "[lr]_[0-9]+_joint_.*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators=IGRIS_C_WBT_ACTUATORS,
    soft_joint_pos_limit_factor=0.98,
)
```

- [ ] **Step 3: 설치·import 확인**

```bash
cd ~/IsaacLab && ./isaaclab.sh -p -m pip install -q -e /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt
./isaaclab.sh -p -c "import igris_c_wbt; from igris_c_wbt.assets.igris_c import IGRIS_C_WBT_CFG, STUDENT_JOINT_NAMES, TRACK_BODY_NAMES; print(igris_c_wbt.EXT_ROOT, len(STUDENT_JOINT_NAMES), len(TRACK_BODY_NAMES), IGRIS_C_WBT_CFG.spawn.activate_contact_sensors)"
```
Expected: `.../igris/igris_c_wbt 23 14 True` (isaaclab import 는 app 없이도 cfg 모듈까지는 로드된다 — 실패하면 import 를 함수 안으로 지연시킨다).

- [ ] **Step 4: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt && git commit -m "feat(wbt): igris_c_wbt 패키지 골격 + 배포 자산 cfg (암시 PD)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: `motion/quat.py` — xyzw 쿼터니언 헬퍼 + 6D 회전 표현 (TDD)

**Files:**
- Create: `igris_c_wbt/motion/quat.py`
- Test: `tests/test_quat.py`

**Interfaces:**
- Produces (torch, xyzw, 임의 배치 `...`): `quat_conj`, `quat_inv`, `quat_mul(a,b)`(브로드캐스트), `quat_apply(q,v)`, `quat_apply_inverse(q,v)`, `yaw_quat(q)`, `matrix_from_quat(q)->(...,3,3)`, `quat_from_euler_xyz(r,p,y)`, `wxyz_to_xyzw`, `xyzw_to_wxyz`, `rot6d(R)->(...,6)` = `[R00,R01,R10,R11,R20,R21]`, `relative_ori_6d(q_a,q_b)` = `rot6d(R(q_a⁻¹⊗q_b))`, `anchor_ori_yawfree_6d(q_ref,q_rob)`(로브로스/C++ `MotionRootState`)

- [ ] **Step 1: 실패하는 테스트**

```python
# tests/test_quat.py
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as R

from igris_c_wbt.motion import quat as Q


def rand_xyzw(n, seed):
    return torch.tensor(R.random(n, random_state=seed).as_quat(), dtype=torch.float64)   # scipy = xyzw


def test_mul_apply_match_scipy():
    a, b = rand_xyzw(6, 1), rand_xyzw(6, 2)
    v = torch.tensor(np.random.default_rng(0).normal(size=(6, 3)))
    exp = (R.from_quat(a.numpy()) * R.from_quat(b.numpy())).as_quat()
    got = Q.quat_mul(a, b).numpy()
    assert np.allclose(np.abs((got * exp).sum(1)), 1, atol=1e-9)
    assert np.allclose(Q.quat_apply(a, v).numpy(), R.from_quat(a.numpy()).apply(v.numpy()), atol=1e-9)
    assert np.allclose(Q.quat_apply_inverse(a, v).numpy(), R.from_quat(a.numpy()).inv().apply(v.numpy()), atol=1e-9)
    assert np.allclose(Q.quat_apply(a[:, None].expand(6, 3, 4), v[:, None].expand(6, 3, 3)).numpy()[:, 0],
                       R.from_quat(a.numpy()).apply(v.numpy()), atol=1e-9)      # 배치 (N,B,·)


def test_yaw_and_matrix():
    q = rand_xyzw(5, 3)
    yaw = R.from_quat(q.numpy()).as_euler("ZYX")[:, 0]
    yq = Q.yaw_quat(q).numpy()
    assert np.allclose(R.from_quat(yq).as_euler("ZYX")[:, 0], yaw, atol=1e-9)
    assert np.allclose(Q.matrix_from_quat(q).numpy(), R.from_quat(q.numpy()).as_matrix(), atol=1e-9)
    r, p, y = torch.tensor([0.1, -0.2]), torch.tensor([0.3, 0.0]), torch.tensor([-1.0, 2.0])
    exp = R.from_euler("xyz", np.stack([r, p, y], 1)).as_quat()
    got = Q.quat_from_euler_xyz(r, p, y).numpy()
    assert np.allclose(np.abs((got * exp).sum(1)), 1, atol=1e-9)


def test_convert_roundtrip():
    q = rand_xyzw(4, 4)
    assert torch.allclose(Q.wxyz_to_xyzw(Q.xyzw_to_wxyz(q)), q)
    assert torch.allclose(Q.xyzw_to_wxyz(q)[:, 0], q[:, 3])


def test_rot6d_order_and_relative():
    q = rand_xyzw(3, 5)
    Rm = Q.matrix_from_quat(q)
    six = Q.rot6d(Rm)
    assert torch.allclose(six, torch.stack([Rm[:, 0, 0], Rm[:, 0, 1], Rm[:, 1, 0], Rm[:, 1, 1], Rm[:, 2, 0], Rm[:, 2, 1]], 1))
    a, b = rand_xyzw(3, 6), rand_xyzw(3, 7)
    rel = (R.from_quat(a.numpy()).inv() * R.from_quat(b.numpy())).as_matrix()
    assert np.allclose(Q.relative_ori_6d(a, b).numpy(), rel[:, :, :2].reshape(3, 6), atol=1e-9)


def test_anchor_ori_yawfree_matches_vendor_formula():
    """로브로스 reference_observations.motion_anchor_ori_b (wxyz, Isaac Lab 2.x) 를 scipy 로 재구현해 비교."""
    q_ref, q_rob = rand_xyzw(100, 8), rand_xyzw(100, 9)

    def no_yaw(q):                                   # yaw_quat(q)^-1 * q
        yaw = R.from_quat(q).as_euler("ZYX")[:, 0]
        return R.from_euler("z", yaw).inv() * R.from_quat(q)
    rel = no_yaw(q_rob.numpy()).inv() * no_yaw(q_ref.numpy())
    exp = rel.as_matrix()[:, :, :2].reshape(100, 6)
    got = Q.anchor_ori_yawfree_6d(q_ref, q_rob).numpy()
    assert np.allclose(got, exp, atol=1e-7)
    # 같은 자세면 항등: [1,0,0,1,0,0]
    same = Q.anchor_ori_yawfree_6d(q_ref, q_ref)
    assert torch.allclose(same, torch.tensor([1.0, 0, 0, 1, 0, 0], dtype=same.dtype).expand(100, 6), atol=1e-9)
    # yaw 만 다르면 항등
    yawed = Q.quat_mul(Q.quat_from_euler_xyz(torch.zeros(100), torch.zeros(100), torch.rand(100) * 6 - 3), q_ref)
    assert torch.allclose(Q.anchor_ori_yawfree_6d(q_ref, yawed), same, atol=1e-7)
```

- [ ] **Step 2: 실패 확인**

Run: `cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt && ~/IsaacLab/isaaclab.sh -p -m pytest tests/test_quat.py -q`
Expected: FAIL — `ImportError: cannot import name 'quat'`

- [ ] **Step 3: 구현**

```python
# igris_c_wbt/motion/quat.py
"""xyzw 쿼터니언 torch 헬퍼 (Isaac Lab 3.0 규약). sim 비의존 — 테스트·NPZ 파생·관측 공식이 공유한다."""
from __future__ import annotations

import torch


def quat_conj(q):
    return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)


def quat_inv(q):
    return quat_conj(q) / (q * q).sum(-1, keepdim=True).clamp_min(1e-12)


def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dim=-1)


def quat_apply(q, v):
    xyz, w = q[..., :3], q[..., 3:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def quat_apply_inverse(q, v):
    return quat_apply(quat_conj(q), v)


def yaw_quat(q):
    x, y, z, w = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zeros = torch.zeros_like(yaw)
    return torch.stack([zeros, zeros, torch.sin(yaw / 2), torch.cos(yaw / 2)], dim=-1)


def matrix_from_quat(q):
    x, y, z, w = q.unbind(-1)
    two = 2.0 / (q * q).sum(-1)
    return torch.stack([
        torch.stack([1 - two * (y * y + z * z), two * (x * y - z * w), two * (x * z + y * w)], -1),
        torch.stack([two * (x * y + z * w), 1 - two * (x * x + z * z), two * (y * z - x * w)], -1),
        torch.stack([two * (x * z - y * w), two * (y * z + x * w), 1 - two * (x * x + y * y)], -1),
    ], dim=-2)


def quat_from_euler_xyz(roll, pitch, yaw):
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return torch.stack([qx, qy, qz, qw], dim=-1)


def wxyz_to_xyzw(q):
    return q[..., [1, 2, 3, 0]]


def xyzw_to_wxyz(q):
    return q[..., [3, 0, 1, 2]]


def rot6d(rot_mat):
    """회전행렬의 첫 두 열, 행 우선 → [R00,R01,R10,R11,R20,R21] (BeyondMimic·로브로스·C++ MotionRootState 동일)."""
    return rot_mat[..., :, :2].reshape(*rot_mat.shape[:-2], 6)


def relative_ori_6d(q_a, q_b):
    """b 를 a 프레임에서 본 상대 회전(q_a⁻¹ ⊗ q_b)의 6D — 교사 motion_anchor_ori_b / robot_body_ori_b."""
    return rot6d(matrix_from_quat(quat_mul(quat_inv(q_a), q_b)))


def anchor_ori_yawfree_6d(q_ref, q_rob):
    """로브로스 motion_anchor_ori_b == C++ MotionRootState: 양쪽 yaw 를 제거한 뒤 로봇 기준 레퍼런스 상대 회전 6D."""
    ref_local = quat_mul(quat_inv(yaw_quat(q_ref)), q_ref)
    rob_local = quat_mul(quat_inv(yaw_quat(q_rob)), q_rob)
    return rot6d(matrix_from_quat(quat_mul(quat_inv(rob_local), ref_local)))
```

- [ ] **Step 4: 통과 확인**

Run: `~/IsaacLab/isaaclab.sh -p -m pytest tests/test_quat.py -q`
Expected: 5 passed

- [ ] **Step 5: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/igris_c_wbt/motion/quat.py igris/igris_c_wbt/tests/test_quat.py && git commit -m "feat(wbt): xyzw 쿼터니언 헬퍼 + 6D 회전 표현 (교사/학생 관측 공식)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: `motion/npz_motion.py` — 다중 clip NPZ 로더 (TDD, 실데이터)

**Files:**
- Create: `igris_c_wbt/motion/npz_motion.py`
- Test: `tests/test_npz_motion.py`

**Interfaces:**
- Produces: `MultiClipMotion(npz_path, robot_joint_names, robot_body_names, track_body_names, anchor_body_name="base_link", device="cpu", expected_fps=50.0)` with attrs `fps, num_frames, joint_ids (23,) long, body_ids (14,) long, anchor_idx int, joint_pos/joint_vel (T,23), body_pos_w/body_lin_vel_w/body_ang_vel_w (T,14,3), body_quat_w (T,14,4) xyzw, body_pos_b (T,14,3), anchor_lin_vel_b/anchor_ang_vel_b (T,3), clip_offsets (K+1,) long, clip_weights (K,) float(합 1), clip_of_frame (T,) long, clip_end (T,) long, clip_names list[str]`

- [ ] **Step 1: 실패하는 테스트**

```python
# tests/test_npz_motion.py
import numpy as np
import pytest
import torch

from igris_c_wbt.assets.igris_c import STUDENT_JOINT_NAMES, TRACK_BODY_NAMES
from igris_c_wbt.motion import quat as Q
from igris_c_wbt.motion.npz_motion import MultiClipMotion

NPZ = "/home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz"
NPZ20 = "/home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/amass_qc20.npz"


def robot_names():
    d = np.load(NPZ, allow_pickle=False)
    joints = [str(x) for x in d["joint_names"]][::-1] + ["Joint_Wrist_Yaw_Left", "l_0_joint_thumb_proximal"]   # 순서 뒤집고 관절 추가 → 이름 매핑 검증
    bodies = ["r_thumb_distal"] + [str(x) for x in d["body_names"]][::-1]
    return joints, bodies


def test_mapping_and_conversion():
    joints, bodies = robot_names()
    m = MultiClipMotion(NPZ, joints, bodies, list(TRACK_BODY_NAMES))
    assert m.fps == 50.0 and m.num_frames == 754
    assert [joints[i] for i in m.joint_ids.tolist()] == list(STUDENT_JOINT_NAMES)
    assert [bodies[i] for i in m.body_ids.tolist()] == list(TRACK_BODY_NAMES)
    assert m.anchor_idx == 0
    d = np.load(NPZ, allow_pickle=False)
    bn = [str(x) for x in d["body_names"]]
    i_hand = bn.index("Left_Hand")
    assert np.allclose(m.body_pos_w[:, 1].numpy(), d["body_pos_w"][:, i_hand], atol=1e-6)
    assert np.allclose(m.body_quat_w[:, 1].numpy(), d["body_quat_w"][:, i_hand][:, [1, 2, 3, 0]], atol=1e-6)   # wxyz→xyzw
    assert np.allclose(m.joint_pos.numpy(), d["joint_pos"], atol=1e-6)


def test_body_pos_b_matches_npz_definition():
    joints, bodies = robot_names()
    m = MultiClipMotion(NPZ, joints, bodies, list(TRACK_BODY_NAMES))
    d = np.load(NPZ, allow_pickle=False)
    bn = [str(x) for x in d["body_names"]]
    sel = [bn.index(n) for n in TRACK_BODY_NAMES]
    assert np.allclose(m.body_pos_b.numpy(), d["body_pos_b"][:, sel], atol=2e-4)
    assert np.allclose(m.anchor_lin_vel_b.numpy(), d["body_lin_vel_b"][:, bn.index("base_link")], atol=2e-4)
    assert np.allclose(m.anchor_ang_vel_b.numpy(), d["body_ang_vel_b"][:, bn.index("base_link")], atol=2e-4)


def test_clip_table_single_and_multi():
    joints, bodies = robot_names()
    m = MultiClipMotion(NPZ, joints, bodies, list(TRACK_BODY_NAMES))
    assert m.clip_offsets.tolist() == [0, 754] and torch.allclose(m.clip_weights, torch.tensor([1.0]))
    assert m.clip_end.tolist() == [754] * 754
    m20 = MultiClipMotion(NPZ20, joints, bodies, list(TRACK_BODY_NAMES))
    assert len(m20.clip_names) == 20 and m20.clip_offsets[-1].item() == m20.num_frames
    assert m20.clip_of_frame[m20.clip_offsets[1].item()].item() == 1
    assert m20.clip_end[m20.clip_offsets[1].item() - 1].item() == m20.clip_offsets[1].item()
    assert abs(m20.clip_weights.sum().item() - 1.0) < 1e-6


def test_rejects_wrong_fps_and_missing_names(tmp_path):
    joints, bodies = robot_names()
    with pytest.raises(ValueError):
        MultiClipMotion(NPZ, joints, bodies, list(TRACK_BODY_NAMES), expected_fps=30.0)
    with pytest.raises(ValueError):
        MultiClipMotion(NPZ, joints[:-5], bodies, list(TRACK_BODY_NAMES))
```

- [ ] **Step 2: 실패 확인**

Run: `~/IsaacLab/isaaclab.sh -p -m pytest tests/test_npz_motion.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'igris_c_wbt.motion.npz_motion'`

- [ ] **Step 3: 구현**

```python
# igris_c_wbt/motion/npz_motion.py
"""학습 NPZ(retargeting/tools/pkl_to_npz.py 산출, 로브로스 계약) → torch 다중 clip 모션.

NPZ 는 wxyz·34 바디·23 관절(STUDENT 순서)·50 Hz. 여기서 로봇 articulation 의 관절/바디 인덱스로 이름 매핑하고
xyzw 로 바꾸며, 추적 바디 14개만 남긴다. 학생 관측용 앵커 프레임 파생값(body_pos_b, anchor_*_vel_b)은
14 바디 기준으로 재계산한다(NPZ 의 body_*_b 와 같은 정의: R_anchorᵀ(p − p_anchor)).
"""
from __future__ import annotations

import numpy as np
import torch

from . import quat as Q


class MultiClipMotion:
    def __init__(self, npz_path, robot_joint_names, robot_body_names, track_body_names,
                 anchor_body_name="base_link", device="cpu", expected_fps=50.0):
        d = np.load(npz_path, allow_pickle=False)
        self.path = str(npz_path)
        self.fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        if abs(self.fps - expected_fps) > 1e-6:
            raise ValueError(f"NPZ fps {self.fps} ≠ 정책 fps {expected_fps}: {npz_path}")
        joint_names = [str(x) for x in d["joint_names"]]
        body_names = [str(x) for x in d["body_names"]]
        robot_joint_names, robot_body_names = list(robot_joint_names), list(robot_body_names)
        missing = [n for n in joint_names if n not in robot_joint_names] + [n for n in track_body_names if n not in robot_body_names]
        if missing:
            raise ValueError(f"로봇에 없는 이름: {missing}")
        missing = [n for n in track_body_names if n not in body_names]
        if missing:
            raise ValueError(f"NPZ 에 없는 추적 바디: {missing}")
        f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)  # noqa: E731

        self.device = device
        self.joint_names = joint_names
        self.track_body_names = list(track_body_names)
        self.joint_ids = torch.tensor([robot_joint_names.index(n) for n in joint_names], dtype=torch.long, device=device)
        self.body_ids = torch.tensor([robot_body_names.index(n) for n in track_body_names], dtype=torch.long, device=device)
        self.anchor_idx = self.track_body_names.index(anchor_body_name)
        sel = [body_names.index(n) for n in track_body_names]

        self.joint_pos = f32(d["joint_pos"])
        self.joint_vel = f32(d["joint_vel"])
        self.body_pos_w = f32(d["body_pos_w"][:, sel])
        self.body_quat_w = Q.wxyz_to_xyzw(f32(d["body_quat_w"][:, sel]))
        self.body_lin_vel_w = f32(d["body_lin_vel_w"][:, sel])
        self.body_ang_vel_w = f32(d["body_ang_vel_w"][:, sel])
        self.num_frames = int(self.joint_pos.shape[0])

        qa = self.body_quat_w[:, self.anchor_idx]
        pa = self.body_pos_w[:, self.anchor_idx]
        n_b = len(track_body_names)
        self.body_pos_b = Q.quat_apply_inverse(qa[:, None, :].expand(-1, n_b, -1), self.body_pos_w - pa[:, None, :])
        self.anchor_lin_vel_b = Q.quat_apply_inverse(qa, self.body_lin_vel_w[:, self.anchor_idx])
        self.anchor_ang_vel_b = Q.quat_apply_inverse(qa, self.body_ang_vel_w[:, self.anchor_idx])

        offsets = np.asarray(d["clip_offsets"], dtype=np.int64)
        if offsets[0] != 0 or offsets[-1] != self.num_frames:
            raise ValueError(f"clip_offsets {offsets.tolist()} vs T={self.num_frames}")
        weights = np.asarray(d["clip_weights"], dtype=np.float64)
        self.clip_names = [str(x) for x in d["clip_names"]]
        self.clip_offsets = torch.as_tensor(offsets, device=device)
        self.clip_weights = torch.as_tensor(weights / weights.sum(), dtype=torch.float32, device=device)
        lengths = np.diff(offsets)
        clip_of_frame = np.repeat(np.arange(len(lengths)), lengths)
        self.clip_of_frame = torch.as_tensor(clip_of_frame, device=device)
        self.clip_end = self.clip_offsets[self.clip_of_frame + 1]
```

- [ ] **Step 4: 통과 확인**

Run: `~/IsaacLab/isaaclab.sh -p -m pytest tests/test_npz_motion.py -q`
Expected: 4 passed

- [ ] **Step 5: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/igris_c_wbt/motion/npz_motion.py igris/igris_c_wbt/tests/test_npz_motion.py && git commit -m "feat(wbt): 다중 clip NPZ 모션 로더 (이름 매핑·xyzw·앵커 프레임 파생)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: `motion/sampler.py` — 적응 샘플러 (TDD)

**Files:**
- Create: `igris_c_wbt/motion/sampler.py`
- Test: `tests/test_sampler.py`

**Interfaces:**
- Produces: `AdaptiveClipSampler(clip_offsets (K+1,) long, clip_weights (K,), fps, bin_seconds=1.0, uniform_ratio=0.1, alpha=0.001, device="cpu")` with `num_bins`, `bin_start/bin_end/bin_clip (B,)`, `bin_of_frame (T,)`, `fail_ema (B,)`, `probabilities() -> (B,)`, `sample(n) -> (n,) long frames`, `record_failures(frames)`, `update_ema()`, `metrics() -> dict(entropy, top1_prob, top1_bin)`

- [ ] **Step 1: 실패하는 테스트**

```python
# tests/test_sampler.py
import torch

from igris_c_wbt.motion.sampler import AdaptiveClipSampler


def make():
    # clip0: 100 frames (2 bins), clip1: 300 frames (6 bins) @ 50 Hz, 가중 0.25/0.75
    return AdaptiveClipSampler(torch.tensor([0, 100, 400]), torch.tensor([0.25, 0.75]), fps=50.0, bin_seconds=1.0)


def test_bins_respect_clip_boundaries():
    s = make()
    assert s.num_bins == 8
    assert s.bin_start.tolist() == [0, 50, 100, 150, 200, 250, 300, 350]
    assert s.bin_end.tolist() == [50, 100, 150, 200, 250, 300, 350, 400]
    assert s.bin_clip.tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    assert s.bin_of_frame[99].item() == 1 and s.bin_of_frame[100].item() == 2


def test_initial_probabilities_follow_clip_weights():
    s = make()
    p = s.probabilities()
    assert abs(p[:2].sum().item() - 0.25) < 1e-6 and abs(p[2:].sum().item() - 0.75) < 1e-6
    assert torch.allclose(p[:2], p[:2].mean().expand(2)) and torch.allclose(p[2:], p[2:].mean().expand(6))


def test_failures_raise_bin_probability_but_keep_floor():
    s = make()
    s.record_failures(torch.tensor([160, 170, 180] * 40))     # bin 3 에 실패 120건
    s.update_ema()
    p = s.probabilities()
    assert p[3].item() > 0.9
    assert (p > 0).all()
    torch.manual_seed(0)
    frames = s.sample(2000)
    assert ((frames >= 150) & (frames < 200)).float().mean().item() > 0.85
    assert frames.min().item() >= 0 and frames.max().item() < 400


def test_sample_within_bin_and_metrics():
    s = make()
    torch.manual_seed(1)
    frames = s.sample(500)
    assert (s.bin_of_frame[frames] == s.bin_of_frame[frames]).all() and frames.dtype == torch.long
    m = s.metrics()
    assert 0.0 < m["entropy"] <= 1.0 and 0.0 < m["top1_prob"] <= 1.0 and 0.0 <= m["top1_bin"] < 1.0
```

- [ ] **Step 2: 실패 확인**

Run: `~/IsaacLab/isaaclab.sh -p -m pytest tests/test_sampler.py -q`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: 구현**

```python
# igris_c_wbt/motion/sampler.py
"""BeyondMimic 적응 샘플링의 다중 clip 확장.

전역 프레임 축을 clip 별로 bin_seconds 짜리 bin 으로 나눈다(clip 경계를 넘지 않음). bin 확률은
clip 가중(프레임 수 배율)을 bin 수로 나눈 기본값에 (실패 EMA + 균일 바닥) 을 곱한다. 실패 EMA 는
BeyondMimic 과 같이 alpha 로 갱신한다.
"""
from __future__ import annotations

import math

import torch


class AdaptiveClipSampler:
    def __init__(self, clip_offsets, clip_weights, fps, bin_seconds=1.0, uniform_ratio=0.1, alpha=0.001, device="cpu"):
        offsets = torch.as_tensor(clip_offsets, dtype=torch.long).cpu()
        weights = torch.as_tensor(clip_weights, dtype=torch.float32).cpu()
        weights = weights / weights.sum()
        frames_per_bin = max(1, int(round(fps * bin_seconds)))
        starts, ends, clips = [], [], []
        for c in range(len(offsets) - 1):
            s, e = int(offsets[c]), int(offsets[c + 1])
            n_bins = max(1, math.ceil((e - s) / frames_per_bin))
            for b in range(n_bins):
                starts.append(s + b * frames_per_bin)
                ends.append(min(e, s + (b + 1) * frames_per_bin))
                clips.append(c)
        self.device = device
        self.bin_start = torch.tensor(starts, dtype=torch.long, device=device)
        self.bin_end = torch.tensor(ends, dtype=torch.long, device=device)
        self.bin_clip = torch.tensor(clips, dtype=torch.long, device=device)
        self.num_bins = len(starts)
        bins_per_clip = torch.bincount(self.bin_clip.cpu(), minlength=len(weights)).float()
        self.bin_base = (weights[self.bin_clip.cpu()] / bins_per_clip[self.bin_clip.cpu()]).to(device)
        self.bin_of_frame = torch.repeat_interleave(torch.arange(self.num_bins, device=device), (self.bin_end - self.bin_start))
        self.uniform_ratio, self.alpha = uniform_ratio, alpha
        self.fail_ema = torch.zeros(self.num_bins, device=device)
        self._current_fail = torch.zeros(self.num_bins, device=device)

    def record_failures(self, frames):
        bins = self.bin_of_frame[torch.as_tensor(frames, device=self.device).long()]
        self._current_fail += torch.bincount(bins, minlength=self.num_bins).float()

    def update_ema(self):
        self.fail_ema = self.alpha * self._current_fail + (1.0 - self.alpha) * self.fail_ema
        self._current_fail.zero_()

    def probabilities(self):
        p = self.bin_base * (self.fail_ema + self.uniform_ratio / self.num_bins)
        return p / p.sum()

    def sample(self, n):
        p = self.probabilities()
        bins = torch.multinomial(p, n, replacement=True)
        span = (self.bin_end[bins] - self.bin_start[bins]).float()
        frames = self.bin_start[bins] + (torch.rand(n, device=self.device) * span).long()
        return torch.minimum(frames, self.bin_end[bins] - 1)

    def metrics(self):
        p = self.probabilities()
        entropy = -(p * (p + 1e-12).log()).sum() / math.log(max(self.num_bins, 2))
        return {"entropy": float(entropy), "top1_prob": float(p.max()), "top1_bin": float(p.argmax()) / self.num_bins}
```

- [ ] **Step 4: 통과 확인**

Run: `~/IsaacLab/isaaclab.sh -p -m pytest tests -q`
Expected: 13 passed

- [ ] **Step 5: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/igris_c_wbt/motion/sampler.py igris/igris_c_wbt/tests/test_sampler.py && git commit -m "feat(wbt): clip 가중 적응 샘플러

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: `mdp/commands.py` — `MotionCommand` (다중 clip, 재앵커, 리셋)

**Files:**
- Create: `igris_c_wbt/tasks/tracking/mdp/commands.py`

**Interfaces:**
- Consumes: `MultiClipMotion`, `AdaptiveClipSampler`
- Produces: `MotionCommandCfg(CommandTermCfg)` 필드 `asset_name="robot", motion_file, anchor_body_name="base_link", body_names, pose_range, velocity_range, joint_position_range=(-0.1,0.1), adaptive_bin_seconds=1.0, adaptive_uniform_ratio=0.1, adaptive_alpha=0.001, eval_mode=False`; `MotionCommand` 프로퍼티(스펙 §4.3): `command, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, anchor_pos_w, anchor_quat_w, anchor_lin_vel_w, anchor_ang_vel_w, anchor_pos_z, body_pos_b, anchor_lin_vel_b, anchor_ang_vel_b, robot_joint_pos, robot_joint_vel, robot_body_pos_w, robot_body_quat_w, robot_body_lin_vel_w, robot_body_ang_vel_w, robot_anchor_pos_w, robot_anchor_quat_w, robot_anchor_lin_vel_w, robot_anchor_ang_vel_w, body_pos_relative_w, body_quat_relative_w, time_steps, joint_ids, body_ids`

- [ ] **Step 1: 구현** (sim 필요 → 검증은 Task 8 스모크)

```python
# igris_c_wbt/tasks/tracking/mdp/commands.py
"""BeyondMimic MotionCommand 의 Isaac Lab 3.0 / 다중 clip 이식.

- 관측·보상이 쓰는 프로퍼티 이름은 BeyondMimic 과 동일하게 유지한다.
- 쿼터니언은 전부 xyzw, 로봇 데이터는 link 프레임(.torch).
- clip 끝에 도달한 env 는 샘플러로 새 프레임을 받고 상태를 다시 쓴다(BeyondMimic 동일).
"""
from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING, Sequence

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from igris_c_wbt.motion import quat as Q
from igris_c_wbt.motion.npz_motion import MultiClipMotion
from igris_c_wbt.motion.sampler import AdaptiveClipSampler

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionCommand(CommandTerm):
    cfg: "MotionCommandCfg"

    def __init__(self, cfg: "MotionCommandCfg", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        if cfg.body_names[0] != self.robot.body_names[0] or cfg.body_names[0] != cfg.anchor_body_name:
            raise ValueError(f"body_names[0]={cfg.body_names[0]} 는 articulation root({self.robot.body_names[0]}) 이자 앵커여야 한다")
        policy_fps = 1.0 / (env.cfg.decimation * env.cfg.sim.dt)
        self.motion = MultiClipMotion(cfg.motion_file, self.robot.joint_names, self.robot.body_names, list(cfg.body_names),
                                      anchor_body_name=cfg.anchor_body_name, device=self.device, expected_fps=policy_fps)
        self.joint_ids = self.motion.joint_ids
        self.body_ids = self.motion.body_ids
        self.anchor_idx = self.motion.anchor_idx
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.sampler = AdaptiveClipSampler(self.motion.clip_offsets, self.motion.clip_weights, fps=self.motion.fps,
                                           bin_seconds=cfg.adaptive_bin_seconds, uniform_ratio=cfg.adaptive_uniform_ratio,
                                           alpha=cfg.adaptive_alpha, device=self.device)
        n_b = len(cfg.body_names)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, n_b, 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, n_b, 4, device=self.device)
        self.body_quat_relative_w[:, :, 3] = 1.0
        for k in ("error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
                  "error_body_pos", "error_body_rot", "error_body_lin_vel", "error_body_ang_vel",
                  "error_joint_pos", "error_joint_vel", "sampling_entropy", "sampling_top1_prob", "sampling_top1_bin"):
            self.metrics[k] = torch.zeros(self.num_envs, device=self.device)

    # ------------------------------------------------------------ reference (motion) side
    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self): return self.motion.joint_pos[self.time_steps]
    @property
    def joint_vel(self): return self.motion.joint_vel[self.time_steps]
    @property
    def body_pos_w(self): return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]
    @property
    def body_quat_w(self): return self.motion.body_quat_w[self.time_steps]
    @property
    def body_lin_vel_w(self): return self.motion.body_lin_vel_w[self.time_steps]
    @property
    def body_ang_vel_w(self): return self.motion.body_ang_vel_w[self.time_steps]
    @property
    def anchor_pos_w(self): return self.motion.body_pos_w[self.time_steps, self.anchor_idx] + self._env.scene.env_origins
    @property
    def anchor_quat_w(self): return self.motion.body_quat_w[self.time_steps, self.anchor_idx]
    @property
    def anchor_lin_vel_w(self): return self.motion.body_lin_vel_w[self.time_steps, self.anchor_idx]
    @property
    def anchor_ang_vel_w(self): return self.motion.body_ang_vel_w[self.time_steps, self.anchor_idx]
    @property
    def anchor_pos_z(self): return self.motion.body_pos_w[self.time_steps, self.anchor_idx, 2:3]
    @property
    def body_pos_b(self): return self.motion.body_pos_b[self.time_steps]
    @property
    def anchor_lin_vel_b(self): return self.motion.anchor_lin_vel_b[self.time_steps]
    @property
    def anchor_ang_vel_b(self): return self.motion.anchor_ang_vel_b[self.time_steps]

    # ------------------------------------------------------------ robot side (link frames, xyzw)
    @property
    def robot_joint_pos(self): return self.robot.data.joint_pos.torch[:, self.joint_ids]
    @property
    def robot_joint_vel(self): return self.robot.data.joint_vel.torch[:, self.joint_ids]
    @property
    def robot_body_pos_w(self): return self.robot.data.body_link_pos_w.torch[:, self.body_ids]
    @property
    def robot_body_quat_w(self): return self.robot.data.body_link_quat_w.torch[:, self.body_ids]
    @property
    def robot_body_lin_vel_w(self): return self.robot.data.body_link_lin_vel_w.torch[:, self.body_ids]
    @property
    def robot_body_ang_vel_w(self): return self.robot.data.body_link_ang_vel_w.torch[:, self.body_ids]
    @property
    def robot_anchor_pos_w(self): return self.robot.data.body_link_pos_w.torch[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_quat_w(self): return self.robot.data.body_link_quat_w.torch[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_lin_vel_w(self): return self.robot.data.body_link_lin_vel_w.torch[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_ang_vel_w(self): return self.robot.data.body_link_ang_vel_w.torch[:, self.robot_anchor_body_index]

    # ------------------------------------------------------------ CommandTerm hooks
    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = math_utils.quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)
        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(-1)
        self.metrics["error_body_rot"] = math_utils.quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(-1)
        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(-1)
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(-1)
        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)
        m = self.sampler.metrics()
        for k, v in m.items():
            self.metrics[f"sampling_{k}"][:] = v

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        n = env_ids.numel()
        tm = getattr(self._env, "termination_manager", None)
        if tm is not None and not self.cfg.eval_mode:
            failed = tm.terminated[env_ids]
            if failed.any():
                self.sampler.record_failures(self.time_steps[env_ids][failed])
        if self.cfg.eval_mode:
            k = self.motion.clip_offsets.numel() - 1
            frames = self.motion.clip_offsets[env_ids % k]
        else:
            frames = self.sampler.sample(n)
        self.time_steps[env_ids] = frames

        origins = self._env.scene.env_origins[env_ids]
        root_pos = self.motion.body_pos_w[frames, 0] + origins
        root_quat = self.motion.body_quat_w[frames, 0].clone()
        root_lin = self.motion.body_lin_vel_w[frames, 0].clone()
        root_ang = self.motion.body_ang_vel_w[frames, 0].clone()
        joint_pos = self.motion.joint_pos[frames].clone()
        joint_vel = self.motion.joint_vel[frames].clone()
        if not self.cfg.eval_mode:
            rng = torch.tensor([self.cfg.pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")], device=self.device)
            s = math_utils.sample_uniform(rng[:, 0], rng[:, 1], (n, 6), device=self.device)
            root_pos = root_pos + s[:, :3]
            root_quat = Q.quat_mul(Q.quat_from_euler_xyz(s[:, 3], s[:, 4], s[:, 5]), root_quat)
            rng = torch.tensor([self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")], device=self.device)
            s = math_utils.sample_uniform(rng[:, 0], rng[:, 1], (n, 6), device=self.device)
            root_lin, root_ang = root_lin + s[:, :3], root_ang + s[:, 3:]
            lo, hi = self.cfg.joint_position_range
            joint_pos = joint_pos + math_utils.sample_uniform(lo, hi, joint_pos.shape, device=self.device)
        limits = self.robot.data.soft_joint_pos_limits.torch[env_ids][:, self.joint_ids]
        joint_pos = torch.clamp(joint_pos, limits[..., 0], limits[..., 1])
        full_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        full_vel = torch.zeros_like(full_pos)
        full_pos[:, self.joint_ids] = joint_pos
        full_vel[:, self.joint_ids] = joint_vel
        self.robot.write_joint_position_to_sim_index(position=full_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=full_vel, env_ids=env_ids)
        self.robot.write_root_pose_to_sim_index(root_pose=torch.cat([root_pos, root_quat], dim=-1), env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat([root_lin, root_ang], dim=-1), env_ids=env_ids)

    def _update_command(self):
        self.time_steps += 1
        ended = self.time_steps >= self.motion.clip_end[self.time_steps - 1]
        if self.cfg.eval_mode:
            self.time_steps = torch.where(ended, self.time_steps - 1, self.time_steps)     # 끝 프레임 홀드
        else:
            ids = torch.nonzero(ended).flatten()
            if ids.numel() > 0:
                self._resample_command(ids)
        n_b = self.body_pos_relative_w.shape[1]
        rob_pos = self.robot_anchor_pos_w[:, None, :].expand(-1, n_b, -1)
        rob_quat = self.robot_anchor_quat_w[:, None, :].expand(-1, n_b, -1)
        ref_pos = self.anchor_pos_w[:, None, :].expand(-1, n_b, -1)
        ref_quat = self.anchor_quat_w[:, None, :].expand(-1, n_b, -1)
        delta_pos_w = rob_pos.clone()
        delta_pos_w[..., 2] = ref_pos[..., 2]
        delta_ori_w = Q.yaw_quat(Q.quat_mul(rob_quat, Q.quat_inv(ref_quat)))
        self.body_quat_relative_w = Q.quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + Q.quat_apply(delta_ori_w, self.body_pos_w - ref_pos)
        if not self.cfg.eval_mode:
            self.sampler.update_ema()


@configclass
class MotionCommandCfg(CommandTermCfg):
    class_type: type = MotionCommand
    asset_name: str = "robot"
    motion_file: str = MISSING
    anchor_body_name: str = "base_link"
    body_names: list[str] = MISSING
    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}
    joint_position_range: tuple[float, float] = (-0.1, 0.1)
    adaptive_bin_seconds: float = 1.0
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001
    eval_mode: bool = False
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    debug_vis: bool = False
```

- [ ] **Step 2: 문법·import 확인**

Run: `~/IsaacLab/isaaclab.sh -p -c "import ast,sys; ast.parse(open('/home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt/igris_c_wbt/tasks/tracking/mdp/commands.py').read()); print('ok')"`
Expected: `ok` (isaaclab.envs 임포트는 app 이 필요하므로 실제 로드는 Task 8)

- [ ] **Step 3: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/igris_c_wbt/tasks/tracking/mdp/commands.py && git commit -m "feat(wbt): MotionCommand (다중 clip·재앵커·리셋, Isaac Lab 3.0 xyzw)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: 관측·LPF·보상·종료·이벤트

**Files:**
- Create: `igris_c_wbt/tasks/tracking/mdp/observations.py`, `filters.py`, `rewards.py`, `terminations.py`, `events.py`
- Modify: `igris_c_wbt/tasks/tracking/mdp/__init__.py`

**Interfaces:**
- Produces (모두 `(env, command_name="motion", …)`): 교사 `motion_anchor_pos_b (N,3)`, `motion_anchor_ori_b (N,6)`, `robot_body_pos_b (N,42)`, `robot_body_ori_b (N,84)`; 학생 `motion_joint_pos (N,23)`, `motion_joint_vel (N,23)`, `motion_anchor_pos_z (N,1)`, `motion_anchor_ori_b_yawfree (N,6)`, `motion_body_pos_b (N,42)`, `motion_anchor_lin_vel_b (N,3)`, `motion_anchor_ang_vel_b (N,3)`; LPF 클래스 `joint_vel_lpf(env, cutoff_hz, asset_cfg)`, `base_ang_vel_lpf(env, cutoff_hz, asset_cfg)`, `motion_joint_vel_lpf(env, cutoff_hz, command_name)`, `motion_anchor_lin_vel_b_lpf`, `motion_anchor_ang_vel_b_lpf`; 보상 `motion_global_anchor_position_error_exp(env, command_name, std)`, `motion_global_anchor_orientation_error_exp`, `motion_relative_body_position_error_exp(env, command_name, std, body_names=None)`, `motion_relative_body_orientation_error_exp`, `motion_global_body_linear_velocity_error_exp`, `motion_global_body_angular_velocity_error_exp`; 종료 `bad_anchor_pos_z_only(env, command_name, threshold)`, `bad_anchor_ori(env, asset_cfg, command_name, threshold)`, `bad_motion_body_pos_z_only(env, command_name, threshold, body_names=None)`; 이벤트 `randomize_joint_default_pos(env, env_ids, asset_cfg, pos_distribution_params=None, operation="abs", distribution="uniform")`

- [ ] **Step 1: observations.py**

```python
# igris_c_wbt/tasks/tracking/mdp/observations.py
"""교사(BeyondMimic) 관측과 학생(로브로스 배포 계약) 관측. 쿼터니언 xyzw."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from igris_c_wbt.motion import quat as Q

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from .commands import MotionCommand


def _cmd(env: "ManagerBasedRLEnv", name: str) -> "MotionCommand":
    return env.command_manager.get_term(name)


# ---- 교사 (BeyondMimic PolicyCfg / PrivilegedCfg)
def motion_anchor_pos_b(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    pos_b, _ = math_utils.subtract_frame_transforms(c.robot_anchor_pos_w, c.robot_anchor_quat_w, c.anchor_pos_w, c.anchor_quat_w)
    return pos_b


def motion_anchor_ori_b(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    return Q.relative_ori_6d(c.robot_anchor_quat_w, c.anchor_quat_w)


def robot_body_pos_b(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    n_b = c.robot_body_pos_w.shape[1]
    pos_b = Q.quat_apply_inverse(c.robot_anchor_quat_w[:, None, :].expand(-1, n_b, -1),
                                 c.robot_body_pos_w - c.robot_anchor_pos_w[:, None, :])
    return pos_b.reshape(env.num_envs, -1)


def robot_body_ori_b(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    n_b = c.robot_body_quat_w.shape[1]
    six = Q.relative_ori_6d(c.robot_anchor_quat_w[:, None, :].expand(-1, n_b, -1), c.robot_body_quat_w)
    return six.reshape(env.num_envs, -1)


# ---- 학생 (robros_lab reference_observations / C++ obs.yaml)
def motion_joint_pos(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).joint_pos


def motion_joint_vel(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).joint_vel


def motion_anchor_pos_z(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).anchor_pos_z


def motion_anchor_ori_b_yawfree(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    return Q.anchor_ori_yawfree_6d(c.anchor_quat_w, c.robot_anchor_quat_w)


def motion_body_pos_b(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).body_pos_b.reshape(env.num_envs, -1)


def motion_anchor_lin_vel_b(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).anchor_lin_vel_b


def motion_anchor_ang_vel_b(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).anchor_ang_vel_b
```

- [ ] **Step 2: filters.py**

```python
# igris_c_wbt/tasks/tracking/mdp/filters.py
"""C++ 배포 노드의 1차 LPF 를 학생 관측에 재현한다. y ← y + α(x − y), α = 1 − exp(−2π f_c · step_dt).
리셋된 env 는 다음 호출에서 y ← x 로 초기화한다."""
from __future__ import annotations

import math

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg


class _LowPassTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._y = None
        self._pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None, **kwargs):
        if env_ids is None:
            self._pending[:] = True
        else:
            self._pending[torch.as_tensor(env_ids, device=self._pending.device)] = True

    def _raw(self, env, **kwargs) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, env, cutoff_hz: float, **kwargs) -> torch.Tensor:
        x = self._raw(env, **kwargs)
        if self._y is None:
            self._y = x.clone()
        if self._pending.any():
            self._y[self._pending] = x[self._pending]
            self._pending[:] = False
        alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * env.step_dt)
        self._y = self._y + alpha * (x - self._y)
        return self._y.clone()


class joint_vel_lpf(_LowPassTerm):
    def _raw(self, env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        return env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids]


class base_ang_vel_lpf(_LowPassTerm):
    def _raw(self, env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        return env.scene[asset_cfg.name].data.root_ang_vel_b.torch


class motion_joint_vel_lpf(_LowPassTerm):
    def _raw(self, env, command_name: str = "motion"):
        return env.command_manager.get_term(command_name).joint_vel


class motion_anchor_lin_vel_b_lpf(_LowPassTerm):
    def _raw(self, env, command_name: str = "motion"):
        return env.command_manager.get_term(command_name).anchor_lin_vel_b


class motion_anchor_ang_vel_b_lpf(_LowPassTerm):
    def _raw(self, env, command_name: str = "motion"):
        return env.command_manager.get_term(command_name).anchor_ang_vel_b
```

- [ ] **Step 3: rewards.py / terminations.py / events.py**

```python
# igris_c_wbt/tasks/tracking/mdp/rewards.py
"""BeyondMimic rewards.py 이식. 전부 exp(−err²/std²)."""
from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils


def _cmd(env, name):
    return env.command_manager.get_term(name)


def _body_idx(command, body_names):
    return [i for i, n in enumerate(command.cfg.body_names) if body_names is None or n in body_names]


def motion_global_anchor_position_error_exp(env, command_name: str, std: float) -> torch.Tensor:
    c = _cmd(env, command_name)
    err = torch.sum((c.anchor_pos_w - c.robot_anchor_pos_w) ** 2, dim=-1)
    return torch.exp(-err / std**2)


def motion_global_anchor_orientation_error_exp(env, command_name: str, std: float) -> torch.Tensor:
    c = _cmd(env, command_name)
    err = math_utils.quat_error_magnitude(c.anchor_quat_w, c.robot_anchor_quat_w) ** 2
    return torch.exp(-err / std**2)


def motion_relative_body_position_error_exp(env, command_name: str, std: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = _body_idx(c, body_names)
    err = torch.sum((c.body_pos_relative_w[:, idx] - c.robot_body_pos_w[:, idx]) ** 2, dim=-1)
    return torch.exp(-err.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(env, command_name: str, std: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = _body_idx(c, body_names)
    err = math_utils.quat_error_magnitude(c.body_quat_relative_w[:, idx], c.robot_body_quat_w[:, idx]) ** 2
    return torch.exp(-err.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(env, command_name: str, std: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = _body_idx(c, body_names)
    err = torch.sum((c.body_lin_vel_w[:, idx] - c.robot_body_lin_vel_w[:, idx]) ** 2, dim=-1)
    return torch.exp(-err.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(env, command_name: str, std: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = _body_idx(c, body_names)
    err = torch.sum((c.body_ang_vel_w[:, idx] - c.robot_body_ang_vel_w[:, idx]) ** 2, dim=-1)
    return torch.exp(-err.mean(-1) / std**2)
```

```python
# igris_c_wbt/tasks/tracking/mdp/terminations.py
"""BeyondMimic terminations.py 이식 (xyzw, .torch)."""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from igris_c_wbt.motion import quat as Q


def _cmd(env, name):
    return env.command_manager.get_term(name)


def bad_anchor_pos_z_only(env, command_name: str, threshold: float) -> torch.Tensor:
    c = _cmd(env, command_name)
    return torch.abs(c.anchor_pos_w[:, 2] - c.robot_anchor_pos_w[:, 2]) > threshold


def bad_anchor_ori(env, asset_cfg: SceneEntityCfg, command_name: str, threshold: float) -> torch.Tensor:
    c = _cmd(env, command_name)
    g = env.scene[asset_cfg.name].data.GRAVITY_VEC_W.torch
    g_ref = Q.quat_apply_inverse(c.anchor_quat_w, g)
    g_rob = Q.quat_apply_inverse(c.robot_anchor_quat_w, g)
    return torch.abs(g_ref[:, 2] - g_rob[:, 2]) > threshold


def bad_motion_body_pos_z_only(env, command_name: str, threshold: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = [i for i, n in enumerate(c.cfg.body_names) if body_names is None or n in body_names]
    err = torch.abs(c.body_pos_relative_w[:, idx, 2] - c.robot_body_pos_w[:, idx, 2])
    return torch.any(err > threshold, dim=-1)
```

```python
# igris_c_wbt/tasks/tracking/mdp/events.py
"""BeyondMimic randomize_joint_default_pos 이식. default_joint_pos_nominal 을 남기고(내보내기가 읽음),
액션 항의 default offset 을 동기화한다. base COM 은 Isaac Lab 3.0 내장 randomize_rigid_body_com 을 쓴다."""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg


def _joint_ids_tensor(asset, joint_ids):
    if isinstance(joint_ids, slice):
        return torch.arange(asset.num_joints, device=asset.device)
    return torch.as_tensor(joint_ids, device=asset.device, dtype=torch.long)


def randomize_joint_default_pos(env, env_ids, asset_cfg: SceneEntityCfg, pos_distribution_params=None,
                                operation: str = "abs", distribution: str = "uniform"):
    asset = env.scene[asset_cfg.name]
    default = asset.data.default_joint_pos
    buf = default.torch if hasattr(default, "torch") else default
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    if not hasattr(asset.data, "default_joint_pos_nominal"):
        asset.data.default_joint_pos_nominal = buf[0].clone()
    joint_ids = _joint_ids_tensor(asset, asset_cfg.joint_ids)
    if pos_distribution_params is not None:
        pos = buf.clone()
        _randomize_prop_by_op(pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution)
        buf[env_ids] = pos[env_ids]
    term = env.action_manager.get_term("joint_pos")
    term._offset[env_ids] = buf[env_ids][:, term._joint_ids]
```

`mdp/__init__.py`:
```python
from isaaclab.envs.mdp import *  # noqa: F401,F403
from .commands import *  # noqa: F401,F403
from .events import *  # noqa: F401,F403
from .filters import *  # noqa: F401,F403
from .observations import *  # noqa: F401,F403
from .rewards import *  # noqa: F401,F403
from .terminations import *  # noqa: F401,F403
```

- [ ] **Step 4: 문법 확인 + 커밋**

Run: `for f in observations filters rewards terminations events; do ~/IsaacLab/isaaclab.sh -p -c "import ast; ast.parse(open('/home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt/igris_c_wbt/tasks/tracking/mdp/$f.py').read()); print('$f ok')"; done` (한 번에 확인하려면 파이썬 한 프로세스에서 5개 파일을 순회)
Expected: 5× ok

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/igris_c_wbt/tasks/tracking/mdp && git commit -m "feat(wbt): 교사/학생 관측·LPF·보상·종료·이벤트 (BeyondMimic 이식)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: env cfg · 로봇 cfg · 에이전트 cfg · gym 등록

**Files:**
- Create: `igris_c_wbt/tasks/tracking/tracking_env_cfg.py`, `config/igris_c/flat_env_cfg.py`, `config/igris_c/__init__.py`, `config/igris_c/agents/rsl_rl_ppo_cfg.py`, `config/igris_c/agents/rsl_rl_distillation_cfg.py`

**Interfaces:**
- Produces: `TrackingEnvCfg`; `IgrisTrackingFlatEnvCfg`(PPO, student=None), `IgrisTrackingFlatDistillEnvCfg`(critic=None), `IgrisTrackingFlatEvalEnvCfg`(eval_mode, 100 env, push 없음, 세 그룹 유지); gym id `Igris-Tracking-Flat-v0`, `Igris-Tracking-Flat-Distill-v0`, `Igris-Tracking-Flat-Eval-v0`; `IgrisTrackingPPORunnerCfg`, `IgrisTrackingDistillationRunnerCfg`

- [ ] **Step 1: tracking_env_cfg.py**

```python
# igris_c_wbt/tasks/tracking/tracking_env_cfg.py
"""BeyondMimic TrackingEnvCfg 의 IGRIS-C / Isaac Lab 3.0 판. 관측 그룹: policy(교사 130) / critic(256) / student(1601)."""
from __future__ import annotations

from dataclasses import MISSING

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from igris_c_wbt.assets.igris_c import (ANCHOR_BODY_NAME, CONTACT_ALLOWED_REGEX, EE_BODY_NAMES, STUDENT_JOINT_NAMES,
                                        TRACK_BODY_NAMES)
from igris_c_wbt.tasks.tracking import mdp

VELOCITY_RANGE = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2),
                  "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78)}
POLICY_JOINTS = SceneEntityCfg("robot", joint_names=list(STUDENT_JOINT_NAMES), preserve_order=True)
HISTORY = 20


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(friction_combine_mode="multiply", restitution_combine_mode="multiply",
                                                        static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
    )
    robot: ArticulationCfg = MISSING
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0))
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)


@configclass
class CommandsCfg:
    motion = mdp.MotionCommandCfg(
        asset_name="robot", anchor_body_name=ANCHOR_BODY_NAME, body_names=list(TRACK_BODY_NAMES),
        pose_range={"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01),
                    "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
        velocity_range=VELOCITY_RANGE, joint_position_range=(-0.1, 0.1),
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=list(STUDENT_JOINT_NAMES), preserve_order=True,
                                           scale=0.25, use_default_offset=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.25, n_max=0.25))
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": POLICY_JOINTS}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": POLICY_JOINTS}, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": POLICY_JOINTS})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": POLICY_JOINTS})
        actions = ObsTerm(func=mdp.last_action)

    @configclass
    class StudentCfg(ObsGroup):
        """로브로스 배포 계약(1601): 히스토리 5항×20 + 모션 7항. 순서 고정."""
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": POLICY_JOINTS}, noise=Unoise(n_min=-0.01, n_max=0.01), history_length=HISTORY)
        joint_vel = ObsTerm(func=mdp.joint_vel_lpf, params={"cutoff_hz": 16.0, "asset_cfg": POLICY_JOINTS}, noise=Unoise(n_min=-0.5, n_max=0.5), history_length=HISTORY)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), history_length=HISTORY)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel_lpf, params={"cutoff_hz": 50.0}, noise=Unoise(n_min=-0.2, n_max=0.2), history_length=HISTORY)
        actions = ObsTerm(func=mdp.last_action, history_length=HISTORY)
        motion_joint_pos = ObsTerm(func=mdp.motion_joint_pos, params={"command_name": "motion"})
        motion_joint_vel = ObsTerm(func=mdp.motion_joint_vel_lpf, params={"cutoff_hz": 8.0, "command_name": "motion"})
        motion_anchor_pos_z = ObsTerm(func=mdp.motion_anchor_pos_z, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b_yawfree, params={"command_name": "motion"})
        motion_body_pos_b = ObsTerm(func=mdp.motion_body_pos_b, params={"command_name": "motion"})
        motion_anchor_lin_vel_b = ObsTerm(func=mdp.motion_anchor_lin_vel_b_lpf, params={"cutoff_hz": 8.0, "command_name": "motion"})
        motion_anchor_ang_vel_b = ObsTerm(func=mdp.motion_anchor_ang_vel_b_lpf, params={"cutoff_hz": 8.0, "command_name": "motion"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()
    student: StudentCfg = StudentCfg()


@configclass
class EventCfg:
    physics_material = EventTerm(func=mdp.randomize_rigid_body_material, mode="startup",
                                 params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                                         "static_friction_range": (0.3, 1.6), "dynamic_friction_range": (0.3, 1.2),
                                         "restitution_range": (0.0, 0.5), "num_buckets": 64})
    add_joint_default_pos = EventTerm(func=mdp.randomize_joint_default_pos, mode="startup",
                                      params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
                                              "pos_distribution_params": (-0.01, 0.01), "operation": "add"})
    base_com = EventTerm(func=mdp.randomize_rigid_body_com, mode="startup",
                         params={"asset_cfg": SceneEntityCfg("robot", body_names=ANCHOR_BODY_NAME),
                                 "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)}})
    push_robot = EventTerm(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(1.0, 3.0),
                           params={"velocity_range": VELOCITY_RANGE})


@configclass
class RewardsCfg:
    motion_global_anchor_pos = RewTerm(func=mdp.motion_global_anchor_position_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.3})
    motion_global_anchor_ori = RewTerm(func=mdp.motion_global_anchor_orientation_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.4})
    motion_body_pos = RewTerm(func=mdp.motion_relative_body_position_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.3})
    motion_body_ori = RewTerm(func=mdp.motion_relative_body_orientation_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.4})
    motion_body_lin_vel = RewTerm(func=mdp.motion_global_body_linear_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 1.0})
    motion_body_ang_vel = RewTerm(func=mdp.motion_global_body_angular_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 3.14})
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    joint_limit = RewTerm(func=mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": POLICY_JOINTS})
    undesired_contacts = RewTerm(func=mdp.undesired_contacts, weight=-0.1,
                                 params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[CONTACT_ALLOWED_REGEX]), "threshold": 1.0})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(func=mdp.bad_anchor_pos_z_only, params={"command_name": "motion", "threshold": 0.25})
    anchor_ori = DoneTerm(func=mdp.bad_anchor_ori, params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8})
    ee_body_pos = DoneTerm(func=mdp.bad_motion_body_pos_z_only, params={"command_name": "motion", "threshold": 0.25, "body_names": list(EE_BODY_NAMES)})


@configclass
class TrackingEnvCfg(ManagerBasedRLEnvCfg):
    scene: TrackingSceneCfg = TrackingSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
        self.viewer.eye = (1.5, 1.5, 1.5)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
```

- [ ] **Step 2: flat_env_cfg.py + 등록 + 에이전트 cfg**

```python
# igris_c_wbt/tasks/tracking/config/igris_c/flat_env_cfg.py
from __future__ import annotations

from isaaclab.utils import configclass

from igris_c_wbt.assets.igris_c import IGRIS_C_WBT_CFG
from igris_c_wbt.tasks.tracking.tracking_env_cfg import TrackingEnvCfg


@configclass
class IgrisTrackingFlatEnvCfg(TrackingEnvCfg):
    """교사 PPO: student 그룹은 계산하지 않는다."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_CFG
        self.observations.student = None


@configclass
class IgrisTrackingFlatDistillEnvCfg(TrackingEnvCfg):
    """증류: policy(교사 입력) + student. critic 불필요."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_CFG
        self.observations.critic = None


@configclass
class IgrisTrackingFlatEvalEnvCfg(TrackingEnvCfg):
    """평가: clip 처음부터 결정적으로 재생(끝에서 홀드), 푸시 없음, 세 그룹 유지. episode_length 는 스크립트가 clip 길이로 덮어쓴다."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_CFG
        self.scene.num_envs = 100
        self.commands.motion.eval_mode = True
        self.events.push_robot = None
```

```python
# igris_c_wbt/tasks/tracking/config/igris_c/agents/rsl_rl_ppo_cfg.py
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class IgrisTrackingPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 250
    experiment_name = "igris_c_tracking"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True,
                             distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0,
    )
```

```python
# igris_c_wbt/tasks/tracking/config/igris_c/agents/rsl_rl_distillation_cfg.py
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlMLPModelCfg


@configclass
class IgrisTrackingDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 250
    experiment_name = "igris_c_tracking_student"
    obs_groups = {"student": ["student"], "teacher": ["policy"]}
    # 학생: 로브로스 배포 구조(512,512,256,128), 정규화 포함
    student = RslRlMLPModelCfg(hidden_dims=[512, 512, 256, 128], activation="elu", obs_normalization=True,
                               distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1))
    # 교사: PPO actor 와 동일 구조여야 actor_state_dict 가 로드된다
    teacher = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True,
                               distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0))
    algorithm = RslRlDistillationAlgorithmCfg(num_learning_epochs=2, learning_rate=1.0e-3, gradient_length=15, loss_type="mse")
```

```python
# igris_c_wbt/tasks/tracking/config/igris_c/__init__.py
import gymnasium as gym

from . import agents  # noqa: F401

gym.register(
    id="Igris-Tracking-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:IgrisTrackingFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:IgrisTrackingPPORunnerCfg",
    },
)
gym.register(
    id="Igris-Tracking-Flat-Distill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:IgrisTrackingFlatDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
    },
)
gym.register(
    id="Igris-Tracking-Flat-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:IgrisTrackingFlatEvalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:IgrisTrackingPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
    },
)
```
`config/igris_c/agents/__init__.py` 는 비워 둔다(위에서 `from . import agents` 로 패키지만 확인).

- [ ] **Step 3: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/igris_c_wbt/tasks && git commit -m "feat(wbt): TrackingEnvCfg(policy/critic/student) + IGRIS-C env·PPO·증류 cfg + gym 등록

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 8: `scripts/smoke_env.py` — env 통합 스모크 (첫 실행 디버깅 지점)

**Files:**
- Create: `scripts/smoke_env.py`

**Interfaces:**
- CLI: `--task Igris-Tracking-Flat-v0 --motion_file <npz> --num_envs 16 --steps 200 [--random]` + AppLauncher 인자(`--headless`, `--device`)

- [ ] **Step 1: 스크립트**

```python
# scripts/smoke_env.py
"""env 를 만들고 N 스텝 돌려 관측 그룹 차원·종료율·리셋 경로를 확인한다.
    ~/IsaacLab/isaaclab.sh -p scripts/smoke_env.py --headless --num_envs 16 --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-Eval-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--random", action="store_true", help="무작위 액션(기본: 0 액션 = default 자세 홀드)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import igris_c_wbt.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.commands.motion.motion_file = args.motion_file
env = gym.make(args.task, cfg=env_cfg).unwrapped
obs, _ = env.reset()
for g, t in obs.items():
    print(f"obs[{g}] {tuple(t.shape)}")
cmd = env.command_manager.get_term("motion")
print("motion frames", cmd.motion.num_frames, "clips", len(cmd.motion.clip_names), "joint_ids", cmd.joint_ids.tolist()[:5], "body_ids", cmd.body_ids.tolist())
dones = torch.zeros(args.num_envs, device=env.device)
for i in range(args.steps):
    act = torch.rand(args.num_envs, env.action_manager.total_action_dim, device=env.device) * 2 - 1 if args.random else torch.zeros(args.num_envs, env.action_manager.total_action_dim, device=env.device)
    obs, rew, terminated, truncated, info = env.step(act)
    dones += terminated.float()
    if i % 50 == 0:
        m = env.command_manager.get_term("motion").metrics
        print(f"step {i}: reward {rew.mean().item():.3f}  err_anchor_pos {m['error_anchor_pos'].mean().item():.3f}  err_body_pos {m['error_body_pos'].mean().item():.3f}  terminated {int(terminated.sum())}")
print("total terminations", int(dones.sum()), "of", args.num_envs * args.steps, "env-steps")
env.close()
simulation_app.close()
```

- [ ] **Step 2: 실행 (여기서 3.0 포팅 오류를 실제로 만난다 — import → cfg → step 순으로 고친다)**

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt && ~/IsaacLab/isaaclab.sh -p scripts/smoke_env.py --headless --num_envs 16 --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz 2>&1 | grep -v "^\[INFO\]\|^\[WARNING\]" | tail -40
```
Expected: `obs[policy] (16, 130)`, `obs[critic] (16, 256)`, `obs[student] (16, 1601)`, 200 스텝 완주. 0 액션이면 로봇이 default 자세를 잡다 레퍼런스와 어긋나 몇 번 종료되는 것은 정상. 예외가 나면 스택트레이스의 첫 프레임을 고치고 재실행(예상 지점: `write_*_index` 시그니처, `.torch` 누락, `soft_joint_pos_limits` 인덱싱, `ProxyArray` 연산, `default_joint_pos` 쓰기, `PhysxCfg` 필드명).
`--task Igris-Tracking-Flat-v0` 로도 한 번(학생 그룹 None) 돌려 `obs[student]` 가 빠지는지 확인.

- [ ] **Step 3: 커밋 (수정된 파일 포함)**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt && git commit -m "feat(wbt): env 스모크 스크립트 + 3.0 포팅 수정 (policy 130 / critic 256 / student 1601 확인)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 9: `scripts/replay_npz.py` — 운동학 재생으로 NPZ↔sim 프레임 규약 검증

**Files:**
- Create: `scripts/replay_npz.py`

**Interfaces:**
- CLI: `--motion_file --num_envs 4 --steps 0(=clip 전체)` + AppLauncher. 출력: `robot_body_pos_b`(sim FK, 앵커 프레임) vs `motion_body_pos_b`(NPZ) 평균·최대 오차, 관절 오차.

- [ ] **Step 1: 스크립트**

```python
# scripts/replay_npz.py
"""레퍼런스를 매 스텝 write_*_to_sim 으로 강제하고(운동학 재생) 한 물리 스텝 뒤 FK 를 읽어 NPZ 의 앵커 프레임
바디 위치와 비교한다. 오차가 1 cm 안이면 관절/바디 순서·xyzw·link 프레임 규약이 NPZ 와 정합한 것이다.
    ~/IsaacLab/isaaclab.sh -p scripts/replay_npz.py --headless --motion_file .../box_pickup_clean.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-Eval-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import igris_c_wbt.tasks  # noqa: E402,F401
from igris_c_wbt.motion import quat as Q  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.commands.motion.motion_file = args.motion_file
env_cfg.events.push_robot = None
env = gym.make(args.task, cfg=env_cfg).unwrapped
env.reset()
cmd = env.command_manager.get_term("motion")
robot = env.scene["robot"]
motion = cmd.motion
T = motion.num_frames if args.steps == 0 else min(args.steps, motion.num_frames)
env_ids = torch.arange(args.num_envs, device=env.device)
err_pos, err_joint = [], []
for t in range(T):
    frames = torch.full((args.num_envs,), t, dtype=torch.long, device=env.device)
    cmd.time_steps[:] = frames
    full_pos = robot.data.default_joint_pos.torch.clone()
    full_pos[:, cmd.joint_ids] = motion.joint_pos[frames]
    full_vel = torch.zeros_like(full_pos)
    full_vel[:, cmd.joint_ids] = motion.joint_vel[frames]
    robot.write_joint_position_to_sim_index(position=full_pos, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=full_vel, env_ids=env_ids)
    root_pose = torch.cat([motion.body_pos_w[frames, 0] + env.scene.env_origins, motion.body_quat_w[frames, 0]], dim=-1)
    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat([motion.body_lin_vel_w[frames, 0], motion.body_ang_vel_w[frames, 0]], -1), env_ids=env_ids)
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(env.physics_dt)
    n_b = cmd.robot_body_pos_w.shape[1]
    sim_b = Q.quat_apply_inverse(cmd.robot_anchor_quat_w[:, None, :].expand(-1, n_b, -1), cmd.robot_body_pos_w - cmd.robot_anchor_pos_w[:, None, :])
    err_pos.append(torch.norm(sim_b - cmd.body_pos_b, dim=-1))
    err_joint.append(torch.abs(cmd.robot_joint_pos - cmd.joint_pos))
ep = torch.cat(err_pos); ej = torch.cat(err_joint)
print(f"frames {T}  body_pos_b 오차: mean {ep.mean().item()*100:.2f} cm  max {ep.max().item()*100:.2f} cm  (바디별 max: {[round(v*100,1) for v in ep.amax(dim=0).tolist()]})")
print(f"joint 오차: mean {ej.mean().item():.4f} rad  max {ej.max().item():.4f} rad")
env.close()
simulation_app.close()
```

- [ ] **Step 2: 실행·판정**

Run: `~/IsaacLab/isaaclab.sh -p scripts/replay_npz.py --headless --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz 2>&1 | grep -v "^\[INFO\]\|^\[WARNING\]" | tail -5`
Expected: `body_pos_b 오차 mean < 1.0 cm, max < 3.0 cm`, joint 오차 max < 0.02 rad. 크면 (a) 특정 바디만 크다 → USD 링크 프레임이 MJCF 와 다름(NPZ 를 만든 GMR MJCF 와 USD 의 프레임 차이 — `sync_mjcf_from_isaaclab.py` 로 동기화된 모델이므로 원칙적으로 0 이어야 함), (b) 전부 크다 → xyzw/link-COM 문제. 결과 수치를 커밋 메시지에 남긴다.

- [ ] **Step 3: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/scripts/replay_npz.py && git commit -m "feat(wbt): NPZ 운동학 재생 검증 스크립트 (body_pos_b 오차 X.XX cm)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 10: `scripts/train.py` · `scripts/tail_tb.py` — 교사 PPO 스모크(300 iter)

**Files:**
- Create: `scripts/train.py`, `scripts/tail_tb.py`

**Interfaces:**
- `train.py` CLI: `--task --motion_file --num_envs --max_iterations --seed --run_name --distill --load_run --load_checkpoint` + AppLauncher. 로그 `igris_c_wbt/logs/rsl_rl/<experiment>/<YYYY-mm-dd_HH-MM-SS>_<run_name>/{model_*.pt, params/env.yaml, params/agent.yaml, events.*}`
- `tail_tb.py <run_dir> [--tags ...]`: 최신 스칼라 표

- [ ] **Step 1: train.py**

```python
# scripts/train.py
"""교사 PPO / 학생 증류 학습 (Isaac Lab 3.0 train_rsl_rl.py 흐름, hydra 없이).
    교사: ~/IsaacLab/isaaclab.sh -p scripts/train.py --headless --task Igris-Tracking-Flat-v0 --motion_file <npz> --run_name box_teacher
    증류: ~/IsaacLab/isaaclab.sh -p scripts/train.py --headless --task Igris-Tracking-Flat-Distill-v0 --distill --motion_file <npz> \
             --load_run <교사 run 디렉터리명> --load_checkpoint model_3000.pt --run_name box_student
"""
import argparse
import os
from datetime import datetime
from importlib import metadata

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--run_name", default="")
parser.add_argument("--distill", action="store_true", help="rsl_rl_cfg_entry_point 대신 증류 cfg 사용, 교사 체크포인트 로드")
parser.add_argument("--load_run", default=".*", help="교사(또는 재개) run 디렉터리 정규식 — 실험 디렉터리 기준")
parser.add_argument("--load_experiment", default="igris_c_tracking", help="교사 체크포인트가 있는 experiment_name")
parser.add_argument("--load_checkpoint", default="model_.*.pt")
parser.add_argument("--resume", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

import igris_c_wbt  # noqa: E402
import igris_c_wbt.tasks  # noqa: E402,F401
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

entry = "rsl_rl_distillation_cfg_entry_point" if args.distill else "rsl_rl_cfg_entry_point"
env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
agent_cfg = load_cfg_from_registry(args.task, entry)
if args.seed is not None:
    agent_cfg.seed = args.seed
if args.max_iterations is not None:
    agent_cfg.max_iterations = args.max_iterations
agent_cfg.run_name = args.run_name
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
env_cfg.seed = agent_cfg.seed
env_cfg.commands.motion.motion_file = os.path.abspath(args.motion_file)

log_root = str(igris_c_wbt.LOG_ROOT / agent_cfg.experiment_name)
run_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else "")
log_dir = os.path.join(log_root, run_dir)
os.makedirs(log_dir, exist_ok=True)
env_cfg.log_dir = log_dir

resume_path = None
if args.distill or args.resume:
    src_root = str(igris_c_wbt.LOG_ROOT / (args.load_experiment if args.distill else agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(src_root, args.load_run, args.load_checkpoint)
    print(f"[train] 체크포인트 로드: {resume_path}")

env = gym.make(args.task, cfg=env_cfg)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
Runner = DistillationRunner if args.distill else OnPolicyRunner
runner = Runner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
if resume_path is not None:
    runner.load(resume_path)
dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
print(f"[train] log_dir={log_dir} iterations={agent_cfg.max_iterations} envs={env.num_envs}")
runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
env.close()
simulation_app.close()
```

- [ ] **Step 2: tail_tb.py**

```python
# scripts/tail_tb.py
"""tensorboard 이벤트 파일의 최신 스칼라를 표로. 백그라운드 학습 모니터용 (sim 불필요, 어느 파이썬이든 tensorboard 만 있으면 됨).
    ~/IsaacLab/isaaclab.sh -p scripts/tail_tb.py logs/rsl_rl/igris_c_tracking/<run> [--every 100]
"""
import argparse
import glob
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT_TAGS = ["Train/mean_reward", "Train/mean_episode_length", "Loss/value", "Loss/surrogate", "Loss/behavior",
                "Policy/mean_std", "Episode_Termination/anchor_pos", "Episode_Termination/anchor_ori",
                "Episode_Termination/ee_body_pos", "Episode_Termination/time_out",
                "Metrics/motion/error_anchor_pos", "Metrics/motion/error_body_pos", "Metrics/motion/error_joint_pos",
                "Metrics/motion/sampling_entropy", "Perf/total_fps"]

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)
ap.add_argument("--every", type=int, default=0, help="N iter 간격 히스토리 (0=최신만)")
args = ap.parse_args()
files = sorted(glob.glob(os.path.join(args.run_dir, "events.out.tfevents.*")))
if not files:
    raise SystemExit(f"이벤트 파일 없음: {args.run_dir}")
acc = EventAccumulator(args.run_dir, size_guidance={"scalars": 0})
acc.Reload()
have = set(acc.Tags()["scalars"])
for tag in args.tags:
    if tag not in have:
        continue
    ev = acc.Scalars(tag)
    if args.every:
        pts = [e for e in ev if e.step % args.every == 0] or ev[-1:]
        print(f"{tag}: " + "  ".join(f"{e.step}:{e.value:.3f}" for e in pts[-12:]))
    else:
        print(f"{tag:45s} step {ev[-1].step:6d}  {ev[-1].value:.4f}")
```

- [ ] **Step 3: 교사 스모크 300 iter (전경 실행, 4096 env — OOM 이면 2048)**

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt
~/IsaacLab/isaaclab.sh -p scripts/train.py --headless --task Igris-Tracking-Flat-v0 --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz --max_iterations 300 --run_name smoke 2>&1 | grep -v "^\[INFO\]\|^\[WARNING\]" | tail -30
RUN=$(ls -td logs/rsl_rl/igris_c_tracking/*_smoke | head -1); ~/IsaacLab/isaaclab.sh -p scripts/tail_tb.py $RUN --every 50
```
Expected: `Train/mean_reward` 가 iter 0 → 300 사이에 상승, `Episode_Termination/anchor_pos+anchor_ori+ee_body_pos` 합이 하락, `Perf/total_fps` 기록(4096 env 기준 값을 README 에 남긴다 — 1단계 소요 시간 추정 근거).

- [ ] **Step 4: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/scripts/train.py igris/igris_c_wbt/scripts/tail_tb.py && git commit -m "feat(wbt): 학습 스크립트(PPO/증류) + tensorboard tail; 교사 300 iter 스모크 통과

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 11: 학생 ONNX 내보내기 · 평가 스크립트

**Files:**
- Create: `igris_c_wbt/utils/exporter.py`, `scripts/export_student.py`, `scripts/play.py`
- Test: `tests/test_exporter.py`

**Interfaces:**
- `exporter.export_student_onnx(model: MLPModel, path: str, metadata: dict[str, str] | None = None) -> str` — 그래프 `obs`[1,obs_dim] → 정규화(Sub/Div) → MLP → `actions`[1,act_dim], opset 18, `dynamo=False`; `metadata` 는 `onnx.StringStringEntryProto` 로 부착
- `exporter.build_metadata(env, run_path: str) -> dict[str, str]` — 로브로스 키 13개
- `exporter.csv(values, decimals=3) -> str`
- `play.py` CLI: `--task Igris-Tracking-Flat-Eval-v0 --motion_file --checkpoint <pt> [--distill] --num_envs 100` → 생존율·오차 JSON 출력, `--export <onnx>` 시 학생 ONNX 내보내기(--distill 전용)

- [ ] **Step 1: 실패하는 테스트 (sim 비의존: MLPModel 을 더미 obs 로 구성)**

```python
# tests/test_exporter.py
import numpy as np
import onnx
import pytest
import torch
from tensordict import TensorDict

from igris_c_wbt.utils.exporter import csv, export_student_onnx


def make_student(obs_dim=1601, act_dim=23):
    from rsl_rl.models import MLPModel
    obs = TensorDict({"student": torch.randn(4, obs_dim)}, batch_size=[4])
    m = MLPModel(obs, {"student": ["student"]}, "student", act_dim, hidden_dims=[512, 512, 256, 128], activation="elu",
                 obs_normalization=True, distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.1})
    with torch.no_grad():
        m.obs_normalizer._mean.normal_(); m.obs_normalizer._std.uniform_(0.5, 2.0)
    return m.eval()


def test_export_graph_contract(tmp_path):
    m = make_student()
    meta = {"joint_names": "a,b", "action_scale": "0.25", "observation_history_lengths": csv([20] * 5 + [1] * 7)}
    path = export_student_onnx(m, str(tmp_path / "student.onnx"), meta)
    g = onnx.load(path)
    assert [i.name for i in g.graph.input] == ["obs"] and [o.name for o in g.graph.output] == ["actions"]
    assert [d.dim_value for d in g.graph.input[0].type.tensor_type.shape.dim] == [1, 1601]
    assert [d.dim_value for d in g.graph.output[0].type.tensor_type.shape.dim] == [1, 23]
    assert {op.version for op in g.opset_import if op.domain == ""} == {18}
    assert {p.key: p.value for p in g.metadata_props}["action_scale"] == "0.25"
    assert {p.key: p.value for p in g.metadata_props}["observation_history_lengths"].startswith("20.000,20.000")
    ops = {n.op_type for n in g.graph.node}
    assert {"Sub", "Div", "Gemm", "Elu"} <= ops


def test_export_matches_torch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    m = make_student()
    path = export_student_onnx(m, str(tmp_path / "s.onnx"))
    x = torch.randn(1, 1601)
    with torch.no_grad():
        ref = m(TensorDict({"student": x}, batch_size=[1])).numpy()
    out = ort.InferenceSession(path).run(None, {"obs": x.numpy()})[0]
    assert np.allclose(out, ref, atol=1e-4)


def test_csv_format():
    assert csv([1, 2.5, -0.33333]) == "1.000,2.500,-0.333"
```

- [ ] **Step 2: 실패 확인**

Run: `~/IsaacLab/isaaclab.sh -p -m pytest tests/test_exporter.py -q`
Expected: FAIL — `ModuleNotFoundError: igris_c_wbt.utils.exporter`

- [ ] **Step 3: exporter.py**

```python
# igris_c_wbt/utils/exporter.py
"""학생 MLPModel → 배포 ONNX (student_130.onnx 와 같은 계약: obs[1,1601] → actions[1,23], opset 18,
정규화가 그래프에 포함, 로브로스 메타데이터 키)."""
from __future__ import annotations

import copy
import os

import onnx
import torch
import torch.nn as nn


def csv(values, decimals: int = 3) -> str:
    return ",".join(f"{float(v):.{decimals}f}" for v in values)


class _StudentExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm = copy.deepcopy(model.obs_normalizer)
        self.mlp = copy.deepcopy(model.mlp)

    def forward(self, obs):
        return self.mlp(self.norm(obs))


def export_student_onnx(model, path: str, metadata: dict[str, str] | None = None, verbose: bool = False) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wrapper = _StudentExport(model).to("cpu").eval()
    dummy = torch.zeros(1, model.obs_dim)
    torch.onnx.export(wrapper, dummy, path, export_params=True, opset_version=18, verbose=verbose,
                      input_names=["obs"], output_names=["actions"], dynamic_axes=None, dynamo=False)
    if metadata:
        g = onnx.load(path)
        for k, v in metadata.items():
            entry = g.metadata_props.add()
            entry.key, entry.value = k, str(v)
        onnx.save(g, path)
    return path


def build_metadata(env, run_path: str) -> dict[str, str]:
    """robros_lab attach_onnx_metadata 와 같은 키. env 는 학생 그룹이 있는 env(Distill/Eval)."""
    robot = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    jids = list(term._joint_ids)
    joint_names = [robot.joint_names[i] for i in jids]
    stiffness = robot.data.joint_stiffness.torch[0, jids].tolist()
    damping = robot.data.joint_damping.torch[0, jids].tolist()
    nominal = getattr(robot.data, "default_joint_pos_nominal", None)
    default = (nominal[jids] if nominal is not None else robot.data.default_joint_pos.torch[0, jids]).tolist()
    group = "student"
    obs_names = list(env.observation_manager.active_terms[group])
    cfgs = env.cfg.observations.student
    hist = [max(1, int(getattr(getattr(cfgs, n), "history_length", 0) or 1)) for n in obs_names]
    cmd_cfg = env.cfg.commands.motion
    scale = term._scale
    scale_str = f"{float(scale):.3g}" if not torch.is_tensor(scale) else csv(scale[0].tolist())
    return {
        "run_path": run_path,
        "joint_names": ",".join(joint_names),
        "joint_stiffness": csv(stiffness), "joint_damping": csv(damping),
        "default_joint_pos": csv(default),
        "command_names": "motion",
        "observation_group_names": group,
        "observation_names": ",".join(obs_names),
        "observation_history_lengths": csv(hist),
        "action_scale": scale_str,
        "anchor_body_name": cmd_cfg.anchor_body_name,
        "body_name_patterns": ",".join(cmd_cfg.body_names),
        "resolved_body_names": ",".join(cmd_cfg.body_names),
    }
```

- [ ] **Step 4: 테스트 통과 (onnxruntime 설치 후 두 번째 테스트도 실행)**

```bash
cd ~/IsaacLab && ./isaaclab.sh -p -m pip install -q onnxruntime
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt && ~/IsaacLab/isaaclab.sh -p -m pytest tests -q
```
Expected: 16 passed (`dynamo=False` 를 torch 가 거부하면 인자를 빼고 `torch.onnx.export` 기본으로 시도한 뒤 opset 을 확인한다)

- [ ] **Step 5: play.py (평가 + 내보내기)**

```python
# scripts/play.py
"""체크포인트 평가(clip 처음부터 결정적 재생) + 학생 ONNX 내보내기.
    교사: ~/IsaacLab/isaaclab.sh -p scripts/play.py --headless --motion_file <npz> --checkpoint logs/.../model_3000.pt
    학생: ... --distill --checkpoint logs/.../igris_c_tracking_student/<run>/model_1500.pt --export exports/<run>/student.onnx
"""
import argparse
import json
import os
from importlib import metadata

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-Eval-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--distill", action="store_true", help="학생 체크포인트 평가(student 그룹으로 행동)")
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--export", default=None, help="학생 ONNX 경로 (--distill 전용)")
parser.add_argument("--episodes", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

import igris_c_wbt.tasks  # noqa: E402,F401
from igris_c_wbt.utils.exporter import build_metadata, export_student_onnx  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

entry = "rsl_rl_distillation_cfg_entry_point" if args.distill else "rsl_rl_cfg_entry_point"
env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.commands.motion.motion_file = os.path.abspath(args.motion_file)
agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args.task, entry), metadata.version("rsl-rl-lib"))
# clip 길이만큼 한 에피소드 (Eval env 는 끝 프레임 홀드)
import numpy as np  # noqa: E402
d = np.load(args.motion_file, allow_pickle=False)
clip_len = int(np.diff(d["clip_offsets"]).max())
env_cfg.episode_length_s = clip_len / float(d["fps"])
env = gym.make(args.task, cfg=env_cfg)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
Runner = DistillationRunner if args.distill else OnPolicyRunner
runner = Runner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint, load_cfg={"student": True, "teacher": True} if args.distill else None)
policy = runner.get_inference_policy(device=env.unwrapped.device)
raw = env.unwrapped
cmd = raw.command_manager.get_term("motion")
results = []
for ep in range(args.episodes):
    obs, _ = env.reset()
    survived = torch.ones(args.num_envs, dtype=torch.bool, device=raw.device)
    errs = {k: [] for k in ("error_anchor_pos", "error_body_pos", "error_joint_pos")}
    for t in range(clip_len):
        with torch.inference_mode():
            act = policy(obs)
            obs, rew, dones, extras = env.step(act)
            policy.reset(dones)
        terminated = raw.termination_manager.terminated
        survived &= ~terminated
        for k in errs:
            errs[k].append(cmd.metrics[k][survived].mean().item() if survived.any() else float("nan"))
    results.append({"survival": survived.float().mean().item(), **{k: float(np.nanmean(v)) for k, v in errs.items()}})
summary = {k: float(np.mean([r[k] for r in results])) for k in results[0]}
print("EVAL " + json.dumps({"checkpoint": args.checkpoint, "clip_len": clip_len, "num_envs": args.num_envs, **summary}))
if args.export:
    if not args.distill:
        raise SystemExit("--export 는 --distill 학생 체크포인트에만")
    meta = build_metadata(raw, args.checkpoint)
    path = export_student_onnx(policy, args.export, meta)
    print(f"EXPORT {path}")
env.close()
simulation_app.close()
```
`runner.load(..., load_cfg=...)` 는 증류 체크포인트에서 optimizer/iteration 을 건너뛰기 위한 것이다(평가엔 불필요).

- [ ] **Step 6: 스모크 체크포인트로 play 실행 확인 + 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt
CK=$(ls -t logs/rsl_rl/igris_c_tracking/*_smoke/model_*.pt | head -1)
~/IsaacLab/isaaclab.sh -p scripts/play.py --headless --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz --checkpoint $CK --num_envs 32 2>&1 | grep -E "^EVAL"
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/igris_c_wbt/utils/exporter.py igris/igris_c_wbt/scripts/play.py igris/igris_c_wbt/scripts/export_student.py igris/igris_c_wbt/tests/test_exporter.py 2>/dev/null; git add igris/igris_c_wbt/igris_c_wbt/utils/exporter.py igris/igris_c_wbt/scripts/play.py igris/igris_c_wbt/tests/test_exporter.py && git commit -m "feat(wbt): 학생 ONNX 내보내기(로브로스 메타데이터) + 평가 스크립트

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```
(`scripts/export_student.py` 는 별도 파일 없이 `play.py --export` 로 대체한다 — 스펙 §8 의 이름은 이 기능을 가리킨다.)

---

### Task 12: ③ 1단계 — 단일 clip 교사 → 증류 → ONNX → sim_local 검증 (백그라운드)

**Files:**
- Create: `sim_local/params_teleop_wbt.yaml`, `igris_c_wbt/README.md`
- 산출(미커밋): `logs/rsl_rl/igris_c_tracking/<t>_box_teacher/model_3000.pt`, `logs/rsl_rl/igris_c_tracking_student/<t>_box_student/model_1500.pt`, `exports/box_student/student.onnx`, `sim_local/videos/box_pickup_wbt_*.mp4`

- [ ] **Step 1: 교사 PPO 백그라운드 실행**

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_wbt
nohup setsid ~/IsaacLab/isaaclab.sh -p scripts/train.py --headless --task Igris-Tracking-Flat-v0 --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz --max_iterations 3000 --run_name box_teacher > logs/box_teacher.out 2>&1 < /dev/null &
echo $! > logs/box_teacher.pid
```
모니터: `RUN=$(ls -td logs/rsl_rl/igris_c_tracking/*_box_teacher | head -1); ~/IsaacLab/isaaclab.sh -p scripts/tail_tb.py $RUN --every 250` 을 30분 간격으로. 완료 판정: `model_3000.pt` 존재 + 프로세스 종료. 실패(NaN, 크래시)면 `logs/box_teacher.out` 꼬리를 보고 재실행.

- [ ] **Step 2: 교사 평가**

```bash
CK=$(ls -td logs/rsl_rl/igris_c_tracking/*_box_teacher | head -1)/model_3000.pt
~/IsaacLab/isaaclab.sh -p scripts/play.py --headless --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz --checkpoint $CK --num_envs 100 2>&1 | grep -E "^EVAL"
```
Expected: `survival ≥ 0.8, error_body_pos < 0.10, error_anchor_pos < 0.15`. 미달이면 6000 iter 로 `--resume`(재개 지원은 `--resume --load_run <run>`) 하거나 보상 std 를 조정하지 말고 결과를 그대로 기록한 뒤 증류로 진행(정책이 부분적으로만 추종해도 파이프라인 검증은 가능).

- [ ] **Step 3: 학생 증류 백그라운드 실행**

```bash
TEACHER_RUN=$(basename $(ls -td logs/rsl_rl/igris_c_tracking/*_box_teacher | head -1))
nohup setsid ~/IsaacLab/isaaclab.sh -p scripts/train.py --headless --distill --task Igris-Tracking-Flat-Distill-v0 --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz --load_run $TEACHER_RUN --load_checkpoint model_3000.pt --max_iterations 1500 --run_name box_student > logs/box_student.out 2>&1 < /dev/null &
```
모니터: `Loss/behavior` 하락, `Train/mean_reward` 가 교사 수준으로 접근.

- [ ] **Step 4: 학생 평가 + ONNX**

```bash
SK=$(ls -td logs/rsl_rl/igris_c_tracking_student/*_box_student | head -1)/model_1500.pt
~/IsaacLab/isaaclab.sh -p scripts/play.py --headless --distill --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz --checkpoint $SK --num_envs 100 --export exports/box_student/student.onnx 2>&1 | grep -E "^EVAL|^EXPORT"
~/IsaacLab/isaaclab.sh -p -c "import onnx; g=onnx.load('exports/box_student/student.onnx'); print([(i.name,[d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.graph.input], [(o.name,[d.dim_value for d in o.type.tensor_type.shape.dim]) for o in g.graph.output]); print({p.key:p.value[:40] for p in g.metadata_props})"
```
Expected: `survival ≥ 0.7`; ONNX `obs [1,1601] → actions [1,23]`, 메타데이터 13 키.

- [ ] **Step 5: sim_local 재생 (C++ 노드 + MuJoCo)**

`sim_local/params_teleop_wbt.yaml` = `params_teleop_wristhold.yaml` 복사 후 `policy.onnx_path: "/igris/igris_c_wbt/exports/box_student/student.onnx"` 로 변경. 그 다음 `sim_local/README.md` "텔레옵 녹화 pkl 재생" 절차 그대로(정책 노드만 `--config /igris/sim_local/params_teleop_wbt.yaml`), 퍼블리셔 `--pkl /igris/retargeting/teleop/box_pickup.clean.pkl`, 녹화 `videos/box_pickup_wbt.npz`, 지표 `tools/replay_metrics.py`, 렌더 `render_replay.py` → `videos/box_pickup_wbt_replay.mp4`, 비교 hstack `videos/box_pickup_wbt_compare.mp4`(좌 `box_pickup_clean_ref.mp4`). 정책 로그에서 `action_hz=50`·ONNX 로드 라인 확인. 학습 중이면 GPU 가 바쁘므로 학습이 끝난 뒤 실행한다.
Expected(스펙 §10): 기립 유지·완주(낙상 없음) + 발 들림 ≥ 2 회 또는 yaw 추종률 ≥ 50 %. 미달이면 수치와 원인 가설(교사 성능/증류 gap/sim 차이)을 README 에 기록.

- [ ] **Step 6: README + 커밋**

`igris_c_wbt/README.md`: 설치, 명령 6개(smoke/replay/train/play/export/tail), 결과 표(교사 EVAL, 학생 EVAL, sim_local 지표, 소요 시간·fps). `sim_local/README.md` 에 "학습 학생(student.onnx) 재생 (날짜)" 절 추가.

```bash
cd /home/rcv/workspace/Project_Humanoid && git add igris/igris_c_wbt/README.md igris/sim_local/params_teleop_wbt.yaml igris/sim_local/README.md && git commit -m "docs(wbt): 단일 clip 교사→학생→ONNX→sim_local 결과

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 13: ③ 2단계 — AMASS 서브셋 혼합 학습 (1단계 결과 후 파라미터 확정)

- [ ] **Step 1: 혼합 NPZ 생성** — `retargeting/tools/pkl_to_npz.py --segments qc/segments.jsonl --segments-root retargeted --max-clips 100 box_pickup.clean.pkl(teleop/) --weight box_pickup.clean=10 --out npz/mix100.npz --check` (clip 수 N 은 1단계 `Perf/total_fps` 로 3000 iter 가 24 h 안에 끝나도록 정한다)
- [ ] **Step 2: 교사 PPO** — `--motion_file npz/mix100.npz --max_iterations 10000 --run_name mix_teacher` 백그라운드, `Metrics/motion/sampling_entropy` 로 적응 샘플링 동작 확인
- [ ] **Step 3: 증류 → ONNX → sim_local** — 1단계와 동일 절차, box_pickup + AMASS 회귀(무술/사진 클립) 재생
- [ ] **Step 4: 결과 기록·커밋·메모리 갱신** — README 표에 2단계 행 추가, 메모리 `teleop-motion-training-pipeline.md` 를 ②③ 상태로 갱신
