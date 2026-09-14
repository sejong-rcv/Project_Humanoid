# igris_curobo ← igris_pyroki 신규 기능 이식 (cuRobo 백엔드) 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 팀원 브랜치 `origin/feat/igris-palm-facing` 의 `igris_pyroki` 신규 기능(손목/팔/waist-assist 솔버, palm 파이프라인, object-centric grasp-lock, VIVE neutral 프리뷰, 궤적 프로파일 스택)을 cuRobo 백엔드 패키지 `igris/igris_curobo`(파이썬 패키지 `igris_ik`)에 같은 공개 계약으로 제공하고, 궤적 프로파일을 ZMQ 브리지로 sim/실기에서 실행하는 CLI 를 추가한다.

**Architecture:** 범용 `HandIK`(활성 관절 부분집합 + `l/r_hand_root` 양손 목표 + 잠긴 관절을 시드 값으로 런타임 재잠금 + solve 마다 rest 목표/가중 갱신) 하나를 cuRobo 위에 만들고 pyroki 의 솔버 이름(`BimanualIK`, `WristOrientationIK`, `WristAxisAlignmentIK`, `WaistAssistedBimanualIK`)을 그 위에 얹는다. JAX 를 쓰지 않는 원본 모듈은 import 만 바꿔 복사한다. 실기 상태·명령은 기존 ZMQ 브리지(`robot_io`/`robot_control`/`RobotMonitor`)로 흐르고, `RobotMonitor` 에는 관절 목표 주입 메서드 하나만 더한다. 기존 `UpperBodyIK`·`IKConfig` 기본값·로봇 모니터 튜닝은 바꾸지 않는다.

**Tech Stack:** Python 3.11, cuRobo 0.8.0+13(`~/workspace/curobo`, 수정 금지), torch CUDA, numpy, yourdfpy, pyzmq, viser(선택), pytest. GPU RTX 4090.

**Spec:** `igris/docs/superpowers/specs/2026-09-07-igris-curobo-pyroki-port-design.md` (§1 원본 정리, §3 결정 1–11)

## Global Constraints

- 작업 리포 `/home/rcv/workspace/Project_Humanoid`, 브랜치 `feat/igris-curobo`, 패키지 `igris/igris_curobo`(모든 아래 경로는 이 디렉터리 기준). `igris/igris_pyroki` 는 **읽지도 수정하지도 않는다** — 원본은 스크래치 사본 `PF=/tmp/claude-1000/-home-rcv-workspace-Project-Humanoid-igris/125715ca-d1ba-4939-aabc-1ca3446867a8/scratchpad/pf/igris/igris_pyroki` 에서 읽는다(`$PF/src/igris_pyroki/...`, `$PF/tests/...`).
- 실행 환경: `cd ~/workspace/curobo && source .venv/bin/activate`; 설치는 `uv pip install -e /home/rcv/workspace/Project_Humanoid/igris/igris_curobo --no-deps`(이미 editable 설치돼 있음, 새 console script 를 추가한 Task 뒤에만 재실행). pip 바이너리 없음(`uv pip`).
- 테스트: 패키지 루트에서 `python -m pytest tests/<file> -v`. 실제 솔버 테스트는 파일 머리에 `from tests.cuda import CUDA_AVAILABLE` + `@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")`(클래스 데코레이터) 또는 모듈 수준 `pytest.importorskip("torch")` + `pytest.skip("CUDA required", allow_module_level=True)` 관례를 따른다(기존 `tests/test_ik_solver.py` 참고).
- "복사·이식" 지시는: `cp $PF/src/igris_pyroki/X.py src/igris_ik/X.py` 후 `sed -i 's/igris_pyroki/igris_ik/g'`, 그 다음 Task 에 적힌 기능 수정만 적용. 원본 docstring/주석의 PyRoki 언급은 cuRobo 로 고친다. 무관한 리팩터링 금지.
- cuRobo API 는 소스에서 시그니처 확인: `~/workspace/curobo/curobo/_src/solver/solver_ik.py`, `_src/kinematics/…/kinematics.py`(`get_link_poses`, `update_kinematics_config`, `lock_jointstate`), `_src/cost/tool_pose_criteria.py`, `_src/cost/wp_tool_pose.py`(회전 오차 = `q_cur·q_goal⁻¹` 벡터부 × 축 가중치 → **base 프레임 축**). 기존 패키지 `src/igris_ik/ik.py`(`_optimizer_config`, `_enable_rest_cost`, `_set_rest_target`, `_rest_target_pointers`, `UpperBodyIK`)와 `model.py` 가 정본 패턴이다.
- 관절 순서: SDK 31축(`constants.SDK_JOINT_NAMES`), URDF 이름 `constants.URDF_JOINT_NAMES`(같은 순서). 팔 15–28, 손목 `[19,20,21,26,27,28]`, 허리 0–2, 다리 3–14, 목 29–30.
- 한글 링크명(`l_hand_본체1_5`)이 URDF 에 있다. 파일 입출력 `encoding="utf-8"`.
- 커밋 메시지 끝:
  ```
  Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01BVj8gxXCrgwDZnQfsFGdP1
  ```
- 성능: `BimanualIK` 로컬 solve p95 < 11 ms, 손목-only < 5 ms, 재잠금 1회 < 0.5 s.
- 기존 테스트 회귀 없음(`python -m pytest tests -q`, 0904 기준 179 passed / 3 skipped).

---

## 파일 구조

```
src/igris_ik/
  geometry.py        [T1 수정] HandPoses, PoseDelta, UpperBodyPoses
  constants.py       [T1 수정] WRIST_SDK_INDICES
  _rigid.py          [T1 신규(복사)] 쿼터니언/포즈 유틸
  result.py          [T1 수정] HandIKDiagnostics, WaistAssistDiagnostics
  model.py           [T2 수정] active_joints/tool_frames 인수, relock(), forward_full()
  hand_ik.py         [T3 신규] HandIKConfig, HandIK, BimanualIK, WristOrientationIK, WristAxisAlignmentIK
  palm_alignment.py, hand_ground_alignment.py, palm_facing.py, palm_approach.py, palm_twist.py [T4 복사]
  waist_assist.py    [T5 신규] apply_palm_facing(복사) + WaistAssistConfig + WaistAssistedBimanualIK
  palm_contact.py, grasp_alignment.py, grasp_approach.py, object_pose.py, object_control.py,
  vr_object_fusion.py, live_grasp.py                                   [T6 복사(+1 함수 재작성)]
  realtime/{tracker_packet,zmq_transport,transforms,home,neutral,target_generator,teleop,
            teleop_log,virtual_bridge,fixed_waist}.py                  [T7 복사]
  robot/__init__.py, robot/{trajectory,trajectory_planner,trajectory_executor,experiment_log}.py [T8 복사]
  gui/live_grasp.py, gui/vr_neutral.py, gui/real_palm_align.py, gui/_viser_compat.py [T9]
  gui/robot_monitor.py                                                  [T10 수정] set_arm_joint_targets
  realtime/arm_trajectory.py                                            [T10 신규]
  cli.py             [T9, T10 수정]  __init__.py, realtime/__init__.py, gui/__init__.py [T9, T11]
tests/  각 Task 의 테스트(원본 tests 이식 + 신규)
README.md, pyproject.toml [T11]
```

---

### Task 1: 공용 타입 — HandPoses/PoseDelta/UpperBodyPoses, WRIST 인덱스, _rigid, 진단 타입

**Files:**
- Modify: `src/igris_ik/geometry.py`, `src/igris_ik/constants.py`, `src/igris_ik/result.py`
- Create: `src/igris_ik/_rigid.py`
- Test: `tests/test_geometry.py`(추가), `tests/test_rigid.py`(신규), `tests/test_targets_result.py`(추가)

**Interfaces:**
- Produces: `geometry.HandPoses(left: Pose, right: Pose)`, `geometry.PoseDelta(position, wxyz).identity()/.apply(pose)`, `geometry.UpperBodyPoses(torso, left, right)`; `constants.WRIST_SDK_INDICES = [19,20,21,26,27,28]`; `_rigid.{quaternion_multiply, quaternion_conjugate, rotate_vector, compose_pose, inverse_pose, relative_pose, quaternion_angle, slerp_wxyz}`; `result.HandIKDiagnostics(solve_time_s, left_position_error_m, right_position_error_m, left_orientation_error_rad, right_orientation_error_rad, used_global)` + 프로퍼티 `max_position_error_m`, `max_orientation_error_rad`, `max_hand_position_error_m`, `max_hand_orientation_error_rad`; `result.WaistAssistDiagnostics(HandIKDiagnostics)` + 필드 `max_reach_ratio, pitch_assistance, waist_yaw_rad, waist_pitch_rad, palm_facing_weight, palm_angle_error_rad, finger_alignment_error_rad, hand_separation_m`(기본 0.0, 검증은 `$PF/src/igris_pyroki/result.py` 의 `WaistAssistDiagnostics.__post_init__` 그대로); `SolveResult.diagnostics` 타입 검사를 `IKDiagnostics | HandIKDiagnostics` 허용으로 완화.

- [ ] **Step 1: 실패하는 테스트**

`tests/test_geometry.py` 에 추가:
```python
def test_hand_poses_and_delta():
    from igris_ik.geometry import HandPoses, Pose, PoseDelta
    left = Pose([0.1, 0.2, 0.3], [1, 0, 0, 0])
    hands = HandPoses(left, Pose([0.1, -0.2, 0.3], [1, 0, 0, 0]))
    moved = PoseDelta([0.02, 0, 0], [1, 0, 0, 0]).apply(hands.left)
    np.testing.assert_allclose(moved.position, [0.12, 0.2, 0.3])
    assert PoseDelta.identity().apply(left).position.tolist() == left.position.tolist()
    with pytest.raises(ValueError):
        HandPoses(left, "no")

def test_upper_body_poses_requires_three_poses():
    from igris_ik.geometry import Pose, UpperBodyPoses
    p = Pose([0, 0, 0], [1, 0, 0, 0])
    assert UpperBodyPoses(p, p, p).torso is p
    with pytest.raises(ValueError):
        UpperBodyPoses(p, p, None)
```
`tests/test_rigid.py`: `$PF/tests/test_tracker_transforms.py` 를 복사해 `igris_pyroki.realtime.transforms` → `igris_ik._rigid` 로 바꾼다(그 파일이 검증하는 함수는 `_rigid` 와 동일 구현). 추가로:
```python
def test_slerp_endpoints_and_angle():
    from igris_ik._rigid import quaternion_angle, slerp_wxyz
    a = np.array([1.0, 0, 0, 0]); b = np.array([np.cos(0.5), 0, 0, np.sin(0.5)])
    np.testing.assert_allclose(slerp_wxyz(a, b, 0.0), a); np.testing.assert_allclose(slerp_wxyz(a, b, 1.0), b)
    assert abs(quaternion_angle(a, b) - 1.0) < 1e-12
```
`tests/test_targets_result.py` 에 추가:
```python
def test_hand_ik_diagnostics_properties():
    from igris_ik.result import HandIKDiagnostics, WaistAssistDiagnostics, SolveResult
    d = HandIKDiagnostics(0.01, 0.001, 0.002, 0.03, 0.04, used_global=False)
    assert d.max_position_error_m == 0.002 and d.max_hand_orientation_error_rad == 0.04
    w = WaistAssistDiagnostics(0.01, 0.001, 0.002, 0.03, 0.04, used_global=True, pitch_assistance=0.5)
    assert w.pitch_assistance == 0.5
    with pytest.raises(ValueError):
        WaistAssistDiagnostics(0.01, 0.001, 0.002, 0.03, 0.04, used_global=True, pitch_assistance=1.5)
    q = RobotConfiguration.from_sdk(np.zeros(31))
    assert SolveResult(q, True, True, (), d).diagnostics is d
```
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_geometry.py tests/test_rigid.py tests/test_targets_result.py -v` → ImportError/AttributeError.
- [ ] **Step 3: 구현** — `geometry.py`: `$PF/src/igris_pyroki/geometry.py` 의 `PoseDelta`, `HandPoses`, `UpperBodyPoses` 클래스를 그대로 붙인다(`_quaternion_multiply` 는 기존 `multiply_wxyz` 로 대체). `constants.py`: `WRIST_SDK_INDICES = np.asarray([19, 20, 21, 26, 27, 28], dtype=np.int32)` 추가 + 쓰기 금지 루프에 포함. `_rigid.py`: `$PF/src/igris_pyroki/_rigid.py` 복사(import 만 변경). `result.py`: `HandIKDiagnostics`(위 필드, `__post_init__` 은 `IKDiagnostics` 와 같은 유한·비음수 검사 + `used_global` bool), `WaistAssistDiagnostics(HandIKDiagnostics)`(원본 필드·검증 복사), `SolveResult.__post_init__` 의 `isinstance(self.diagnostics, IKDiagnostics)` 를 `(IKDiagnostics, HandIKDiagnostics)` 로.
- [ ] **Step 4: 통과 확인** — 위 명령 PASS, 그리고 `python -m pytest tests/test_targets_result.py tests/test_geometry.py tests/test_public_api.py -q` 회귀 없음.
- [ ] **Step 5: 커밋** — `git add src/igris_ik/{geometry,constants,result,_rigid}.py tests/test_{geometry,rigid,targets_result}.py` / `feat(igris_ik): HandPoses·PoseDelta·UpperBodyPoses, _rigid 유틸, HandIK 진단 타입`

---

### Task 2: RobotModel — 활성 관절 부분집합, 툴 프레임 덮어쓰기, 런타임 재잠금, 전축 FK

**Files:**
- Modify: `src/igris_ik/model.py`
- Test: `tests/test_model.py`(추가)

**Interfaces:**
- Consumes: 기존 `RobotModel(config: IKConfig)`, `build_robot_dict(config, urdf_path)`.
- Produces:
  - `build_robot_dict(config, urdf_path, *, active_joints: Sequence[str] | None = None, tool_frames: Sequence[str] | None = None) -> dict` — `active_joints` 가 주어지면 `lock_joints` = `URDF_JOINT_NAMES` 중 활성이 아닌 **모든** 관절 → 패키지 기본자세 값(waist_mode/neck_mode 무시), `tool_frames` 가 주어지면 `k["tool_frames"] = list(tool_frames)`.
  - `RobotModel(config, *, active_joints=None, tool_frames=None)`; 속성 `locked_joint_values: dict[str, float]`(현재 잠금값, relock 뒤 갱신).
  - `RobotModel.relock(values: Mapping[str, float]) -> "KinematicsParams"` — 잠긴 관절 이름→값(부분집합 허용) 으로 `robot_dict["kinematics"]["lock_joints"]` 갱신, `KinematicsCfg.from_robot_yaml_file(copy.deepcopy(robot_dict), device_cfg=...)` 로 재생성, 자기 `_kinematics.update_kinematics_config(new.kinematics_config)`, `locked_joint_values` 갱신, 새 `kinematics_config` 반환(솔버 rollout 에 적용용). 활성 관절 이름이 들어오면 `ValueError`.
  - `RobotModel.forward_full(q_sdk: Sequence[float]) -> dict[str, tuple[np.ndarray, np.ndarray]]` — 31축 SDK 배열을 받아 `tool_frames` 의 포즈를 **모든 관절 활성**인 별도 kinematics(`lock_joints = {}`, 지연 생성)로 계산. 잠금값과 무관하게 정확.

- [ ] **Step 1: 실패하는 테스트** (`tests/test_model.py` 에 추가; 파일의 기존 CUDA skip 관례 유지)
```python
class SubsetModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from igris_ik.ik_config import IKConfig
        from igris_ik.model import RobotModel
        cls.model = RobotModel(
            IKConfig(),
            active_joints=("l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
                           "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch"),
            tool_frames=("l_hand_root", "r_hand_root"),
        )

    def test_active_and_tool_frames(self):
        self.assertEqual(self.model.active_joint_names, ("l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
                                                         "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch"))
        self.assertEqual(self.model.tool_frames, ("l_hand_root", "r_hand_root"))
        self.assertIn("l_elbow_pitch", self.model.locked_joint_values)
        self.assertNotIn("l_wrist_yaw", self.model.locked_joint_values)

    def test_relock_moves_fk_and_full_fk_is_lock_independent(self):
        from igris_ik.assets import load_default_pose
        q_sdk = load_default_pose().q_sdk.copy()
        q_active = np.zeros(6)
        before = self.model.forward(q_active)["l_hand_root"][0]
        q_sdk[18] = -1.0   # l_elbow_pitch
        self.model.relock({"l_elbow_pitch": -1.0})
        after = self.model.forward(q_active)["l_hand_root"][0]
        self.assertGreater(np.linalg.norm(after - before), 0.05)
        self.assertAlmostEqual(self.model.locked_joint_values["l_elbow_pitch"], -1.0)
        q_sdk[19:22] = 0.0
        full = self.model.forward_full(q_sdk)["l_hand_root"][0]
        np.testing.assert_allclose(full, after, atol=1e-5)
        with self.assertRaises(ValueError):
            self.model.relock({"l_wrist_yaw": 0.1})

    def test_relock_is_fast(self):
        import time
        t0 = time.perf_counter(); self.model.relock({"l_elbow_pitch": -0.5}); dt = time.perf_counter() - t0
        self.assertLess(dt, 0.5)
```
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_model.py -v -k Subset` → TypeError(unexpected kwarg).
- [ ] **Step 3: 구현** — `build_robot_dict` 에 두 kwarg 추가(활성 집합이 주어지면 `lock = {name: float(default[name]) for name in URDF_JOINT_NAMES if name not in set(active_joints)}`; 다리 잠금값은 그 결과에 포함되므로 기존 `lock_joints` 를 덮는다). `RobotModel.__init__` 에 kwarg 전달·보관. `relock`:
```python
def relock(self, values):
    import copy
    from curobo.kinematics import KinematicsCfg
    lock = self.robot_dict["kinematics"]["lock_joints"]
    for name, value in values.items():
        if name not in lock:
            raise ValueError(f"{name} is not a locked joint")
        lock[name] = float(value)
    new = KinematicsCfg.from_robot_yaml_file(copy.deepcopy(self.robot_dict), device_cfg=self.device_cfg)
    self._kinematics.update_kinematics_config(new.kinematics_config)
    self.locked_joint_values = dict(lock)
    return new.kinematics_config
```
`forward_full`: 첫 호출에 `full = copy.deepcopy(self.robot_dict); full["kinematics"]["lock_joints"] = {}` 로 `Kinematics` 를 만들고(`self._full_kinematics`, `self._full_joint_names = tuple(kin.joint_names)`), 이후 `q_sdk` 를 `URDF_JOINT_NAMES.index(name)` 로 그 순서로 재배열해 `get_link_poses`. 반환 형식은 `forward` 와 동일.
- [ ] **Step 4: 통과 확인** — `python -m pytest tests/test_model.py tests/test_ik_solver.py -q` (기존 UpperBodyIK 회귀 없음).
- [ ] **Step 5: 커밋** — `feat(igris_ik): RobotModel 활성 관절 부분집합·툴 프레임·런타임 재잠금·전축 FK`

---

### Task 3: HandIK — cuRobo 양손 솔버와 pyroki 이름(BimanualIK/Wrist*)

**Files:**
- Create: `src/igris_ik/hand_ik.py`
- Test: `tests/test_hand_ik.py`(신규; `$PF/tests/test_solver.py`, `test_delta_solver.py`, `test_wrist_orientation.py` 를 합쳐 이식)

**Interfaces:**
- Consumes: Task 1 타입, Task 2 `RobotModel(config, active_joints=, tool_frames=)`, `relock`, `forward_full`; `ik.py` 의 `_optimizer_config`, `_enable_rest_cost`, `_set_rest_target`, `_rest_target_pointers`, `_orientation_error`(import 해서 재사용, 복사 금지).
- Produces:
```python
JOINT_SETS = {
  "arms": URDF_JOINT_NAMES[15:29],
  "wrists": ("l_wrist_yaw","l_wrist_roll","l_wrist_pitch","r_wrist_yaw","r_wrist_roll","r_wrist_pitch"),
  "arms_waist_yaw": ("waist_yaw",) + URDF_JOINT_NAMES[15:29],
  "arms_waist_yaw_pitch": ("waist_yaw","waist_pitch") + URDF_JOINT_NAMES[15:29],
}
@dataclass(frozen=True)
class HandIKConfig:
    joint_set: Literal["arms","wrists","arms_waist_yaw","arms_waist_yaw_pitch"] = "arms"
    position_axes_weight: tuple[float,float,float] = (1.0,1.0,1.0)
    rotation_axes_weight: tuple[float,float,float] = (1.0,1.0,1.0)   # base-frame axes
    max_position_error_m: float = 0.008
    max_orientation_error_rad: float = 0.08
    rest_weight: float = 5.0
    null_space_weight: Mapping[str,float] = {"arm":0.08,"waist_yaw":1.0,"waist_pitch":1.0}   # 그룹별
    lock_tolerance_rad: float = 1e-4
    control_dt_s: float = 1/90; velocity_limit_rad_s: Mapping[str,float] = {"arm":4.0,"waist":1.5}
    global_num_seeds: int = 32; local_num_iters: int = 100; recovery_after_frames: int = 5
    self_collision_check: bool = True; self_collision_buffer_m: float = 0.005; device: str = "cuda:0"
    # 별칭 프로퍼티: max_hand_position_error_m / max_hand_orientation_error_rad (waist-assist·object_control 이 읽음)
class HandIK:
    TOOL_FRAMES = ("l_hand_root", "r_hand_root")
    def __init__(self, config: HandIKConfig = HandIKConfig()) -> None
    @staticmethod default_configuration() -> RobotConfiguration
    sdk_limits: tuple[np.ndarray, np.ndarray]     # 31축 하한/상한(URDF, waist 는 IKConfig 한계), 읽기 전용
    def reset(self, q_sdk=None) -> None          # warm start 버림(다음 solve 는 global)
    def warmup(self, q_sdk) -> None
    def forward(self, q_sdk) -> HandPoses        # hand_root 포즈, forward_full 기반(어떤 q 에도 정확)
    def forward_upper_body(self, q_sdk) -> UpperBodyTargets   # left/right=hand_root, torso, head 포함(툴 프레임에 torso/head 를 함께 넣어 forward_full 로 계산)
    def solve(self, q_sdk, left: Pose, right: Pose) -> SolveResult   # diagnostics: HandIKDiagnostics, reasons ⊂ {"position_residual","orientation_residual","self_collision"}
    def solve_delta(self, q_sdk, left_delta: PoseDelta, right_delta: PoseDelta, *, reference: Literal["current","default"]) -> SolveResult
    # 하위 클래스가 쓰는 내부 훅
    def _solve_active(self, q_sdk: RobotConfiguration, left, right, *, rest_active: np.ndarray | None = None, rest_dof_weights: Sequence[float] | None = None) -> tuple[np.ndarray, bool, bool]  # (q_active 클립, collision_free, used_global)
class BimanualIK(HandIK):            # joint_set="arms"
RealtimeBimanualIK = BimanualIK      # 별칭(cuRobo 로컬 솔버가 이미 지연 상한)
class WristOrientationIK(HandIK):    # joint_set="wrists", position_axes_weight=(0,0,0)
class WristAxisAlignmentIK(WristOrientationIK):   # rotation_axes_weight=(1,1,0); reasons 의 orientation_residual 대신 "axis_residual"(hand_root Y축 각 오차 > max_orientation_error_rad); diagnostics 의 orientation error 필드 = 축 오차
```
잠금 규칙: `solve()` 는 `locked = {name: q_sdk[URDF index]}`(활성 아닌 몸체 관절 전부, 다리·목 포함)를 `model.locked_joint_values` 와 비교해 최대 차이 > `lock_tolerance_rad` 면 `new = model.relock(locked)` 후 두 솔버의 rollout 마다 `rollout.transition_model.robot_model.update_kinematics_config(new)`(같은 `kinematics_config` 객체는 한 번만, `id()` 로 중복 제거) 하고 `reset()`. 출력 `q_out = joint_map.active_to_sdk(q_active, q_sdk)` 이므로 잠긴 축은 입력값이 **비트 단위로** 통과한다.

- [ ] **Step 1: 실패하는 테스트** (`tests/test_hand_ik.py`, 모듈 수준 CUDA skip; 솔버는 `setUpClass` 에서 1회 생성 + `warmup`)
```python
class BimanualIKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from igris_ik.hand_ik import BimanualIK
        cls.ik = BimanualIK(); cls.q0 = cls.ik.default_configuration(); cls.ik.warmup(cls.q0)

    def test_forward_matches_full_fk_and_reach(self):
        hands = self.ik.forward(self.q0)
        r = self.ik.solve(self.q0, hands.left.translated([0.03, 0.0, 0.0]), hands.right.translated([0.0, -0.03, 0.02]))
        self.assertTrue(r.success, r.reasons)
        np.testing.assert_array_equal(r.q_sdk[FIXED_SDK_INDICES], self.q0.q_sdk[FIXED_SDK_INDICES])
        self.assertLess(r.diagnostics.max_position_error_m, 0.008)

    def test_unreachable_reports_position_residual(self):
        hands = self.ik.forward(self.q0)
        r = self.ik.solve(self.q0, hands.left.translated([5.0, 0, 0]), hands.right)
        self.assertFalse(r.success); self.assertIn("position_residual", r.reasons)

    def test_locked_joints_follow_the_seed(self):
        q = self.q0.q_sdk.copy(); q[0] = 0.3; q[2] = -0.2   # waist yaw/pitch
        hands = self.ik.forward(q)          # exact FK at the new waist
        r = self.ik.solve(q, hands.left.translated([0.02, 0, 0]), hands.right)
        self.assertTrue(r.success, r.reasons)
        np.testing.assert_array_equal(r.q_sdk[:3], q[:3])
        self.assertAlmostEqual(self.ik.model.locked_joint_values["waist_yaw"], 0.3)
        self.assertTrue(r.diagnostics.used_global)   # relock resets the warm start

    def test_solve_delta_reference_modes(self):
        from igris_ik.geometry import PoseDelta
        r = self.ik.solve_delta(self.q0, PoseDelta([0.02, 0, 0], [1, 0, 0, 0]), PoseDelta.identity(), reference="default")
        self.assertTrue(r.success)
        left = self.ik.forward(r.configuration).left.position - self.ik.forward(self.q0).left.position
        np.testing.assert_allclose(left, [0.02, 0, 0], atol=0.008)
        with self.assertRaises(ValueError):
            self.ik.solve_delta(self.q0, PoseDelta.identity(), PoseDelta.identity(), reference="nope")

    def test_local_solve_latency(self):
        hands = self.ik.forward(self.q0); times = []
        for i in range(60):
            r = self.ik.solve(self.q0, hands.left.translated([0.0005 * i, 0, 0]), hands.right); times.append(r.diagnostics.solve_time_s)
        self.assertLess(sorted(times)[int(0.95 * 59)], 0.011)

class WristIKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from igris_ik.hand_ik import WristAxisAlignmentIK, WristOrientationIK
        cls.orient = WristOrientationIK(); cls.axis = WristAxisAlignmentIK()
        cls.q0 = cls.orient.default_configuration(); cls.orient.warmup(cls.q0); cls.axis.warmup(cls.q0)

    def _seed(self):
        q = self.q0.q_sdk.copy(); q[[18, 25]] = -math.pi / 3; q[[15, 16, 17, 22, 23, 24]] += 0.20; return q

    def test_only_wrists_move_and_shoulders_pass_through_bit_exact(self):
        q = self._seed(); hands = self.orient.forward(q)
        from igris_ik._rigid import quaternion_multiply
        tw = np.array([math.cos(0.1), math.sin(0.1), 0, 0])
        r = self.orient.solve(q, Pose(hands.left.position, quaternion_multiply(tw, hands.left.wxyz)), hands.right)
        self.assertTrue(r.success, r.reasons)
        moved = np.abs(r.q_sdk - q) > 1e-9
        self.assertTrue(set(np.flatnonzero(moved)) <= {19, 20, 21, 26, 27, 28})
        np.testing.assert_array_equal(r.q_sdk[[15, 16, 17, 18, 22, 23, 24, 25]], q[[15, 16, 17, 18, 22, 23, 24, 25]])

    def test_axis_alignment_reports_axis_error(self):
        from igris_ik._rigid import rotate_vector
        q = self._seed(); hands = self.axis.forward(q)
        from igris_ik.palm_alignment import ground_normal_hand_root_targets   # Task 4 이전이면 이 테스트는 skip 표시 후 Task 4 에서 활성화
        targets = ground_normal_hand_root_targets(hands, pelvis_wxyz=[1, 0, 0, 0])
        r = self.axis.solve(q, targets.left, targets.right)
        self.assertTrue(r.success, r.reasons)
        got = self.axis.forward(r.configuration)
        for pose, sign in ((got.left, -1.0), (got.right, 1.0)):
            y = rotate_vector(pose.wxyz, [0, sign, 0]); self.assertGreater(y @ np.array([0, 0, 1.0]), math.cos(0.13))
        strict = type(self.axis)(dataclasses.replace(self.axis.config, max_orientation_error_rad=1e-12)); strict.warmup(self.q0)
        self.assertIn("axis_residual", strict.solve(q, targets.left, targets.right).reasons)
```
(`test_axis_alignment_reports_axis_error` 는 Task 4 의 `palm_alignment` 가 필요하므로, Task 3 에서는 `ground_normal_hand_root_targets` 대신 `hands` 의 회전을 손으로 만든 "Y축이 base Z 를 향하는" 목표로 작성해도 된다 — 방법: 원본 `$PF/src/igris_pyroki/palm_alignment.py` 의 `ground_normal_hand_root_targets` 를 테스트 파일 안에 그대로 복사해서 사용.)
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_hand_ik.py -v` → ModuleNotFoundError.
- [ ] **Step 3: 구현** — `hand_ik.py`. 핵심:
```python
def _ik_config(config: HandIKConfig) -> IKConfig:
    nsw = config.null_space_weight
    return IKConfig(waist_mode="ik", neck_mode="fixed", third_keypoint="torso",
                    null_space_weight={"waist_yaw": nsw.get("waist_yaw", 1.0), "waist_pitch": nsw.get("waist_pitch", 1.0),
                                       "waist_roll": 1.0, "arm": nsw["arm"], "neck": 0.05},
                    rest_weight=config.rest_weight, control_dt_s=config.control_dt_s,
                    velocity_limit_rad_s={"arm": config.velocity_limit_rad_s["arm"], "waist": config.velocity_limit_rad_s["waist"], "neck": 3.0},
                    global_num_seeds=config.global_num_seeds, local_num_iters=config.local_num_iters,
                    recovery_after_frames=config.recovery_after_frames, self_collision_check=config.self_collision_check,
                    self_collision_buffer_m=config.self_collision_buffer_m, device=config.device)

class HandIK:
    def __init__(self, config=HandIKConfig()):
        from curobo.types import ToolPoseCriteria
        self.config = config
        active = JOINT_SETS[config.joint_set]
        self.model = RobotModel(_ik_config(config), active_joints=active, tool_frames=self.TOOL_FRAMES + ("torso", "head"))
        self.joint_map = ActiveJointMap.from_names(self.model.active_joint_names)
        self._locked_names = tuple(n for n in URDF_JOINT_NAMES if n not in active)
        self._locked_sdk = np.asarray([URDF_JOINT_NAMES.index(n) for n in self._locked_names])
        weights = list(config.position_axes_weight) + list(config.rotation_axes_weight)
        criteria = {"l_hand_root": ToolPoseCriteria(terminal_pose_axes_weight_factor=weights),
                    "r_hand_root": ToolPoseCriteria(terminal_pose_axes_weight_factor=weights),
                    "torso": ToolPoseCriteria(terminal_pose_axes_weight_factor=[0.0]*6),
                    "head": ToolPoseCriteria(terminal_pose_axes_weight_factor=[0.0]*6)}
        self._global = self.model.make_ik_solver(num_seeds=config.global_num_seeds,
            optimizer_configs=["ik/particle_ik.yml", _optimizer_config("lbfgs_ik.yml", config.rest_weight)],
            optimization_dt=None, override_optimizer_num_iters={"particle": None, "lbfgs": None},
            velocity_regularization_weight=None, use_lm_seed=True, exit_early=False)
        self._local = self.model.make_ik_solver(num_seeds=1,
            optimizer_configs=[_optimizer_config("lbfgs_retarget_ik.yml", config.rest_weight)],
            optimization_dt=config.control_dt_s, override_optimizer_num_iters={"lbfgs": config.local_num_iters},
            velocity_regularization_weight=None, use_lm_seed=False, exit_early=False)
        cspace = self.model.robot_dict["kinematics"]["cspace"]
        nsw = dict(zip(cspace["joint_names"], cspace["null_space_weight"], strict=True))
        self._rest_dof_weights = [nsw[n] for n in self.model.active_joint_names]
        for solver in (self._global, self._local):
            solver.update_tool_pose_criteria(criteria); _enable_rest_cost(solver, self._rest_dof_weights)
        self._joint_names = list(self._global.joint_names)
        self._rest_target = self.joint_map.sdk_to_active(load_default_pose().q_sdk)
        self._rest_pending = [self._global, self._local]; self._rest_pointers = {}
        self._prev_solution = None; self._prev_velocity = None; self._local_failures = 0
        self._tool_order = ["l_hand_root", "r_hand_root", "torso", "head"]
        self.sdk_limits = self._sdk_limits()          # URDF 한계(패치된 URDF 를 yourdfpy 로 읽거나 model 의 full kinematics 한계) 31축, waist 는 config 한계
        self._lock = threading.RLock()
```
`_ensure_lock(q_sdk)`: 위 잠금 규칙. `_relock_solvers(new)`: `seen=set()` 로 rollout 순회. `_solve_active(...)`: `ik.py` 의 `solve` 본문과 같은 global/local 선택·rest pin·재-pin 로직을 두되 goal 은 4 프레임(`torso`/`head` 는 `_ZERO_POSE`), `rest_active`/`rest_dof_weights` 가 주어지면 solve 직전에 `_set_rest_target(solver, rest_active)` 와 `for cost in _cspace_costs(solver): cost.config.cspace_target_dof_weight.copy_(torch.as_tensor(rest_dof_weights, ...))`(주어지지 않으면 기본 rest 유지; 한 번 바꾸면 다음 solve 가 다시 기본으로 돌리도록 항상 명시적으로 쓴다). `solve()`: `_ensure_lock` → `_solve_active` → `q_out = joint_map.active_to_sdk(np.clip(q_active, lower, upper), q_sdk)` → `poses = model.forward_full(q_out)` → 오차·reasons → `SolveResult(..., HandIKDiagnostics(...))`. `forward()`: `model.forward_full(q)` 의 hand_root 두 개. `warmup()`: `UpperBodyIK.warmup` 과 같은 순서(global, local, reset). `WristAxisAlignmentIK.solve`: 부모 결과에서 `orientation_residual` 제거 후 Y축 각 오차(`rotate_vector(actual, [0,1,0])·rotate_vector(target,[0,1,0])` 의 acos)로 `axis_residual` 판정, 진단의 orientation 필드를 축 오차로 교체.
- [ ] **Step 4: 통과 확인** — `python -m pytest tests/test_hand_ik.py -v`, 그리고 `python -m pytest tests/test_ik_solver.py -q` 회귀 없음. p95 기준 미달이면 `local_num_iters` 는 건드리지 말고 원장에 수치 기록.
- [ ] **Step 5: 커밋** — `feat(igris_ik): HandIK — cuRobo 양손 부분집합 솔버 + BimanualIK/WristOrientationIK/WristAxisAlignmentIK`

---

### Task 4: Palm 파이프라인 5 모듈 이식

**Files:**
- Create(복사): `src/igris_ik/palm_alignment.py`, `hand_ground_alignment.py`, `palm_facing.py`, `palm_approach.py`, `palm_twist.py`
- Test(복사): `tests/test_palm_alignment.py`, `test_hand_ground_alignment.py`, `test_palm_facing.py`, `test_palm_approach.py`, `test_palm_twist.py`

**Interfaces:**
- Consumes: Task 3 `WristAxisAlignmentIK`, `WristOrientationIK`, `BimanualIK`(`forward -> HandPoses`, `solve(q, left, right) -> SolveResult`, `reset(q)`); Task 1 `_rigid`, `HandPoses`, `Pose`, `RobotConfiguration`.
- Produces: 원본과 동일한 공개 이름 — `ground_normal_hand_root_targets`, `solve_ground_aligned_wrists`/`GroundAlignedWristSolution`/`DEFAULT_ELBOW_PITCH_RAD`, `palm_center_poses`/`palm_facing_hand_root_targets`/`palm_facing_diagnostics`/`solve_facing_palms`/`solve_ground_aligned_facing_palms`/`PalmFacingSolution`/`PalmFacingDiagnostics`/`PALM_CENTER_OFFSET_M`, `palm_gap_m`/`palm_approach_hand_root_targets`/`solve_minimum_motion_palm_approach`/`PalmApproachSolution`, `palm_twist_hand_root_targets`/`solve_parallel_palm_twist`/`PalmTwistSolution`.

- [ ] **Step 1: 테스트 이식** — 5개 테스트 파일 복사 + sed. 수정: (a) `from igris_pyroki.solver import BimanualIK` 류 → `from igris_ik.hand_ik import ...`; (b) `result.SolverDiagnostics` 참조 → `result.HandIKDiagnostics`; (c) 실제 솔버 클래스는 CUDA skip 데코레이터; (d) `ik.to_pyroki`/`ik.mapping`/`ik._last_q` 를 쓰는 단정은 삭제하거나 `ik.forward` 기반으로 바꾼다; (e) `min_collision_distance_m` 단정 삭제; (f) `WristOrientationSolverConfig(max_orientation_error_rad=…)` → `HandIKConfig` 를 `dataclasses.replace(WristAxisAlignmentIK().config, ...)` 로.
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_palm_*.py tests/test_hand_ground_alignment.py -v` → ModuleNotFoundError.
- [ ] **Step 3: 모듈 복사** — 5개 복사 + sed. 수정: `from igris_ik.solver import BimanualIK` → `from igris_ik.hand_ik import BimanualIK`; `from igris_ik.wrist_orientation import ...` → `from igris_ik.hand_ik import ...`; `from igris_ik.result import IKResult, SolverDiagnostics` → `from igris_ik.result import HandIKDiagnostics, IKResult`(`IKResult` 는 `SolveResult` 별칭이 이미 있음); `GroundAlignedWristSolution.diagnostics` 타입 힌트 `HandIKDiagnostics | None`. `solve_minimum_motion_palm_approach`/`solve_parallel_palm_twist` 의 `isinstance(ik, WristOrientationIK)` 배제 검사는 유지(HandIK 계층에서 유효).
- [ ] **Step 4: 통과 확인** — 위 5 파일 + `tests/test_hand_ik.py`(Task 3 의 축 정렬 테스트를 `palm_alignment` import 로 교체). 기대: 4단계가 기본 자세에서 `success=True`. 실패 시 `reasons`·오차 수치를 원장에 적고, 원본 `README` 가 "best effort + reasons 가능" 이라고 명시한 접근/회전 단계는 `success` 대신 오차 상한(중심 오차 < 0.02 m) 단정으로 완화해도 된다 — 단, 지면 정렬·palm-facing 단계는 반드시 `success`.
- [ ] **Step 5: 커밋** — `feat(igris_ik): 양손 palm 파이프라인(지면 정렬·facing·접근·회전) 이식`

---

### Task 5: WaistAssistedBimanualIK

**Files:**
- Create: `src/igris_ik/waist_assist.py`
- Test: `tests/test_waist_assist.py`(이식)

**Interfaces:**
- Consumes: Task 3 `HandIK._solve_active(..., rest_active=, rest_dof_weights=)`, `forward_upper_body`, `JOINT_SETS`; `workspace.FixedWaistWorkspace.igris_default()`; Task 1 `WaistAssistDiagnostics`, `_rigid.slerp_wxyz`.
- Produces:
```python
@dataclass(frozen=True) class PalmFacingTargetResult(targets, applied_weight, separation_m, max_angle_error_rad, finger_alignment_error_rad)
def apply_palm_facing(targets: HandPoses, *, weight: float, min_separation_m: float) -> PalmFacingTargetResult   # 원본 복사
@dataclass(frozen=True)
class WaistAssistConfig(HandIKConfig):
    joint_set = "arms_waist_yaw"            # enable_waist_pitch=True 면 __post_init__ 에서 "arms_waist_yaw_pitch"
    pitch_activation_start: float = 0.75; pitch_activation_full: float = 0.90
    yaw_follow_gain: float = 0.35; yaw_rest_weight: float = 1.0
    pitch_rest_weight_locked: float = 20.0; pitch_rest_weight_active: float = 0.05
    palm_facing_min_separation_m: float = 0.12; shoulder_roll_rest_weight: float = 0.5
    enable_waist_pitch: bool = False
    def pitch_assistance(self, reach_ratio) -> float      # 원본 smoothstep 그대로
class WaistAssistedBimanualIK(HandIK):
    def __init__(self, config: WaistAssistConfig = WaistAssistConfig())
    workspace: FixedWaistWorkspace
    def forward(self, q) -> HandPoses
    def solve(self, q, targets: HandPoses, *, palm_facing_weight: float = 0.0) -> SolveResult   # diagnostics=WaistAssistDiagnostics, reasons ⊂ {"hand_position_residual","hand_orientation_residual","self_collision"}
```
solve 알고리즘(원본 2-stage 를 단일 stage 로, 스펙 §3-4): ① `apply_palm_facing` 으로 유효 타깃; ② `reach_ratio`(원본 `_reach_ratio`)·`pitch_assistance`; ③ rest 목표(활성 순서) = 패키지 기본자세, 단 `waist_yaw` 항목 = `_yaw_reference(configuration, targets)`(원본 공식), `waist_pitch` 항목(활성일 때) = 시드 pitch; rest 가중 = 팔 `null_space_weight["arm"]`, 어깨 roll 2축 `shoulder_roll_rest_weight`, yaw `yaw_rest_weight`, pitch `locked*(1-a)+active*a`; ④ `_solve_active(..., rest_active, rest_dof_weights)`; ⑤ 출력·FK·오차·진단. waist_roll·다리·목은 잠긴 축이므로 시드 통과.

- [ ] **Step 1: 테스트 이식** — `$PF/tests/test_waist_assist.py` 복사 + sed. `PalmFacingTargetPolicyTest`·`WaistAssistPolicyTest`(순수)는 그대로. 실제 솔버 클래스는 CUDA skip. 삭제/수정: `test_arm_prior_keeps_warm_start_but_biases_shoulder_roll_to_home`(`_arm_solve_priors` 사적 API) 삭제; `ik.mapping`/`_last_q` 사용 단정 삭제; `min_collision_distance_m` 삭제; yaw 추종·pitch 대역·보존·palm-facing 단정(원본 수치: yaw +0.04 목표에서 Δyaw > 0.005, roll 비트 보존, reach 0.72 vs 0.88 에서 pitch 보조 0 vs > 0.8 및 |Δpitch| 차 > 0.005, pitch 비활성 시 pitch 비트 보존, 다리·목 섭동 비트 보존, palm 각 오차 < 0.15 → 이동 후 < 1e-3)는 유지.
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_waist_assist.py -v` → ModuleNotFoundError.
- [ ] **Step 3: 구현** — 위 인터페이스. `_yaw_reference` 는 `forward_upper_body` 의 torso 위치를 쓴다(원본은 `super().forward` 의 torso).
- [ ] **Step 4: 통과 확인** — 위 파일 + `tests/test_hand_ik.py`. pitch 잠금 가중 기본값(20.0)에서 "reach 0.72 → |Δpitch| < 0.005" 가 안 맞으면 값을 올려 맞추고 원장에 기록.
- [ ] **Step 5: 커밋** — `feat(igris_ik): WaistAssistedBimanualIK — 팔 우선 허리 yaw/pitch 보조 + palm-facing`

---

### Task 6: Grasp-lock 스택 7 모듈 이식

**Files:**
- Create(복사): `src/igris_ik/palm_contact.py`, `grasp_alignment.py`, `grasp_approach.py`, `object_pose.py`, `object_control.py`, `vr_object_fusion.py`, `live_grasp.py`
- Test(복사): `tests/test_palm_contact.py`, `test_grasp_alignment.py`, `test_grasp_approach.py`, `test_object_pose.py`, `test_object_control.py`, `test_vr_object_fusion.py`, `test_live_grasp.py`, `test_live_grasp_profiles.py`, `test_object_teleop_profiles.py`

**Interfaces:**
- Consumes: Task 5 `WaistAssistedBimanualIK`(`forward`, `solve(q, HandPoses, palm_facing_weight=)`, `reset`, `config.max_hand_position_error_m`), Task 1 타입, `assets.load_visual_urdf`, `assets.urdf_configuration`.
- Produces: 원본 공개 이름 전부(스펙 §1.3). 유일한 재작성: `palm_contact.rcv_friction_clamp_frames(urdf, configuration: RobotConfiguration) -> RcvFrictionClampFrames` — 인수가 `(robot, q_pyroki)` 에서 `(yourdfpy URDF, RobotConfiguration)` 로 바뀐다. 구현: `urdf.update_cfg(urdf_configuration(urdf, configuration))` 뒤 `urdf.get_transform(f"{side}_hand_본체1_6", "base_link")`/`..._4` 로 원점을, dip 힌지 축은 `urdf.joint_map[f"{side}_hand_dof_joint_dip"]` 의 `axis` 를 그 joint 의 parent 링크 세계 회전으로 돌려 얻는다(원본은 PyRoki twist 의 각속도 부분 = 같은 양). `load_visual_urdf()` 의 dip 관절 revolute 변환은 그대로 유효.

- [ ] **Step 1: 테스트 이식** — 9 파일 복사 + sed. 순수 테스트(`test_live_grasp.py` 의 `DeterministicWaistIK`, `test_object_control.py` 의 `SpyIK` 등)는 `WaistAssistIKResult` → `SolveResult`, `WaistAssistDiagnostics(...)` 생성 인수를 Task 1 시그니처(`used_global=` 필수, `min_collision_distance_m` 제거)로 바꾼다. 실제 솔버 클래스(`test_live_grasp_profiles.py`, `test_object_teleop_profiles.py`, `test_object_control.py::ObjectCentricRealSolverTest`, `test_palm_contact.py` 의 실제 링크 테스트)는 CUDA skip, `rcv_friction_clamp_frames(ik.robot, ik.to_pyroki(q0))` 호출을 `rcv_friction_clamp_frames(load_visual_urdf(), q0)` 로.
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_grasp_*.py tests/test_object_*.py tests/test_vr_object_fusion.py tests/test_live_grasp*.py tests/test_palm_contact.py -v`.
- [ ] **Step 3: 모듈 복사** — 7 파일 복사 + sed. `object_control.py`: `from igris_ik.result import WaistAssistDiagnostics` 유지(Task 1 에 있음), `ObjectCentricDiagnostics.ik` 타입 검사는 `HandIKDiagnostics` 도 허용. `palm_contact.rcv_friction_clamp_frames` 재작성(위). `live_grasp.py` 의 `ik` 덕타이핑 검사(`forward/solve/reset/config`)는 `HandIK` 가 만족.
- [ ] **Step 4: 통과 확인** — 위 명령. 프로파일 테스트의 수치(−0.010 m 하강, roll ±0.03 rad, closure ≤ `max_hand_position_error_m`)가 cuRobo 에서 안 맞으면 원장에 실패 항목·오차를 적고 다음 Task 로 진행(튜닝은 Task 11 에서 판단).
- [ ] **Step 5: 커밋** — `feat(igris_ik): object-centric grasp-lock·live grasp 스택 이식`

---

### Task 7: VIVE neutral-delta 실시간 스택 이식

**Files:**
- Create(복사): `src/igris_ik/realtime/{tracker_packet,zmq_transport,transforms,home,neutral,target_generator,teleop,teleop_log,virtual_bridge,fixed_waist}.py`
- Modify: `src/igris_ik/realtime/__init__.py`(새 이름 export)
- Test(복사): `tests/test_tracker_packet.py`, `test_zmq_transport.py`, `test_robot_home.py`, `test_tracker_neutral.py`, `test_streaming_target_generator.py`, `test_vr_teleop_session.py`, `test_vr_teleop_log.py`, `test_virtual_tracker_bridge.py`, `test_realtime_fixed_waist.py`

**Interfaces:**
- Consumes: 기존 `realtime/session.py::RealtimeIKSession`(`ik.solve(sample.reference, sample.targets)`), `realtime/types.py::TrackerSample(targets: UpperBodyTargets)`, `realtime/mailbox.py`, `realtime/metrics.py`; Task 3 `BimanualIK`; `gmr.GmrTrajectory`.
- Produces: 원본 공개 이름. **타입 치환 규칙**: 이 스택에서 원본의 `UpperBodyPoses(torso, left, right)` 는 전부 기존 `UpperBodyTargets(left=, right=, torso=)` 로 바꾼다(`RealtimeIKSession`/`TrackerSample` 이 그 타입을 요구). `robot.types.LowStateSnapshot` 의존(`home.py`, `teleop.py`)은 `realtime/home.py` 안에 `LowStateSnapshot(q_joint: np.ndarray(31), received_at_s: float, imu_wxyz=None, imu_rpy=None)` frozen dataclass 를 정의해 대체(원본 `robot/types.py` 의 검증 로직 복사). `fixed_waist.FixedWaistUpperBodyAdapter(ik: BimanualIK)`: `forward(cfg) -> UpperBodyTargets`(`ik.forward_upper_body`), `solve(cfg, UpperBodyTargets) -> SolveResult`(`ik.solve(cfg, targets.left, targets.right)` 결과를 `IKDiagnostics(solve_time_s, l/r 오차…, head_orientation_error_rad=0.0, used_global=…)` 로 재포장), `warmup`, `reset`, `default_configuration`. `UpperBodyIKResult`/`UpperBodyDiagnostics` 는 만들지 않는다.
- [ ] **Step 1: 테스트 이식** — 9 파일 복사 + sed + 위 타입 치환(`UpperBodyPoses` → `UpperBodyTargets`, `UpperBodyIKResult` → `SolveResult`, `UpperBodyDiagnostics` → `IKDiagnostics`). `test_realtime_fixed_waist.py` 의 `max_iterations=0` ValueError 테스트와 `RealtimeUpperBodyIK`/`UpperBodyIK` 비교 테스트는 삭제; `torso` 오차 0.0 단정은 `head_orientation_error_rad == 0.0` 으로.
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_tracker_*.py tests/test_zmq_transport.py tests/test_robot_home.py tests/test_streaming_target_generator.py tests/test_vr_teleop_*.py tests/test_virtual_tracker_bridge.py tests/test_realtime_fixed_waist.py -v`.
- [ ] **Step 3: 모듈 복사·수정** — 10 파일. `realtime/__init__.py` 에 `ZmqTrackerPublisher, ZmqTrackerReceiver, TrackerPacket, TrackerRole, MountConfiguration, NeutralMapper, RobotHomeDetector, SDK_GUI_HOME_Q, StreamingTargetGenerator, ReadOnlyVRTeleopSession, VRTeleopState, VRTeleopRecorder, GmrVirtualTrackerSource, run_virtual_tracker_bridge, FixedWaistUpperBodyAdapter` 를 원본 `realtime/__init__.py` 와 같은 방식으로 export(원본 파일의 정확한 이름 목록을 따른다).
- [ ] **Step 4: 통과 확인** — 위 명령 + `tests/test_realtime_session.py tests/test_realtime_source.py -q` 회귀 없음.
- [ ] **Step 5: 커밋** — `feat(igris_ik): VIVE 트래커 패킷·neutral 캘리브레이션·read-only 텔레옵 세션 이식`

---

### Task 8: 궤적 프로파일·플래너·실행기·실험 로그 이식

**Files:**
- Create: `src/igris_ik/robot/__init__.py`, `src/igris_ik/robot/{trajectory,trajectory_planner,trajectory_executor,experiment_log}.py`
- Test(복사): `tests/test_robot_trajectory.py`, `test_robot_trajectory_planner.py`, `test_robot_trajectory_executor.py`, `test_experiment_log.py`, `test_bimanual_experiment_dry_run.py`

**Interfaces:**
- Consumes: Task 3 `BimanualIK`(`solve`, `sdk_limits`, `forward`), `workspace.FixedWaistWorkspace`, Task 1 타입.
- Produces: 원본 공개 이름 — `ProfileKind`, `ProfileSpec`(+classmethods), `TrajectoryLimits`, `BimanualPoseSample`, `BimanualPoseTrajectory`, `generate_profile`; `ArmJointTrajectory(rate_hz, full_q, duration_s, max_joint_velocity_rad_s, max_joint_acceleration_rad_s2)`, `PlannedArmTrajectory`(필드 `min_collision_distance_m` 제거), `PlanFailure`, `BimanualTrajectoryPlanner(ik, workspace).plan(capture, capture_hands, spec, limits, *, rate_hz=100.0, progress=None)`; `TrajectoryExecutor(clock=, wait=).start(plan, submit) / freeze() / join() / status() -> ExecutorStatus`; `ExperimentRecorder(root, clock=)`, `ExperimentPaths`. `experiment_log.record_sample(timestamp_s, command_q, measured_q, session, executor)` 의 `session: SessionStatus` 인수는 `session_state: str`(예 `"FOLLOWING"`)과 `trip: str | None` 두 인수로 바꾼다(`SessionStatus` 는 이식하지 않음).
- [ ] **Step 1: 테스트 이식** — 5 파일 복사 + sed. 플래너 테스트의 가짜 IK 는 `diagnostics=HandIKDiagnostics(..., used_global=False)` 로, `min_collision_distance_m < 0 → collision` 단정은 `collision_free=False → "collision"` 로. `test_experiment_log.py` 의 `SessionStatus` 픽스처는 문자열/None 으로. `test_bimanual_experiment_dry_run.py` 는 CUDA skip + `BimanualIK` import 경로 변경.
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_robot_trajectory*.py tests/test_experiment_log.py tests/test_bimanual_experiment_dry_run.py -v`.
- [ ] **Step 3: 모듈 복사·수정** — 4 파일 + `robot/__init__.py`(원본에서 위 이름만 export). `trajectory_planner._solve_once` 의 충돌 게이트를 `not result.collision_free` 로, `diagnostics.max_position_error_m`/`max_orientation_error_rad` 는 `HandIKDiagnostics` 프로퍼티와 동일 이름이라 그대로.
- [ ] **Step 4: 통과 확인** — 위 명령. dry-run 은 9개 프로파일 전부 `FIXED_SDK_INDICES` 불변이어야 한다.
- [ ] **Step 5: 커밋** — `feat(igris_ik): 양팔 궤적 프로파일·IK 검증 플래너·데드라인 실행기·실험 로그 이식`

---

### Task 9: Viser GUI 3종 + CLI 4종

**Files:**
- Create: `src/igris_ik/gui/live_grasp.py`, `gui/vr_neutral.py`, `gui/real_palm_align.py`
- Modify: `src/igris_ik/gui/_viser_compat.py`(`resolve_viser_port` 없으면 원본에서 추가), `gui/__init__.py`, `cli.py`, `pyproject.toml`(scripts: `igris-live-grasp-viser`, `igris-vr-virtual-bridge`, `igris-vr-neutral-viser`, `igris-real-palm-align-viser`)
- Test: `tests/test_live_grasp_gui.py`(원본 `test_gui_contract.py` 의 live-grasp 부분), `tests/test_vr_neutral_gui.py`, `tests/test_vr_neutral_cli.py`, `tests/test_real_palm_align_gui.py`, `tests/test_real_palm_align_cli.py`

**Interfaces:**
- Consumes: Task 3–8 전부; `assets.load_visual_urdf(load_meshes=True)`, `assets.urdf_configuration(urdf, cfg)`(원본 `load_pyroki_urdf`/`ik.to_pyroki` 대체); `realtime/robot_io.RobotStateSubscriber`(`receive()`, `last_state: RobotState(q, imu_quat, t_wall, seq, mode)`, `age_s()`); `realtime/gravity.base_rotation_from_imu`(IMU→base 회전; 파일에서 정확한 함수명·규약 확인).
- Produces: `gui.LiveGraspTeleopViewer(session, q_sdk, port, box_dimensions_m)`, `gui.ViserLiveGraspSource`, `gui.VRNeutralViewer(ik: BimanualIK, session, port)`, `gui.RealPalmAlignmentViewer(ground_ik, facing_ik, approach_ik, state_source, *, minimum_palm_gap_m, port)`; CLI `cli.live_grasp_viser`, `cli.vr_virtual_bridge`, `cli.vr_neutral_viser`, `cli.real_palm_align_viser`.
- `real_palm_align`: `--state tcp://127.0.0.1:5560`(브리지 상태 엔드포인트, `robot_monitor` CLI 와 같은 기본값) 로 `RobotStateSubscriber` 구독. 뷰어가 30 Hz 틱마다 `receive()`; `age_s() > 0.10` 또는 `imu_quat is None` 이면 후보 ghost/frame 숨김 + `reasons=lowstate_stale`/`imu_unavailable`. pelvis 세계 방향(`imu_wxyz` 인수로 파이프라인에 전달) = `R_base_from_imu(imu_quat)`(gravity.py) · `R_pelvis_torso(q)⁻¹`, 여기서 `R_pelvis_torso(q)` = `approach_ik.forward_upper_body(q).torso.wxyz`. `--imu-mount-rpy-deg`·DDS 인수는 없앤다(`--domain-id`/`--namespace` 대신 `--state`).
- `vr_neutral`: `--robot-source {nominal,bridge}`: `nominal` 은 원본대로 `SDK_GUI_HOME_Q` 합성, `bridge` 는 `RobotStateSubscriber` 로 `LowStateSnapshot(q_joint=state.q, received_at_s=…)` 를 세션에 공급하는 얇은 스레드. IK 는 `BimanualIK` + `FixedWaistUpperBodyAdapter`.
- `live_grasp`: 원본 그대로, `rcv_friction_clamp_frames(load_visual_urdf(), q0)`.
- [ ] **Step 1: 테스트 이식** — 원본 5 테스트 파일에서 위 인터페이스로 바꾼 것(뷰어는 `port=0`, CUDA skip, `subprocess` `--help` 계약: `igris_ik.cli.live_grasp_viser --help` 가 `--port`, `--no-browser`, `--box-dimensions-m` 를 포함하고 stderr 에 `cyclonedds` 없음; `real_palm_align_viser --help` 가 `--state`, `--minimum-palm-gap-m` 포함). `test_real_palm_align_cli.py` 의 `IgrisSdkTransport` mock 은 `RobotStateSubscriber` mock 으로.
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_live_grasp_gui.py tests/test_vr_neutral_*.py tests/test_real_palm_align_*.py -v`.
- [ ] **Step 3: 구현** — 원본 3 뷰어 복사 + sed + 위 치환(`load_pyroki_urdf(load_meshes=True)` → `load_visual_urdf(load_meshes=True)`, `ik.to_pyroki(cfg)` → `urdf_configuration(urdf, cfg)`, `UpperBodyIK.forward(self.session.ik, cfg)` → `self.session.ik.forward_upper_body(cfg)`, `isinstance(ik, BimanualIK)` 검사는 `HandIK`). `cli.py` 에 원본 4 함수 이식(DDS 인수 제거, 위 인수). `gui/__init__.py` 는 기존 export 유지 + 3 뷰어 추가(viser 지연 import 유지). `uv pip install -e … --no-deps` 재실행.
- [ ] **Step 4: 통과 확인** — 위 명령 + `python -m pytest tests/test_gui_contract.py tests/test_robot_monitor.py -q` 회귀 없음. 수동: `igris-live-grasp-viser --no-browser --port 8090` 기동 → 브라우저에서 Lock → `GRASP_ALIGN` 진입 확인(스크린샷 원장 첨부).
- [ ] **Step 5: 커밋** — `feat(igris_ik): live-grasp·VR neutral·palm-align Viser 뷰어와 CLI 4종`

---

### Task 10: 브리지 궤적 실행 — RobotMonitor.set_arm_joint_targets + igris-arm-trajectory

**Files:**
- Modify: `src/igris_ik/gui/robot_monitor.py`(메서드 1개 + 플래그), `src/igris_ik/cli.py`, `pyproject.toml`(`igris-arm-trajectory`)
- Create: `src/igris_ik/realtime/arm_trajectory.py`
- Test: `tests/test_robot_monitor.py`(추가), `tests/test_arm_trajectory.py`(신규)

**Interfaces:**
- Consumes: `RobotMonitor(ik, state_endpoint, cmd_endpoint, port=, control=ControlConfig, gravity_align=)`, `.start(wait_for_state_s)`, `.sync_ik_to_robot()`, `.arm()`, `.follow()`, `.stop()`, `.subscriber.last_state`, `.controller`(`ArmController`, `.mode`, `.last_trip`, `.q_cmd`); `vr_teleop_sim` 의 `_wait_for_state/_wait_for_mode/_wait_for_settle/_script`(import 해서 재사용); `robot_io.FakeRobot`; Task 8 플래너/실행기/기록기; Task 3 `BimanualIK`.
- Produces:
  - `RobotMonitor.set_arm_joint_targets(q_arm: Sequence[float] | None) -> None` — 14축 배열이면 `self._ik_arm_q = q_arm`, `self._ik_ok = True`, `self._ik_error_m = 0.0`, `self._joint_target_mode = True`(락 안에서); `None` 이면 모드 해제. `sync_ik_to_robot()`/`set_hand_targets()`/기즈모 콜백(`_solve`)은 `_joint_target_mode` 가 켜져 있으면 `_ik_arm_q` 를 덮어쓰지 않는다(해제 뒤 정상). `snapshot()` 에 `"joint_target_mode": bool` 추가.
  - `realtime/arm_trajectory.run_arm_trajectory(*, profile: str, amplitude_m: float, orientation_deg: float, duration_s: float, cycles: int, velocity_rad_s: float, execute: bool, sim: bool, state_endpoint=STATE_ENDPOINT, cmd_endpoint=CMD_ENDPOINT, viser_port=8084, log_dir: Path | None, ctl_script=..., bridge_script=...) -> dict` — 절차(스펙 §3-11): 모니터 기동·상태 확인 → `sync_ik_to_robot`, `arm` → (`sim`) `ctl.sh mode lowwalk` → `_wait_for_settle` → `sync_ik_to_robot`, `arm` → capture = `RobotConfiguration.from_sdk(last_state.q)` → `planner.plan(capture, ik.forward(capture), spec, limits)`(spec 은 `gui/real_robot.py` 원본의 14종 프로파일 사전을 `PROFILES: dict[str, Callable[[amp, ori, duration, cycles], ProfileSpec]]` 로 옮긴 것) → 요약 출력 → 프리뷰(`monitor.ghost` 를 갱신하는 대신 `monitor.set_arm_joint_targets` 없이, 계획의 `full_q` 를 100 Hz 로 순회하며 `monitor.set_hand_targets` 는 쓰지 말고 **ghost 전용 경로**: `RobotMonitor` 에는 ghost 를 직접 놓는 공개 API 가 없으므로 프리뷰는 실행 전 `duration_s` 동안 `set_arm_joint_targets(q)` 를 **ARMED 상태에서** 호출한다 — ARMED 에서는 명령이 홀드값으로 나가므로 로봇은 움직이지 않고 ghost(IK configuration 렌더)만 궤적을 따라간다: `_ik_configuration` 도 함께 갱신) → `execute` 면 `monitor.follow()` → `TrajectoryExecutor.start(plan.command, submit)` 에서 `submit(q31, index)` = `monitor.set_arm_joint_targets(q31[ARM_SDK_INDICES]); return monitor.controller.mode == "FOLLOWING"` → `join` → 1 s 5차 블렌드로 capture 복귀(원본 `motion.return_to_capture` 의 블렌드 코드 이식, 같은 executor 로 실행) → `monitor.stop()` → `set_arm_joint_targets(None)`. 실행 중 50 ms 마다 `executor.status().max_lateness_s > 0.05` 또는 `controller.mode != "FOLLOWING"` 이면 `executor.freeze()` + `monitor.stop("executor_lateness"|last_trip)`. 요약 dict: `planned_duration_s, time_scale, max_position_residual_m, max_joint_velocity_rad_s, executed: bool, submitted, skipped, max_lateness_s, tracking_error_rad_p50/max`(측정 q 대 명령 q, 팔 14축, 실행 구간), `trip: str | None`. `log_dir` 가 있으면 `ExperimentRecorder` 로 기록.
  - CLI `igris-arm-trajectory --profile symmetric_forward --amplitude-m 0.02 --orientation-deg 5 --duration-s 4 --cycles 1 --velocity-rad-s 0.10 [--execute] [--sim] [--state …] [--cmd …] [--viser-port 8084] [--log-dir …]`. 인수 상한은 원본 GUI 범위(병진 ≤ 0.10 m, 회전 ≤ 30°, 속도 ∈ {0.10,0.20,0.30}).
- [ ] **Step 1: 실패하는 테스트**
  - `tests/test_robot_monitor.py` 에 추가(기존 `FakeRobot` 픽스처 패턴 재사용): `set_arm_joint_targets` 뒤 `snapshot()["joint_target_mode"]` True, `sync_ik_to_robot()` 가 `_ik_arm_q` 를 바꾸지 않음(`monitor._ik_arm_q` 비교), FOLLOWING 에서 틱 뒤 `controller.q_cmd[ARM]` 가 목표 쪽으로 슬루, `None` 으로 해제.
  - `tests/test_arm_trajectory.py`(CUDA skip): `FakeRobot` 을 임시 포트로 띄우고 `run_arm_trajectory(profile="symmetric_forward", amplitude_m=0.01, orientation_deg=5, duration_s=1.0, cycles=1, velocity_rad_s=0.10, execute=True, sim=False, state_endpoint=..., cmd_endpoint=..., viser_port=0, log_dir=tmp)` → 요약 `executed` True, `skipped == 0`, `tracking_error_rad_max < 0.05`(FakeRobot 은 명령을 즉시 따라감), `trip is None`, `log_dir` 에 `metadata.json`+`trace.npz`; `execute=False` 면 명령 q 가 홀드값에서 안 움직임(FakeRobot 상태 q 변화 < 1e-6).
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_robot_monitor.py -k joint_target tests/test_arm_trajectory.py -v`.
- [ ] **Step 3: 구현** — 위 인터페이스. `robot_monitor.py` 변경은 `set_arm_joint_targets`, `_joint_target_mode` 초기화, `_solve()` 앞의 가드 3줄, `snapshot` 키 1개로 제한.
- [ ] **Step 4: 통과 확인** — 위 명령 + `tests/test_robot_monitor.py tests/test_vr_teleop_sim.py -q` 회귀 없음.
- [ ] **Step 5: 커밋** — `feat(igris_ik): igris-arm-trajectory — 브리지로 양팔 궤적 프로파일 계획·프리뷰·실행`

---

### Task 11: 공개 API·문서·전체 검증

**Files:**
- Modify: `src/igris_ik/__init__.py`(지연 import: 원본 `__init__.py` 의 `__getattr__` 패턴으로 Task 1–8 공개 이름 추가), `README.md`, `pyproject.toml`(version 0.5.0)
- Test: `tests/test_public_api.py`(추가), 전체 스위트

- [ ] **Step 1: 테스트** — `test_public_api.py` 에 `set(igris_ik.__all__) ⊇ {"BimanualIK","WristOrientationIK","WristAxisAlignmentIK","WaistAssistedBimanualIK","WaistAssistConfig","HandIK","HandIKConfig","HandPoses","PoseDelta","UpperBodyPoses","LiveGraspTeleopSession","ObjectCentricBimanualIK","RigidBimanualGrasp","VirtualObjectFusion","PalmContactModel","solve_ground_aligned_facing_palms","solve_minimum_motion_palm_approach","solve_parallel_palm_twist"}` 와 fresh-process 검사(`import igris_ik` 가 torch/viser/mujoco 를 import 하지 않음, `igris_ik.robot` import 가 viser 를 끌지 않음), console scripts 12+5 개 존재.
- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_public_api.py -v`.
- [ ] **Step 3: 구현** — `__init__.py`, README 새 절(양손 palm 파이프라인, grasp-lock 시뮬, VIVE 프리뷰, 궤적 실행 CLI, **회전 축 가중치 = base 프레임**, **재잠금 0.3 s 비용과 발생 조건**, 진단에서 `min_collision_distance_m` 이 빠진 이유), 버전.
- [ ] **Step 4: 전체 검증** — `python -m pytest tests -q`(GPU) 전부 통과 또는 원장에 skip 사유; `python -m pytest tests -q -p no:cacheprovider --timeout 600` 없으면 파일 단위로. 벤치마크 `igris-vr-realtime-benchmark igris/sim_local/box_pickup.pkl --tracker-hz 90 --ik-deadline-ms 16.67 --json-output /tmp/claude-1000/.../bench.json`(--viser 없이) 로 `UpperBodyIK` p95 ≤ 9.5 ms 회귀 없음.
- [ ] **Step 5: 커밋** — `feat(igris_ik): 공개 API·README — pyroki 신규 기능 cuRobo 이식 완료`

---

### Task 12 (오케스트레이터 수행): sim_local WALK_LOW 실측

계획 문서의 마지막 검증은 서브에이전트가 아니라 오케스트레이터가 수행한다. 절차: `up.sh` → sim launch → `SKIP_LOW=1 ./bringup.sh` → `igris-arm-trajectory --profile symmetric_forward --amplitude-m 0.02 --duration-s 4 --sim --execute --log-dir sim_local/logs/arm_traj` → 요약(추적 오차·누락·트립)과 viser 스크린샷을 원장에 기록. `igris-real-palm-align-viser --state tcp://127.0.0.1:5560` 로 sim 상태에서 4단계 ghost 가 뜨는지 확인.

---

## Self-review 메모

- 스펙 §3 결정 1(hand_root 툴 프레임)→T2/T3, 2(재잠금)→T2/T3, 3(클래스 통합)→T3, 4(단일 stage)→T5, 5(진단)→T1, 6(clamp frames)→T6, 7(브리지 상태·gravity)→T9, 8(VIVE 스키마 공존)→T7, 9(robot 순수 로직)→T8, 10(테스트 전략)→각 Task Step 1, 11(브리지 실행)→T10. §6 검증→T11/T12.
- 타입 일관성: `SolveResult`(=`IKResult`) 의 `diagnostics` 가 `IKDiagnostics | HandIKDiagnostics`; `WaistAssistDiagnostics ⊂ HandIKDiagnostics`; VIVE 스택은 `UpperBodyTargets`, grasp 스택은 `UpperBodyPoses`(컨트롤러 chest/left/right) — 두 타입이 공존하는 이유를 README 에 한 줄 적는다.
