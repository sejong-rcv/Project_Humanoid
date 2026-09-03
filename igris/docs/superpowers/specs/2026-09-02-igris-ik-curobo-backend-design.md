# igris_ik: IGRIS-C 상체 IK 백엔드를 PyRoki → cuRoboV2 로 교체 (설계)

- 날짜: 2026-09-02
- 상태: 승인됨 (설계 대화에서 결정 4건 확정)
- 선행 문서: `igris/igris_pyroki/README.md`(현 구현), 2026-09-02 리뷰 결과(대화 기록), `2026-08-10-isaac-teleop-igris-design.md`(HMD→허리 직접 매핑 노선, 본 설계에서 폐기)

## 1. 목표

정지 상태(골반 고정)의 IGRIS-C 상체를 VR 3-keypoint(양손 6D + HMD 방향)로 추종하는 IK 라이브러리. 입력은 pelvis 프레임 타깃, 출력은 SDK 순서 31축 q. 백엔드를 PyRoki(JAX/CPU)에서 cuRoboV2(torch/CUDA)로 바꾸면서 리뷰에서 지적한 결함을 함께 해소한다.

리뷰 지적 → 본 설계의 처리:

| 지적 | 처리 |
|---|---|
| 실패 시 이전 q 반환 → 로봇 정지 | 항상 최선의 해 반환, `success`/`reasons`는 진단 |
| torso 6D 타깃이 3축 waist와 불일치 | torso 타깃 제거, 머리는 방향 yaw/pitch만 |
| 머리 roll 이 waist 폭주 유발 | 머리 축 가중치 roll 0, 위치 0 |
| waist 가 손 타깃 따라 31° 숙임 | waist 한계 축소(yaw ±45°, pitch −20..+10°, roll ±8°) + pitch/roll 강한 rest |
| 스무딩·속도 제한 없음 | 로컬 IK 속도 정규화 + 현실적 관절 속도 한계 |
| 충돌 모델 구 7개, 머리·골반·허벅지 없음 | cuRobo RobotBuilder 자동 구 피팅(몸체 32링크) + 손 수동 구 |
| 콜드스타트 지역해 | 첫 프레임/리셋/복구 시 32시드 글로벌 IK |
| workspace 반경 0.72 m ≠ 실제 0.51 m | 어깨 기준 최대 반경을 0.52 m 로 수정 |
| 병렬링크 waist/wrist 가동역 | 범위 밖. README 에 명시 |

## 2. 결정 사항 (확정)

1. **waist**: IK 참여. yaw 는 낮은 rest 로 자유롭게(±45°), pitch/roll 은 좁은 한계(−20..+10°, ±8°)와 높은 rest. 설정으로 완전 고정 모드 제공. HMD→waist 직접 매핑은 채택하지 않음(실험: 손+머리 동시 40° 회전 시 IK 가 waist 37°·neck 3° 로 스스로 추론, 고개만 돌리면 neck 40°·waist 1°).
2. **머리**: HMD 6D 중 방향 yaw/pitch 만 사용. 위치·roll 가중치 0.
3. **패키지**: `igris_pyroki` → `igris_ik` 개명, pyroki/jax 의존 제거. 개명 전 HEAD 에 git tag `igris-pyroki-final`.
4. **충돌**: 자기충돌만. 환경 장애물은 `scene_model` 설정 필드(경로 또는 dict)로 훅만 열어 둠.

**2026-09-03 결정: 세 번째 keypoint 는 head 가 아니라 `torso` 링크다** — HMD 는 torso 의 방향 센서이고 방향만(위치 가중치 0) 쓴다. `IKConfig.third_keypoint="torso"`(기본, `neck_mode="fixed"` 에서만 허용), `"head"` 는 neck IK 용 옵션으로 격하.

## 3. 비범위

MPC, 환경 장애물 정의, 사람→로봇 스케일/캘리브레이션, 컨트롤러 grip→hand_root 툴 오프셋, DDS/LowCmd 실기 명령, 병렬링크 결합 가동역.

## 4. 실행 환경

- cuRobo: `~/workspace/curobo` (v0.8.0 + 13 커밋, HEAD `8726021`, 로컬 패치 2건: `parser_urdf.py` 메시 scale 반영, `build_robot_model.py --batch-size`). venv: `~/workspace/curobo/.venv` (Python 3.11, torch 2.11+cu128). 이 venv 에 `igris_ik` 를 editable 설치해 개발·테스트한다.
- GPU: RTX 4090. 테스트는 CUDA 필수(없으면 skip).
- 기존 curobo 리포의 `igris_c*.yml` 3개는 구형 링크 명명(`Link_Waist_Yaw`)이라 사용하지 않는다.

## 5. 로봇 모델 (cuRobo YAML)

생성 스크립트 `igris_curobo/tools/build_curobo_model.py` 로 재현 가능해야 하며, 산출 YAML 은 `src/igris_ik/data/curobo/igris_c_rcv_hand_pelvis.yml` 로 커밋한다.

- URDF: 패키지 내장 `data/igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf` (igris_c_description_public v2.1.0 과 sha256 동일). `package://igris_c_description/` 은 패키지 data 디렉토리로 해석. YAML 의 `urdf_path`/`asset_root_path` 는 런타임에 패키지 경로로 덮어쓴다(절대경로 커밋 금지).
- 구 피팅: `RobotBuilder.fit_collision_spheres(use_collision_mesh=True)` 로 `<collision>` 이 있는 몸체 32링크(pelvis, waist 2, torso, 다리 12, 팔 14, neck, head)만 피팅. 손의 visual 메시 76개(나사류)는 피팅하지 않는다.
- 손 구: `l_hand_root`/`r_hand_root` 에 수동 구 6~8개. 위치·반경은 손 부품 메시 전체를 hand_root 프레임(손가락 0 자세)으로 변환한 합집합 bbox 에서 유도, 반경 ≤ 3.5 cm. 스크립트가 계산해 YAML 에 기록.
- 목표 총 구 수 ≤ 250. `--sphere-density` 로 조정.
- 자기충돌 ignore: `compute_collision_matrix` 샘플링(≥1000 샘플). `self_collision_buffer` 0.005 m. **수동 추가 ignore(검토 대상 산출물)**: forearm/wrist_rod/wrist_connector↔hand_root(손 구가 행렬 계산 뒤에 붙으므로 필수) 외에, density 0.08 에서 bracket 링크 구가 2 mm 로 퇴화해 모든 자세에서 겹치는 탓에 `torso↔{l,r}_shoulder_bracket`, `torso↔{l,r}_upper_arm`, `pelvis↔{l,r}_hip_bracket` 도 ignore 됨(최종 리뷰에서 확인). 결과적으로 팔이 몸통에 파고드는 접촉은 forearm/wrist/hand 수준에서만 검출된다. 후속: bracket/팔 링크를 높은 density + 고정 seed 로 재피팅하고 수동 torso/pelvis ignore 를 제거.
- `lock_joints`: 다리 12축 = 패키지 기본자세(`default_pose.json`) 값. 손가락 8축은 lock 에 넣지 않는다(툴 프레임이 `*_hand_root` 에서 끝나 cuRobo 가 손가락 관절을 체인에서 잘라내므로 0 고정과 동치이고, 넣으면 로더가 KeyError). waist 고정 모드에서는 런타임에 waist 3축도 lock 에 추가(dict 수정).
- 활성 DoF(IK 모드): waist 3 + 팔 14 + 목 2 = 19.
- 관절 한계 덮어쓰기(런타임 dict): waist_yaw ±45°, waist_pitch [−20°, +10°](음수 = 앞으로 숙임), waist_roll ±8°. 팔·목은 URDF 값.
- 속도 한계: URDF 는 100 rad/s 라 무의미. 유효 한계 팔 4, waist 1.5, 목 3 rad/s. cuRobo 가 직접 덮어쓰기를 지원하면 그 필드, 아니면 `cspace.velocity_scale` 로 구현.
- cspace: `default_joint_position` = 패키지 기본자세를 **`cspace.joint_names` 순서로** 런타임에 덮어쓴다(빌더 산출 YAML 의 값은 어깨 roll 85° 등 별개의 일반 retract 자세였고 다리 값도 `lock_joints` 와 최대 1.02 rad 어긋났음 — Task 4 에서 교체). `null_space_weight` 초기값 waist_yaw 0.1, waist_pitch/roll 1.0, 팔 0.15, 목 0.05 (YAML cspace 순서 31개로 기록). 설정으로 조정.
- `tool_frames`: `l_hand_root`, `r_hand_root`, `head`, `torso`.

## 6. 솔버

패키지 공개 API 는 클래스 하나로 통합한다: `igris_ik.UpperBodyIK`.

### 6.1 타입

- `Pose(position, wxyz)` (기존 유지).
- `UpperBodyTargets(left: Pose, right: Pose, head: Pose, torso_yaw: float | None = None)`. `head` 는 HMD 6D 를 그대로 넣되 솔버가 yaw/pitch 만 쓴다. `torso_yaw` 는 가슴 트래커용 yaw 힌트(rad, pelvis 프레임), 기본 None.
- `IKResult(configuration: RobotConfiguration, success: bool, collision_free: bool, reasons: tuple[str, ...], diagnostics: IKDiagnostics)`. `diagnostics` 는 손 좌/우 위치·방향 오차, 머리 방향 오차(yaw/pitch 성분), 최소 자기충돌 거리(가능하면), solve_time_s, `used_global: bool`.
- 제거: `BimanualIK`, `RealtimeUpperBodyIK`, `HandPoses`, `UpperBodyPoses`, `PoseDelta`/`solve_delta`, `SolverDiagnostics`/`UpperBodyDiagnostics`/`UpperBodyIKResult`.
- 유지: `RobotConfiguration`(31축), `IgrisJointMap`(cuRobo 활성/잠금 관절명 기반으로 재구성), `FixedWaistWorkspace`(반경 수정).

### 6.2 설정 `IKConfig` (frozen dataclass)

- `waist_mode: "ik" | "fixed"` (기본 "ik")
- `waist_limits_deg: {yaw: (-45, 45), pitch: (-20, 10), roll: (-8, 8)}`
  - **결정 변경 2026-09-03: SDK 한계까지 확장** — 기본값을 URDF(SDK) 한계 − 2° 마진인 `{yaw: (-88, 88), pitch: (-48, 14.5), roll: (-16, 16)}` 로 바꿨다. 목 고정 기본 모드에서 옛 한계는 몸통 yaw 1.0 rad 에 허리가 0.77 rad 로 포화해 손 오차 6.8 mm·팔 비틀림 0.475 rad 를 남겼고, ±88° 에서는 허리 0.99 rad·팔 0.085 rad 다. sim WALK_LOW 허리 yaw ±1.0 rad 스윕에서 균형·추종 정상.
- `null_space_weight: {waist_yaw: 0.1, waist_pitch: 1.0, waist_roll: 1.0, arm: 0.08, neck: 0.05}` (팔은 Task 7 벤치마크 스윕으로 0.15→0.08 확정: 0.15 는 정상상태에서 손을 기본자세 쪽으로 끌어 90 Hz 스트림의 34% 프레임이 8 mm 잔차를 넘고 글로벌 복구가 잦아짐; 0.05 이하는 waist/neck 배분·연속성 테스트가 깨짐)
- `rest_weight: 5.0` (구현 중 확정: 10.0 은 손을 7~10 mm 끌어당겨 8 mm 임계·복구 경로를 건드리고, 3.0 은 연속 solve 에서 IK 분기 점프를 허용. rest 목표는 패키지 기본자세를 cuRobo cspace 비용 버퍼에 직접 기록)
- `hand_axes_weight: xyz [1,1,1], rpy [1,1,1]`; `head_axes_weight: xyz [0,0,0], rpy [0,1,1]`; `torso_yaw_weight: 0.0`
- `max_hand_position_error_m: 0.008`, `max_hand_orientation_error_rad: 0.08`, `max_head_orientation_error_rad: 0.087`
- `control_dt_s: 1/90`
- `velocity_limit_rad_s: {arm: 4.0, waist: 1.5, neck: 3.0}`
- `global_num_seeds: 32`, `local_num_iters: int | None`, `recovery_after_frames: 5` (로컬 잔차 연속 초과 시 글로벌 1회, 0 이면 비활성)
- `self_collision_check: True`, `self_collision_buffer_m: 0.005`, `scene_model: str | dict | None = None`
- `device: "cuda:0"`

### 6.3 알고리즘

1. 초기화: YAML 로드 → dict 패치(경로, lock_joints, 한계, 속도, null-space 가중치) → `IKSolverCfg.create(robot=dict, ...)` 로 **글로벌 솔버**(기본 particle+lbfgs, `global_num_seeds`)와 **로컬 솔버**(`lbfgs_retarget_ik.yml` 기반 dict, `num_seeds=1`, `velocity_regularization_weight`, `cspace_target_weight>0` 로 rest 편향, `use_lm_seed=False`, `exit_early=False`) 두 개 생성. `update_tool_pose_criteria` 로 축 가중치 적용.
2. `warmup(q_sdk)`: 기본자세 FK 타깃으로 글로벌·로컬 각 1회 실행(CUDA graph 컴파일).
3. `solve(q_sdk, targets)`:
   - 타깃 → `GoalToolPose.from_poses({...})`. torso 는 항상 포함하되 `torso_yaw` 가 None 이거나 가중치 0 이면 기여 0.
   - 이전 해가 없거나 `reset()` 직후 또는 복구 조건이면 글로벌, 아니면 이전 해를 `seed_config`, 이전 해+속도를 `current_state` 로 로컬.
   - 해를 관절 한계로 클램프 → SDK 31축 조립(waist·팔·목은 해, 다리·손가락은 입력 `q_sdk` 값 그대로).
   - FK(`kinematics.get_link_poses`)로 손 위치/방향 오차, 머리 yaw/pitch 오차 계산. `collision_free` 는 cuRobo 결과의 자기충돌 제약 만족 여부(없으면 구 거리 계산).
   - `success = 오차 임계 만족 and collision_free`. **q 는 성공 여부와 무관하게 반환**.
   - 이전 해·속도 갱신(항상).
4. `reset(q_sdk=None)`: 이전 해 폐기 → 다음 solve 는 글로벌.
5. `forward(q_sdk) -> UpperBodyTargets`: FK 로 손·머리 포즈(테스트·GMR 재생용).

### 6.4 성능 목표

RTX 4090, 자기충돌 on, 로컬 솔브 p95 < 11 ms(90 Hz 예산 내). 미달 시 `local_num_iters` 축소 → 구 수 축소 순으로 조정하고 측정값을 README 에 기록. **측정(2026-09-02, box_pickup.pkl 90 Hz, 4,190 샘플, arm 0.08)**: solve p50/p95/p99 8.85/9.53/10.28 ms, 잔차 실패 65 (1.6%, 전부 self_collision), deadline miss 1, 최대 손 잔차 8.61 mm, 글로벌 복구 0%, `local_num_iters` 100.

## 7. 패키지 개명·의존성

- 디렉토리 `igris/igris_pyroki` → `igris/igris_curobo`, 모듈 `src/igris_ik`, import·pyproject `name = "igris-ik"`, 스크립트 엔트리(`igris-gmr-viser` 등) 유지하되 모듈 경로만 변경, README 전면 갱신.
- 의존성: `numpy`, `pyyaml`, `yourdfpy`(에셋 검증), `torch`·`curobo` 는 venv 에 설치된 것을 사용(pyproject 에는 `curobo` 를 명시하되 소스 설치 안내). `[sim] = mujoco`, `[dev] = pytest, build`. jax/jaxls/jaxlie/jax_dataclasses/pyroki 제거.
- 잔존 도구 적응: `gmr.py`(타깃 = GMR 프레임 FK 의 손·머리), `realtime/*`(`TrackerSample.targets: UpperBodyTargets`), `gui/*`(BimanualIK→UpperBodyIK, workspace 반경), `sim/*`(mujoco 선택), `cli.py`, `examples/*`.

## 8. 검증

단위 테스트(`tests/`, CUDA 없으면 skip):
1. cuRobo FK 의 기본자세 손 위치가 기존 검증값(`[-0.019573, 0.233345, -0.170672]` 등)과 1e-4 m 내 일치 — 모델 교차검증.
2. waist·목·팔을 섭동한 참조자세의 FK 타깃 재구성: 손 5 mm/3°, 머리 yaw/pitch 3° 이내.
3. 허리 추론: 손+머리를 pelvis z 축으로 40° 회전 → waist yaw ≥ 30°, neck yaw ≤ 10°. 머리만 40° → neck ≥ 30°, waist ≤ 5°.
4. 머리 roll 20° → waist roll 변화 < 3°, 손 오차 < 5 mm.
5. 도달 초과 타깃(+40 cm) → `success=False` 이지만 반환 q 가 직전 해에서 움직임(정지 아님), 손 오차가 직전보다 작거나 같음.
6. 연속성: 10 cm 원 궤적 60스텝에서 스텝당 max|Δq| ≤ 0.15 rad.
7. 자기충돌 유발 타깃(손을 몸통 안으로): 자기충돌 검사 on 솔버는 손 잔차 ≥ 0.08 m(구 반경 3.5 cm + buffer 0.5 cm 로 몸통 밖에 머묾), 검사 off 솔버는 그보다 ≥ 0.03 m 더 파고듦 — 검사가 해를 실제로 바꾸는지 검증(cuRobo 는 제약을 만족한 해를 돌려주므로 `collision_free=False` 를 직접 유발하기 어렵다).
8. waist 고정 모드: 출력 waist == 입력 waist(비트 동일).
9. 다리·손가락 통과: 출력 다리 12축 == 입력.
10. `IgrisJointMap` 왕복 변환, `RobotConfiguration` 검증(기존 테스트 유지).

벤치마크: `igris-vr-realtime-benchmark` 를 GMR pkl 로 실행해 solve p50/p95/p99, 실패 수, 최대 잔차를 README 에 기록.

구 모델 확인: 기본자세에서 자기충돌 없음(테스트), 빌더 viser 시각화 1회(수동).

## 8.1 알려진 한계와 후속 과제 (최종 리뷰 2026-09-02)

- 글로벌 solve(첫 프레임, `reset()` 후, `recovery_after_frames` 복구)는 속도 정규화가 없어 그 프레임의 관절 점프가 무제한이다(`used_global=True` 로 표시). 실기 소비자는 해당 프레임을 슬루 제한하거나 `recovery_after_frames=0` 으로 중간 복구를 끄고 `reset()` 만 쓴다. 후속: 이전 해 기준 ±v·dt 로 클램프한 글로벌 복구.
- 자기충돌 모델의 torso↔upper_arm/shoulder_bracket, pelvis↔hip_bracket 쌍이 ignore 됨(§5). 후속: 재피팅 + 고정 seed.
- 90 Hz 벤치마크의 잔여 self_collision 실패(1.5%)는 실제 접촉인지 5 mm buffer 과민인지 미조사. 후속: 위반 링크 쌍 로깅 1회.
- 구 피팅은 비결정적(seed 없음)이고 좌우 팔 구 수가 비대칭(l_forearm 8 vs r_forearm 5). 커밋된 YAML 이 정본.
- rest 목표 pin 은 솔버당 1회이며 배치/horizon 변경 시 버퍼가 재할당되면 재-pin 이 필요(최종 수정에서 data_ptr 감시로 보강). LM seed 솔버(글로벌 시드용)는 rest 미적용.

## 9. 리스크

- 구 피팅·ignore 행렬 계산 수 분: 스크립트 1회 실행 후 YAML 커밋으로 흡수.
- 첫 solve CUDA graph 컴파일 수 초: `warmup` 필수, README 명시.
- cuRobo API 변동: 커밋 8726021 고정, 로컬 패치 2건은 curobo 리포에 커밋하거나 README 에 diff 명시.
- 한글 링크명(`l_hand_본체1_5`)이 YAML 에 들어감: UTF-8 로 저장, 로드 테스트.
- 속도 한계·rest 가중치는 초기값이며 벤치마크로 조정.
- waist 축 부호(URDF yaw 축 −z, pitch 축 −y): 한계는 URDF 관절 공간 기준으로 적용하고 테스트 3·4 로 방향 검증.
