# igris_curobo: igris_pyroki 신규 기능(팀원 브랜치)을 cuRobo 백엔드로 이식 (설계)

- 날짜: 2026-09-07
- 상태: **승인됨(2026-09-07)** — 비범위·`robot/` 범위(브리지 실행 포함)·서브에이전트(Opus SDD) 확정, §7 참조
- 원본: `origin/feat/igris-palm-facing` 의 `igris/igris_pyroki` (tjkim, 2026-08-28 ~ 09-05, 약 80 커밋, 136 파일, +27.6k 줄). `origin/feat/igris-real-viser` 는 그 조상(09-03) 이라 별도 취급 안 함.
- 대상: `igris/igris_curobo` (파이썬 패키지 `igris_ik`, 브랜치 `feat/igris-curobo`). `igris/igris_pyroki` 는 건드리지 않는다.
- 선행: `2026-09-02-igris-ik-curobo-backend-design.md`(cuRobo 백엔드), `2026-09-03-vr-umi-keypoint-pipeline-direction.md`(VR 파이프라인 방향), `igris_pyroki/CURRENT_PROGRESS.md`(원본 상태 문서)

## 1. igris_pyroki 에 새로 추가된 내용 (정리)

원본 5bc68b2(우리가 cuRobo 로 옮긴 기준) 대비. 코드 기준으로 **JAX/PyRoki 를 직접 import 하는 파일은 4개뿐**(`solver.py`, `upper_body.py`, `wrist_orientation.py`, `waist_assist.py`)이고 나머지는 전부 `ik` 객체의 덕타이핑 인터페이스(`forward/solve/reset/warmup/default_configuration/config`)만 쓴다.

### 1.1 IK 솔버 확장 (백엔드 종속)

| 클래스 | 활성 관절 | 목표 | 비고 |
|---|---|---|---|
| `BimanualIK` / `RealtimeBimanualIK` | 팔 14축(허리·다리·목 = 입력값 고정) | hand_root 6D 양손 | 기존 pyroki API. `RealtimeBimanualIK` 는 반복 3회 제한판, `solve_delta` |
| `WristOrientationIK` | 손목 6축만 | 양손 **방향만**(위치 가중치 0) | 반복 10회 |
| `WristAxisAlignmentIK` | 손목 6축만 | hand_root **Y축 방향만**(Y축 둘레 회전 자유) | 진단 `axis_residual` |
| `WaistAssistedBimanualIK` | 팔 14 + waist_yaw (+ waist_pitch 옵션) | hand_root 양손 + 선택적 palm-facing 관계 | ① 팔만 먼저 풀고 ② yaw 추종(rest 목표 = 손 회전 평균 × 0.35 게인, rest 가중 2.0)·pitch 는 reach 비 0.75→0.90 에서 smoothstep 으로 해제(기본 off), 어깨 roll 중립 prior(10.0) |
| `UpperBodyIK` / `RealtimeUpperBodyIK` | 허리 3 + 팔 14 | torso 6D + 양손 | 원본과 동일(우리 cuRobo `UpperBodyIK` 가 이미 대체) |

### 1.2 양손 palm 파이프라인 (순수 기하 + 위 솔버 호출)

`README` 정본 순서: ① `solve_ground_aligned_wrists`(IMU 지면 법선에 hand_root 왼손 −Y/오른손 +Y 정렬, 팔꿈치 시드 −60°, 손목 6축만) → ② `solve_ground_aligned_facing_palms`(양 palm +X 가 서로의 중심을 향함, 손가락 +Z 공통 투영 방향) → ③ `solve_minimum_motion_palm_approach`(palm center 중점 유지·최소 간격 0.10 m 까지 대칭 접근, 팔 14축) → ④ `solve_parallel_palm_twist`(palm center 고정, mirrored-Y 축 평행 회전 ±90°). 좌표 규약: palm center = hand_root +Z 0.125 m, palm normal = +X. 모듈: `palm_alignment.py`, `hand_ground_alignment.py`, `palm_facing.py`, `palm_approach.py`, `palm_twist.py`, `_rigid.py`(쿼터니언/포즈 합성 유틸).

### 1.3 Object-centric grasp-lock 텔레옵 (백엔드 독립)

- `palm_contact.py`: RCV 마찰 클램프 접촉 프레임(비엄지 link `1-6`/`1-4` 원점 중점, +Z 손가락, +X 안쪽 법선), 상자 치수 → 좌우 grasp site, pregrasp 후퇴 0.08 m, palm 잔차. `rcv_friction_clamp_frames(robot, q)` 만 PyRoki `Robot` 객체를 직접 씀.
- `object_pose.py`: 가상 ArUco 마커 샘플, `RigidBimanualGrasp`(lock 시점 object↔hand 변환 캡처 → 이후 object 포즈에서 양손 타깃 재생성, 순서·세션 오류 시 FAULT_LOCKED).
- `object_control.py`: `ObjectCentricBimanualIK` — 양손을 하나의 object 샘플에서 원자적으로 수락/거부, 좌/우 재구성 object 오차·bimanual closure 오차, advisory/hard 사유 분리.
- `vr_object_fusion.py`: 두 컨트롤러를 하나의 강체 object 프레임으로 융합, 조작자 손 불일치(0.015/0.030 m, 8°/15°) 경고/차단.
- `grasp_alignment.py`(0.8 s minimum-jerk 2구간 정렬), `grasp_approach.py`(FAR/NEAR/ALIGNED 판정, 차단 사유 순서 고정).
- `live_grasp.py`: 상태기계 `HAND_TELEOP → (Lock) GRASP_ALIGN(0.8 s, 10-step preflight) → OBJECT_TELEOP → (Unlock, 무점프 재중심) HAND_TELEOP`, `FAULT_LOCKED`(stale 0.15 s, 세션 변경, 시퀀스 정지). advisory 사유 = `hand_position_residual`/`hand_orientation_residual`(+object tracking/closure), hard = 자기충돌·관절한계·솔버 무효.

### 1.4 VIVE neutral-delta read-only 프리뷰 (백엔드 독립)

- `realtime/tracker_packet.py` + `zmq_transport.py`: 자체 스키마 v1(JSON, `trackers[{role: chest|left_wrist|right_wrist, serial, valid, position, wxyz}]`, `tracking_universe="standing"`), PUB bind / SUB connect, CONFLATE=1, 100 ms 타임아웃. **우리 Quest 퍼블리셔 스키마(`igris_ee_pose_v1`)와 다르다.**
- `realtime/home.py`: SDK GUI Home(31축 0, 어깨 roll ±0.4) 근접 0.05 rad·정지 0.02 rad/s·1 s 안정 → 1 s 평균으로 로봇 neutral 캡처.
- `realtime/neutral.py`: 트래커 마운트 JSON(`vive_mounts.json`: serial, tracker→body/wrist, axis_map SO(3)), 2 s 평균으로 chest-상대 wrist neutral 캡처, 이후 delta 만 로봇 home 손 포즈에 합성(위치 axis_map·스케일, 회전 우측 곱), 점프 0.08 m/25° 거부, `FixedWaistWorkspace` 게이트.
- `realtime/target_generator.py`(100 Hz 고정, 속도 0.10·가속 0.50 rad/s² 추적기), `realtime/teleop.py`(상태기계 `WAITING_FOR_ROBOT_HOME → HOME_READY → WAITING_FOR_TRACKERS → VR_NEUTRAL_CAPTURING → PREVIEW_READY/RUNNING`, 타임아웃 150 ms → `VR_FAULT_LOCKED`), `teleop_log.py`(NPZ 기록), `virtual_bridge.py`(GMR pkl → 가상 트래커 스트림), `fixed_waist.py`(양팔 IK 를 3-pose 인터페이스로 감싸는 어댑터).

### 1.5 실기 LowCmd 실험 스택 `robot/` (네이티브 SDK 종속 부분 있음)

- 순수 로직: `types.py`, `command.py`(팔 14축만 갱신·나머지 캡처값 유지·속도 제한), `trajectory.py`(14종 프로파일: 대칭/반대 병진·회전, 원, 8자, 6-DoF 리사주, 100 Hz, 5차 블렌딩), `trajectory_planner.py`(IK 로 웨이포인트 전부 검증, 속도/가속 초과 시 duration 재스케일 ≤4회, 원자적), `trajectory_executor.py`(벽시계 데드라인, 누락 프레임 스킵), `experiment_log.py`, `telemetry.py`, `preflight.py`, `state_monitor.py`.
- SDK 종속: `sdk_transport.py`(CycloneDDS `igris_c_sdk` py3.12 wheel, `MitCommandStreamer` 300 Hz, `rt/lowcmd`·`rt/lowstate`, IMU→pelvis 변환), `session.py`(DDS 공유버스 전제의 소유권 상태기계: 외부 writer 감지·echo 타임아웃·데드라인 미스), `motion.py`(네이티브 publish rate 95–105 Hz 게이트).

### 1.6 GUI / CLI

`igris-live-grasp-viser`(DDS 없음), `igris-vr-virtual-bridge`, `igris-vr-neutral-viser`(nominal 또는 SDK 모니터), `igris-real-palm-align-viser`(SDK 읽기 전용 LowState/IMU), `igris-real-preflight`(SDK), `igris-real-viser`(유일한 LowCmd 발행 도구, `--enable-lowcmd`). 모든 뷰어가 `load_pyroki_urdf` + `ik.to_pyroki`(PyRoki 관절 순서)에 결합돼 있다. 기존 GMR 재생·벤치마크·MuJoCo 모듈은 원본에서 **삭제**됐다(우리 패키지엔 남아 있고 유지).

### 1.7 원본이 스스로 밝힌 미구현·미검증

토크 인식 널스페이스, 속도/가속 제한이 붙은 실기 명령 경로, 실제 ArUco/카메라, 물리 VIVE/OpenVR 브리지, MuJoCo 접촉 동역학, 실기 object-centric 실행. 실기 검증은 단일 팔 왕복·3축 병진·100/250 Hz 통신만.

## 2. 목표와 비범위

**목표**: §1 의 기능을 `igris_ik`(cuRobo) 위에 같은 공개 계약으로 제공한다. 백엔드 독립 모듈은 import 만 바꿔 그대로 가져오고, 4개 솔버 모듈은 cuRobo 로 다시 쓴다. 기존 `UpperBodyIK`·로봇 모니터·튜닝값은 **변경하지 않는다**(소스 어댑터로 붙임).

**비범위**: 네이티브 CycloneDDS SDK 경로(`sdk_transport`, `session`, `preflight` DDS 검사, `motion` 네이티브 카운터, `igris-real-viser`/`igris-real-preflight`) — cuRobo venv(py3.11)에서 SDK(py3.12 ABI)를 못 쓰고, 실기 명령은 이미 검증된 ZMQ↔DDS 브리지 경로(`robot_io`/`robot_control`/`robot_monitor`)가 있다. pyroki 판 `UpperBodyIK`/`RealtimeUpperBodyIK`(torso 6D) — cuRobo `UpperBodyIK` 가 대체. GUI 의 시각 요소 재설계.

## 3. 결정 사항 (제안)

1. **손 툴 프레임**: 새 솔버들은 `l/r_hand_root` 를 툴 프레임으로 쓴다(palm 파이프라인·접촉 모델이 hand_root 좌우 거울 규약 위에 정의돼 있어 그대로가 맞다). 기존 `UpperBodyIK` 의 `wrist_connector` 는 유지. hand_root 는 이미 collision link 라 cuRobo 가 손가락 체인을 잘라내는 규칙도 동일.
2. **잠긴 관절 = 시드 값(런타임 재잠금)**: pyroki 판은 비활성 관절을 입력값에 비트 단위로 고정했다. cuRobo 는 `lock_joints` 값을 `fixed_transforms` 에 굽지만, `KinematicsCfg.from_robot_yaml_file`(0.28 s) 로 재생성해 `update_kinematics_config` 로 in-place 갱신하면 CUDA 그래프를 유지한 채 바뀐다(솔버 1개의 rollout 전부가 버퍼 하나를 공유함을 0907 실측, 갱신 0.5 ms, 갱신 뒤 solve 정상). 규칙: `solve()` 직전 시드의 잠긴 관절이 현재 잠금값과 `lock_tolerance_rad`(1e-4) 이상 다르면 재잠금 + warm start 리셋. 손목-only 솔버(팔꿈치 시드 −60°)와 측정 자세 기반 프리뷰가 이것을 요구한다. FK(`forward`)는 31축 전부 활성인 별도 kinematics 로 계산해 어떤 q 에도 정확하다.
3. **솔버 클래스 통합**: `HandIK`(범용: 활성 관절 집합 + hand_root 양손 목표 + 축별 가중치 + solve 마다 rest 목표/가중 갱신) 하나를 만들고, pyroki 이름은 얇은 서브클래스/팩토리로 유지한다 — `BimanualIK`(팔 14), `RealtimeBimanualIK = BimanualIK`(cuRobo 로컬 솔버가 이미 지연 상한), `WristOrientationIK`(손목 6, 위치 가중 0), `WristAxisAlignmentIK`(회전 가중 base 프레임 (1,1,0): 지면 법선 ≈ base Z 가정, 진단은 진짜 축 오차), `WaistAssistedBimanualIK`(팔 14 + waist_yaw [+ pitch]). cuRobo 회전 오차 가중치는 `q_cur·q_goal⁻¹` 벡터부에 곱해지므로 **base 프레임 축**이다 — 목표 프레임 축이 아님을 README 에 명시.
4. **Waist-assist 는 단일 stage**: pyroki 의 "팔 먼저, 그다음 허리" 2-stage 는 반복 예산(3회) 때문에 필요했던 편향이다. cuRobo 로컬 솔버(100 반복, warm start)에서 같은 비용함수(yaw rest 2.0 ≫ 팔 rest)로 한 번에 푼다. pitch "잠금 가중 1000" 은 LBFGS 조건수를 해치므로 pitch 비활성 시 아예 lock, 활성 시 가중 블렌드(기본값은 구현 중 튜닝, 수락 기준: `enable_waist_pitch=False` 에서 pitch 변화 0, reach 0.75 이하에서 pitch 변화 < 0.5°).
5. **진단 타입**: `min_collision_distance_m` 은 cuRobo 가 싸게 주지 않으므로 뺀다. `HandIKDiagnostics(solve_time_s, l/r position/orientation error, used_global)` + `max_position_error_m/max_orientation_error_rad` 프로퍼티, `WaistAssistDiagnostics` 는 원본 필드(reach 비, pitch 블렌드, yaw/pitch, palm-facing 가중·각 오차·손가락 정렬·손 간격) 유지. 결과 타입은 기존 `SolveResult`(=`IKResult`) 재사용(`diagnostics` 필드 타입만 넓힘).
6. **`rcv_friction_clamp_frames`**: PyRoki `Robot` 대신 패키지 yourdfpy URDF(`assets.load_visual_urdf`) FK 로 `*_hand_본체1_6`/`1_4` 원점과 dip 축을 읽는다(손가락 0 자세, 상수).
7. **LowState 입력 = ZMQ 브리지**: `igris-real-palm-align-viser` 는 `robot_io.RobotStateSubscriber`(q 31 + `imu_quat`)를 구독한다. pelvis 세계 방향 = `realtime/gravity.py` 의 IMU→base 규약 × (측정 q 로 FK 한 pelvis→torso 회전)⁻¹ — sim/실기 모두 IMU 가 torso 위에 있다는 0905 실측을 반영(원본은 마운트 rpy + 허리 3축 수동 제거).
8. **VIVE 스키마는 별도 소스로 공존**: `tracker_packet`/`zmq_transport` 를 그대로 가져오되 `igris_ee_pose_v1`(Quest) 경로와 합치지 않는다. 합치는 것은 후속.
9. **`robot/` 는 순수 로직만 이식**: `trajectory`, `trajectory_planner`(`collision_free` 게이트로 대체), `trajectory_executor`, `experiment_log` 를 라이브러리 + 테스트로 가져온다. `command`/`types`/`session`/`preflight`/`motion`/`telemetry`/`state_monitor`/`sdk_transport` 는 가져오지 않는다 — 명령 합성·속도 제한·게이트는 브리지 경로의 `ArmController` 가 이미 맡고 있고, DDS 소유권 상태기계는 ZMQ 브리지(단일 writer)에 해당 없음.
11. **브리지로 실제 실행 (사용자 결정 09-07)**: 새 CLI `igris-arm-trajectory` 와 `realtime/arm_trajectory.py`.
    - `RobotMonitor` 에 공개 메서드 하나 추가: `set_arm_joint_targets(q_arm14)` — 제어 틱이 IK 해 대신 이 관절 목표를 `ArmController.tick(ik_q_arm=…, ik_ok=True, ik_hand_error_m=0)` 에 넣는다(`ik_error_m` 0 이므로 잔차 게이트는 통과, 추적 오차·state timeout 게이트는 그대로). 기즈모/IK 경로와 배타적(`joint_target_mode` 플래그): 플래그가 켜져 있는 동안 기즈모 솔브는 계속 돌지만 제어 스레드에 먹이지 않으며, `sync_ik_to_robot()`·`set_hand_targets()` 는 이 플래그를 해제하지 않는다 — 재생 중인 계획을 기즈모가 가로챌 수 없도록 관절 목표 캐시를 유지하고, 해제는 `set_arm_joint_targets(None)` 만 한다(최종 리뷰 반영, 2026-09-07). 그 밖의 모니터 코드·튜닝값은 건드리지 않는다.
    - 절차(`vr_teleop_sim` 과 동일한 기동): 상태 수신 확인 → `sync_ik_to_robot` → `arm` → (`--sim` 이면 `ctl.sh mode lowwalk` → settle → **재-Arm**) → 측정 자세를 capture 로 `BimanualIK`(허리 = 측정값 재잠금) 플래너 실행 → 계획 요약 출력(잔차·시간 스케일·최대 관절 속도) → viser ghost 로 궤적 재생(프리뷰) → `--execute` 일 때만 `follow` 후 100 Hz `TrajectoryExecutor` 가 `set_arm_joint_targets` 에 샘플 제출(`ArmController` 50 Hz 슬루 1.0 rad/s ≥ 프로파일 상한 0.3 rad/s, 브리지 `--max-step-rad 0.3` 게이트 통과) → 1 s 5차 블렌드로 capture 복귀 → `stop()` 홀드 → 요약(추적 오차 p50/max, 누락 샘플, 최대 지연, 트립 사유). `--execute` 없으면 계획+프리뷰(dry run)만.
    - 게이트: 실행기 지연 > 50 ms 또는 `ArmController` 트립(state_timeout/tracking_error) 시 실행기 freeze + 홀드, 요약에 사유. 실기에서는 `--sim` 없이 쓰며 모드 전환은 조작자가 모니터 절차대로(Arm → `mode lowwalk` → 재-Arm) 한 뒤 CLI 를 `--no-arm`… 대신 CLI 가 Arm 을 항상 새로 잡는다(재-Arm 규칙 0905 실측).
    - 기록: `experiment_log.ExperimentRecorder` 로 `metadata.json` + `trace.npz`(명령 q·측정 q·타임스탬프·모드·트립).
10. **테스트 전략**: 원본 테스트를 그대로 옮기되 (a) 실제 솔버 테스트는 `tests/cuda.py` 로 CUDA skip, (b) PyRoki 반복 예산·JIT 종속 단정은 제거, (c) 수치 기준(손 8 mm/0.08 rad, 축 오차, object 프로파일 −0.010 m·roll ±0.03 rad, closure ≤ 8 mm)은 유지. 통과 못 하는 프로파일은 튜닝 항목으로 원장에 기록.

## 4. 구성 요소와 파일

```
igris/igris_curobo/src/igris_ik/
  geometry.py        [수정] HandPoses, PoseDelta, UpperBodyPoses 추가
  constants.py       [수정] WRIST_SDK_INDICES
  result.py          [수정] HandIKDiagnostics, WaistAssistDiagnostics
  model.py           [수정] RobotModel(config, active_joints=, tool_frames=), relock(values), 전축 FK kinematics
  hand_ik.py         [신규] HandIKConfig, HandIK, BimanualIK, WristOrientationIK, WristAxisAlignmentIK
  waist_assist.py    [신규] apply_palm_facing, WaistAssistConfig, WaistAssistedBimanualIK
  _rigid.py, palm_alignment.py, hand_ground_alignment.py, palm_facing.py, palm_approach.py,
  palm_twist.py, palm_contact.py, grasp_alignment.py, grasp_approach.py, object_pose.py,
  object_control.py, vr_object_fusion.py, live_grasp.py          [이식: import 만 변경]
  realtime/{tracker_packet,zmq_transport,transforms,home,neutral,target_generator,teleop,
            teleop_log,virtual_bridge,fixed_waist}.py                [이식]
  robot/{trajectory,trajectory_planner,trajectory_executor,experiment_log}.py [이식·축소]
  realtime/arm_trajectory.py                                        [신규] 브리지 궤적 실행기(계획→프리뷰→실행→복귀)
  gui/robot_monitor.py                                              [수정] set_arm_joint_targets 만 추가
  gui/{live_grasp,vr_neutral,real_palm_align}.py                    [이식: URDF 로더·상태 소스 교체]
  cli.py             [수정] live_grasp_viser, vr_virtual_bridge, vr_neutral_viser, real_palm_align_viser, arm_trajectory
  __init__.py        [수정] 지연 import 로 공개 이름 추가
tests/               [이식] 위 각 모듈 테스트 + tests/cuda.py skip
README.md            [수정] 새 기능 절, 회전 가중치 프레임·재잠금 비용 명시
```

`HandIK` 계약(어댑터 대상 전부가 쓰는 것): `default_configuration()`, `warmup(q)`, `reset(q)`, `forward(q) -> HandPoses`(hand_root), `forward_upper_body(q) -> UpperBodyPoses`, `solve(q, left, right) -> IKResult`, `sdk_limits`, `config.max_position_error_m/max_orientation_error_rad`. `WaistAssistedBimanualIK.solve(q, HandPoses, *, palm_facing_weight=0.0) -> IKResult(WaistAssistDiagnostics)`, `config.max_hand_position_error_m/max_hand_orientation_error_rad`.

## 5. 데이터 흐름 (변경점만)

- palm 프리뷰: 브리지 state(q, imu_quat) → pelvis up 벡터 → ①② 손목-only `HandIK`(재잠금: 측정 q + 팔꿈치 −60°) → ③④ 팔 `HandIK`(재잠금: 측정 허리) → viser ghost. 로봇이 정지해 있으므로 재잠금은 사실상 1회.
- live grasp: `WaistAssistedBimanualIK`(기본 자세, 재잠금 없음) → `LiveGraspTeleopSession` → viser. 원본과 동일.
- VR neutral: `BimanualIK` → `FixedWaistUpperBodyAdapter`(`SolveResult` 반환, torso 오차 0) → 기존 `RealtimeIKSession` → 100 Hz 추적기 → viser/로그.

## 6. 성능·검증 기준

- `BimanualIK` 로컬 solve p95 < 11 ms(기존 기준 유지), 손목-only < 5 ms. 재잠금 1회 < 0.5 s.
- 원본 실제-솔버 테스트(팔·손목·palm 4단계·waist-assist·object 프로파일·live-grasp 프로파일) 통과. 실패 항목은 수치와 함께 원장에 기록하고 튜닝 여부를 판단.
- 기존 `igris_curobo` 테스트(0904 기준 179 passed) 회귀 없음.
- CLI 4종 `--help` + viser 기동 계약 테스트(포트 0).

- `igris-arm-trajectory`: `FakeRobot`(robot_io) 상대 dry run + `--execute` 인수 테스트(추적 오차 ≤ 0.05 rad, 누락 0), sim_local WALK_LOW 실측 1회(대칭 전방 20 mm·4 s) 영상/CSV.

## 7. 사용자 결정 (2026-09-07)

1. 비범위(네이티브 SDK 경로 제외) 동의.
2. `robot/` 궤적 스택은 **브리지로 실제 실행까지** 포함(§3-11).
3. 구현은 Opus SDD(태스크별 implementer + reviewer, 원장 `.superpowers/sdd/2026-09-07-igris-curobo-pyroki-port/progress.md`).
