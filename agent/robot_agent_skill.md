# IGRIS Robot Agent Skill 설계 기준

## 목적

IGRIS-C의 현재 관절 상태와 IMU 자세로부터 지면에 정렬되고 서로 마주 보는 양손 자세를
만든 뒤, 손바닥 중심을 지정한 최소 간격까지 대칭 접근시키고 왼손 로컬 `-Y`와
오른손 로컬 `+Y`가 이루는 공통 지면 법선 주위로 회전시키는 후보 자세를 계산한다.
이 기능은 `igris_pyroki`의 순수 계산 API를 사용하며 DDS 구독, Viser 표시, LowCmd 발행을
직접 수행하지 않는다. 이후 Robot Agent Skill에서는 이 문서를 기능 계약으로 사용한다.

## 현재 구현 위치

- 패키지: `igris_pyroki`
- 기본 공개 함수: `solve_ground_aligned_facing_palms`
- 단계별 공개 함수: `solve_ground_aligned_wrists`, `solve_facing_palms`
- 접근 공개 함수: `solve_minimum_motion_palm_approach`
- mirrored-Y 회전 공개 함수: `solve_parallel_palm_twist`
- 공개 solver: `WristAxisAlignmentIK`, `WristOrientationIK`
- 접근 solver: `BimanualIK`
- 반환 타입: `GroundAlignedWristSolution`, `PalmFacingSolution`, `PalmApproachSolution`,
  `PalmTwistSolution`
- 구현 파일: `src/igris_pyroki/hand_ground_alignment.py`
- Palm-facing 구현: `src/igris_pyroki/palm_facing.py`
- Palm-approach 구현: `src/igris_pyroki/palm_approach.py`
- Palm-twist 구현: `src/igris_pyroki/palm_twist.py`
- Viser 연동: `src/igris_pyroki/gui/real_palm_align.py`

Viser도 별도 계산을 복제하지 않고 facing 통합 함수, 접근 함수, mirrored-Y 회전 함수를
순서대로 호출한다.

## 좌표계 계약

입력 `imu_wxyz`는 `[w, x, y, z]` 순서의 **pelvis frame의 world orientation**이어야 한다.
센서 원시 quaternion을 그대로 넣지 말고, IMU mount와 torso-to-pelvis 변환까지 반영된
값을 전달한다. 현재 SDK transport에서는 이 보정을 수행한 `LowStateSnapshot.imu_wxyz`를
사용한다.

목표 HAND ROOT 축은 다음과 같다.

- 왼손 HAND ROOT `-Y`: 위쪽 지면 법선
- 오른손 HAND ROOT `+Y`: 위쪽 지면 법선
- 양손 HAND ROOT `+X`, `+Z`: 지면 접평면과 평행
- 지면 법선 둘레의 회전: 현재 HAND ROOT `+X`를 지면에 투영한 가장 가까운 heading

1단계는 손 위치나 양손 간 접촉 위치를 맞추지 않고 각 HAND ROOT의 Y축 방향만 IK
목표로 사용한다. 2단계 palm center는 각 HAND ROOT 로컬 `+Z` 방향으로 `0.125 m`
떨어진 점이다. 두 중심점을 잇는 선을 지면에 투영하고 각 palm-center frame의 `+X`가
반대쪽 중심점을 향하게 한다.

## Python API

```python
import math

from igris_pyroki import (
    BimanualIK,
    WristAxisAlignmentIK,
    WristOrientationIK,
    solve_ground_aligned_facing_palms,
    solve_minimum_motion_palm_approach,
    solve_parallel_palm_twist,
)

# 프로세스 시작 시 한 번 생성하고 계속 재사용한다.
ground_solver = WristAxisAlignmentIK()
facing_solver = WristOrientationIK()
approach_solver = BimanualIK()
q0 = ground_solver.default_configuration()
ground_solver.warmup(q0)
facing_solver.warmup(q0)
approach_solver.warmup(q0)

solution = solve_ground_aligned_facing_palms(
    ground_solver,
    facing_solver,
    q_sdk=current_q_31,             # SDK 순서 31축 관절각, rad
    imu_wxyz=pelvis_world_wxyz,     # [w, x, y, z]
)

if solution.success:
    q_candidate_31 = solution.configuration.q_sdk
else:
    print(solution.reasons)
    print(solution.diagnostics)

approach = solve_minimum_motion_palm_approach(
    approach_solver,
    solution,
    approach_ratio=0.5,     # 0.0=start gap, 1.0=minimum gap
    minimum_gap_m=0.10,
)

rotation = solve_parallel_palm_twist(
    approach_solver,
    approach,
    twist_angle_rad=math.radians(20.0),
)
```

양쪽 elbow seed를 바꾸려면 rad 단위로 명시한다.

```python
solution = solve_ground_aligned_facing_palms(
    ground_solver,
    facing_solver,
    q_sdk=current_q_31,
    imu_wxyz=pelvis_world_wxyz,
    elbow_pitch_rad=(-0.8, -0.9),
)
```

`solve_ground_aligned_facing_palms()`는 두 단계를 한 번에 연결하는 기본 API다. 중간
지면 정렬 결과가 필요한 디버깅·시각화 코드에서는
`solution.ground_solution`을 사용한다. 두 단계를 서로 다른 시점에 실행해야 하는
특수한 경우에만 `solve_ground_aligned_wrists()`와 `solve_facing_palms()`를 직접
호출한다.

## 입력 계약

### `ik`

- 1단계는 `WristAxisAlignmentIK`, 2단계는 `WristOrientationIK` 인스턴스를 사용한다.
- JAX/PyRoki 초기 컴파일 비용을 반복하지 않도록 매 frame 새로 만들지 않는다.
- 실시간 루프 진입 전에 두 solver의 `warmup()`을 각각 한 번 호출한다.

### `q_sdk`

- `RobotConfiguration` 또는 길이 31의 실수 배열을 받는다.
- 관절 순서는 IGRIS-C SDK 순서이고 단위는 rad이다.
- NaN, Inf, bool 또는 잘못된 길이는 허용하지 않는다.

### `imu_wxyz`

- 정규화 가능한 길이 4 quaternion이며 순서는 `[w, x, y, z]`다.
- 원시 IMU frame이 아니라 보정된 pelvis의 world orientation을 전달한다.
- Euler RPY를 quaternion 자리에 전달하지 않는다.

### `elbow_pitch_rad`

- 좌우 순서의 길이 2 배열이고 단위는 rad이다.
- 기본값은 `(-pi/3, -pi/3)`, 즉 좌우 `elbow_pitch = -60 deg`다.

## 출력 계약

`GroundAlignedWristSolution`은 한 번의 계산에 사용된 모든 단계를 보존한다.

- `seed_configuration`: 현재 관절각에 elbow seed를 적용한 IK 시작 자세
- `seed_hands`: seed configuration의 양손 HAND ROOT FK
- `target_hands`: IMU 지면 법선으로 만든 양손 목표 HAND ROOT pose
- `ik_result`: 원시 `IKResult`
- `solved_hands`: 계산된 관절각을 다시 FK한 실제 도달 HAND ROOT pose
- `configuration`: `ik_result.configuration` 편의 접근자
- `success`: 해의 허용 잔차 통과 여부
- `reasons`: 실패 또는 best-effort 사유
- `diagnostics`: solve time, 좌우 축 잔차 및 collision distance

`PalmFacingSolution`은 1단계 결과를 보존하면서 다음 항목을 추가한다.

- `ground_solution`: 입력으로 사용한 1단계 결과
- `target_hands`: 지면 정렬과 palm-facing을 결합한 목표 HAND ROOT pose
- `solved_hands`: 2단계 관절각을 다시 FK한 실제 도달 pose
- `configuration`: 2단계 원시 IK configuration의 편의 접근자
- `success`: 1단계와 2단계가 모두 성공했을 때만 `True`
- `reasons`: 두 단계의 실패 사유를 중복 없이 합친 값
- `diagnostics.ground_axis_error_rad`: 최종 지면 정렬 오차
- `diagnostics.left_facing_error_rad`: 왼손 palm이 오른손 contact를 향하는 오차
- `diagnostics.right_facing_error_rad`: 오른손 palm이 왼손 contact를 향하는 오차
- `diagnostics.palm_opposition_error_rad`: 양손 palm normal의 대향 오차

`palm_center_poses(hand_root_poses)`는 각 HAND ROOT pose에 로컬
`translation(0, 0, 0.125)`를 적용하며 orientation은 HAND ROOT와 동일하게 유지한다.

`PalmApproachSolution`은 2단계 결과와 접근 결과를 함께 보존한다.

- `facing_solution`: 접근 기준이 된 2단계 결과
- `approach_ratio`: `[0, 1]` 접근 비율
- `initial_gap_m`, `target_gap_m`, `actual_gap_m`: 손바닥 중심 간격
- `target_hands`: 중점을 유지하며 대칭 이동한 HAND ROOT 목표
- `configuration`: full-arm IK 후보 관절각
- `success`, `reasons`: 앞 단계 실패까지 합친 최종 판정

접근 목표는 양손 orientation과 palm-center 중점을 유지한다. 매 호출마다 full-arm solver를
`facing_solution.configuration`으로 reset하므로 rest cost는 고정된 시작 자세 대비 관절
변화를 최소화한다. 이는 시간 또는 경로 길이를 최적화한 trajectory가 아니라 단일 자세의
가중 관절 변화량을 줄이는 IK다. 시작 간격이 `minimum_gap_m`보다 작으면 손을 벌리지 않는다.

`PalmTwistSolution`은 접근 결과와 mirrored-Y 회전 결과를 함께 보존한다.

- `approach_solution`: 회전 기준이 된 3단계 결과
- `twist_angle_rad`: 왼손 `-Y` / 오른손 `+Y` 공통 물리축 주위 회전각
- `target_hands`: palm center 위치와 손바닥 대향 관계를 보존한 HAND ROOT 목표
- `target_gap_m`, `actual_gap_m`: 목표 및 IK 결과 palm-center 간격
- `max_center_error_m`: 양쪽 중 큰 palm-center 위치 잔차
- `max_orientation_error_rad`: 양쪽 중 큰 HAND ROOT orientation 잔차
- `configuration`: 3단계 자세를 rest pose로 사용한 full-arm IK 후보 관절각
- `success`, `reasons`: 앞 단계 실패까지 합친 최종 판정

지면 정렬 상태에서 왼손 로컬 `-Y`와 오른손 로컬 `+Y`는 같은 물리적 지면 법선이다.
왼손에는 로컬 Y 음의 각도, 오른손에는 양의 각도를 적용하여 palm normal의 대향
관계를 유지하며 지면 접평면 안의 평행 각도만 바꾼다. palm-center 위치를 유지하기
위해 HAND ROOT 로컬 `+Z 0.125 m` 오프셋을 역보상한다.

1·2단계 출력은 입력 측정값과 비교해 다음 축만 달라질 수 있다.

- `l_elbow_pitch`, `r_elbow_pitch`: 지정한 elbow seed로 설정
- 좌우 `wrist_yaw`, `wrist_roll`, `wrist_pitch`: IK가 계산

3단계 접근과 4단계 회전에서는 좌우 shoulder, elbow, wrist 14축을 허용한다. Waist,
하지 및 neck은 모든 단계에서 입력 관절각을 유지한다.

## Agent 실행 절차

1. 두 wrist solver와 full-arm approach solver를 한 번 생성하고 각각 warm-up한다.
2. 외부 transport 계층에서 최신 LowState 31축 관절각과 보정된 pelvis quaternion을 받는다.
3. timestamp, freshness, quaternion 유효성을 먼저 확인한다.
4. `solve_ground_aligned_facing_palms()`를 호출한다.
5. 최종 `success`, `reasons`, `diagnostics`, `ground_solution`과 wrist 변화량을 검사한다.
6. 승인된 접근 비율과 최소 간격으로 `solve_minimum_motion_palm_approach()`를 호출한다.
7. 접근 결과의 target/actual gap, arm delta, `success`, `reasons`를 검사한다.
8. 승인된 mirrored-Y 회전각으로 `solve_parallel_palm_twist()`를 호출한다.
9. 회전 결과의 palm-center 오차, orientation 오차, gap, `success`, `reasons`를 검사한다.
10. preview에서는 실제 HAND ROOT, 최종 palm-center 좌표축과 단계별 ghost를 구분해 표시한다.
11. 현실 로봇 후보 명령으로 사용할 때는 별도의 activation, ownership, joint-limit,
   collision, tracking-error, rate-limit 및 watchdog gate를 통과시킨다.

## 안전 및 권한 경계

- 이 함수는 LowCmd publisher나 command streamer를 만들지 않는다.
- 이 함수는 로봇 연결, 활성화, 명령 주기 유지 또는 E-stop을 담당하지 않는다.
- `success=False`여도 관절 한계 안의 best-effort configuration이 포함될 수 있다.
- best-effort 결과를 자동으로 현실 로봇에 전달하지 않는다.
- solver 내부의 joint-limit/self-collision cost는 현실 로봇 안전 승인을 대체하지 않는다.
- 하지 controller와 동시에 사용할 경우 단일 writer 또는 명시적 arbiter가 필요하다.
- command ownership이 정해지기 전에는 계산 결과를 read-only preview로만 사용한다.

## Viser 확인

현재 read-only 시각화는 다음 명령으로 실행한다.

```bash
igris-real-palm-align-viser \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --imu-mount-rpy-deg 0 90 0 \
  --minimum-palm-gap-m 0.10 \
  --port 8091
```

- solid robot: 실제 LowState
- amber ghost: 통합 결과의 `ground_solution`
- cyan ghost: `solve_ground_aligned_facing_palms()`의 최종 결과
- violet ghost: `solve_minimum_motion_palm_approach()`의 접근 후보
- red-orange ghost: `solve_parallel_palm_twist()`의 mirrored-Y 회전 후보
- blue frame: 실제 LowState의 HAND ROOT 좌표축
- green frame: 최종 회전 target의 HAND ROOT 로컬 `+Z 0.125 m` palm-center 좌표축
- cyan frame: 최종 회전 IK 결과에서 계산한 palm-center 좌표축
- `Palm approach (%)`: `0%`는 시작 간격, `100%`는 기본 `10 cm`; 변경 시에만 재계산
- `Palm approach`: 시작·최소·목표·실제 간격과 arm joint delta L2 진단
- `Palm rotation (deg)`: `-90°`부터 `+90°`, `0°`는 접근 결과; 변경 시에만 재계산
- `Palm rotation`: 회전각, target/actual gap, center 및 orientation 오차 진단

Viser에는 Activate와 Execute가 없으며 read-only 상태를 유지한다.

## 현재 검증 범위

2026-09-05 기준 다음 항목을 확인했다.

- 순수 함수 및 공개 API 테스트
- 왼손 `-Y`, 오른손 `+Y` 지면 법선 정렬
- 기울어진 pelvis quaternion에 대한 지면 접평면 계산
- wrist 외 관절 보존과 elbow seed 적용
- Viser가 독립 계산 없이 같은 함수를 사용하는 통합 테스트
- 고정 `+Z 0.125 m` palm-center와 서로 마주 보는 `+X`축 2단계 IK
- 중점·orientation을 유지하는 대칭 접근 target과 full-arm 최소변화 3단계 IK
- `0–100%` 접근 slider, 기본 최소 간격 `10 cm`, slider 변경 시에만 재계산
- 왼손 `-Y` / 오른손 `+Y` 공통 물리축 주위 회전과 palm-center/대향 관계 보존 target
- `-90–+90°` 회전 slider, 접근 비율 변경 시 최종 회전 후보 연동 재계산
- read-only CLI가 LowCmd publisher를 생성하지 않는 테스트

이는 계산 및 preview 검증 범위다. 이 함수의 출력을 현실 로봇 command로 전달하는 경로는
별도의 실기 안전 gate와 승인이 필요하다.

## 향후 정식 Skill 전환

이 문서는 아직 Codex가 자동 발견하는 `SKILL.md`가 아니다. 정식 Skill로 전환할 때는
다음 구조를 사용한다.

```text
igris-ground-align-wrists/
├── SKILL.md
├── agents/
│   └── openai.yaml
└── references/
    └── robot_agent_skill.md
```

`SKILL.md`에는 호출 절차와 안전 gate만 간결하게 두고, 이 문서는 좌표계·API·진단 계약을
담은 reference로 유지한다.

## 계획: 박스 양손 접근 완료 모니터

### 구현 상태

- 상태: `IMPLEMENTED_SYNTHETIC_ONLY`
- 목적: VLA 접근 동작이 양손 pre-grasp 목표에 도달했는지 판정한다.
- 첫 구현 범위: deterministic approach monitor, VLA lifecycle coordinator,
  simulated VLA adapter, synthetic/JSONL replay 및 dashboard
- 외부 전제: 좌우 손목 RGB 영상에서 박스 grasp target marker를 검출하고 reference 대비
  오차를 출력하는 기능
- 제외: 실제 marker 검출, 실제 카메라 transport, 실제 VLA 종료 연결, grasp command 및
  robot hardware command

구현된 범위는 `approach_contracts`, `approach_monitor`, `approach_coordinator`,
`approach_sources`, `approach_scenarios`, loopback read API 및 dashboard다. 다음 10개
virtual-time replay를 제공한다.

```text
approach_success | left_marker_loss | stale_right | camera_skew |
box_displaced | vla_stop_timeout | vla_stop_failure |
pose_lost_after_stop | dwell_boundaries | stop_idempotency
```

이는 synthetic/JSONL 계산 및 preview 검증 결과다. 실제 marker 검출, 카메라 transport,
live VLA 종료 연결, grasp command 및 robot hardware command는 구현·실기 검증 범위에
포함되지 않는다.

### 카메라 역할

- torso RGB-D는 박스 가시성, 조기 이동, 장면 가림 등 전역 상태를 관찰한다.
- 좌우 손목 RGB 카메라는 각 손의 grasp target marker에 대한 국소 reference-view 오차를
  관찰한다.
- 손목 카메라 사이의 정밀 extrinsic은 사용하지 않는다. 각 카메라는 독립적인 readiness
  evidence를 출력하고 timestamp 기준으로 결합한다.
- marker는 접촉 중심을 피해서 배치하며, 근접 영상에서도 일부 target feature를 관측할 수
  있다고 가정한다. 실제 marker 형태와 검출 구현은 후속 작업에서 이 문서에 추가한다.

### 권한 경계

```text
Marker/Torso Observation Adapter
        -> ApproachMonitor
        -> APPROACH_READY event
        -> DeterministicExecutive
        -> VLA stop request and acknowledgement
        -> settle revalidation
        -> READY_STABLE
        -> Agent selects the next validated grasp skill
```

- `ApproachMonitor`는 관측과 판정만 수행하고 VLA 또는 로봇을 중단하지 않는다.
- deterministic coordinator만 VLA lifecycle adapter에 stop을 요청한다.
- Agent는 `READY_STABLE` 이후에만 다음 validated grasp skill을 선택한다.
- grasp, joint, trajectory 및 hardware command 권한은 이 모니터에 추가하지 않는다.

### 입력 요약

각 손목 marker observation은 camera ID, frame/sequence, capture timestamp, target/reference
ID, tracking state, normalized center error, scale error, rotation error, perspective error 및
quality flags를 포함한다. Torso observation은 timestamp, box visibility, premature box
displacement, scene occlusion 및 quality flags를 포함한다.

첫 버전 threshold는 synthetic test용 `DEMO_ONLY` 설정이다. 실제 허용 범위는 동일 박스와
동일 배치에서 수집한 reference 영상 및 반복 trial 분포로 별도 결정한다.

### 상태와 전환

```text
WAITING -> APPROACHING -> APPROACH_READY
        -> VLA_STOPPING -> READY_STABLE
```

- stale, 필수 입력 누락, 좌우 timestamp 비동기, marker 유실 또는 torso scene 가림은
  `UNKNOWN`이며 active dwell을 초기화한다.
- torso 관측에서 grasp 전 박스 이동이 검출되거나 VLA stop 뒤 양손 ready 조건이 깨지면
  `REAPPROACH_REQUIRED`다.
- 양손 reference-view 오차와 torso scene validity가 dwell 동안 유지될 때만
  `APPROACH_READY`를 한 번 발행한다.
- VLA stop acknowledgement 이후 settle window 동안 같은 조건이 유지될 때만
  `READY_STABLE`과 `transition_allowed=true`를 출력한다.
- `APPROACH_READY`만으로 grasp 성공을 주장하지 않는다. 실제 파지 성공은 후속 torso
  RGB-D lift/hold monitor가 별도로 판정한다.

### Agent-facing query

```text
get_approach_snapshot()
wait_for_approach_event(timeout_s)
get_approach_evidence(event_id)
```

모든 non-running 판정은 raw observation, threshold, dwell 및 VLA acknowledgement를 포함한
evidence를 남긴다. Agent 호출 지연은 VLA stop timing에 영향을 주지 않는다.

### 2026-09-05 synthetic 검증 근거

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q`: `103 passed`
- loopback dashboard에서 `approach_success`의 `READY_STABLE/ALLOWED` 확인
- `left_marker_loss`, `vla_stop_timeout`, `pose_lost_after_stop`에서 정확한 reason과
  `BLOCKED` 확인
- 기존 task `success` replay의 `DONE` 회귀 확인
- 브라우저 error/warning log 없음

위 결과는 synthetic observation과 simulated VLA lifecycle에만 적용된다.

## Stage-A orchestration skeleton

### 구현 상태

- 상태: `IMPLEMENTED_SYNTHETIC_ONLY`
- 고정 정상 경로:
  `OBSERVE -> VLA_APPROACH -> GRASP -> LIFT -> HOLD -> SETDOWN -> DONE`
- `PREPARE_HANDS`는 Agent가 명시적으로 요청할 때만 `OBSERVE` 앞에 삽입한다.
- 정상 전환은 deterministic executive가 담당한다.
- `FAILED`, `UNKNOWN`, `TIMEOUT`은 `RECOVERY_REQUIRED`에서 멈추며 Agent가
  `RETRY`, `REOBSERVE`, `SETDOWN`, `ABORT` 중 하나를 선택한다.
- `SAFETY_STOPPED`는 일반 복구 대기와 분리한다. 현재 safety adapter와 보호 동작은
  구현하지 않았으며 synthetic outcome 계약만 존재한다.

구현 파일은 `stage_a_contracts`, `stage_a_executive`, `stage_a_adapters`,
`stage_a_scenarios`다. `VLA_APPROACH`는 기존 `ApproachCoordinator`를 감싸고,
나머지 정상 성공 replay는 기존 `RuleBasedMonitor`의 observe/grasp/lift/hold/setdown
판정을 하나의 session으로 유지해 사용한다.

### Skill 문서와 adapter 관계

이 문서는 Skill의 기능, 입출력, 성공 조건 및 권한 경계에 대한 기준 계약이다. Markdown을
런타임에 해석해 실행하지 않는다. Executive에는 계약별 adapter를 명시적으로 등록한다.

```text
robot_agent_skill.md contract
        -> lifecycle/monitor adapter
        -> StageAExecutive
```

현재 손바닥 정렬·접근·회전 계산은 선택적 `PREPARE_HANDS` 자리에 연결할 대상이다.
현 skeleton에서는 `SimulatedSkillAdapter`만 사용하며 `igris_pyroki`를 직접 호출하지 않는다.
실제 연결 시에도 계산 후보를 robot command로 간주하지 않고 별도의 activation, ownership,
collision, joint-limit, tracking 및 watchdog gate를 유지한다.

### Agent-facing API

```text
start_stage_a(run_id, t_s, prepare_hands=False)
get_stage_a_snapshot()
wait_for_stage_a_event(timeout_s)
get_stage_a_evidence(event_id)
submit_recovery_decision(decision, t_s)
abort_stage_a(reason, t_s)
```

`stage_a_success`는 기존 approach/task monitor replay를 연결해 `DONE`까지 진행한다.
`stage_a_retry`는 `LIFT_STALLED`에서 멈춘 뒤 Agent `RETRY`를 기록하고 재개한다. 두 경로의
adapter actuation authority는 `NONE`이며 실제 관측, Skill transport, safety arbiter,
planner, controller 또는 robot hardware와 연결되지 않는다.

### 실행 중 approach observation ingress

`ObservationIngressAdapter`는 Stage-A가 `VLA_APPROACH`에 진입한 뒤 외부 producer가
`ApproachSample`을 한 프레임씩 전달하는 transport-agnostic 경계다.

```text
vision/manual producer
        -> ObservationIngressAdapter.push(ApproachSample)
        -> ApproachCoordinator
        -> StepResult
        -> StageAExecutive
```

- `start(run_id, t_s)` 이후에만 관측을 받는다.
- 입력 `run_id`는 현재 Stage-A run과 같아야 한다.
- `poll(t_s)`은 queue에서 한 관측을 꺼내 기존 `ApproachCoordinator`에 전달한다.
- 관측이 없더라도 demo timeout 전에는 `WAITING_FOR_APPROACH_OBSERVATION`으로 대기한다.
- 마지막 관측 또는 adapter 시작 이후 `input_timeout_s` 동안 새 관측이 없으면
  `UNKNOWN / APPROACH_OBSERVATION_TIMEOUT`을 반환한다.
- Executive는 이 `UNKNOWN`을 `RECOVERY_REQUIRED`로 변환하고 Agent 판단을 기다린다.
- `cancel()`은 pending observation을 비우며 robot command를 생성하지 않는다.

첫 구현의 `input_timeout_s=0.5`는 synthetic 검증용 `DEMO_ONLY` 값이다. 실제 카메라
주기, detector 지연 및 timestamp 분포를 측정하기 전에는 실기 threshold로 사용하지 않는다.
현재 lifecycle은 `SimulatedVlaAdapter`이고 실제 VLA stop transport는 연결되지 않았다.

검증 시나리오는 다음 두 개다.

```text
stage_a_ingress
stage_a_ingress_timeout
```

`stage_a_ingress`는 실행 시작 후 approach 관측 5개를 `PUSH_AND_TICK`으로 주입해
`GRASP`를 거쳐 `DONE`까지 진행한다. `stage_a_ingress_timeout`은 관측을 주입하지 않고
`VLA_APPROACH / RECOVERY_REQUIRED`에서 멈춘다. 두 시나리오 모두 synthetic이며
actuation authority는 `NONE`이다.
