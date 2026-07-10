# 검증 통과 궤적의 실기(rcv_worker) 재생 — 설계

날짜: 2026-07-10
상태: 승인 대기
선행 문서: [2026-07-09-umi-data-verification-design.md](2026-07-09-umi-data-verification-design.md)

## 1. 배경과 목표

umi_verifier는 UMI EE 궤적을 cuRobo IK로 q14 joint 궤적으로 변환하고 Isaac Sim physics replay로 검증한다(선행 문서). 본 설계는 **검증을 통과(PASS)한 q14 궤적을 실제 AI Worker 기체(rcv_worker)에서 그대로 재생**하는 경로를 추가한다.

핵심 전제 (분석으로 확인됨):

- 실기는 `assets/rcv_worker/rcv_worker.urdf` 기준으로 정의된다. 이 URDF는 ROBOTIS `ffw_bg2_follower.urdf.xacro`에서 autogenerate된 것으로, 구동 조인트 17개(lift 1 + head 2 + 양팔 14)가 ai_worker BG2 rev4 하드웨어 인터페이스(`number_of_joints: 17`)와 일치한다. 그리퍼 조인트는 URDF에서 fixed.
- sim과 실기는 **동일한 q14 웨이포인트(30Hz, rad, 타임스탬프)** 를 목표로 받는다. 다른 것은 추종 계층뿐이다: sim은 프레임당 타깃 유지 + PhysX PD drive, 실기는 JointTrajectoryController(JTC)의 cubic 보간(100Hz 샘플링) + 다이나믹셀 내장 PID. IK는 verifier에서 1회만 풀리고 로봇 쪽 재계산은 없다.
- 검증이 보장하는 속성(도달 가능·충돌 없음·속도 한계 내)은 궤적 자체의 속성이므로 실기에 그대로 이전된다. 밀리초 단위 추종 특성(게인, 마찰, 백래시)은 sim-to-real 갭으로 남으며, 실기 측 path_tolerance와 실행 리포트로 관리한다.

## 2. 확정 결정 사항

| 항목 | 결정 |
|---|---|
| 실행 모델 | **오프라인**: sim 검증 → PASS 궤적 파일 export → 실기 재생. 온라인 스트리밍은 범위 외 |
| 전송 방식 | **FollowJointTrajectory 액션 goal 1회 전송** (A안). 전체 궤적을 goal 하나에 담아 전송, 로봇 PC가 자체 실행. 토픽 스트리밍(B안)·MoveIt 경유(C안)는 배제 |
| 그리퍼 | **범위 제외**. URDF에서 fixed이며 IK/검증 대상 아님. 추후 단계에서 별도 추가 |
| 배포 토폴로지 | 명령은 개발 PC(ROS2 Humble 호스트), 구동은 로봇 탑재 PC(ai_worker Jazzy Docker). 같은 LAN + 같은 `ROS_DOMAIN_ID`, DDS로 통신. `trajectory_msgs`/`control_msgs`는 Humble↔Jazzy 간 메시지 정의 동일. 문제 시 개발 PC에도 Jazzy 컨테이너로 대체 실행 |
| 코드 배치 | 신규 bringup·replay 패키지 모두 **ai_worker 저장소 안**, 기존 ffw 패턴 준수. umi_verifier에는 export 기능만 최소 추가 |
| 테스트 제약 | **셀프 리뷰 단계에서 실기 제어 금지**. mock 하드웨어(`use_mock_hardware:=true`)로 우회 검증. 실기 절차는 체크리스트 문서로만 제공 |

## 3. 아키텍처

```
[개발 PC]                                          [로봇 PC (탑재)]
┌─────────────────────────────┐                   ┌──────────────────────────────┐
│ umi_verifier (기존, Isaac)   │                   │ ai_worker Jazzy Docker        │
│  verify_dataset → PASS 판정  │                   │                              │
│  ＋ ① trajectory export 추가 │                   │ ② rcv_worker bringup (신규)   │
│     └→ ep_XXX.traj.json     │                   │   controller_manager 100Hz    │
└──────────┬──────────────────┘                   │   arm_l/arm_r/head/lift JTC  │
           │ 파일                                  │   DynamixelHardware           │
┌──────────▼──────────────────┐    DDS (LAN,      │      │ /dev/follower USB      │
│ ③ replay 노드 (신규, rclpy)  │    같은            │      ▼                       │
│  JSON 로드 → preflight       │◄──DOMAIN_ID──────►│   다이나믹셀 17축              │
│  → setup pose → goal 전송    │   FollowJoint-    └──────────────────────────────┘
│  → /joint_states 기록·리포트  │   Trajectory
└─────────────────────────────┘
```

검증(Isaac/cuRobo)과 실행(ROS2)은 traj JSON 파일로만 연결된다. umi_verifier의 "ROS import 금지" 원칙은 유지된다.

## 4. 컴포넌트

### ① trajectory export — umi_verifier 최소 수정

- 위치: `umi_verifier/cli/verify_dataset.py`, verdict 산출 직후.
- config 추가: `report.export_trajectory: true|false`(기본 false), `report.export_dir`.
- PASS 에피소드만 저장. verdict가 PASS가 아니면 저장하지 않는다.
- `qd`는 replay feed-forward용으로 이미 계산되는 값(`(q_i − q_{i−1}) / (t_i − t_{i−1})`)을 그대로 기록.

파일 포맷 (`ep_XXX.traj.json`):

```json
{
  "schema": "rcv_worker_traj/v1",
  "episode": "ep_0003",
  "verdict": "PASS",
  "created": "2026-07-10T12:00:00+09:00",
  "joint_names": ["arm_l_joint1", "...", "arm_r_joint7"],
  "locked_joints": {"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0},
  "rate_hz": 30.0,
  "points": [{"t": 0.0, "q": [/*14*/], "qd": [/*14*/]}]
}
```

`joint_names`는 umi_verifier `types.py`의 `JOINT_ORDER`(arm_l_joint1~7, arm_r_joint1~7)와 동일해야 하며, export 시 assert로 강제한다.

### ② rcv_worker bringup — ai_worker 안 신규 variant (ffw_bg2_rev4 복제)

| 새 파일 | 베이스 | 비고 |
|---|---|---|
| `ffw_description/urdf/rcv_worker_follower/rcv_worker_follower.urdf.xacro` | `assets/rcv_worker/rcv_worker.urdf` | URDF를 패키지 안으로 복사하고 ros2_control xacro include를 추가하는 래퍼 |
| `ffw_description/ros2_control/rcv_worker_follower/rcv_worker_follower.ros2_control.xacro` | `ffw_bg2_rev4_follower` 동일 파일 | DynamixelHardware, 17축, dxl ID/레지스터 매핑 재사용. `use_mock_hardware`/`use_sim` 분기 유지 |
| `ffw_bringup/config/rcv_worker_follower/rcv_worker_follower_ai_hardware_controller.yaml` | `ffw_bg2_rev4_follower` 동일 파일 | `arm_l/arm_r/head/lift_controller`(모두 JTC, position cmd) + `joint_state_broadcaster`. **`constraints`(per-joint `trajectory` path tolerance, `goal` tolerance, `goal_time`) 추가** — bg2 원본에 없던 안전장치 |
| `ffw_bringup/launch/rcv_worker_follower_ai.launch.py` | `ffw_bg2_follower_ai.launch.py` | leader 텔레옵 토픽 remapping 제거(replay 전용). `use_mock_hardware`/`use_sim` 인자 유지 |

기구 일치 증명(자동화, 로봇 불필요): bg2_rev4 xacro를 전개한 URDF와 `rcv_worker.urdf`의 조인트 origin/axis/limit diff 스크립트를 두고, dxl 매핑 재사용의 근거 리포트를 남긴다. dxl ID/모델/방향의 실기 최종 확인은 §7 실기 체크리스트(T4)에서만 수행한다.

### ③ replay 패키지 — `rcv_worker_replay` (ai_worker 안 신규 ament_python)

의존성: `rclpy, trajectory_msgs, control_msgs, sensor_msgs`만. Humble 호스트에서 빌드·실행 가능해야 한다(ai_worker 다른 패키지에 의존하지 않음).

CLI: `replay_episode <traj.json> [--time-scale 1.0] [--setup-duration 5.0] [--dry-run] [--yes] [--force] [--report-dir DIR]`

실행 단계:

1. **Preflight** (모터 명령 0건 상태에서 전부 판정 — §5 표 참조)
2. **Setup**: 현재 `/joint_states` 읽기 → `lift_controller`(-0.5)·`head_controller`(0,0) 이동 → 양팔을 첫 웨이포인트로. 기존 `ffw_bringup/joint_trajectory_executor.py`의 quintic 100-point 패턴 재사용, 기본 5초. 완료 후 본 실행 전 오퍼레이터 확인 대기(`--yes`로 생략)
3. **Execute**: q14를 좌 7 / 우 7로 분할. `time_from_start = t × time_scale`, `velocities = qd ÷ time_scale`. path/goal tolerance를 goal에 포함해 `arm_l`·`arm_r` goal 동시 전송
4. **Monitor**: `/joint_states` 기록. 한쪽 팔 abort 시 반대쪽 goal 즉시 cancel. `/joint_states` 0.5초 이상 두절 시 전체 cancel. Ctrl+C → 전체 cancel(JTC가 현 위치 hold)
5. **Report**: 명령 vs 실제 per-joint 오차(max/RMS), 액션 결과, 종료 사유를 실행 리포트 JSON으로 저장. 종료 코드: 0=성공, 2=preflight 실패, 3=실행 중 abort, 4=사용자 중단

`--time-scale`은 1.0 이상만 허용(감속 전용). `--dry-run`은 goal 전송만 제외하고 전 단계 수행(preflight + goal 내용 출력).

## 5. 에러 처리 · 안전

3겹 구조: 동작 전 차단 → 동작 중 자동 중단 → 수동 개입.

**동작 전 (preflight)**

| 검사 | 실패 시 |
|---|---|
| 스키마/버전, verdict==PASS (`--force`로만 우회) | 즉시 종료 |
| `joint_names` 정확 일치: 앞 7개 = `arm_l_controller` 조인트 순서, 뒤 7개 = `arm_r_controller` 조인트 순서 | 즉시 종료 |
| 전 포인트 위치 한계(URDF limit) + 속도 한계(2.5 rad/s, time_scale 반영) 재검사 | 즉시 종료 |
| `/joint_states` 수신 + 액션 서버 4개 응답 (timeout 5s) | 즉시 종료 |
| 현재 자세 ↔ setup 목표 간 거리 출력 후 오퍼레이터 확인 | 사용자 중단 |

위치·속도 한계 테이블은 `rcv_worker.urdf`에서 추출해 replay 패키지 상수로 내장한다(패키지 독립성 유지).

**동작 중 (자동)**

- JTC `path_tolerance`: 추종 오차 초과 시 로봇 PC 쪽에서 자체 abort → 현 위치 hold. 네트워크 두절과 무관하게 작동
- 양팔 연동 중단: 한쪽 abort → 반대쪽 즉시 cancel
- `/joint_states` 워치독(0.5s), `goal_time` tolerance

**수동**

- Ctrl+C → goal 전부 cancel → 현 위치 hold(탈진 아님)
- 하드웨어 비상: 기존 `set_dxl_torque` 서비스로 토크 차단, 물리 E-stop은 기체 측 절차
- `disable_torque_at_init: true` 유지 → bringup 직후 자발적 움직임 없음

## 6. 테스트 전략 (실기 제어 금지 제약 하)

T1~T3은 구현·셀프리뷰 단계에서 수행, T4는 문서로만 제공.

- **T1. 유닛 (pytest, ROS 불필요)**: export 라운드트립·PASS-only·qd 일치성; preflight 각 검증기(한계 초과/조인트명 불일치/FAIL verdict 거부); goal 빌더(좌우 분할·time_scale·tolerance); quintic setup 궤적.
- **T2. mock 통합 (개발 PC 완결, 모터 없음)**: Jazzy Docker에서 `rcv_worker_follower_ai.launch.py use_mock_hardware:=true`(mock_components/GenericSystem이 하드웨어 대역) ↔ Humble 호스트에서 `replay_episode` 합성 에피소드 실행. 검증: cross-distro DDS discovery 실증, preflight 통과, setup→execute 시퀀스, `/joint_states` 기록의 명령 궤적 일치, 고의 tolerance 0으로 abort·연동 cancel 동작, 리포트 생성. **한계**: mock은 명령을 그대로 상태로 에코하므로 배선(토픽/액션/타이밍/분할) 검증이며 동역학 검증이 아니다. 동역학은 Isaac에서 기검증, 실기 추종 특성은 T4에서만 확인된다.
- **T3. dry-run + 기구 일치 증명 (자동화)**: 실제 traj 파일 `--dry-run` 전체 통과; bg2_rev4 전개 URDF vs `rcv_worker.urdf` 조인트 diff 리포트.
- **T4. 실기 체크리스트 (사용자 입회 실행용 문서)**: ① 로봇 PC bringup + dxl ping/ID 확인 → ② `--dry-run` → ③ setup pose만(`--time-scale 2.0`) → ④ 짧은 에피소드 절반 속도 재생 → ⑤ 정상 확인 후 1.0 재생. 각 단계 E-stop 대기 상태 명시.

## 7. 리스크와 미해결 항목

| 리스크 | 완화 |
|---|---|
| 실기 dxl 매핑(ID/모델/방향/오프셋)이 bg2_rev4 설정과 다를 가능성 | T3 기구 diff로 URDF 계층 일치를 증명하되, 레지스터 계층은 T4 ①(dxl ping/ID 확인)에서 최종 검증. 불일치 발견 시 ros2_control xacro만 수정하면 됨 |
| Humble↔Jazzy cross-distro DDS 비공식 지원 | T2에서 실증. 실패 시 개발 PC에 Jazzy 컨테이너를 띄워 replay 노드만 그 안에서 실행(코드 변경 없음) |
| 실기 추종 오차(게인/마찰/백래시) | path_tolerance 자동 abort + 실행 리포트(명령 vs 실제 오차)로 정량화. 첫 실행은 `--time-scale 2.0` |
| lift=-0.5 고정값이 실기 데이터 수집 환경과 다를 가능성 | traj 파일의 `locked_joints`를 setup 단계에서 그대로 사용 — sim과 동일 조건 보장. 값 자체가 틀렸다면 verifier config에서 수정 후 재검증 |

범위 외(추후): 그리퍼 구동, 온라인 스트리밍(B안), MoveIt 통합, `cyclo_control` 연동.
