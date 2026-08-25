# IGRIS-C Controller (`igris_c_controller`) 역할 정리

작성일: 2026-08-22

## 이 문서의 근거와 한계

`igris_c_controller`는 이 워크스페이스에 **바이너리 배포본으로만** 존재합니다.
구현 `.cpp`는 하나도 없고(유일하게 발견된 cpp는 CMake의 컴파일러 감지용 probe 파일),
실행파일·`.so`·헤더·런치 스크립트·설정·모델 자산만 있습니다.

따라서 이 문서는 다음에서 역추론한 것입니다:

- 설치된 헤더 (`igris_c_lib`, `igris_c_shm`, `igris_c_bridge`, `igris_c_mujoco`)
- 런치 스크립트 (`real.launch.py`, `simulation.launch.py`)
- 설정 (`igris_c_controller/share/igris_c_controller/configs/params.yaml`)
- 모델·모션 자산 (`nn_model/onnx/`, `motions/`)

**확인된 것과 추론한 것을 부록 A/B에 분리해 두었습니다. 추론 부분은 그대로 믿지 마십시오.**

경로는 별도 표기가 없으면 `igris/ws/ws/install/` 기준입니다.

---

## 0. 시스템 안에서의 위치

```
[오퍼레이터 측]                      [로봇 온보드 PC (Jetson/NUC)]

PICO → GMR → Redis → redis_to_ros2_bridge.py
  ↓ /gmr/teleop/retarget_frame
igris_c_gmt_public  (정책 추론, 50 Hz)
  ↓
  ══ DDS rt/lowcmd ═══ 유일한 네트워크 경계 ═══▶  igris_c_bridge (bridge_real/bridge_sim)
                                                    ↓ 공유메모리 (SPSC)
                                                 igris_c_controller (real / sim)   ← 이 문서
                                                    ↓ 공유메모리
                                                 igris_c_can  또는  igris_c_mujoco
                                                    ↓ CAN / MuJoCo physics
                                                 모터 드라이버 → 토크
```

bridge ↔ controller ↔ can/mujoco는 **POSIX 공유메모리**로 붙어 있습니다.
공유메모리는 네트워크를 건널 수 없으므로 이 셋은 물리적으로 같은 머신입니다.

---

## 1. `real`과 `sim`은 같은 컨트롤러의 두 빌드

로직은 동일하고, 붙는 하드웨어 추상화만 다릅니다.

| | `real` | `sim` |
|---|---|---|
| 액추에이터/센서 | `igris_c_can_control_node` (실 CAN, 실 IMU) | `igris_c_mujoco` + `igris_c_can_dummy_node` |
| 브리지 | `bridge_real` | `bridge_sim` (`simulation: True`) |
| RobotState의 environment | `ROBOT_ENV_REAL` | `ROBOT_ENV_SIM` |
| 게인 세트 | `kp_real` / `kd_real` 계열 | `kp_sim` / `kd_sim` 계열 |

두 런치(`real.launch.py`, `simulation.launch.py`)는 `shm_zero_node`로 모든 공유메모리
세그먼트를 0으로 밀고 시작하며, 이게 rc=0으로 끝나야 나머지 노드가 뜹니다.

DDS 토픽 이름·네임스페이스·도메인은 양쪽이 동일합니다.
그래서 **`igris_c_gmt_public`은 sim/real 전환 시 재빌드도 설정 변경도 필요 없습니다.**

---

## 2. 로봇 상태 머신

`igris_c_lib/include/igris_c_lib/common/robotControlState.h`

```
NOT_READY → IDLE → STOP
          ├ LOW                             ← igris_c_gmt_public이 들어가는 모드
          ├ HIGH_MOTION_ACTIVE / STANDBY
          ├ WALK_LOW
          ├ WALK_HIGH_MOTION_ACTIVE / STANDBY
          └ WHOLE_BODY_CONTROL
```

전이는 DDS `rt/service/control_mode/request`로 요청합니다.
명령 어휘는 `igris_c_bridge/include/igris_c_bridge/schema/control_mode_mapping.hpp`:

```
MOTION_PRESET, MOTION_PRESET_CYCLIC_TOGGLE, JOINT_POSITION_HOLD, MOTION_STOP,
WALKMODE_ON, LOW_LEVEL_JOINT_CONTROL, LOW_LEVEL_WALKMODE_ON,
HIGH_LEVEL_WALKMODE_ON, HIGH_LEVEL_JOINT_CONTROL, CUSTOM_MODE_1..10
```

`igris_c_gmt_public/src/tools/gmr_control_mode_dds_bridge.cpp`의 PICO 매핑:

| PICO 입력 | 발행하는 명령 |
|---|---|
| B 버튼 | `LOW_LEVEL_JOINT_CONTROL` |
| 오른쪽 스틱 버튼 | `JOINT_POSITION_HOLD` |
| 왼쪽 스틱 버튼 | `MOTION_PRESET` + `preset_id="HOME"` |

---

## 3. 모드별 제어기 — 컨트롤러 자체의 능력

**핵심: LOW 모드는 컨트롤러의 여러 모드 중 하나일 뿐이다.**
컨트롤러는 원래 외부 정책 없이 혼자 로봇을 다 돌릴 수 있습니다.

| 모드 | 컨트롤러가 하는 일 | 자산 |
|---|---|---|
| `MOTION_PRESET` | 사전 녹화 모션 재생 | `motions/*.json` 25개 — `HOME`, `WALK_STANDBY`, `BALANCE`, `HI_WAVE`, `SALUTE`, `HAND_SHAKE`, `DAB`, `HEAD_NOD`, `GRAND_JETE`, `PLIE`, `REVERENCE` 등 |
| `WALKMODE` | **자체 RL 보행 정책** 실행 | `nn_model/onnx/` — `walkv1_20251224`, `walkv2_20260323` (actor.onnx + normalizer.onnx), `walkv3_20260609`, `walkv4_20260512`, `walkv5_20260615` (policy.onnx 단일) |
| `WHOLE_BODY_CONTROL` | QP 기반 전신 제어 | `igris_c_lib/wholebody_function.h`, `qp.h` — task-space 토크, 접촉력 재분배, ZMP, qpOASES |
| `JOINT_POSITION_HOLD` | 현재 관절각 고정 | — |
| **`LOW`** | **외부 LowCmd를 받아 통과** | ← `igris_c_gmt_public` |

WBC 헤더는 `tocabi_lib/robot_data.h`를 include하고 `using namespace TOCABI`를 씁니다.
서울대 DYROS의 TOCABI 계열 코드 베이스입니다. 주요 함수:

```
GravityCompensationTorque, TaskControlTorqueQP, ContactTorqueQP,
ContactForceRedistributionTorque(Walking), GetZMPpos_from_ContactForce,
ForceRedistributionTwoContactMod2
```

> 보행은 원래 컨트롤러가 자기 정책으로 합니다.
> `igris_c_gmt_public`은 그걸 우회해 GMT 정책으로 전신을 직접 모는 모드입니다.

---

## 4. 관절공간 ↔ 모터공간 변환 (`JointManager`)

`igris_c_lib/include/igris_c_lib/kinematics/JointManager.h`

IGRIS-C는 31 DoF 중 **5개 그룹이 4절링크 병렬 기구**입니다.
따라서 관절각 ≠ 모터각이고, 이 변환이 컨트롤러의 핵심 기능 중 하나입니다.

병렬 그룹 (`link.h:344-350`, `shm/command.h:101` 주석 — 두 출처 일치):

```
WAIST(0), LEFT_ANKLE(1), RIGHT_ANKLE(2), LEFT_WRIST(3), RIGHT_WRIST(4)
```

### 주요 API

```cpp
// 상태 방향: 모터각 → 관절각 (4절링크 FK)
int motor2Joint(const motorStatusData_st &from, jointStatusData_st &to);          // :45
int motor2Joint(const motorStatusData_st &from, RobotCommand &to);                // :43

// 명령 방향: 관절 명령 → 모터 명령 (4절링크 IK + 안전 + 게인 매핑)
int jointCommand2Motor(const motorStatusData_st &motor_status,                    // :82-89
                       const RobotCommand &from,
                       motorCommandData_st &to,
                       parallel_kinematic_modes,           // MOTOR_SPACE | JOINT_SPACE
                       parallel_ik_solver_modes,           // GLOBAL | LOCAL
                       parallel_safety_modes,              // CLIP | SATURATE
                       parallel_soft_safeset_modes,        // SOFT | HARD
                       parallel_pd_gain_mapping_enabled,   // bool[5]
                       parallel_ff_torque_compensation_enabled);  // bool[5]

// private: 관절 게인 → 모터 게인 변환 (위 플래그가 게이트)
void Joint2MotorGains(parallel_kinematic_modes,                                   // :106
                      parallel_pd_gain_mapping_enabled,
                      desired_joint_kp, desired_joint_kd,
                      desired_motor_kp, desired_motor_kd);
```

`parallel_ff_torque_compensation_enabled`는 4개 오버로드 중 `:73`, `:89` 두 개에만 있습니다.

### 모드 enum (`link.h:340-343`)

```cpp
enum class ParallelLinkCommandMode  { MOTOR_SPACE, JOINT_SPACE };
enum class ParallelLinkIKSolverMode { GLOBAL, LOCAL };
enum class ParallelLinkSafetyMode   { CLIP, SATURATE };
enum class ParallelLinkSoftSafeSetMode : bool { SOFT = true, HARD = false };
```

### 기구학 자산 (`JointManager.h`)

```
:92,118   std::array<Parallel4BarLink, 5> parallel_fourbar_links_
:97       wrist_fourbar_inverse_kinematics(input_angle, *output_angle, side)
:99       wrist_fourbar_forward_kinematics(..., double *vel_ratio, double *torque_ratio)
:125      std::array<Eigen::Matrix2d, 5> parallel_link_zero_pose_constant_jacobians_
:120-123  {left,right}_wrist_zero_pose_{velocity,torque}_ratios_
:130-133  {left,right}_wrist_forward_{velocity,torque}_ratios_
```

즉 위치 변환만 하는 게 아니라 **야코비안 기반 속도비·토크비**까지 처리합니다.
(단, 명시적 `vel_ratio`/`torque_ratio` 출력 인자와 멤버는 헤더상 **손목 전용**입니다.
발목·허리는 `parallel_link_zero_pose_constant_jacobians_`가 담당하는 것으로 보입니다.)

### 헤더에 박힌 기본값

```
:166-169   parallel_kinematic_modes_          = { JOINT_SPACE ×5 }
:171-173   parallel_pd_gain_mapping_enabled_  = { false ×5 }
:162-164   parallel_soft_safeset_modes_       = { HARD ×5 }
```

`link.h:353-354`:
```cpp
static constexpr double kPlaHardSafeSetCoef = 0.95;
static constexpr double kPlaSoftSafeSetCoef = 0.8;
```

---

## 5. 안전 계층

`igris_c_controller/share/igris_c_controller/configs/params.yaml`에
**관절공간과 모터공간 양쪽으로** 리밋이 정의돼 있습니다:

```
position_max / position_min                (:8  / :17)
velocity_max / velocity_min                (:28 / :37)
torque_max   / torque_min                  (:64 / :74)
motor_position_max / motor_position_min    (:86 / :95)
motor_velocity_max / motor_velocity_min    (:106 / :115)
motor_torque_max   / motor_torque_min      (:125 / :135)
```

그 외:

- `configs/safe_set_polygons/` — 2D 폴리곤으로 **병렬 관절 쌍의 조합**을 제한
  (ankle pitch·roll 동시 조합처럼 개별 리밋으로는 못 잡는 것). `igris_c_lib/kinematics/safe_set.h`의
  `SafeSet2D`, `SafeSetManager`가 소비.
- 모터 에러 발생 시 런타임 토크 억제 + 브리지 커맨드 경로의 낮은 토르소-kp 억제
  (`params.yaml:322-333` 주석에 명시된 3중 게이트).
- IMU 유효성 감시 — `igris_c_shm/shm/state.h`의 `flags` 비트필드
  (`dataValid`, `accValid`, `gyroValid`, `rpyValid`, `quatValid`, `serialConnected`,
  `frameSync`, `dataFresh` + invalid 카운터).

---

## 6. 중력보상

`params.yaml:335` `gravity_comp_gain` (31개, 시스템 관절 순서):

```
waist(3개)      : 1.0
다리(12개)      : 0.0        ← 의도적으로 0
팔·손목(14개)   : 1.0
목(2개)         : 1.0
```

`params.yaml:344` `gravity_comp_offset`는 전부 0.0.

RBDL 중력 토크를 관절별로 스케일해 더합니다.
`params.yaml:322-328` 주석에 따르면 토크 경로에 3중 게이트가 있습니다:
(1) `robot.yaml`의 모듈 enable 플래그, (2) 여기 per-joint gain/offset,
(3) 런타임 모터 에러 억제 + 낮은 토르소-kp 억제.

> **LOW 모드에서도 적용됩니다.** 정책의 PD 토크만으로 상체를 드는 게 아닙니다.

---

## 7. LOW 모드 한 사이클에서 일어나는 일

```
1. motor2Joint()          모터 상태 → 관절 상태 (병렬링크 FK)  →  rt/lowstate 발행 (300 Hz)
2. bridge SHM에서 LowCmd 수신
   → RobotCommand { kinematicModes[5], q, qDot, torque, kp, kd }  (관절공간)
3. jointCommand2Motor()   PJS 역기구학 + safe-set 클램프 + 게인/토크비 매핑
4. + 중력보상 토크
5. 상태 머신 / 안전 게이트 통과
6. motorCommandData_st  →  SHM  →  CAN (또는 MuJoCo)
```

`motorCommandData_st` (`igris_c_shm/shm/command.h:39`)가 나르는 것:

```cpp
uint32_t control_mode[31];   // IDLE / POSITION_CONTROL / CURRENT_CONTROL /
                             // TORQUE_CONTROL / HYBRID_CONTROL / POSITION_CURRENT_CONTROL
double target_position[31];
double target_torque[31];
double target_current[31];
double target_speed[31];
double target_kp[31];
double target_kd[31];
```

최종적으로 CAN 계층
(`igris_c_can/motor/protocol_packet_v4.h:217`)에서:

```cpp
motionModeControlCommand(uint16_t id, float kp, float kd, float pos, float speed, float feedforward)
```

MIT 임피던스 모드입니다. **실제 토크는 모터 드라이버 펌웨어가 자기 내부 루프에서 계산합니다:**

```
τ = kp·(q_des − q) + kd·(dq_des − q̇) + τ_ff
```

`igris_c_gmt_public`은 `dq_des = 0`, `τ_ff = 0`을 보내므로 `τ = kp·(q_des − q) − kd·q̇`.
즉 위치 제어가 아니라 **임피던스(가상 스프링-댐퍼) 제어**입니다.

시뮬레이션에서는 이 마지막 단계를 `igris_c_mujoco`가 대신합니다
(`igris_c_mujoco/ros_controller.h` — physics 2100 Hz, `MUJOCO_DATA_DECIMATION 7` → 300 Hz publish,
`MUJOCO_COMMAND_DELAY 10` 스텝 ≈ 4.76 ms 지연 모델링).

---

## 8. 헷갈리기 쉬운 구분: 게인이 어디서 오는가

`params.yaml`의 게인 테이블은 **컨트롤러 자체 모드용**입니다:

```
kp_sim / kd_sim                     (:146 / :155)
kp_sim_stiff / kd_sim_stiff         (:164 / :173)
kp_sim_soft / kd_sim_soft           (:182 / :191)
kp_rl_sim / kd_rl_sim               (:200 / :206)
kp_rl_wm2 / kd_rl_wm2               (:212 / :221)
kp_rl_wm3 / kd_rl_wm3               (:230 / :243)
kp_rl_wm5 / kd_rl_wm5               (:256 / :265)
kp_real / kd_real                   (:274 / :282)
kp_stiff_real / kd_stiff_real       (:290 / :298)
kp_soft_real / kd_soft_real         (:306 / :314)
```

**LOW 모드에서는 kp/kd가 LowCmd에 실려 오므로
`igris_c_gmt_public/config/action.yaml`의 값이 쓰입니다.**
두 테이블을 혼동하면 안 됩니다.

---

## 9. 요약

`igris_c_controller`는 단순한 명령 중계기가 아니라 **로봇의 본체 제어기**입니다.
자체 보행 RL 정책, 모션 라이브러리, QP 전신 제어기, 상태 머신, 안전 계층,
병렬링크 기구학을 모두 갖고 있습니다.

`igris_c_gmt_public`이 쓰는 LOW 모드는 그중 "명령 생성만 외부에 위임하는" 모드입니다.
위임되지 않는 것:

- 병렬링크 관절↔모터 변환
- 관절/모터 리밋, safe-set 폴리곤
- 중력보상
- 상태 머신, 모터 에러 시 토크 억제
- 300 Hz 실시간 루프 유지

즉 **`igris_c_gmt_public`이 모터를 직접 때리는 게 아닙니다.**
LOW 모드여도 위 계층을 전부 통과합니다.
정책이 하드 리밋을 넘긴 목표를 보내도 컨트롤러가 한 번 더 막습니다.

---

## 부록 A. 확인된 출처 (파일:라인)

경로 기준: `igris/ws/ws/install/`

| 주장 | 출처 |
|---|---|
| 상태 머신 10개 상태 | `igris_c_lib/.../common/robotControlState.h:10-21` |
| 명령 어휘 (BridgeCommandType) | `igris_c_bridge/.../schema/control_mode_mapping.hpp:32-51` |
| PICO 버튼 → 명령 매핑 | `igris_c_gmt_public/src/tools/gmr_control_mode_dds_bridge.cpp:100-128` |
| 병렬 그룹 5개 이름 | `igris_c_shm/.../shm/command.h:101` (주석), `igris_c_lib/.../kinematics/link.h:344-350` |
| 병렬 모드 enum 4종 | `igris_c_lib/.../kinematics/link.h:340-343` |
| safe-set 계수 0.95 / 0.8 | `igris_c_lib/.../kinematics/link.h:353-354` |
| JointManager API 시그니처 | `igris_c_lib/.../kinematics/JointManager.h:43,45,59-89,106` |
| 4절링크 / 야코비안 / 속도·토크비 멤버 | `igris_c_lib/.../kinematics/JointManager.h:92,97,99,118,120-133` |
| 헤더 기본값 (JOINT_SPACE, gain_mapping=false, HARD) | `igris_c_lib/.../kinematics/JointManager.h:161-173` |
| 리밋 테이블 (관절/모터 양쪽) | `igris_c_controller/share/.../configs/params.yaml:8-143` |
| 게인 테이블 10종 | `igris_c_controller/share/.../configs/params.yaml:146-320` |
| 중력보상 gain/offset + 3중 게이트 주석 | `igris_c_controller/share/.../configs/params.yaml:322-351` |
| 보행 정책 모델 5종 | `igris_c_controller/share/.../nn_model/onnx/` |
| 모션 프리셋 25종 | `igris_c_controller/share/.../motions/*.json` |
| WBC 함수 목록, TOCABI 계보 | `igris_c_lib/.../wholebody_function.h:1-60`, `qp.h` |
| real/sim 런치 구성 차이 | `igris_c_controller/share/.../launch/{real,simulation}.launch.py` |
| ROBOT_ENV_SIM/REAL 구분 | `igris_c_bridge/.../bridge_main.hpp:28-31` (주석) |
| `motorCommandData_st` 필드 | `igris_c_shm/.../shm/command.h:39-53` |
| CAN MIT 모드 시그니처 | `igris_c_can/.../motor/protocol_packet_v4.h:217-218` |
| MuJoCo 레이트/지연 상수 | `igris_c_mujoco/.../ros_controller.h` (`MUJOCO_DATA_DECIMATION`, `MUJOCO_COMMAND_DELAY`) |
| IMU 유효성 플래그 | `igris_c_shm/.../shm/state.h` (`struct flags`) |

---

## 부록 B. 확인하지 못한 것 / 추론

### B-1. `LowCmd`의 `MS`/`PJS`가 `ParallelLinkCommandMode`로 어떻게 매핑되는가

타입이 **세 개**이고, 셋째로 가는 변환 코드는 `.so` 안입니다.

```
igris_c_sdk_public/.../igris_c_msgs.hpp:22   enum class KinematicMode { MS, PJS }
igris_c_shm/.../shm/command.h:92-95          enum class KinematicMode : uint32_t { MS=0, PJS=1 }
igris_c_lib/.../kinematics/link.h:340        enum class ParallelLinkCommandMode { MOTOR_SPACE, JOINT_SPACE }
```

앞의 둘이 같은 의미인 건 확실합니다(이름·값 동일).
셋째와의 대응(`MS→MOTOR_SPACE`, `PJS→JOINT_SPACE`)은 **이름과 서수(0/1)가 일치한다는
근거만의 추론**입니다. 헤더 어디에도 이 대응을 명시한 곳이 없습니다
(`link.h`에는 "PJS"라는 문자열 자체가 없음).

### B-2. `igris_c_gmt_public` 커밋 `b47f188`("unmapped gain")의 원인

확인된 사실은 두 개뿐입니다:

1. 이 커밋이 바꾼 게 정확히 병렬 6관절(WR, WP, LAP, RAP, LAR, RAR) 게인뿐
   (660.6/230.6/93.4/77.6 → 100/100/55/55). `git show b47f188` 확인.
2. `parallel_pd_gain_mapping_enabled_` **헤더 기본값**이 `{false×5}`.

**이 둘을 잇는 인과는 확인되지 않았습니다.**
컨트롤러가 런타임에 이 배열을 어떻게 세팅하는지 모르며(헤더 기본값이 곧 실사용값이라는
보장 없음), 게인 변경 이유가 단순 실기 튜닝 결과일 수도 있습니다.
커밋 메시지의 "unmapped"가 이 플래그를 가리킨다는 것도 해석입니다.

확정하려면:

```bash
# 1) 심볼/문자열에 설정 키가 노출돼 있는지
strings ws/ws/install/igris_c_controller/lib/igris_c_controller/real | grep -i "gain_mapping\|pd_gain"
nm -DC ws/ws/install/igris_c_lib/lib/*.so | grep -i "Joint2MotorGains\|gain"

# 2) 실측 — sim에서 병렬 관절 게인만 2배로 올리고 스텝 응답 비교.
#    야코비안 매핑이 켜져 있으면 응답 변화가 게인 비율과 선형으로 맞지 않음.
```

### B-3. 각 모드의 실제 제어 루프 구현

3장의 모드별 동작은 **자산(모델·모션 파일)과 설정, 명령 어휘에서 역추론**한 것입니다.
`WALKMODE`가 언제 어떤 walkvN을 로드하는지, `WHOLE_BODY_CONTROL`의 태스크 구성이 무엇인지,
LOW 모드 루프의 정확한 순서는 확인하지 못했습니다.
7장의 사이클 순서도 합리적 추론이지 코드 확인이 아닙니다.

### B-4. `robot.yaml`

`simulation.launch.py` / `real.launch.py`가 요구하는 최상위 설정 파일
(`/robros/configs/robot.yaml`, 개발용 `<repo>/configs/robot/dev_robot.yaml`)이
이 워크스페이스에 없습니다. 모듈 enable 플래그(중력보상 등), MuJoCo 모델 선택,
네트워크 설정이 여기서 결정되므로, 이 문서의 여러 "옵션" 항목은 실제로 켜져 있는지
확인할 수 없습니다.

---

## 부록 C. 2026-08-24 실측 추가 — URDF 관련 컨트롤러 제약

RCV 핸드 URDF 통합 작업(로컬 MuJoCo 시뮬, `sim_local/`)에서 실측으로 확인:

### C-1. 링크 수/구조 민감성

컨트롤러가 정상 동작하는 URDF 구조는 launch가 생성하는 xacro 산출물
(`xacro igris_c_v2.urdf.xacro base_type:=pelvis parallel:=false end_effector:=none`,
33링크) **뿐이다**. 여기에 링크를 **2개만 추가해도**(리포의 정적 `igris_c_v2.urdf`,
hand_dummy 포함 35링크) HIGH_LEVEL 모드의 HOME 자세 유지가 무너져 기립하지 못한다.
143링크 모델에서는 로봇이 능동 토크로 뒤로 ~1 m 튕겨나간다.
TOCABI 계열 고정 크기 링크 배열의 오버플로로 추정되나 바이너리라 미확인.

→ 컨트롤러 URDF는 33링크 구조를 유지하고 **관성값만** 수정해야 한다.
   (`igris_c_rcv_hand_ctrl.urdf`가 이 방식)

### C-2. 손목 질량 임계

`wrist_connector` 합성 질량에 따라 LOW 모드(LowCmd 수신 중) 컨트롤 스레드가 갈린다:

| 손 질량 | LOW 모드 control 스레드 |
|---|---|
| 0.15 / 0.3 kg | 300 Hz 정상 |
| 0.6 kg | **5~7 Hz로 저하** (사이클 ~200 ms) |

- 중력보상 모듈 OFF 시 0.6 kg에서도 300 Hz → 중력보상 경로의 질량 의존 로직이 원인.
- 저하 상태에서도 로봇 기립·정책 50 Hz는 정상 (LowCmd 전달은 update 스레드 담당,
  6분+ 연속 검증). 단 실기에서는 이 스레드가 안전 감시를 겸하므로 주의.
- 임계는 0.3~0.6 kg 사이. 상세: `sim_local/README.md` "RCV Hand URDF" 섹션.
