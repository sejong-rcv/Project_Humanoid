# IGRIS-C SDK 구조도 — ControlMode 문서와 sim_local·SDK 분석의 결합

작성일: 2026-08-26
근거: Robros 개발자센터 v2.1.x [ControlMode](https://www.robros.co.kr/ko/developers/v2.1.x/6111de84-6936-4ca9-9f80-4a99b6fdc80a/ControlMode) (Last Updated 2026-07-10),
`igris_c_sdk_public/` (v2.1.0), `ws/install/` 온보드 바이너리 트리의 헤더·문자열, `sim_local/` 실측, `igris_c_gmt_public/` 소스.
자매 문서: [`igris_c_controller_role.md`](igris_c_controller_role.md)(컨트롤러 내부), [`teleop_full_pipeline.md`](teleop_full_pipeline.md)(텔레옵 전 구간).

---

## 0. 한 장 요약

```
 [사용자 프로세스]            ‖ DDS 와이어 ‖        [로봇 온보드 PC — 같은 머신]
                              ‖ igris_c_<id>/… ‖
 SDK 클라이언트               ‖                ‖   igris_c_bridge          POSIX SHM            igris_c_controller       액추에이터
 ┌──────────────────┐         ‖                ‖  ┌──────────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────┐
 │ ChannelFactory   │ rt/lowcmd ───────────────▶ │ DdsManager   │──▶│ /igris_c_control │──▶│ RobotControlMode │──▶│ igris_c_can  │
 │ Publisher<T>     │ rt/service/*/request ────▶ │ Ros2Manager  │   │   _shm (SPSC)    │   │  LOW_LEVEL_MODE  │   │  (CAN, MIT)  │
 │ Subscriber<T>    │ ◀─── rt/lowstate 300 Hz ── │ TcpServer    │◀──│ /igris_c_robot_  │◀──│  HIGH_LEVEL_MODE │   │      or      │
 │ IgrisC_Client    │ ◀─── rt/robotstate ─────── │  ↓ 공통 어휘  │   │   state_spmc     │   │  JOINT_HOLD_MODE │◀──│ igris_c_     │
 │                  │ ◀─── rt/service/*/response │ BridgeCommand│   │ /igris_c_can_spmc│   │  …               │   │  mujoco      │
 └──────────────────┘         ‖                ‖  │  Type (0~18) │   │  or /mujoco_shm  │   │ 3 스레드 FIFO    │   │  2100 Hz     │
                              ‖                ‖  └──────────────┘   └──────────────────┘   └──────────────────┘   └──────────────┘
```

- **SDK 의 역할은 DDS 경계를 건너는 것 하나**다. 토픽·서비스 전부가 `igris_c_<robot_id>/rt/…` 아래로 해석되고, 브리지가 이를 SHM 으로 옮기면 그 뒤는 컨트롤러 소관.
- 제어 모드 명령은 **세 계층에서 같은 숫자(0~18)** 를 쓴다: IDL `ControlModeCommandType` = ROS 2 `.srv` 상수 = SHM `BridgeCommandType`. 컨트롤러가 이를 내부 `RobotControlMode` 로 바꾸고, 결과 상태를 `rt/robotstate`(`RobotControlState`, 10종) 로 되돌려 준다.
- sim_local 은 이 구조를 그대로 컨테이너에 띄운 것이다. 바뀌는 것은 `bridge_sim` + `igris_c_mujoco` 뿐이고, 사용자 측 코드(`igris_c_gmt_public`, `igris_ctl`)는 실기와 동일하다.

---

## 1. 배포물 레이아웃 — 런타임 3종, 타입 1벌

| 트리 | 내용 | 우리 환경에서의 상태 |
|---|---|---|
| `cyclonedds/` | 네이티브 C++ SDK. `include/igris_c_sdk/*.hpp` + `lib/libigris_c_sdk.a` + 번들 Cyclone DDS 0.10.5. 예제 9종 (`cyclonedds_service`, `_low_level_control`, `_gui_client`, …) | 컨테이너(`igris-sim`, Ubuntu 24.04)에서 `igris_ctl`·`igris_c_gmt_public` 이 이걸로 링크 |
| `dist/igris_c_sdk-2.1.0-py3-none-any.whl` | pybind 바인딩 `igris_c_sdk_py.cpython-312-x86_64-linux-gnu.so` — **py3.12 전용** | 호스트 pixi env 는 py3.11 → 사용 불가. 호스트에서 필요하면 `ros2/` 패키지를 빌드([[igris-c-sdk-host-ws]]) |
| `ros2/src/igris_c_sdk_public/` | ament 패키지 `igris_c_sdk` (msg 11 + srv 5 + 예제 노드 6). 패키지명은 **DDS 타입 해시가 브리지와 같아야 해서 고정** | 호스트 pixi env 에서 colcon 빌드 완료(0821). 실기 구독은 `--qos-reliability best_effort` 필수 |
| `cyclonedds.xml` | NIC 고정 샘플(`eth0`). `CYCLONEDDS_URI` 로 지정 | sim_local 은 `cyclonedds_local.xml`(autodetermine) 로 대체 |

세 트리는 **같은 IDL 모듈 `igris_c::msg::dds`** 를 공유한다(`igris_c_msgs.hpp` 는 IDL→C++ 생성물, `.msg/.srv` 는 같은 필드의 ROS 2 표현).

### 연결 매개변수 2개

| | 결정 주체 | sim_local | 랩 실기 |
|---|---|---|---|
| DDS domain | `ChannelFactory::Init(domain_id, …)` = `ROS_DOMAIN_ID` | 0 | 0 |
| 네임스페이스 `igris_c_<suffix>` | 로봇 `robot.yaml` `network.cyclonedds.namespace.user_suffix` | `igris_c_001` | `igris_c_IG17` |

`ChannelFactory::resolve()` 는 앞의 `/` 를 떼고 네임스페이스를 붙인다 — `"/rt/lowcmd"` 로 격리를 우회할 수 없다.

---

## 2. 클라이언트 API 계층

```
igris_c_sdk::ChannelFactory   (싱글턴, DomainParticipant + 네임스페이스)
   ├─ Publisher<T>  / Subscriber<T>          ← 스트림: rt/lowcmd, rt/lowstate, rt/robotstate, rt/bmsstate, rt/cmd_vel, rt/handcmd, rt/handstate
   └─ IgrisC_Client                          ← 서비스 5종을 request Publisher + response Subscriber 쌍으로 감싼 것
         InitBms / SetTorque / InitHand / SendControlModeCommand / SendMujocoSimCmd
         (request_id 로 매칭, std::promise/future, timeout_ms 기본 5000)
QosProfile::Default() ≈ rclcpp::QoS(10) · SensorData() ≈ best-effort keep-last · Services()
```

### 서비스 5종 — SDK → 브리지 → 컨트롤러

| SDK 메서드 | DDS 토픽 (`<topic>/request`, `/response`) | 브리지 → SHM | 컨트롤러 측 |
|---|---|---|---|
| `InitBms(BmsInitType)` | `rt/service/bms_init` | `canShm_st.bms_service`/`initialize_service` (OnOff) | igris_c_can(실기) / 브리지 mujoco reader 가 합성(시뮬) |
| `SetTorque(TorqueType)` | `rt/service/torque` | `canShm_st.torque_service` | 토크 OFF 면 `TORQUE_OFF_MODE` 로 강제 |
| `InitHand()` | `rt/service/hand_init` | `handV1Shm_st.hand_init_service` | igris_c_hand |
| `SendControlModeCommand(type, preset_id, is_cyclic)` | `rt/service/control_mode` | `controlShm_st.ctrl_service` (`BridgeServiceRequest_st{command_type, preset_id[64], is_cyclic}`) | `robotHandler` 디스패치 → `RobotControlMode` |
| `SendMujocoSimCmd(type)` | `rt/service/mujoco_sim` | `mujocoShm_st.sim_service` | **bridge_sim 만 등록**. bridge_real 은 거부 |

`BmsInitType`: `BMS_INIT_NONE`(0)=전원 OFF · `BMS_INIT`(1) · `MOTOR_INIT`(2) · `BMS_AND_MOTOR_INIT`(3) · `BMS_OFF`(4)=**브리지 미처리, error_code −2**.
`TorqueType`: `TORQUE_NONE`(0, 예약) · `TORQUE_ON`(1) · `TORQUE_OFF`(2).

### 스트림 토픽 카탈로그 (브리지 바이너리 문자열 기준)

| 토픽 | 타입 | 방향 | 비고 |
|---|---|---|---|
| `rt/lowcmd` | `LowCmd` | 사용자 → 로봇 | `controlShm_st.lowcmd_buffer` (SPSC). **DDS 와 ROS 2 양쪽에서 동시에 발행하면 안 됨**(브리지가 경고: "lowcmd_buffer has multiple producers") |
| `rt/lowstate` | `LowState` | 로봇 → 사용자 | 300 Hz. QoS best-effort |
| `rt/robotstate` | `RobotState{state, environment}` | 로봇 → 사용자 | 브리지가 `robotStateShm_st.control_state_buffer` 를 50 ms 주기로 읽어 발행. **웹 문서에 없음** |
| `rt/bmsstate` | `BmsState` | 로봇 → 사용자 | 저주기. `body_power, legs_power, estop, connect, battery, bms_init_state` |
| `rt/cmd_vel` | `WalkTwist` | 사용자 → 로봇 | `controlShm_st.walk_buffer`. 역시 단일 트랜스포트만 |
| `rt/handcmd` / `rt/handstate` | `HandCmd` / `HandState` | 양방향 | 5지 핸드 id 11–16(R)/21–26(L), q 0–1 정규화 |
| `rt/imu_state`, `rt/joint_state`, `rt/motor_state` | — | 로봇 → 사용자 | 브리지 문자열에만 존재, 용도 미확인 |

---

## 3. ControlMode — 세 계층을 한 표로

웹 문서의 19종 + 브리지 SHM enum + 컨트롤러 바이너리 문자열 + `rt/robotstate` 를 맞춘 표. "상태" 열은 컨트롤러가 되돌려 주는 `RobotControlState` 로, **LOW 계열만 실측 확인**(`igris_c_gmt_public` 이 `ROBOT_STATE_LOW | WALK_LOW` 를 `low_command_mode` 로 판정)이고 나머지는 이름 대응 추정이다.

| # | `ControlModeCommandType` (IDL/srv) = `BridgeCommandType` (SHM) | 컨트롤러 동작 (`RobotControlMode`) | 계층 | `rt/robotstate` (추정 표시 *) | sim_local `igris_ctl` |
|---|---|---|---|---|---|
| 0 | `MOTION_PRESET` + `preset_id` | `startMotionPreset(id)` — 필요 시 **`HIGH_LEVEL_MODE` 로 자동 전환** 후 시작 | High | `HIGH_MOTION_ACTIVE`* | `mode home`, `mode preset:NAME` |
| 1 | `MOTION_PRESET_CYCLIC_TOGGLE` + `is_cyclic` | `setMotionPresetCyclic()` | High | — | — |
| 2 | `JOINT_POSITION_HOLD` | → `JOINT_HOLD_MODE` | — | `IDLE`* | `mode hold` |
| 3 | `MOTION_STOP` | `holdCurrentPosition()` → `MOTION_STOP_MODE`. **HIGH_LEVEL(_WALK)_MODE 에서만** | High | `STOP`* | `mode stop` |
| 4 | `WALKMODE_ON` | → `WALK_MODE` (문서). `sim` 바이너리에 `WALK_MODE` 문자열 없음 — 미확인 | — | — | `mode walk` |
| 5 | `LOW_LEVEL_JOINT_CONTROL` | → `LOW_LEVEL_MODE`. 이후 `rt/lowcmd` 통과 | **Low** | **`ROBOT_STATE_LOW` (확인)** | `mode low` |
| 6 | `LOW_LEVEL_WALKMODE_ON` | → `LOW_LEVEL_WALK_MODE` | Low | `WALK_LOW` (gmt 도 low_command 로 취급) | — |
| 7 | `HIGH_LEVEL_WALKMODE_ON` | → `HIGH_LEVEL_WALK_MODE` | High | `WALK_HIGH_MOTION_*`* | — |
| 8 | `HIGH_LEVEL_JOINT_CONTROL` | → `HIGH_LEVEL_MODE` | High | `HIGH_MOTION_STANDBY`* | — |
| 9–18 | `CUSTOM_MODE_1..10` | 내부 전용, **미제공** (파이썬 예제 메뉴에는 노출돼 있으나 쓰지 말 것) | — | — | — |

컨트롤러에는 웹 문서에 없는 모드 문자열이 더 있다: `TORQUE_OFF_MODE`, `MOTION_STOP_MODE`, `UNKNOWN_CONTROL_MODE`. `RobotControlState` 에는 `NOT_READY`, `WHOLE_BODY_CONTROL` 도 있다(진입 명령은 SDK 에 없음).

### 전환 게이트 — 문서 + 바이너리 + 실측

| 규칙 | 출처 |
|---|---|
| 모드 전환은 **본체 전원 + 토크 ON + E-Stop 해제** 일 때만 수락 | SDK README |
| 토크 OFF 상태에서 LOW 요청 → 거부, `Switching to TORQUE_OFF_MODE for safety` | sim_local 실측 |
| **정지 상태(STOP)에서는 어떤 모드 전환도 불가, `HOME` 프리셋만 수락** — `Cannot switch control mode while in stopped state. Please start 'HOME' motion preset` / `Robot is currently stopped. Only 'HOME' preset can be started` | `sim` 바이너리 문자열 |
| `MOTION_STOP` 은 HIGH_LEVEL_MODE / HIGH_LEVEL_WALK_MODE 에서만 | 웹 + 바이너리 문자열 |
| `MOTION_PRESET` — 웹은 "HIGH_LEVEL 계층에서만, 그 외 거부" 라 하지만 바이너리는 `Switching to HIGH_LEVEL_MODE to start motion preset` 을 찍고 **자동 전환**한다. sim_local `bringup.sh` 가 토크 ON 직후 `mode home` 을 바로 보내 성공하는 것과 일치 | 바이너리 문자열 + 실측 |
| 런타임 SHM 이 0.5~1 s 이상 끊기면 `forceStop: entering JOINT_HOLD safe stop (runtime SHM degraded)`. 복구돼도 `holding in JOINT_HOLD (run HOME preset to resume)` — sim_local 에선 `./bringup.sh` 재실행만이 답 | 바이너리 문자열 + 실측 |
| 넘어진 채 `HOME` 을 줘도 관절 보간이라 못 일어난다 → 자세를 붙잡은 채(`mode home`) `sim reset` 반복 | sim_local 실측 |
| `WALK_STANDBY` 프리셋은 서 있는 상태에서 전환 시 붕괴(z 0.887→0.046) — 보행 정책 전용으로 보임 | sim_local 실측 |

### sim_local 기동 순서를 ControlMode 언어로

```
[1] sim resume     MujocoSimCmd RESUME        → MuJoCo 는 일시정지로 시작. 안 하면 MotorStatus 0 Hz
[2] torque on      TorqueCmd TORQUE_ON        → 전환 게이트 통과 조건
[3] mode home      MOTION_PRESET "HOME"       → 컨트롤러가 HIGH_LEVEL_MODE 로 자동 전환, HOME 자세를 "붙잡음"
[4] sim reset ×N   MujocoSimCmd RESET         → 컨트롤러가 붙잡고 있을 때만 스폰 자세로 서 있음. base z > 0.7 될 때까지 반복
[5] mode low       LOW_LEVEL_JOINT_CONTROL    → rt/robotstate = ROBOT_STATE_LOW, gmt 가 low_command_mode=true → rt/lowcmd 50 Hz 통과
```

`igris_ctl` 은 `IgrisC_Client` 를 쓰지 않고 `Publisher<…Request>` 로 요청만 던진다(응답 미대기, 디스커버리 대기 800 ms). 성공 여부는 터미널 1(컨트롤러 로그)·터미널 2(gmt 의 `robot_state=`)로 본다.

---

## 4. LowCmd / LowState — 메시지가 SHM 으로 옮겨질 때

```
DDS  LowCmd { header, kinematic_modes[5], motors[31]{id,q,dq,tau,kp,kd} }
  │  bridge DdsManager::lowcmdCallback
  ▼
SHM  bridgeLowcmdData_st { header, motors[MODEL_DOF]{id,q,dq,tau,kp,kd}, kinematic_mode[PARALLEL_JOINT_NUM=5] }   (controlShm_st.lowcmd_buffer, SPSC)
  │  controller update 스레드 → RobotCommand(관절공간) → jointCommand2Motor() (병렬링크 IK·safe-set·게인 매핑) + 중력보상
  ▼
SHM  motorCommandData_st { control_mode[31]=HYBRID_CONTROL, target_position/speed/torque/kp/kd }   (canShm_st.joint_command_buffer 또는 mujocoShm_st.mujoco_command_buffer)
  ▼
CAN MIT 모드  τ = kp(q_des−q) + kd(dq_des−q̇) + τ_ff        /  MuJoCo 2100 Hz, 명령 10 스텝(≈4.76 ms) 지연 큐
```

- `kinematic_modes[5]` 순서 = 병렬링크 그룹 **waist / L_ankle / R_ankle / L_wrist / R_wrist**. `MS`(모터공간)=0, `PJS`(병렬관절공간)=1. `igris_c_gmt_public` 의 `action.yaml` 은 5개 전부 `PJS` 이고 action builder 가 PJS 외를 거부한다.
- `MotorCmd` 는 HYBRID 전용(이전 `MotorMode{CURRENT,HYBRID}` enum 제거). `id` 는 MS 면 모터 인덱스, PJS 면 가상 관절 인덱스.
- `LowState` = `imu_state` + `motor_state[31]`(MS 원시, `temperature`, `status_bits`=`MotorError` 비트) + `joint_state[31]`(PJS 파생). 컨트롤러 `motor2Joint()` 가 두 배열을 채운다.
- `MujocoSimCommandType` 숫자는 **IDL 과 SHM 이 다르다**: IDL `PAUSE=0, RESUME=1, RELOAD=2, RESET=3` vs SHM `NONE=0, PAUSE=1, RESUME=2, RELOAD=3, RESET=4`. 브리지가 변환하므로 SDK 로는 문제없지만 SHM 을 직접 만질 때 주의.

---

## 5. 온보드 측 — 브리지와 SHM 세그먼트

`ws/install/` 에는 실기·시뮬 두 벌의 런치가 있고 차이는 두 노드뿐이다.

| 노드 | `real.launch.py` | `simulation.launch.py` | 역할 |
|---|---|---|---|
| `igris_c_shm/shm_zero_node` | ✓ | ✓ | 모든 SHM 세그먼트 0 초기화(선행) |
| `igris_c_controller/igris_c_param_server` | ✓ | ✓ | `robot.yaml` → ROS 파라미터 |
| 액추에이터 | `igris_c_can_control_node` + `igris_c_imu_node` | **`igris_c_mujoco`** + `igris_c_can_dummy_node` | CAN/IMU ↔ MuJoCo |
| `igris_c_hand` | `igris_c_hand_node` | `igris_c_hand_dummy_node` | 핸드 |
| `igris_c_bridge` | **`bridge_real`** | **`bridge_sim`** (`simulation: True`) | DDS/ROS 2/TCP ↔ SHM |
| `igris_c_controller` | `real` | `sim` (2 s 지연 기동) | 본체 제어기 |
| `igris_c_joystick` | 옵션 | 옵션 | `rt/cmd_vel` 발행 |

### 브리지 내부 (헤더 기준)

```
DdsManager (igris_c::msg::dds)  ─┐
Ros2Manager (igris_c_sdk::msg)  ─┼─▶ CommandRouter / command_schema ─▶ BridgeCommandType (control_mode_mapping.hpp 가 단일 진실)
TcpServer (JSON)                ─┘
ShmCommandWriter   → controlShm_st { command_buffer, walk_buffer, lowcmd_buffer (SPSC ×3), ctrl_service (req/resp) }
ShmRobotStateReader ← robotStateShm_st { control_state_buffer, io_diag_buffer (SPMC) }   50 ms 폴링 → rt/robotstate
ShmSensorReader     ← canShm_st / imuShm_st → rt/lowstate, rt/bmsstate
ShmMujocoReader     ← mujocoShm_st (bridge_sim 전용) → sim_service, 합성 bms 상태
```

같은 와이어에 **두 계층이 공존**한다(랩 실측, [[igris-c-dds-topology]]): 네이티브 DDS `igris_c_IG17/rt/lowstate` (`igris_c::msg::dds::LowState`) 와 ROS 2 `rt/igris_c_IG17/rt/lowstate` (`igris_c_sdk::msg::dds_::LowState_`). `ros2 topic echo` 의 `Failed to parse type hash` 경고는 전자 때문이며 무해.

### SHM 세그먼트

| 이름 | 소유 | 내용 |
|---|---|---|
| `/igris_c_control_shm` | 컨트롤러 생성, 브리지 쓰기 | 명령 입력 전부: `command_buffer`(BridgeServiceRequest), `walk_buffer`, `lowcmd_buffer`, 임베디드 `ctrl_service` |
| `/igris_c_robot_state_spmc` | 컨트롤러 쓰기, 브리지·웹 읽기 | `robotControlStateData_st{control_state, control_mode, prev_control_mode, need_to_go_home, cyclic, control_hz, active_preset_id[64], motion_progress, …}`, `robotIoDiagnosticsData_st{lowcmd_hz, motor_hz, imu_hz, …}` |
| `/igris_c_can_spmc` | igris_c_can | `joint_command_buffer`, `motor_status_buffer`, `joint_status_buffer`, `common_status_buffer`, bms/torque/initialize 서비스 |
| `/mujoco_shm` | igris_c_mujoco | 위와 같은 역할의 시뮬판 + `sim_service`. 상태 링 용량 8, 300 Hz 락스텝 발행 |
| `/igris_c_imu_shm` | igris_c_imu | `imu_buffer` |
| `/igris_c_hand_v1_shm` | igris_c_hand | 핸드 상태·명령·init 서비스 |

컨테이너는 `/dev/shm` 이 격리돼 실기 스택과 이름이 충돌하지 않는다.

---

## 6. sim_local — 이 구조를 어떻게 인스턴스화했나

```
호스트                                    컨테이너 igris-sim (Ubuntu 24.04 / ROS Jazzy / glibc 2.38)
─────────                                 ────────────────────────────────────────────────────────────
planner_bridge.py / GMR ──Redis──▶ redis_to_ros2_bridge.py ──ROS2 /gmr/teleop/retarget_frame──▶ igris_c_gmt_public_node
                                                                                                   │ Subscriber<LowState>  (SensorData)
                                                                                                   │ Subscriber<RobotState>(Default) → low_command_mode
                                                                                                   │ Publisher<LowCmd>     (SensorData, 50 Hz, PJS×5)
                                          ./ctl.sh / bringup.sh → igris_ctl ── Publisher<ControlModeCommandRequest | TorqueCmd | MujocoSimCmd> (Services QoS)
                                                                                                   ▼
                                                                                             DDS igris_c_001/rt/…  (cyclonedds_local.xml, autodetermine)
                                                                                                   ▼
                                          bridge_sim ── SHM ── sim(컨트롤러, Update/Inference/Control FIFO 68~70) ── SHM ── igris_c_mujoco (물리 스레드, rt_physics.sh 로 FIFO 50)
```

| 사용자 측 프로세스 | 쓰는 SDK 요소 | 파일 |
|---|---|---|
| `igris_c_gmt_public_node` (정책, control 300 Hz / policy 50 Hz) | `ChannelFactory`, `Subscriber<LowState>`, `Subscriber<RobotState>`, `Publisher<LowCmd>` | `igris_c_gmt_public/src/io/robot_io.cpp` |
| `igris_ctl` (`sim/torque/mode`) | `ChannelFactory`, `Publisher<MujocoSimCmd|TorqueCmd|ControlModeCommandRequest>` | `sim_local/tools_ws/src/igris_sim_ctl/src/igris_ctl.cpp` |
| `gmr_control_mode_dds_bridge` (PICO 버튼 → 모드) | `Publisher<ControlModeCommandRequest>`: `/gmr/lowcmd_start`→5, `/gmr/stop`→2, `/gmr/go_home`→0 "HOME" | `igris_c_gmt_public/src/tools/gmr_control_mode_dds_bridge.cpp` |
| `state_recorder.py`, `ros2 topic echo` | ROS 2 계층 (`igris_c_sdk` 패키지 타입) | `sim_local/tools/` |

실기 전환 시 바뀌는 것: 네임스페이스(`igris_c_001`→`igris_c_IG17`), `CYCLONEDDS_URI`(NIC), `sim` 명령 불가(bridge_real 은 `mujoco_sim` 서비스 미등록). 정책 노드·`igris_ctl mode/torque` 는 그대로.

### 300 Hz 의 정체 (SDK 관점)

`rt/lowstate` 300 Hz 는 자유 타이머가 아니라 **MuJoCo 2100 Hz 스텝 7개마다 SHM 으로 발행하는 락스텝** 이다(`MUJOCO_DATA_DECIMATION 7`). 컨트롤러 3 스레드는 SCHED_FIFO 라 면역이고, 굶으면 Hz 가 떨어지는 유일한 스레드는 MuJoCo 물리 스레드(SCHED_OTHER) → `rt_physics.sh` 가 FIFO 50 으로 승격. 정책 노드의 ORT 스핀 스레드가 이를 굶긴 것이 08-26 이전 붕괴의 원인이었다([[igris-sim-local-300hz-lockstep]]).

---

## 7. 웹 문서와 코드·실측이 어긋나는 곳

| 항목 | 웹 문서 | 코드 / 실측 |
|---|---|---|
| `MOTION_PRESET` 시작 조건 | HIGH_LEVEL 계층에서만, 그 외 거부 | 컨트롤러가 `Switching to HIGH_LEVEL_MODE to start motion preset` 로 **자동 전환**. 단 정지(STOP) 상태에선 `HOME` 만 |
| `RobotControlMode` 목록 | 6종 | + `TORQUE_OFF_MODE`, `MOTION_STOP_MODE`, `UNKNOWN_CONTROL_MODE`; `WALK_MODE` 문자열은 `sim` 바이너리에서 못 찾음 |
| `rt/robotstate` | 언급 없음 | 존재(`RobotState`, 10 상태 + REAL/SIM). 정책이 LOW 진입을 판정하는 근거 |
| 반복 재생 | `MOTION_PRESET_CYCLIC_TOGGLE` 전용 | SDK README: 예제는 `MOTION_PRESET` 의 `is_cyclic` 로도 요청 |
| 파이썬 | `dist/*.whl` 설치 | py3.12 전용. 호스트(py3.11)에선 ROS 2 패키지 빌드로 대체 |
| QoS | 언급 없음 | 스트림은 best-effort(`SensorData`). ROS 2 로 구독 시 `--qos-reliability best_effort` 없으면 무한 대기 |
| `MujocoSimCommandType` | — | IDL 과 SHM 의 숫자가 다름(브리지가 변환) |
| 전환 게이트 | 전원+토크+E-Stop | + SHM 끊김 시 `forceStop`→JOINT_HOLD 후 HOME 필요, 토크 OFF 시 `TORQUE_OFF_MODE` 강제 |

---

## 부록. 출처 (파일:위치)

| 주장 | 출처 |
|---|---|
| 19종 명령, 컨트롤러 매핑, 서비스 토픽, LowCmd/LowState 필드 | 웹 ControlMode 페이지 §1–7 |
| IDL enum·클래스 | `igris_c_sdk_public/cyclonedds/include/igris_c_sdk/igris_c_msgs.hpp:22,436–442,496,530,564–577,611–630,677` |
| 클라이언트 API, `SendMujocoSimCmd` sim 전용 주석 | `…/igris_c_client.hpp:60–121` |
| 네임스페이스 해석 규칙 | `…/channel_factory.hpp:25–46` |
| `MotorError` 비트, 타입 별칭 | `…/types.hpp` |
| ROS 2 msg/srv 상수 | `igris_c_sdk_public/ros2/src/igris_c_sdk_public/{msg,srv}/*` |
| 파이썬 휠 ABI | `dist/igris_c_sdk-2.1.0-py3-none-any.whl` 내 `igris_c_sdk_py.cpython-312-…so` |
| `BridgeCommandType`, SHM 서비스 구조체, `MujocoSimCommandType`(SHM) | `ws/install/igris_c_shm/include/igris_c_shm/shm/service.h:28–83` |
| SHM 세그먼트 6종·이름 | `…/shm/types.h:32–166` |
| `robotControlStateData_st`, `robotIoDiagnosticsData_st` | `…/shm/state.h:426–460` |
| `bridgeLowcmdData_st`, `motorCommandData_st`, `control_mode` enum | `…/shm/command.h:28–53,155–169` |
| 브리지 3 트랜스포트 → 단일 어휘 | `ws/install/igris_c_bridge/include/igris_c_bridge/schema/control_mode_mapping.hpp:10–20`, `include/igris_c_bridge/{dds,ros2,tcp,shm}/` |
| 브리지 robot-state 50 ms 폴링 | `…/shm/shm_robot_state_reader.hpp` |
| 브리지 토픽 목록, 다중 생산자 경고 | `strings ws/install/igris_c_bridge/lib/igris_c_bridge/bridge_sim` |
| 컨트롤러 모드 문자열·게이트 메시지 | `strings ws/install/igris_c_controller/lib/igris_c_controller/sim` |
| real/sim 런치 노드 | `ws/install/igris_c_controller/share/igris_c_controller/launch/{real,simulation}.launch.py` |
| MuJoCo 락스텝 상수 | `ws/install/igris_c_mujoco/include/igris_c_mujoco/ros_controller.h:48–51` |
| gmt 의 SDK 사용, `low_command_mode` 판정 | `igris_c_gmt_public/src/io/robot_io.cpp:15–17,43–80`, `config/{params,action,ros}.yaml` |
| PICO 버튼 → 모드 | `igris_c_gmt_public/src/tools/gmr_control_mode_dds_bridge.cpp:77–128` |
| `igris_ctl` 매핑 | `sim_local/tools_ws/src/igris_sim_ctl/src/igris_ctl.cpp:113–160` |
| 기동 순서·함정·300 Hz | `sim_local/README.md`, `sim_local/bringup.sh` |
| 네임스페이스 suffix, MuJoCo 모델 설정 | `sim_local/robot.yaml` |
