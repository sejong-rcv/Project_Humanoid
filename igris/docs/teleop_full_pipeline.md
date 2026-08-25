# IGRIS-C 텔레오퍼레이션 풀 파이프라인

PICO 헤드셋에서 출발해 실제 모터 전류가 생성되기까지의 전 구간 —
플랫폼, 기술 스택, 코드/함수, 각 단계의 입출력.

작성: 2026-08-24. 코드 경로는 `Project_Humanoid/igris/` 기준.
컨트롤러(`ws/install`)는 바이너리 배포본이라 그 내부는 헤더·로그·실측으로 확인한
범위까지만 적고, 추정인 곳은 표시했다.

---

## 0. 조감도

```
[사람] PICO 4 헤드셋+컨트롤러
   │  ① XR 트래킹 (Unity 좌표계)
   ▼
[오퍼레이터 PC · Python 3.10]  GMR 리타게팅          ~100 Hz
   │  ② Redis SET (retarget frame JSON)
   ▼
[오퍼레이터 PC · Python 3.12]  redis_to_ros2_bridge   100 Hz
   │  ③ ROS 2 /gmr/teleop/retarget_frame (std_msgs/String)
   ▼
[정책 PC · C++]  igris_c_gmt_public                    50 Hz
   │  ④ obs 구성 → ONNX 정책 추론 → LowCmd
   │  ⑤ DDS rt/lowcmd                    ◄━━ 유일한 네트워크 경계
   ▼
[로봇 온보드 NUC · C++]  igris_c_bridge                 —
   │  ⑥ SPSC 공유메모리 lowcmd_buffer
   ▼
[NUC]  igris_c_controller (real)                       300 Hz
   │  ⑦ 병렬링크 IK·safe-set·게인매핑·중력보상 → motorCommandData_st
   │  ⑧ SPMC 공유메모리 joint_command_buffer
   ▼
[NUC]  igris_c_can                                     채널별 RT 스레드
   │  ⑨ CAN 프레임 motionModeControlCommand(id,kp,kd,pos,vel,τff)
   ▼
[관절 31개]  모터 드라이버 펌웨어                        수 kHz
   │  ⑩ τ = kp(q_d−q) + kd(q̇_d−q̇) + τff  →  전류 루프
   ▼
[물리]  토크 → 로봇이 사람 동작을 따라 움직임
```

로봇 상태는 역방향으로 같은 경로를 타고 올라온다:
모터 인코더/IMU → CAN → SHM → controller `motor2Joint()`(병렬링크 FK) →
bridge → DDS `rt/lowstate` 300 Hz → `igris_c_gmt_public`의 관측 입력.

---

## ① PICO → XR 트래킹 스트림

| | |
|---|---|
| 플랫폼 | PICO 4 헤드셋 (헤드셋 내 XRoboToolkit 클라이언트) + 오퍼레이터 PC |
| 스택 | `xrobotoolkit_sdk` (python 바인딩 `xrt`) |
| 코드 | `retargeting/GMR/general_motion_retargeting/xrobot_utils.py` |

- `XRobotStreamer` 클래스가 SDK를 감싼다:
  `get_headset_pose()`, `get_left/right_controller_pose()`,
  `get_left/right_hand_data()`, `get_raw_body_data()` →
  `get_processed_body_data()` → `get_current_frame()`
- `coordinate_transform_unity_data()`가 Unity(좌수, y-up) 좌표를
  로봇 좌표(우수, z-up)로 변환.

**입력**: 헤드셋/컨트롤러/바디 트래킹 (PICO 자체 추정)
**출력**: 신체 부위별 pose dict (SMPL-X 바디 프레임 1개 분량)

컨트롤러 버튼은 별개 경로로도 쓰인다(§⑤' 모드 전환 참고).

## ② GMR 리타게팅 → Redis

| | |
|---|---|
| 플랫폼 | 오퍼레이터 PC, **Python 3.10** (ROS와 분리된 환경) |
| 스택 | MuJoCo(IK용 모델), numpy/scipy, GMR(general_motion_retargeting) |
| 코드 | `retargeting/GMR/scripts/xrobot_teleop_to_robot_w_hand.py` |
| 실행 | `bash scripts/retarget_teleop.sh` (robot=`robros_igris_c_v2`, ~100 Hz) |

핵심 호출 체인 (`XRobotTeleopToRobot` 클래스):

```
run()
 ├ teleop_data_streamer.get_current_frame()        # ① 프레임 획득
 ├ process_retargeting(smplx_data)                 # :802
 │   └ qpos = self.retarget.retarget(smplx_data, offset_to_ground=True)   # :813
 │       # GMR = GeneralMotionRetargeting — MuJoCo 모델(assets/robros_igris_c_v2/
 │       # igris_c_v2.xml) 위에서 IK. 사람 키 보정(actual_human_height=1.5)
 ├ build_retarget_frame_payload(qpos)              # :551 — 아래 JSON 구성
 └ redis_publisher.publish_action(..., qpos=, retarget_frame=)   # :1012
```

`Twist2RedisPublisher.publish_action()`
(`general_motion_retargeting/utils/twist2_redis.py:112`)이 Redis 파이프라인으로 SET:

| Redis 키 | 내용 |
|---|---|
| `action_retarget_frame_robros_igris_c_v2` | **retarget frame JSON** (아래 ③의 페이로드) |
| `action_qpos_robros_igris_c_v2` | qpos = [root_pos(3), root_quat(4), dof(31)] |
| `action_dof_pos_robros_igris_c_v2` | qpos[7:] |
| `action_body / action_hand_left / action_hand_right / action_neck` | 손·목 등 별도 채널 (핸드 제어용) |
| `t_action` | 발행 시각 unix ms — 신선도 판단 기준 |

**입력**: SMPL-X 바디 프레임
**출력**: 로봇 관절공간 리타게팅 결과 + 키바디 위치 (Redis, JSON)

## ③ Redis → ROS 2 브릿지

| | |
|---|---|
| 플랫폼 | 오퍼레이터 PC, **Python 3.12** (ROS Jazzy rclpy) — GMR과 파이썬 버전 분리가 이 브릿지의 존재 이유 |
| 스택 | rclpy, raw RESP 소켓 (`RedisRespClient` — redis-py 의존 없음) |
| 코드 | `retargeting/GMR/scripts/redis_to_ros2_bridge.py` |
| 실행 | `bash scripts/run_ros2_redis_bridge.sh` (poll 100 Hz) |

```
RedisToRos2Bridge.__init__()  # :137 — publisher 생성, 기본 프레임 시딩
 └ create_timer(1/poll_hz, self._tick)     # :168
_tick()                        # :201 — MGET(qpos, retarget_frame, t_action)
 └ _publish_values()           # :221 — String(data=repr(frame)) 발행
_check_staleness()             # :293 — t_action 나이 > 150ms 경고
_seed_default_redis_frame()    # GMR 부재 시 기본 자세 시딩
```

**입력**: Redis 키 3종
**출력**: ROS 2 토픽 `/gmr/teleop/retarget_frame` (`std_msgs/msg/String`,
SensorDataQoS best-effort depth 1). 페이로드는 Python dict literal 문자열:

```python
{'fps': 100.0, 'dof_pos': [[...31]], 'dof_vel': [[...31]],
 'link_body_list': [...], 'keybody_pos_local': [[...]],
 'root_pos': [[x,y,z]], 'root_rot': [[w,x,y,z]],
 'root_vel': [[...]], 'root_angvel': [[...]],
 'record_meta': {'unix_ms': ..., 'default': False}}
```

> **주의**: GMR 생산자 없이 브릿지만 돌면 기본 시딩 프레임의
> `keybody_pos_local`이 비어 있어 ④의 관측 구성이 실패한다(action_hz=0, 실측).
> 헤드셋 없는 검증은 `sim_local/tools/gmr_frame_pub.py`(녹화 ONNX→같은 페이로드)로.

## ④ 정책 추론 — `igris_c_gmt_public`

| | |
|---|---|
| 플랫폼 | 정책 PC(또는 NUC), C++17 |
| 스택 | rclcpp(모션 수신 전용), **igris_c_sdk(CycloneDDS)**, ONNX Runtime, Eigen, yaml-cpp |
| 코드 | `igris_c_gmt_public/src/` |
| 실행 | `ros2 run igris_c_gmt_public igris_c_gmt_public_node --config params.yaml --namespace igris_c_<ns>` |

두 개의 루프(`src/main.cpp`):

**메인 루프 (control_hz=300)** — DDS I/O 전담
```
RobotIo::snapshotState()             # rt/lowstate 최신 스냅샷 (시퀀스 변화 시)
 └ StateHandler::update()            # state_handler.cpp:89
     ├ 관절 31 → 정책순서 23 매핑 (kObsToSystemJointMapping)
     ├ updateVelocityFilters()       # q̇/IMU 저역통과 (params.yaml filters)
     └ ComputeBaseLinkAngularVelocity / ComputeProjectedGravity
ActionBuffer::consume()              # 워커가 새 명령을 쓴 경우에만
 └ RobotIo::publish()                # robot_io.cpp:117 → DDS rt/lowcmd
```

**워커 루프 (policy_hz=50)** — 추론 전담
```
StateHandler::readLatest()
MotionHandler::read()                # motion_handler.cpp:109
 └ RosMotionReceiver 콜백이 만든 MotionFrame 원자 스냅샷 로드
     # ros_receiver.cpp: DecodeRetargetFramePayload():283
     #  ├ ExtractArrayNumbers/ExtractStringArray  — dict literal 파싱
     #  ├ MapJointVector():258  — 31→23 관절 매핑
     #  └ NormalizeGmrBodyData():168 — base_link 삽입, 바디 정합성 검사
     # 프레임이 frame_timeout_ms=100 보다 오래되면 stale → 이번 사이클 스킵
ObservationBuilder::build()          # obs_builder.cpp:113
 └ config/obs.yaml 순서대로 obs_functions.h 의 함수 호출, 히스토리 스택
     # joint_pos_rel, joint_vel, projected_gravity, base_ang_vel,
     # last_actions (각 history 20) + motion_* 항목들 → 입력 그룹 텐서
OnnxRunner::run()                    # onnx_runner.cpp:121
 └ Ort::Session::Run()               # models/wbc_teleop/student_130.onnx
     # 출력: raw action 23 (실측 ~0.1–0.2 ms)
ActionBuilder::build()               # action_builder.cpp:179
 ├ buildHoldCommand()                # 베이스 = 현재 측정 q (31)
 ├ composeTargetJointPositions()     # q_des = q_default + a·action_scale(0.25)
 ├ processTargetPositions()          # 비병렬 관절 소프트리밋 셰이핑
 └ command.kp/kd ← action.yaml       # dq=0, τff=0 — 순수 임피던스 명령
ActionBuffer::write()  →  메인 루프가 publish
MotionHandler::advance()             # 명령 성공 시에만 모션 클럭 진행
```

**입력**: `/gmr/teleop/retarget_frame` + DDS `rt/lowstate`
**출력**: DDS `rt/lowcmd` — `igris_c::msg::dds::LowCmd`
= `header` + `kinematic_modes[5]`(PJS×5) + `motors[31]{id,q,dq=0,τ=0,kp,kd}` @ 50 Hz

어느 단계든 실패(모션 stale, obs 실패, ONNX 실패)하면 **발행 자체를 안 한다**
(마지막 명령 재발행 없음 — 의도된 보수적 설계).

## ⑤ DDS — 유일한 네트워크 경계

| | |
|---|---|
| 스택 | CycloneDDS (igris_c_sdk `ChannelFactory`/`Publisher`/`Subscriber`) |
| 토픽 | `<ns>/rt/lowcmd`(↓50 Hz), `<ns>/rt/lowstate`(↑300 Hz), `<ns>/rt/robotstate`(↑) |
| QoS | SensorData = best-effort, depth 1 — 재전송 없음. 무선 비권장 |

네임스페이스는 robot.yaml `suffix_policy`로 결정 (예: `igris_c_001`).

### ⑤' 모드 전환 사이드 채널

PICO 버튼 → `gmr_control_mode_dds_bridge`
(`igris_c_gmt_public/src/tools/gmr_control_mode_dds_bridge.cpp`)
→ DDS `rt/service/control_mode/request`:

| 버튼 | ROS 토픽 | DDS 명령 |
|---|---|---|
| B (A로 활성화 후) | `/gmr/lowcmd_start` | `LOW_LEVEL_JOINT_CONTROL` → LOW 모드 진입 |
| 오른쪽 스틱 | `/gmr/stop` | `JOINT_POSITION_HOLD` |
| 왼쪽 스틱 | `/gmr/go_home` | `MOTION_PRESET` preset_id=HOME |

**로봇이 LOW(`ROBOT_STATE_LOW`) 모드일 때만 rt/lowcmd 가 모터로 전달된다.**

## ⑥ 브릿지 — DDS → 공유메모리

| | |
|---|---|
| 플랫폼 | 로봇 온보드 NUC, Ubuntu 24.04 + ROS Jazzy |
| 코드 | `ws/install/igris_c_bridge/` (바이너리 `bridge_real` / `bridge_sim`) |

- `DdsManager::lowcmdCallback()` (dds_manager.hpp:56) — rt/lowcmd 수신, 최신 버퍼 보관
- `lowcmdForwardingThread()` (shm_sensor_reader.hpp) — `waitAndGetLowCmd()`로 꺼내
  `bridgeLowcmdData_st`(igris_c_shm/shm/command.h)로 변환, **SPSC 링버퍼**
  `controlShm_st::lowcmd_buffer`(`/igris_c_control_shm`, controller가 생성/소유)에 write
- 역방향: controller의 상태를 읽어 `rt/lowstate`(300 Hz)·`rt/robotstate` 발행,
  `RobotEnvironment`(REAL/SIM) 라벨링 (bridge_main.hpp:28)

**입력**: DDS LowCmd / **출력**: SHM `bridgeLowcmdData_st{motors[31], kinematic_mode[5]}`

## ⑦ 컨트롤러 — 관절 명령 → 모터 명령 (핵심 변환 계층)

| | |
|---|---|
| 코드 | `ws/install/igris_c_controller/lib/igris_c_controller/real`(바이너리), 인터페이스는 `igris_c_lib` 헤더 |
| 루프 | control/update 스레드 300 Hz |

LOW 모드 한 사이클 (헤더·로그 기반, 바이너리라 순서는 추정 포함):

```
lowcmd_buffer → RobotCommand{kinematicModes[5], q, qDot, torque, kp, kd}  # 관절공간
JointManager::jointCommand2Motor()          # igris_c_lib/kinematics/JointManager.h:82
 ├ parallel_kinematic_modes: PJS → JOINT_SPACE — 5개 병렬그룹
 │   (waist, L/R ankle, L/R wrist) 4절링크 역기구학: 관절각→모터각
 │   wrist_fourbar_inverse_kinematics() 등, 야코비안으로 속도비/토크비
 ├ ApplyParallelLinkSafety()                # safe_set_polygons 2D 폴리곤 클램프
 ├ Joint2MotorGains()                       # kp/kd 관절→모터 (mapping enabled 시)
 └ parallel_ff_torque_compensation          # (옵션) ff 토크 보정
+ GravityCompensationModule                 # RBDL(robot.yaml URDF 모델)로 중력토크
    # gravity_comp_gain: 다리 0.0 / 허리·팔·목 1.0 — 상체만 보상
    # τff 로 가산. LowCmd 의 τ=0 이어도 여기서 채워짐
+ 안전 게이트: torque on/off, 모터에러 시 억제, 관절/모터 리밋(params.yaml)
→ motorCommandData_st                        # igris_c_shm/shm/command.h:39
    {control_mode[31], target_position, target_speed, target_torque,
     target_kp, target_kd}
→ SPMC 링버퍼 canShm_st::joint_command_buffer (/igris_c_can_spmc)
```

**입력**: 관절공간 LowCmd / **출력**: 모터공간 명령 31개 (+중력보상 τff)

## ⑧⑨ CAN 계층 — 모터 명령 → CAN 프레임

| | |
|---|---|
| 코드 | `ws/install/igris_c_can/` (바이너리 `igris_c_can_control_node`), 헤더 `igris_c_can/` |
| 하드웨어 | PCAN (PEAK CAN), 4채널, 채널별 RT 스레드 (`DummyChannel1..4` 실물 대응) |

- `robot.h: fetchCommand()` — SHM에서 모터 명령 소비
- `protocol_packet_v4.h:217`:

```cpp
static CanMessage motionModeControlCommand(uint16_t id, float kp, float kd,
                                           float pos, float speed, float feedforward);
```

**MIT 모드(임피던스) 패킷** — 목표위치·목표속도·kp·kd·τff를 8바이트 CAN 프레임에
양자화해 모터 드라이버(RMD 계열: X6-P8/P20, X8-P20-120, X2-P28 —
`configs/hardware/*.yaml`)로 송신.

**입력**: motorCommandData_st / **출력**: 관절별 CAN 프레임

## ⑩ 모터 드라이버 펌웨어 — 여기서 비로소 "전류"

| | |
|---|---|
| 플랫폼 | 각 관절의 모터 드라이버 MCU (RMD 계열 펌웨어) |
| 루프 | 수 kHz (드라이버 내부) |

```
τ_cmd = kp·(q_des − q_enc) + kd·(q̇_des − q̇_enc) + τ_ff
i_q   = τ_cmd / kt                       # 토크상수
→ FOC 전류 루프 (currentKP/KI/KD — protocol_packet_v4.h 파라미터)
→ 3상 PWM → 자기장 → 실제 토크
```

`igris_c_gmt_public`이 보낸 값 기준으로는 `q̇_des=0`, `τ_ff`=중력보상(⑦에서 가산)
이므로 실효식은 **τ = kp(q_des−q) − kd·q̇ + τ_grav** — 가상 스프링-댐퍼.
정책이 50 Hz로 목표를 밀고, 위치 오차 자체가 토크의 원천이 된다.
kp/kd는 학습 때 시뮬레이터(Isaac)에서 쓴 값과 동일해야 하는 **정책의 일부**다
(`config/action.yaml`).

---

## 로컬 시뮬레이션에서의 치환

`sim_local/`의 로컬 검증 환경은 ①~⑥까지 동일하고 ⑧~⑩만 치환된다:

| 실물 | 시뮬 |
|---|---|
| `bridge_real` | `bridge_sim` (`ROBOT_ENV_SIM`) |
| `igris_c_can_control_node` + 실 CAN | `igris_c_can_dummy_node` |
| 모터 펌웨어 τ 계산 | `igris_c_mujoco` — 같은 PD식을 MuJoCo 액추에이터로 (2100 Hz 물리, decimation 7 → 300 Hz, 명령 지연 ~4.76 ms 모델링) |
| 실 IMU | MuJoCo 가상 IMU |
| PICO+GMR (헤드셋 필요) | `sim_local/tools/gmr_frame_pub.py` — 녹화 모션 ONNX를 ③과 동일 페이로드로 발행 |

실행 절차·함정(МuJoCo 일시정지 시작, 토크 게이트, HOME→reset 기립 순서,
ONNX 스레드 폭주, URDF 제약)은 `sim_local/README.md` 참조.

## 레이트 요약

| 구간 | 주기 |
|---|---|
| PICO 트래킹 → GMR | ~100 Hz |
| Redis → ROS 브릿지 폴링 | 100 Hz |
| 정책 추론·LowCmd | **50 Hz** (모션 stale 임계 100 ms) |
| lowstate 상태 피드백 | 300 Hz |
| 컨트롤러 루프 | 300 Hz |
| MuJoCo 물리(시뮬) | 2100 Hz |
| 모터 전류 루프(실물) | 수 kHz (펌웨어) |

## 안전 설계 요점

1. 정책 노드는 실패 시 **침묵**한다(재발행 없음) — 불완전한 데이터로 명령하지 않음.
2. LowCmd는 `ROBOT_STATE_LOW`에서만 적용 — 모드 전환은 항상 사람이(PICO 버튼/CLI).
3. 정책이 리밋을 넘겨도 컨트롤러가 관절·모터 리밋, safe-set 폴리곤, 토크 게이트로
   한 번 더 막는다.
4. 손(12-DOF)은 이 경로가 아니라 `action_hand_*` Redis 키 → 별도 핸드 경로
   (`igris_c_hand`, HandCmd)로 간다 — 31모터 경로와 독립.
