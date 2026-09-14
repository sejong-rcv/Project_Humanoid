# igris-robot-monitor: 실기/sim 상태 동기화 + IK ghost 오버레이 + 양팔 명령 (설계)

- 날짜: 2026-09-02
- 상태: 승인(설계 대화에서 4개 결정 확정)
- 선행: `2026-09-02-igris-ik-curobo-backend-design.md`(IK), `igris/docs/igris_c_sdk_structure.md`(SDK), `igris/igris-lerobot/igris_io.py`(실기 구독 정본), `igris/sim_local/tools/sonic/{lowcmd_pub,spike_hold}.py`(sim LowCmd 송신 정본)

## 1. 목표

viser 에서 IK 로 계산한 상체 자세(ghost)와 **실제 로봇(또는 sim_local)의 측정 자세**를 겹쳐 보며, end effector 를 조금씩 움직였을 때 실기가 어떻게 따라오는지(kp/kd 영향 포함)를 관찰·기록하는 도구. 명령은 명시적 토글 뒤 **양팔 14축만** 보낸다.

결정(확정): ① 2단계(모니터링 → 명시적 토글로 명령), ② 명령 관절 = 양팔 14축, 나머지 17축은 스냅샷 홀드, ③ 게인은 벤더(robros_lab) 값에서 시작 + viser 슬라이더, ④ 검증은 sim_local(같은 DDS 계약)로 먼저.

## 2. 구조

```
[robot .183 / sim_local container] ==DDS(cyclonedds 11.0.1)==> dds_zmq_bridge.py ==ZMQ==> igris-robot-monitor (cuRobo venv, viser)
                                   <==DDS LowCmd 50 Hz=========               <==ZMQ cmd==
```

- **브리지**(`igris/igris_curobo/tools/dds_zmq_bridge.py`, 패키지 미설치 스크립트): DDS 가 되는 환경에서 실행. sim: 컨테이너 안(`docker exec`, `start_sonic.sh` 와 같은 멱등 pip: cyclonedds==11.0.1, pyzmq). 상태 타입은 IDL 생성 모듈 `igris-lerobot/messages`(sim lowstate 400 Hz 수신 검증 완료). **LowCmd 송신은 ROS 경로가 기본**(`--cmd-types ros`, rclpy + `igris_c_sdk` ROS 메시지, `LowCmdPublisherROS`): 2026-09-02 sim 실측에서 native cyclonedds 타입(hand-rolled `simlocal`, IDL `generated`) 둘 다 컨트롤러 리더의 TYPE_CONSISTENCY_ENFORCEMENT 에 거부돼 `LowCmd: 0 Hz`, ROS 경로만 `LowCmd: 50 Hz`. 따라서 **실기 브리지 실행 환경은 ROS 2 가 있는 pixi env(`igris/igris_c_pixi_env`, `igris_c_sdk` 빌드 완료, 타입 해시 로봇과 일치)** 이며, ROS 토픽명은 `/igris_c_IG17/rt/lowcmd`. 하드웨어 첫 실행 전 `ros2 topic info -v` 로 리더 매칭을 먼저 확인한다(스펙 §6).
- **ZMQ 계약**(JSON single-frame, 모두 pelvis/SDK 31축 순서):
  - 상태 PUB `tcp://*:5560`, 100 Hz 로 decimate: `{"seq", "t_wall", "t_robot", "ns", "q":[31], "dq":[31], "tau":[31], "mode": <robotstate 문자열 또는 null>}`
  - 명령 SUB `tcp://*:5561`(브리지가 bind, 모니터가 connect): `{"seq", "t_wall", "q":[31], "dq":[31], "kp":[31], "kd":[31], "kinematic_modes":[5]}`
  - 브리지 워치독: 명령이 200 ms 이상 안 오면 **마지막 명령을 계속 50 Hz 재발행**(JOINT_HOLD 트립 방지). 명령을 한 번도 못 받았으면 아무것도 발행하지 않음. `--cmd-hz 50`.
  - 인자: `--ns igris_c_001|igris_c_IG17`, `--state-port`, `--cmd-port`, `--cmd-types`, `--cyclonedds-uri`.
- **모니터**(`igris_ik.gui.robot_monitor` + CLI `igris-robot-monitor --state tcp://172.17.0.2:5560 --cmd tcp://172.17.0.2:5561`):
  - viser: 로봇 2대 오버레이 — 측정(불투명, `state.q`), IK ghost(파랑, 손·머리 transform control → `UpperBodyIK`). 손 컨트롤은 시작 시·`Sync IK to robot` 버튼 시 측정 자세 FK 로 리셋.
  - 패널: 수신 Hz·지연, 제어 모드, 팔 14축 (IK − 측정) 오차 max/mean(rad·deg), 명령 상태(DISARMED/ARMED/FOLLOWING), 게인 슬라이더(어깨·팔꿈치·손목 그룹 kp/kd, 상한 벤더 ×1.5, 하한 0, 변경은 0.5 s 램프), 슬루 한계 슬라이더(rad/s, 기본 1.0), 버튼 `Arm`, `Follow IK`, `STOP`, `Sync IK to robot`, `Record`(CSV 토글).
  - CSV 로깅: 시각, seq, 상태, IK q(14), 명령 q(14), 측정 q(31), dq(31), tau(31), kp/kd(14). 파일 `~/igris_monitor_logs/<timestamp>.csv`.
- **제어 코어**(`igris_ik.realtime.robot_control`, GUI 무관, 단위 테스트 대상): 상태 기계 + 안전 게이트.

- **2026-09-03: 중력 정렬 참조 도입** — 브리지가 상태 프레임에 `imu_quat`(=`LowState.imu_state.quaternion`, wxyz, IMU 사이트 세계 자세)·`imu_gyro`·`imu_acc` 를 실어 보내고, 모니터의 세 기즈모는 중력 정렬 프레임 `G`(원점=pelvis 원점, z=중력 반대, yaw=pelvis yaw)에서 읽어 tilt 회전 `R_PG`(=(0,0,1)→`−g_P` 최소 회전, `igris_ik/realtime/gravity.py`)로 pelvis 프레임 `P` 로 돌린 뒤 IK 에 넣는다(FK 는 역변환으로 기즈모에 되돌림, viser `/igris/pelvis` 프레임이 `R_GP` 로 기운다, `--no-gravity-align` 으로 해제). 근거: walker(WALK_LOW)가 부하에 따라 pelvis 를 기울인다(sim 실측 pitch −1..+6°, roll ±1.7°). IMU 규약 출처는 벤더 `igris_c_gmt_public/src/modules/state_handler.cpp:22-43`(`R_base = R(q_imu)·R_y(−π/2)`), sim base_odom 대조 오차 0.01, `imu_state.rpy` 는 쓰레기값이라 미사용.

## 3. 명령 상태 기계와 안전

- `DISARMED`: 명령 송신 없음(브리지에 명령이 안 가므로 브리지도 발행 안 함).
- `Arm` → `ARMED(hold)`: 그 순간의 측정 `q` 를 스냅샷 `q_hold` 로 저장, **31축 전부** `q=q_hold, dq=0` 를 50 Hz 로 송신. 게인: 팔 14축 = 슬라이더 값(초기 벤더 kp 121.51/kd 6.08), 나머지 17축 = 벤더 홀드 게인(waist 660.63/34.67, 230.58/12.10, 121.51/6.08; 다리 `params_sonic_vendor.yaml` 값; 목 0/0). `kinematic_modes = [PJS]*5`. 조작자는 이 상태에서 기존 ctl 로 `mode lowwalk`(`LOW_LEVEL_WALKMODE_ON`, robotstate `WALK_LOW`) 전환(도구는 모드를 바꾸지 않는다). `mode low`(`LOW_LEVEL_JOINT_CONTROL`)가 아니다 — §4 실측.
- `Follow IK` → `FOLLOWING`: 팔 14축 목표 = IK 해. 매 틱 `q_cmd_arm ← q_cmd_arm + clip(q_ik − q_cmd_arm, ±slew·dt)` (첫 틱 기준은 `q_hold` 라 점프 없음). 관절 한계 클램프. 나머지 17축은 `q_hold` 유지.
- `STOP`(또는 게이트 트립) → `ARMED(hold)`: 팔 목표를 **현재 명령값**에서 동결(측정값이 아니라 마지막 명령값 — 되튐 방지). 송신은 계속.
- `Disarm`: 송신 중단. 브리지는 마지막 명령을 계속 재발행하므로 로봇은 홀드 유지(안전). 완전 해제는 조작자가 `mode home/hold`.
- 게이트(FOLLOWING → hold): 상태 수신 끊김 > 0.3 s, 팔 14축 |q_cmd − q_meas| 최대 > 0.5 rad, IK `collision_free=False`, IK 손 잔차 > 5 cm 가 30 프레임 연속.
- 게인 변경은 램프(0.5 s), 상한 벤더 ×1.5. `used_global` 프레임의 점프는 슬루 한계가 흡수.

## 4. 검증

- GPU-free: ZMQ 계약 파싱/직렬화 왕복, `FakeRobot`(31축 1차 지연 PD 모델: `q += (q_cmd − q)·min(1, kp·dt/τ)` 형태의 단순 추종, 상태 100 Hz PUB, 명령 SUB) 을 상대로 상태 기계 전이·슬루·게인 램프·게이트 트립·워치독(브리지 로직 함수 단위) 테스트.
- GPU: `UpperBodyIK` + FakeRobot 종단(모니터 코어를 헤드리스로): Arm → Follow → 손 타깃 +5 cm → 명령이 슬루 안에서 수렴, 측정이 명령을 따라감, CSV 생성.
- sim_local 종단(수동 절차, README): 브리지(컨테이너) + 모니터(호스트) → Arm → `./ctl.sh mode lowwalk` → Follow → 손 +5 cm → 측정 팔 관절이 명령을 따라감(로그) → STOP → `./ctl.sh mode home`. **2026-09-02 실측 정정**: SDK LOW 모드는 중력 보상·균형 없는 순수 PD 라 정적 31축 홀드로는 기립을 유지할 수 없다(z 0.88 → 0.05 in < 2 s; `spike_hold.json` 의 `hold_standing=false` 와 동일). 따라서 "LOW 에서 z ≥ 0.7 유지" 는 검증 기준에서 제외하고, 팔 추종 수치는 매단 로봇 또는 다리를 잡는 균형 정책이 있을 때 다시 측정한다. 실기는 스탠드/거치 상태 또는 균형 정책 동반이 전제(README 안전 규칙 7). **2026-09-03 재정정 — 모드가 답이다**: SDK 의 `LOW_LEVEL_WALKMODE_ON`(#6 → `LOW_LEVEL_WALK_MODE`, robotstate `ROBOT_STATE_WALK_LOW`)은 컨트롤러 내부 기립 정책이 다리를 잡으면서 외부 `rt/lowcmd` 를 통과시킨다. sim 실측: 서 있는 로봇에 `mode lowwalk`(ctl.sh/igris_ctl 에 추가) → 외부 명령 없이 z 0.869 유지; 브리지로 31축 벤더 홀드 + l_shoulder_pitch −0.4 rad 램프(0.4 rad/s) → 램프 중 오차 0.044 rad, 정상상태 0.001 rad, z 0.861, 왼쪽 hip pitch −0.38 → −0.33(다리 홀드와 내부 정책의 약한 간섭, 붕괴 없음). 따라서 절차는 `Arm → mode lowwalk → Follow` 이고, `mode walk`(#4 `WALKMODE_ON`)는 다른 모드다.
- 실기는 사용자가 켤 때: 브리지를 lerobot venv 에서 `--ns igris_c_IG17` 로, 나머지 동일. 첫 실기는 게인 벤더값·슬루 0.5 rad/s·손 ±3 cm 부터.

## 5. 비범위

모드 전환 자동화, 다리/waist/목 추종, 핸드(손가락) 명령, 실기 LowCmd 생성 타입 검증 이전의 실기 송신, HMD 스트림 연동(별도 기능).

## 6. 리스크

- 실기 LowCmd 타입 수용 여부(DisallowTypeCoercion): sim 에서 두 타입을 실측, 실기는 먼저 `ros2 topic info -v`/discovery 로 확인. 실패 시 fallback = C++ 경로(`igris_c_gmt_public` external policy) 논의.
- 브리지 워치독이 "마지막 명령 재발행" 이므로 모니터가 죽어도 로봇은 홀드. 반대로 브리지가 죽으면 0.5~1 s 뒤 컨트롤러 JOINT_HOLD(정상 안전 동작).
- 컨테이너 재생성 시 pip 설치 소실 → 브리지 런처가 멱등 설치.
- sim 은 `igris_c_001`, 실기는 `igris_c_IG17` 네임스페이스 — 브리지 인자로만 다름.
