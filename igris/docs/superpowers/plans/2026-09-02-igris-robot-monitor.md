# igris-robot-monitor 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 실기/sim_local 의 관절 상태를 ZMQ 로 받아 viser 에서 IK ghost 와 겹쳐 보고, 명시적 토글 뒤 양팔 14축만 슬루 제한·게인 램프·안전 게이트를 거쳐 LowCmd 로 보내는 모니터링 도구.

**Architecture:** DDS 가 되는 환경(컨테이너/lerobot venv)에서 도는 `dds_zmq_bridge.py` 가 LowState→ZMQ PUB(100 Hz), ZMQ SUB→LowCmd(50 Hz, 워치독 재발행)를 담당한다. cuRobo venv 의 `igris_ik` 는 ZMQ 계약(`realtime/robot_io.py`)과 GUI 무관 제어 코어(`realtime/robot_control.py`: 상태 기계·슬루·게인 램프·게이트)를 가지고, `gui/robot_monitor.py` 가 viser 로 두 로봇을 겹쳐 그린다. 테스트는 `FakeRobot`(ZMQ 로 같은 계약을 말하는 1차 지연 모델)로 하드웨어 없이 한다.

**Tech Stack:** Python 3.11(cuRobo venv: torch/cuRobo, viser 1.0, pyzmq 27, numpy), 컨테이너/lerobot venv: cyclonedds 11.0.1 + IDL 생성 타입(`igris-lerobot/messages`), hand-rolled LowCmd 타입(`sim_local/tools/sonic/lowcmd_pub.py`).

**Spec:** `igris/docs/superpowers/specs/2026-09-02-igris-robot-monitor-design.md`

## Global Constraints

- 패키지: `/home/rcv/workspace/Project_Humanoid/igris/igris_curobo`(파이썬 패키지 `igris_ik`)(branch `feat/igris-ik-curobo`). 환경: `cd ~/workspace/curobo && source .venv/bin/activate` (editable 설치됨; 새 엔트리포인트를 추가하면 `uv pip install -e /home/rcv/workspace/Project_Humanoid/igris/igris_ik --no-deps` 재실행). `~/workspace/curobo` 수정 금지.
- SDK 31축 순서 = `igris_ik.constants.SDK_JOINT_NAMES`(waist 3, L leg 6, R leg 6, L arm 7, R arm 7, neck 2). 팔 = `ARM_SDK_INDICES`(15..28).
- **벤더 홀드 게인(31축, `sim_local/params_sonic_vendor.yaml`)** — 이 값을 그대로 상수로 쓴다:
  - kp: `[121.51457, 660.634418, 230.579719, 118.435253, 122.136354, 121.51457, 118.435253, 93.373568, 77.634366, 118.435253, 122.136354, 121.51457, 118.435253, 93.373568, 77.634366, 121.51457, 121.51457, 121.51457, 121.51457, 30.0, 30.0, 30.0, 121.51457, 121.51457, 121.51457, 121.51457, 30.0, 30.0, 30.0, 0.0, 0.0]`
  - kd: `[6.077864, 34.67, 12.1, 15.079645, 10.367256, 6.077864, 15.079645, 14.863025, 12.355893, 15.079645, 10.367256, 6.077864, 15.079645, 14.863025, 12.355893, 6.077864, 6.077864, 6.077864, 6.077864, 3.0, 3.0, 3.0, 6.077864, 6.077864, 6.077864, 6.077864, 3.0, 3.0, 3.0, 0.0, 0.0]`
  - 팔 명령 초기 게인(슬라이더 초기값): 어깨·팔꿈치(15..18, 22..25) kp 121.51457/kd 6.077864, 손목(19..21, 26..28) kp 30.0/kd 3.0(벤더 배열 그대로). 상한 = 초기값 ×1.5(손목 45/4.5, 어깨·팔꿈치 182.27/9.12), 하한 0.
- ZMQ 계약(JSON single-frame, UTF-8, 값은 float 리스트):
  - 상태(브리지 PUB, 기본 `tcp://*:5560`): `{"seq": int, "t_wall": float, "t_robot": float|null, "ns": str, "q": [31], "dq": [31], "tau": [31], "mode": str|null}`
  - 명령(브리지 SUB bind, 기본 `tcp://*:5561`; 모니터 PUB connect): `{"seq": int, "t_wall": float, "q": [31], "dq": [31], "kp": [31], "kd": [31], "kinematic_modes": [5]}` (kinematic_modes 값 1 = PJS)
- 안전 규칙(spec §3): 도구는 제어 모드를 바꾸지 않는다. Arm 시 31축 스냅샷 홀드, Follow 시 팔 14축만 슬루 제한 이동, STOP/게이트는 **마지막 명령값**에서 동결, Disarm 은 송신 중단(브리지가 마지막 명령 재발행).
- 커밋 메시지 끝에:
  ```
  Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01DGEdiBUMWxxPhkj4mRmRSc
  ```
- 테스트: `python -m pytest <files> -v`. GPU 필요 테스트는 `tests/cuda.py` 의 `CUDA_AVAILABLE` 로 skip. 기존 스위트(105 passed / 3 skipped) 유지.
- sim_local 스택은 현재 떠 있음(컨테이너 `igris-sim`, IP `172.17.0.2`, NS `igris_c_001`, HIGH_LEVEL HOME 기립 z≈0.88). 컨테이너 안 python3 에 cyclonedds 11.0.1 + pyzmq 설치됨(재생성 시 소실 → 런처가 멱등 설치). 컨테이너 안에서 `PYTHONPATH=/igris/igris-lerobot` 이면 `from messages.igris_c_msgs import LowState` 가 sim lowstate 를 ~400 Hz 로 읽는다(검증됨).

---

## 파일 구조

```
igris/igris_curobo/
  src/igris_ik/realtime/robot_io.py        [T1] ZMQ 계약(직렬화/검증), RobotStateSubscriber, RobotCommandPublisher, FakeRobot
  src/igris_ik/realtime/robot_control.py   [T3] ArmController 상태 기계(GUI 무관), 벤더 게인 상수, 슬루/램프/게이트
  src/igris_ik/gui/robot_monitor.py        [T4] viser: 측정 로봇 + IK ghost + 패널, CSV 로깅
  src/igris_ik/cli.py                      [T4] igris-robot-monitor, [T1] igris-fake-robot
  tools/dds_zmq_bridge.py                  [T2] DDS↔ZMQ 브리지(패키지 밖, cyclonedds 환경에서 실행)
  tests/test_robot_io.py [T1], tests/test_robot_control.py [T3], tests/test_robot_monitor.py [T4]
igris/sim_local/start_dds_bridge.sh        [T2] 컨테이너 안에서 브리지 실행(멱등 pip)
igris/igris_curobo/README.md                   [T5] "로봇 모니터" 절 + sim/실기 절차
```

---

### Task 1: ZMQ 로봇 I/O 계약과 FakeRobot

**Files:**
- Create: `src/igris_ik/realtime/robot_io.py`
- Modify: `src/igris_ik/cli.py`, `pyproject.toml`(엔트리 `igris-fake-robot`)
- Test: `tests/test_robot_io.py`

**Interfaces:**
- Produces:
  - `RobotState(seq:int, t_wall:float, t_robot:float|None, ns:str, q:np.ndarray[31], dq:np.ndarray[31], tau:np.ndarray[31], mode:str|None)` frozen; `to_json() -> bytes`, `from_json(payload) -> RobotState`(검증: 길이 31, finite, seq int; 실패 ValueError).
  - `RobotCommand(seq, t_wall, q[31], dq[31], kp[31], kd[31], kinematic_modes[5])` frozen; `to_json`/`from_json` 동일 규칙(kp/kd ≥ 0, kinematic_modes ∈ {0,1}).
  - `RobotStateSubscriber(endpoint, recv_timeout_ms=200)`: SUB(빈 토픽, CONFLATE=1), `receive() -> RobotState|None`, `dropped_malformed`, `last_state`, `age_s()`, `close()`.
  - `RobotCommandPublisher(endpoint)`: PUB connect, `send(cmd: RobotCommand)`, `close()`.
  - `FakeRobot(state_bind="tcp://*:5560", cmd_bind="tcp://*:5561", hz=100.0, tau_s=0.08, q0=default31)`: 스레드로 (a) 명령 SUB(bind) 최신값 유지, (b) 1차 지연 모델 `q += (q_cmd − q)·min(1, dt/tau_s)`(kp>0 인 축만; kp=0 축은 그대로), `dq = Δq/dt`, `tau = kp·(q_cmd−q)`, 상태 PUB(bind) `hz` 로 발행, `mode="FAKE"`. `start()`, `stop()`, `snapshot() -> RobotState`. 명령을 받기 전엔 `q0` 유지.
  - CLI `igris-fake-robot [--state-bind] [--cmd-bind] [--hz] [--tau-s]`: 종료까지 실행.

- [ ] **Step 1: 실패 테스트**

```python
# tests/test_robot_io.py
from __future__ import annotations
import json, socket, time, unittest
import numpy as np
from igris_ik.realtime.robot_io import (FakeRobot, RobotCommand, RobotCommandPublisher, RobotState, RobotStateSubscriber)

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

def _cmd(q, kp=100.0, kd=5.0, seq=1) -> RobotCommand:
    return RobotCommand(seq=seq, t_wall=time.time(), q=np.asarray(q, float), dq=np.zeros(31), kp=np.full(31, kp), kd=np.full(31, kd), kinematic_modes=np.ones(5, int))

class ContractTest(unittest.TestCase):
    def test_state_round_trip_and_validation(self) -> None:
        s = RobotState(seq=3, t_wall=1.5, t_robot=None, ns="igris_c_001", q=np.arange(31.0), dq=np.zeros(31), tau=np.zeros(31), mode=None)
        back = RobotState.from_json(s.to_json())
        np.testing.assert_array_equal(back.q, s.q); self.assertEqual(back.seq, 3); self.assertIsNone(back.mode)
        bad = json.loads(s.to_json()); bad["q"] = bad["q"][:30]
        with self.assertRaises(ValueError): RobotState.from_json(json.dumps(bad))
        bad = json.loads(s.to_json()); bad["q"][0] = "nan"
        with self.assertRaises(ValueError): RobotState.from_json(json.dumps(bad))

    def test_command_round_trip_and_validation(self) -> None:
        c = _cmd(np.zeros(31)); back = RobotCommand.from_json(c.to_json())
        np.testing.assert_array_equal(back.kp, c.kp); self.assertEqual(list(back.kinematic_modes), [1]*5)
        bad = json.loads(c.to_json()); bad["kp"][2] = -1.0
        with self.assertRaises(ValueError): RobotCommand.from_json(json.dumps(bad))
        bad = json.loads(c.to_json()); bad["kinematic_modes"] = [1, 1, 1, 1, 2]
        with self.assertRaises(ValueError): RobotCommand.from_json(json.dumps(bad))

class FakeRobotTest(unittest.TestCase):
    def test_fake_robot_follows_commands_and_streams_state(self) -> None:
        sp, cp = _free_port(), _free_port()
        robot = FakeRobot(state_bind=f"tcp://127.0.0.1:{sp}", cmd_bind=f"tcp://127.0.0.1:{cp}", hz=200.0, tau_s=0.05)
        robot.start()
        sub = RobotStateSubscriber(f"tcp://127.0.0.1:{sp}", recv_timeout_ms=500)
        pub = RobotCommandPublisher(f"tcp://127.0.0.1:{cp}")
        try:
            first = None
            for _ in range(20):
                first = sub.receive()
                if first is not None: break
            self.assertIsNotNone(first); self.assertEqual(first.mode, "FAKE")
            target = first.q.copy(); target[15] += 0.5; target[29] += 0.5   # arm joint and neck
            kp = np.full(31, 100.0); kp[29] = 0.0                            # neck kp 0 -> must not move
            t0 = time.time(); last = first
            while time.time() - t0 < 1.0:
                pub.send(RobotCommand(seq=int(time.time()*1e3), t_wall=time.time(), q=target, dq=np.zeros(31), kp=kp, kd=np.full(31, 5.0), kinematic_modes=np.ones(5, int)))
                st = sub.receive()
                if st is not None: last = st
                time.sleep(0.01)
            self.assertLess(abs(last.q[15] - target[15]), 0.02)
            self.assertLess(abs(last.q[29] - first.q[29]), 1e-6)
            self.assertGreater(last.seq, first.seq); self.assertLess(sub.age_s(), 0.5)
        finally:
            sub.close(); pub.close(); robot.stop()

if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_robot_io.py -v` → ImportError.

- [ ] **Step 3: 구현** — `robot_io.py`: `zmq_source.py` 의 소켓 옵션 패턴(CONFLATE, LINGER 0, RCVTIMEO)과 검증 헬퍼 스타일을 따른다. FakeRobot 은 `threading.Thread(daemon=True)` 두 개(cmd 수신, 상태 발행) + `threading.Lock` 으로 `q_cmd/kp` 공유. 상태 발행 루프는 `time.perf_counter` 기반 고정 주기. `stop()` 은 join(timeout 2 s) 후 소켓/컨텍스트 close.

- [ ] **Step 4: 통과 확인 + 전체 스위트** — `python -m pytest tests/test_robot_io.py -v`, `python -m pytest tests -q`.

- [ ] **Step 5: 커밋** — `feat(igris_ik): 로봇 상태/명령 ZMQ 계약과 FakeRobot`.

---

### Task 2: DDS↔ZMQ 브리지 (컨테이너/실기 공용 스크립트)

**Files:**
- Create: `igris/igris_curobo/tools/dds_zmq_bridge.py`
- Create: `igris/sim_local/start_dds_bridge.sh`
- Test: `igris/igris_curobo/tests/test_dds_bridge_logic.py`(GPU-free, DDS 없이 로직만)

**Interfaces:**
- Consumes: Task 1 의 JSON 계약(브리지는 `igris_ik` 를 import 하지 않는다 — 컨테이너에 없음 — 계약을 **같은 스키마로 독립 구현**하고, 테스트가 두 구현의 왕복 호환을 확인한다).
- Produces: 스크립트 인자 `--ns igris_c_001 --state-port 5560 --cmd-port 5561 --state-hz 100 --cmd-hz 50 --cmd-types simlocal|generated --watchdog-ms 200 --cyclonedds-uri <file>`. 로직 함수(테스트 대상, 파일 상단에 순수 함수로): `decimate(last_pub_t, now, hz) -> bool`, `lowstate_to_dict(sample, ns, t_wall) -> dict`, `dict_to_lowcmd(d, LowCmdT, MotorCmdT, HeaderT, KinematicModeT, seq) -> LowCmd`, `WatchdogPolicy(watchdog_s).next_cmd(now, latest_cmd_dict, latest_cmd_t) -> dict|None`(명령 없으면 None; 최신 명령이 watchdog 보다 오래됐어도 **마지막 명령 반환**).
- 타입 로딩: `--cmd-types simlocal` → `sys.path` 에 `/igris/sim_local/tools/sonic` 추가 후 `from lowcmd_pub import LowCmd, MotorCmd, Header, KinematicMode`(이름은 파일에서 확인해 맞춘다); `generated` → `PYTHONPATH=/igris/igris-lerobot` 전제, `from messages.igris_c_msgs import LowCmd, ...`. LowState 는 항상 `messages.igris_c_msgs.LowState`(sim 400 Hz 검증됨). 컨테이너 밖(실기)에서는 경로가 `/home/rcv/workspace/Project_Humanoid/igris/...` 이므로 `--igris-root` 인자로 루트를 받는다(기본 `/igris`).
- DDS: `DomainParticipant(0)`; reader `Topic(dp, f"{ns}/rt/lowstate", LowState)` QoS BestEffort/KeepLast(5); writer `Topic(dp, f"{ns}/rt/lowcmd", LowCmd)` QoS BestEffort/Volatile/KeepLast(5)(`lowcmd_pub.py` 의 QoS 를 그대로). `robotstate`(`{ns}/rt/robotstate`) 는 타입이 확인되면 `mode` 문자열로 넣고, 아니면 null.
- 루프: 단일 스레드 폴링(`reader.take()` 드레인 → 최신만, ZMQ SUB `NOBLOCK` 드레인 → 최신 명령, 상태 PUB decimate, 명령 writer `cmd_hz` 로 `WatchdogPolicy` 결과 발행). Ctrl-C 로 종료. 5 s 마다 요약(lowstate Hz, 발행 Hz, 명령 age, malformed 수).
- `start_dds_bridge.sh`: `docker exec igris-sim`(TTY 분기는 `ctl.sh` 패턴) 로 `cyclonedds==11.0.1`, `pyzmq` 멱등 설치 후 `ROS/CYCLONEDDS_URI/PYTHONPATH=/igris/igris-lerobot` 설정하고 `python3 /igris/igris_curobo/tools/dds_zmq_bridge.py --ns igris_c_001 --cmd-types ${CMD_TYPES:-simlocal} "$@"` 실행. 호스트에서 접속 IP 는 `docker inspect -f '{{.NetworkSettings.IPAddress}}' igris-sim` 로 출력.

- [ ] **Step 1: 실패 테스트** — `tests/test_dds_bridge_logic.py`: 스크립트를 `importlib.util.spec_from_file_location` 로 로드(모듈 상단에서 cyclonedds 를 import 하지 않도록, DDS import 는 `main()` 안에서). 테스트: `decimate` 가 100 Hz 에서 1 s 에 100±2 회 True; `WatchdogPolicy` 가 명령 없음→None, 최신→그 명령, 오래됨→마지막 명령; `lowstate_to_dict` 가 가짜 sample 객체(joint_state[i].q/dq/tau, header.seq/sec/nanosec)를 계약 dict 로 바꾸고 `RobotState.from_json(json.dumps(d))`(igris_ik 쪽)이 받아들임; `dict_to_lowcmd` 가 가짜 타입 클래스(dataclass)로 31개 motors 의 id=i, q/kp/kd 를 채우고 kinematic_modes 5개를 PJS 로 채움.
- [ ] **Step 2: 실패 확인.**
- [ ] **Step 3: 구현.** `main()` 에서만 DDS import. 예외는 로그 후 계속(malformed 명령은 카운트).
- [ ] **Step 4: sim 실측(필수, 보고서에 기록)** — 컨테이너 안에서 `start_dds_bridge.sh` 실행 후 호스트에서 `igris_ik.realtime.robot_io.RobotStateSubscriber("tcp://172.17.0.2:5560")` 로 상태 수신 Hz 확인(≈100). 그다음 **명령 경로**: 호스트에서 `RobotCommandPublisher("tcp://172.17.0.2:5561")` 로 현재 측정 q 를 31축 홀드 명령(벤더 게인, PJS)으로 50 Hz 송신 → 컨테이너 sim 로그(`sim_local/logs/sim.log`)에 `LowCmd: 50 Hz` 가 찍히는지 확인(찍히면 타입 수용). `--cmd-types generated` 로도 반복해 표에 기록. **`mode low` 전환은 하지 않는다**(Task 5 절차에서 조작자가 한다). 실측 후 명령 송신을 멈추고 브리지를 내린다(브리지 종료 시 마지막 명령 재발행도 멈춤 — HIGH 모드라 무해).
- [ ] **Step 5: 통과 확인 + 커밋** — `feat(igris): DDS↔ZMQ 브리지(LowState→PUB 100 Hz, SUB→LowCmd 50 Hz 워치독) + sim 런처`.

---

### Task 3: ArmController 제어 코어 (GUI 무관)

**Files:**
- Create: `src/igris_ik/realtime/robot_control.py`
- Test: `tests/test_robot_control.py`

**Interfaces:**
- Produces:
  - 상수 `VENDOR_HOLD_KP`, `VENDOR_HOLD_KD`(31, Global Constraints 값), `ARM_GROUPS = {"shoulder": [15,16,17,22,23,24], "elbow": [18,25], "wrist": [19,20,21,26,27,28]}`, `ARM_GAIN_INIT = {"shoulder": (121.51457, 6.077864), "elbow": (121.51457, 6.077864), "wrist": (30.0, 3.0)}`, `ARM_GAIN_MAX = {g: (kp*1.5, kd*1.5)}`.
  - `ControlConfig(cmd_hz=50.0, slew_rad_s=1.0, gain_ramp_s=0.5, state_timeout_s=0.3, max_track_error_rad=0.5, ik_residual_gate_m=0.05, ik_residual_gate_frames=30)`.
  - `class ArmController(config, joint_lower[31], joint_upper[31])`: 상태 `mode ∈ {"DISARMED","ARMED","FOLLOWING"}`; 메서드 `arm(state: RobotState)`, `disarm()`, `follow()`, `stop(reason)`, `set_gains(group, kp, kd)`(즉시 목표, 램프는 tick 에서), `set_slew(rad_s)`, `tick(now, state: RobotState|None, ik_q_arm: np.ndarray[14]|None, ik_ok: bool, ik_hand_error_m: float) -> RobotCommand|None`(DISARMED 이면 None; ARMED 이면 홀드 명령; FOLLOWING 이면 슬루 이동 명령), `last_trip: str|None`, `q_cmd` 속성(31).
  - 게이트(tick 안, FOLLOWING 에서만): `state is None or now − state.t_wall > state_timeout_s` → stop("state_timeout"); `max|q_cmd[arm] − state.q[arm]| > max_track_error_rad` → stop("tracking_error"); `not ik_ok` → stop("ik_collision"); `ik_hand_error_m > ik_residual_gate_m` 가 연속 `ik_residual_gate_frames` → stop("ik_residual").
  - 게인 램프: 각 팔 축 kp/kd 가 목표로 `gain_ramp_s` 동안 선형 이동. 비팔 17축은 벤더 홀드 상수 고정. 목(29,30) kp/kd 0.
  - 명령: `q=q_cmd, dq=0, kp/kd=현재 램프값, kinematic_modes=[1]*5, seq 증가`.

- [ ] **Step 1: 실패 테스트** — `tests/test_robot_control.py`(GPU-free, `RobotState` 를 직접 만들어 사용):
  1. DISARMED tick → None. `arm(state)` → ARMED, tick 명령 q == state.q 전체, kp[0..2] == 벤더 waist, kp[29]==0, kinematic_modes 전부 1.
  2. `follow()` 후 ik_q_arm = q_hold_arm + 0.5 → 20 tick(dt=0.02, slew 1.0) 동안 각 tick |Δq| ≤ 0.02+1e-9, 20 tick 뒤 이동량 ≈ 0.4; 비팔 17축은 q_hold 그대로.
  3. `stop()` → ARMED 이고 명령 q 가 마지막 명령값에서 동결(측정값이 달라도).
  4. 게이트: state 오래됨 → "state_timeout"; 측정이 명령에서 0.6 rad 벌어짐 → "tracking_error"; ik_ok False → "ik_collision"; hand_error 0.1 이 30 tick → "ik_residual"(29 tick 은 아님).
  5. 게인 램프: set_gains("shoulder", 150, 7) → 0.25 s 뒤 중간값, 0.5 s 뒤 도달; 상한 초과 요청은 clip; 음수 ValueError.
  6. 관절 한계 클램프: ik 목표가 upper 를 넘으면 명령은 upper.
  7. `disarm()` → DISARMED, tick None.
- [ ] **Step 2: 실패 확인.** — [ ] **Step 3: 구현.** — [ ] **Step 4: 통과 + 전체 스위트.** — [ ] **Step 5: 커밋** — `feat(igris_ik): ArmController 상태 기계(홀드/슬루/게인 램프/안전 게이트)`.

---

### Task 4: viser 로봇 모니터 + CLI

**Files:**
- Create: `src/igris_ik/gui/robot_monitor.py`
- Modify: `src/igris_ik/cli.py`, `pyproject.toml`(엔트리 `igris-robot-monitor`), `src/igris_ik/gui/__init__.py`
- Test: `tests/test_robot_monitor.py`

**Interfaces:**
- Consumes: `RobotStateSubscriber`, `RobotCommandPublisher`(T1), `ArmController`, 상수(T3), `UpperBodyIK`/`IKConfig`/`UpperBodyTargets`, 기존 `gui/viser_app.py` 의 URDF 로딩·`update_cfg`·transform control 패턴과 `gui/_viser_compat.py`.
- Produces:
  - `class RobotMonitor(ik: UpperBodyIK, state_endpoint, cmd_endpoint, *, port=8083, control: ControlConfig, log_dir=Path("~/igris_monitor_logs"))`: 스레드 1(수신+제어 50 Hz: state 수신 → controller.tick → 명령 송신 → CSV), viser 갱신은 기존 `_LatestRenderWorker` 패턴으로 30 Hz. `start()`, `close()`, `snapshot() -> dict`(수신 Hz, 지연, 모드, 팔 오차 max/mean, controller.mode, last_trip, 게인).
  - viser 구성: 측정 로봇(불투명, URDF 비주얼) + IK ghost(파랑 반투명) 둘 다 pelvis 원점 고정; transform control 3개(좌/우 손·머리; 초기값 = 측정 자세 FK). 패널: 텍스트(상태·Hz·오차), 버튼 `Sync IK to robot`, `Arm`, `Follow IK`, `STOP`, `Disarm`, `Record`, 슬라이더 `slew_rad_s`(0.1~3.0), 그룹별 `kp/kd`(0~max).
  - IK 는 컨트롤 드래그 콜백에서 solve(기존 `BimanualIKViewer._apply_targets` 패턴, `UpperBodyIK` RLock 이 스레드 안전 보장). `ik_q_arm = result.q_sdk[ARM_SDK_INDICES]`, `ik_ok = result.collision_free`, `ik_hand_error_m = diagnostics.max_hand_position_error_m`.
  - CSV 헤더: `t_wall, seq, mode, trip, ik_q_15..28, cmd_q_15..28, q_0..30, dq_0..30, tau_0..30, kp_15..28, kd_15..28`.
  - CLI: `igris-robot-monitor --state tcp://172.17.0.2:5560 --cmd tcp://172.17.0.2:5561 [--port 8083] [--neck-mode fixed|ik] [--slew 1.0] [--log-dir]`.
- [ ] **Step 1: 테스트** — `tests/test_robot_monitor.py`: GPU 게이트. FakeRobot(임의 포트) + `RobotMonitor`(viser port 임의) 를 헤드리스로 띄우고 GUI 대신 메서드 호출: `monitor.arm()` → 0.3 s 뒤 FakeRobot 상태가 유지(정지); 손 타깃을 +5 cm 옮기는 `monitor.set_hand_targets(...)` 후 `monitor.follow()` → 2 s 뒤 명령 팔 q 가 IK 해에 수렴(오차 < 0.01 rad)하고 FakeRobot 측정이 명령을 따름(< 0.05 rad); `monitor.stop()` 뒤 명령 동결; CSV 파일이 생기고 행 수 > 50. 총 실행 ≤ 40 s.
- [ ] **Step 2~4: 실패 확인 → 구현 → 통과(전체 스위트 포함).**
- [ ] **Step 5: 커밋** — `feat(igris_ik): viser 로봇 모니터(측정 로봇+IK ghost 오버레이, 양팔 명령 토글, CSV 로깅)`.

---

### Task 5: sim_local 종단 검증과 README

**Files:**
- Modify: `igris/igris_curobo/README.md`("로봇 모니터" 절), `igris/sim_local/README.md`(브리지 한 줄)
- 산출: `/home/rcv/.claude/jobs/c644ff6f/tmp/monitor_sim_e2e.md`(절차·수치 기록)

- [ ] **Step 1: 절차 실행(sim)** — (1) `igris/sim_local/start_dds_bridge.sh` (컨테이너, NS igris_c_001, cmd-types = Task 2 에서 수용 확인된 값), (2) 호스트 `igris-robot-monitor --state tcp://172.17.0.2:5560 --cmd tcp://172.17.0.2:5561 --port 8083`, (3) viser 에서 `Arm`(홀드 명령 시작, 브리지 로그에 명령 수신 확인, sim 로그에 `LowCmd: 50 Hz`), (4) `./ctl.sh mode low` → 5 s 마다 `base_odom z` 확인, 10 s 동안 z ≥ 0.7 유지, (5) `Follow IK` → 왼손 타깃 +5 cm(x) → CSV 에서 측정 팔 q 가 명령을 따라가는지(정상상태 오차 < 0.05 rad, 수렴 시간 기록), (6) `STOP` → 명령 동결 확인, (7) `./ctl.sh mode home` 으로 복귀. 실패 시(넘어짐 등) 원인·로그를 기록하고 `bringup.sh` 로 복구.
- [ ] **Step 2: README** — 구조 그림, 두 환경(sim/실기)별 브리지 실행법, 모니터 CLI, 안전 규칙(모드 전환은 조작자, Arm→mode low 순서, STOP 의미, 게이트 목록), 첫 실기 권장값(슬루 0.5, ±3 cm), 측정 결과 표(수렴 시간·정상상태 오차).
- [ ] **Step 3: 커밋** — `docs(igris_ik): 로봇 모니터 sim 종단 검증 절차와 결과`.
