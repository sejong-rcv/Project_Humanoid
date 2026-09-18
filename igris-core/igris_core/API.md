# API 사용 예시

이 문서는 애플리케이션이 직접 호출하는 `igris_core` 공개 함수와 메서드의
최소 예시입니다. `_`로 시작하는 내부 메서드와 backend protocol은 문서 대상에서
제외합니다.

실기 예시는 실제 LowCmd를 송신합니다. 호이스트 지지, 빈 동작 공간, E-stop 대기를
확인한 뒤 실행하세요. `status()`와 `recording_health()`만 호출하는 코드는 읽기
전용입니다.

## Robot

### 생성과 연결: `Robot(...)`, `with robot`

설정 파일을 넘기면 namespace, DDS XML, gain, joint limit, safety 설정을 함께
읽습니다. `with`에 들어갈 때 DDS 구독이 시작됩니다.

```python
from igris_core import Robot

robot = Robot(
    config="config/ig17.hardware.toml",
    # 코드에서 특정 축만 덮어쓸 수 있습니다.
    gains={"right_shoulder_pitch": {"kp": 200.0, "kd": 5.0}},
)

with robot:
    print(robot.status())
```

### `status()`

현재 telemetry와 controller 상태를 읽습니다. 초기화, Torque, HOME, LOW 전환이나
LowCmd 송신은 하지 않습니다.

```python
with Robot(config="config/ig17.hardware.toml") as robot:
    state = robot.status()
    print(state["mode"], state["torque_on"], state["ages_s"]["lowstate"])
```

### `recording_health()`

`record_path`를 지정한 경우 recorder의 queue와 오류 카운터를 읽습니다.

```python
with Robot(
    config="config/ig17.hardware.toml",
    record_path="runs/observe.jsonl",
) as robot:
    print(robot.recording_health())
```

### `initialize()`

신선한 telemetry를 확인한 뒤 `BMS + Motor -> Torque ON -> HOME` 순서를 수행합니다.
이미 완료된 상태라면 확인된 단계를 반복하지 않습니다.

```python
with Robot(config="config/ig17.hardware.toml") as robot:
    ready = robot.initialize()
    print(ready["initialization_actions"])
```

`initialize()`는 LOW나 Low-Level Walkmode까지 전환하지 않습니다.

### `prepare(mode="low")`

HOME 완료를 확인하고 LOW로 전환한 뒤 LowCmd writer를 준비합니다.

```python
with Robot(config="config/ig17.hardware.toml") as robot:
    robot.initialize()
    prepared = robot.prepare(mode="low")
    print(prepared["mode"], prepared["prepared"])
```

### `motion(...)`

`Motion` context를 만들고 들어갈 때 첫 LowCmd writer를 획득합니다. 빠져나오면
Joint Position Hold를 한 번 요청해 제어권을 반환합니다.

```python
with Robot(config="config/ig17.hardware.toml") as robot:
    robot.initialize()
    robot.prepare(mode="low")

    with robot.motion(
        # config의 값을 이 세션에서만 덮어쓰기
        gains={"left_shoulder_pitch": {"kp": 200.0, "kd": 5.0}},
        # "limits"는 SDK-neutral joint-limit 검사만 사용합니다.
        safety="limits",
        duration_unit="s",
    ) as motion:
        motion.move_by({"left_shoulder_pitch": -5.0}, unit="deg", duration=3)

    robot.torque_off()
```

`safety="pyroki"`는 같은 Python 환경에 `igris_pyroki`와 PyRoki/JAX 의존성이
설치되어 있어야 합니다. `safety="none"`은 선택적 safety layer만 끄며 제조사
joint-limit·parallel-link safe-set preflight는 계속 수행합니다.

### 직접 호출하는 lifecycle service 메서드

아래 메서드는 모두 `with Robot(...)` 안에서 호출하며, 반환값은 backend가 제공한
service 응답 정보입니다. 일반 애플리케이션은 `initialize()`와 `prepare()`를
우선 사용하고, 다음 호출은 명시적인 상태 전환이 필요할 때 하나씩 선택합니다.

```python
with Robot(config="config/ig17.hardware.toml") as robot:
    robot.initialize_bms_and_motors()  # init 서비스
    robot.initialize_bms()              # BMS만 초기화
    robot.initialize_motors()           # 모터만 초기화
    robot.initialize_hand()             # 제조사 hand init 서비스가 있을 때

    robot.torque_on()                   # Torque ON
    robot.torque_off()                  # Torque OFF
    robot.go_home()                     # HOME 요청

    robot.set_low_level_mode()          # LOW
    robot.set_walkmode_standby()        # WALKMODE STANDBY
    robot.set_low_level_walkmode()      # Low-Level Walkmode
    robot.set_high_level_mode()         # HIGH
    robot.set_high_level_walkmode()     # High-Level Walkmode

    robot.motion_stop()                 # motion stop 서비스
    robot.hold_position()               # Joint Position Hold 서비스
```

위 블록은 메서드별 호출 형태를 보여주기 위한 예시입니다. 실제 운용에서는 상태와
보행 정책에 맞는 호출만 실행하세요. Low-Level Walkmode 종료는 보행 정책 중지,
Joint Position Hold 확인, 호이스트 거치 후 `torque_off()` 순서로 진행합니다.

## Motion

`Motion` 메서드는 반드시 `with robot.motion() as motion:` 안에서 호출합니다.
각 segment의 `duration` 기본 단위는 초이고 quintic trajectory의 전체 시간입니다.
LowCmd 주기는 `control_rate_hz`로 별도 설정하며 기본값은 100 Hz입니다.
`duration_unit="ms"`를 선택하면 같은 숫자를 밀리초로 해석합니다.

### `move_by(changes, unit=..., duration=...)`

현재 command 기준 상대 이동입니다. 지정하지 않은 29개 축은 세션 동안 고정됩니다.

```python
with robot.motion() as motion:
    motion.move_by(
        {
            "left_shoulder_pitch": -10.0,
            "right_shoulder_pitch": -10.0,
        },
        unit="deg",
        duration=3,
    )
```

### `servo(targets, unit=..., duration=..., rebase_from_state=...)`

절대 목표로 이동합니다. 이름 매핑, IK 결과의 `q_sdk`, 31축 벡터를 받을 수
있습니다.

```python
# 필요한 관절만 절대 목표로 지정
with robot.motion() as motion:
    motion.servo(
        {"left_elbow_pitch": -0.5, "left_wrist_pitch": 0.2},
        unit="rad",
        duration=3,
    )

# 외부 IK가 반환한 SDK 순서 31축 q
ik_result = solver.solve(...)
with robot.motion() as motion:
    motion.servo(
        ik_result.q_sdk,
        unit="rad",
        duration=3,
        rebase_from_state=True,
    )
```

`rebase_from_state=True`는 지정한 축의 trajectory 시작점을 fresh motor/joint
feedback으로 다시 잡습니다. torque나 mode를 바꾸지는 않습니다.

### `wait(duration, duration_unit=...)`

현재 목표를 그대로 유지하며 지정 시간 동안 LowCmd를 계속 보냅니다.

```python
with robot.motion() as motion:
    motion.wait(1.0)          # 1초 유지
    motion.wait(500, duration_unit="ms")
```

### `return_to_start(duration=..., duration_unit=...)`

이 `Motion` 세션을 시작할 때 획득한 command 자세로 돌아갑니다.

```python
with robot.motion() as motion:
    motion.move_by({"right_shoulder_pitch": -10}, unit="deg", duration=3)
    motion.return_to_start(duration=3)
```

## 관절 이름과 gain

### `joint_index(name)`, `joint_indices(group)`

SDK 31축 순서를 직접 다루지 않고 canonical 이름과 그룹을 사용합니다.

```python
from igris_core import (
    ARM_INDICES,
    RIGHT_ARM_INDICES,
    joint_index,
    joint_indices,
)

print(joint_index("right_shoulder_pitch"))  # 22
print(joint_index("Shoulder_Pitch_R"))      # 호환 SDK 이름도 허용
print(joint_indices("right_arm"))           # (22, 23, ..., 28)
print(RIGHT_ARM_INDICES)
print(ARM_INDICES)
```

gain은 TOML의 `[motion.gains.*]` 또는 `Robot(..., gains=...)`에서 지정합니다.

```python
from igris_core import STABLE_ARM_GAINS, Robot

with Robot(
    config="config/ig17.hardware.toml",
    gains=STABLE_ARM_GAINS,
) as robot:
    print(robot.status()["gain_overrides"])
```

## Safety와 manufacturer safe-set

### `make_safety_layer(name)`

`"limits"`, `"pyroki"`, `"none"` 중 하나를 선택합니다.

```python
import numpy as np
from igris_core import make_safety_layer

target = np.zeros(31)
layer = make_safety_layer("limits")
report = layer.check(target)
print(report.accepted, report.reasons)
layer.validate(target)  # 거부 시 SafetyViolation 발생
```

### `JointLimitSafetyLayer`, `NoSafetyLayer`, `PyRokiSafetyLayer`

직접 계층을 주입할 수도 있습니다. `warmup()`, `check()`, `validate()` 세 메서드를
제공하는 객체면 `Robot.motion(safety=...)`에 넘길 수 있습니다.

```python
import numpy as np
from igris_core import JointLimitSafetyLayer, NoSafetyLayer, Robot

target = np.zeros(31)
limits = JointLimitSafetyLayer()
print(limits.check(target))

with Robot(config="config/ig17.hardware.toml") as robot:
    robot.initialize()
    robot.prepare(mode="low")
    with robot.motion(safety=limits) as motion:
        motion.wait(1)

# 선택적 PyRoki 계층을 끄는 명시적 no-op
no_safety = NoSafetyLayer()
print(no_safety.check(target).accepted)
```

### `ManufacturerSafeSet`

제조사 parallel-link polygon을 별도로 검사합니다. `kinematic_modes`의 `0`은 MS
(motor space), `1`은 PJS (joint space)입니다.

```python
from igris_core import ManufacturerSafeSet

safe_set = ManufacturerSafeSet(coefficient=0.95)
q_sdk = [0.0] * 31
kinematic_modes = [1, 1, 1, 1, 1]
reasons = safe_set.check(q_sdk, kinematic_modes)
if reasons:
    print("rejected:", reasons)
else:
    safe_set.validate(q_sdk, kinematic_modes)
```

## 커스텀 Dynamixel Hand

Hand는 몸체의 `Robot`/LowCmd와 별도의 직렬 버스를 사용합니다. 일반 애플리케이션은
motor ID와 raw count를 감추는 `HandController`를 사용합니다. 로봇 PC에서 이미
`hand_agent` daemon을 실행 중이면 외부 PC에서는 `HandController.over_ssh()`로
연결합니다.

### `HandController.over_ssh(...)`, `with hand`

context 진입 시 SSH transport를 연결하고 종료 시 연결만 닫습니다. Hand Torque를
자동으로 켜거나 끄지 않습니다.

```python
from igris_core import HandController

with HandController.over_ssh(
    host="igrisc@192.168.99.17",
    socket_path="/tmp/igris-hand.sock",
) as hand:
    print(hand.state)
```

### `state`, `read_state()`, `status()`, `error_ids()`

세 상태 조회 방식은 Hand 명령을 보내지 않습니다. `state`와 `status()`는
`read_state()`와 같은 최신 상태를 반환합니다.

```python
with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    state = hand.read_state()
    print(state["ready"])
    print(state["joints"]["right_mcp"])
    print(hand.error_ids(state))
```

### `activate(...)`

`activate()`는 `Torque OFF -> operating mode/current 설정 -> 목표 자세 -> 오류 확인
-> Torque ON` 순서를 한 번 수행합니다. 인자를 생략하면 `HandConfig`의 기본 자세와
전류 설정을 사용합니다.

```python
from igris_core import HandController

with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    report = hand.activate(
        pose_deg={
            "right_mcp": 60.0,
            "right_thumb_cmc": 310.0,
            "right_thumb_ip": 140.0,
        }
    )
    print(report["state"]["ready"])
```

### `set_pose(pose, unit=...)`

Torque가 켜진 뒤 필요한 관절만 이름으로 갱신합니다. 기본 단위는 degree이며,
`unit="raw"`일 때는 정수 encoder count를 받습니다.

```python
with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    hand.set_pose({"right_mcp": 75.0})
    hand.set_pose({"left_mcp": 1548}, unit="raw")
```

### `off(ids=...)`, `on(ids=...)`

인자를 생략하면 관리하는 여섯 motor 전체를 대상으로 합니다. 오류가 남은 motor는
`on()`이 거부합니다.

```python
with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    hand.off()          # 전체 Torque OFF
    hand.on(ids=[1])    # motor ID 1만 Torque ON
```

### `configure(...)`

operating mode와 current 파라미터는 Torque OFF 상태에서만 바꿀 수 있습니다.

```python
with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    hand.off()
    state = hand.configure(
        operating_mode=5,
        current_limit_mA=500,
        goal_current_mA=350,
    )
```

### `recover(ids=...)`

인자를 생략하면 최신 상태에서 hardware error가 검출된 motor만 reboot합니다.
복구 후 Torque는 계속 OFF이며 자동으로 다시 활성화하지 않습니다.

```python
with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    report = hand.recover()
    print(report["recovered_ids"], report["remaining_error_ids"])
```

### `HandConfig(...)`

장치, motor ID mapping, 기본 pose와 current를 애플리케이션에서 바꿀 수 있습니다.

```python
from igris_core import HandConfig, HandController

config = HandConfig(
    current_limit_mA=450,
    goal_current_mA=300,
    target_pose_deg={"right_mcp": 60.0},
)

with HandController.over_ssh(config, host="igrisc@192.168.99.17") as hand:
    print(hand.status())
```

### 로봇 PC 직접 연결: `DynamixelHand(...)`

로봇 PC에서만 raw bus API가 필요할 때 사용합니다. 일반 제어 코드는
`HandController`를 우선 사용합니다.

```python
from igris_core import DynamixelHand

with DynamixelHand(device="/dev/igris_c_hand") as bus:
    print(bus.state)
    bus.torque(False)
```

raw bus의 설정과 목표 함수도 Torque 조건과 read-back 검사를 적용합니다.

```python
with DynamixelHand(device="/dev/igris_c_hand") as bus:
    bus.torque(False)
    bus.operating_mode(5)
    bus.current_limit(500)
    bus.goal_current(350)
    bus.goal_position({1: 683}, ids=[1])
    bus.torque(True)

    # hardware error motor만 선택하려면 ids를 생략합니다.
    recovery = bus.reboot()
```

### Hand daemon과 watchdog

로봇 PC에서 Unix socket daemon을 시작합니다. watchdog은 새 hardware error를
발견하면 전체 Torque OFF 후 오류 motor만 복구하고, Torque를 자동 재활성화하지
않습니다.

```bash
python3 -m igris_core.hand_agent --daemon --activate \
  --watchdog-interval 0.5 \
  --socket /tmp/igris-hand.sock
```

외부 PC용 CLI는 기본적으로 상태만 읽습니다.

```bash
python examples/hand_remote.py
python examples/hand_remote.py activate
python examples/hand_remote.py pose --joint right_mcp=75
python examples/hand_remote.py off
python examples/hand_remote.py recover
```

daemon을 별도 프로세스가 아니라 Python에서 구성할 때는 `HandAgent`와
`HandWatchdog`을 사용할 수 있습니다.

```python
from igris_core import HandAgent, HandController, HandWatchdog

with HandController() as hand:  # 로봇 PC의 /dev/igris_c_hand 직접 연결
    agent = HandAgent(hand)
    watchdog = HandWatchdog(agent, interval_s=0.5)
    watchdog.start()
    try:
        print(watchdog.status())
        response = agent.handle_request({
            "id": 1,
            "method": "state",
            "params": {},
        })
        print(response)
    finally:
        watchdog.stop()
```

## 설정과 기록

### `load_config(path_or_mapping)`

TOML 또는 inline mapping을 읽고 알 수 없는 키와 profile/backend 불일치를 즉시
거부합니다.

```python
from igris_core.config import load_config

config = load_config("config/ig17.hardware.toml")
print(config["robot"]["namespace"])

inline = load_config({
    "execution": {"profile": "real", "backend": "manufacturer_sdk"},
})
```

### `recording_identity_metadata(config)`

검증된 설정에서 recording에 남길 실행 identity만 추출합니다.

```python
from igris_core.config import load_config
from igris_core.recording import recording_identity_metadata

config = load_config("config/ig17.sim.toml")
metadata = recording_identity_metadata(config, manifest_sha256="a" * 64)
print(metadata)
```

### `JsonlRecorder`

callback에서 plain Python record를 bounded queue에 넣고, JSONL 직렬화와 파일 쓰기는
background thread가 처리합니다. 기존 파일은 덮어쓰지 않습니다.

```python
from igris_core.recording import JsonlRecorder

with JsonlRecorder("runs/events.jsonl", metadata={"experiment": "ik_probe"}) as recorder:
    recorder.record({
        "record_type": "sample",
        "stream": "event",
        "data": {"stage": "target_sent", "joint": "left_wrist_pitch"},
    })
    print(recorder.health())
```

### `summarize_recording(path)`

기존 JSONL을 수정하지 않고 schema, 누락 필드, sequence, host interval, recorder loss를
요약합니다.

```python
from igris_core.quality import summarize_recording

report = summarize_recording("runs/observe.jsonl")
print(report["record_counts"])
print(report["loss"])
```

### `capture_quality_status(report, capture_health)`

관측 capture를 수용할 수 있는지 작은 gate로 판정합니다. telemetry 값 자체의
물리적 정확도를 판정하지는 않습니다.

```python
from igris_core.capture import capture_quality_status
from igris_core.quality import summarize_recording

report = summarize_recording("runs/observe.jsonl")
health = {"dropped_queue_full": 0, "capture_errors": 0,
          "serialization_errors": 0, "write_errors": 0, "flush_errors": 0}
quality = capture_quality_status(report, health)
print(quality["status"], quality["issues"])
```

## SDK-neutral deterministic transport

### `DeterministicMitTransport`

실제 SDK/DDS 없이 LowCmd 입력, MIT 식, feedback 진행을 재현하는 테스트용 transport입니다.
로봇이나 simulator runtime의 증거로 사용하지 않습니다.

```python
from igris_core import DeterministicMitTransport

transport = DeterministicMitTransport(fixed_timestep_s=0.001, seed=0)
transport.connect()
transport.publish({
    "q": [0.0] * 31,
    "dq": [0.0] * 31,
    "tau": [0.0] * 31,
    "kp": [50.0] * 31,
    "kd": [1.0] * 31,
    "kinematic_modes": [0, 0, 0, 0, 0],
})
transport.advance(0.01)
print(transport.snapshot()["q"])
transport.close()
```

제조사 simulator DDS adapter(`ManufacturerSimBackend`)는 runtime factory와 message
codec를 주입해야 하며, 확인되지 않은 runtime을 자동으로 가정하지 않습니다.
