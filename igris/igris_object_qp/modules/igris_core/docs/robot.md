# 🤖 Robot 상태와 service

## 상태만 읽기

```python
from igris_core import Robot

with Robot(config="profiles/ig17.toml") as robot:
    state = robot.status()
    print({
        "fresh": state["fresh"],
        "mode": state["mode"],
        "torque_on": state["torque_on"],
        "estop": state["estop"],
        "home_progress": state["home_progress"],
        "backend": state["backend_kind"],
    })
```

`with Robot(...)`과 `status()`는 service request와 `LowCmd`를 보내지 않습니다.
`fresh`, `ages_s`, `other_writer`를 함께 확인하면 command 전 상태를 점검할
수 있습니다.

CLI:

```bash
uv run python examples/shoulder.py --config profiles/ig17.toml
```

## 명시적 service 호출

다음 메서드는 실제 장비 상태를 변경합니다.

```python
from igris_core import Robot

with Robot(config="profiles/ig17.toml") as robot:
    before = robot.status()
    if not before["fresh"] or before["estop"] or before["other_writer"]:
        raise RuntimeError(f"service preflight failed: {before}")

    response = robot.torque_off()
    after = robot.status()
    print(response)
    print(after["torque_on"])
```

사용 가능한 주요 service는 다음과 같습니다.

```python
robot.initialize_bms_and_motors()
robot.initialize_bms()
robot.initialize_motors()
robot.initialize_hand()
robot.torque_on()
robot.torque_off()
robot.go_home()
robot.set_low_level_mode()
robot.set_walkmode_standby()
robot.set_low_level_walkmode()
robot.set_high_level_mode()
robot.set_high_level_walkmode()
robot.motion_stop()
robot.hold_position()
```

service 응답은 요청 결과이고, 최종 상태는 항상 `status()`로 read-back합니다.

## 초기화와 모드 전환

`initialize()`는 필요한 초기화, Torque ON, HOME 확인을 수행합니다. 이미 fresh
telemetry로 완료된 단계는 건너뛸 수 있습니다.

```python
with Robot(config="profiles/ig17.toml") as robot:
    state = robot.initialize()
    print(state["initialization_actions"])
    print(state["mode"], state["home_progress"])

    robot.prepare(mode="low")
```

`prepare(mode="walk_low")`는 HOME 확인 후 WALK standby와 WALK_LOW 전환을
수행합니다. 보행 정책과 호이스트 조건은 호출자가 먼저 준비해야 합니다.

> ⚠️ `initialize()`, `prepare()`, `torque_on()`, `go_home()`은 로봇을 움직이거나
> controller mode를 바꿀 수 있습니다. 상태 확인만 필요하면 호출하지 않습니다.
