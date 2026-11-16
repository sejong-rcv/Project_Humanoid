# 🎯 Motion

## LOW에서 위치 명령

`prepare(mode="low")` 후 `motion()`을 열어야 `LowCmd`를 송신할 수 있습니다.
`move_by()`는 상대 이동, `servo()`는 절대 target입니다.

```python
from igris_core import Robot

with Robot(config="profiles/ig17.toml") as robot:
    robot.initialize()
    robot.prepare(mode="low")

    with robot.motion() as motion:
        result = motion.move_by(
            {"left_shoulder_pitch": -5.0},
            unit="deg",
            duration=3,
        )
        print(result)
        motion.return_to_start(duration=3)
```

지원 입력:

- joint-name mapping: `{"left_shoulder_pitch": -0.1}`
- 31축 radian vector
- `q_sdk` 속성을 가진 IK 결과

```python
with robot.motion() as motion:
    result = motion.servo(
        {
            "left_shoulder_pitch": -0.17,
            "right_shoulder_pitch": -0.17,
        },
        unit="rad",
        duration=3,
    )
```

관절 이름과 순서는 `URDF_JOINT_NAMES`, `SDK_JOINT_NAMES`,
`JOINT_NAME_TO_INDEX`에서 확인합니다.

## WALK_LOW overlay

WALK_LOW에서는 보행 정책의 최신 full frame을 유지하고 session이 소유한 축만
overlay합니다. 기본 소유 범위는 arms입니다.

```python
with Robot(config="profiles/ig17.toml") as robot:
    robot.initialize()
    robot.prepare(mode="walk_low")
    with robot.motion() as motion:
        motion.move_by(
            {"right_shoulder_pitch": -5.0},
            unit="deg",
            duration=3,
        )
```

소유 범위를 변경할 수 있습니다.

```python
with robot.motion(owned_joints=["arms", "neck"]) as motion:
    motion.move_by({"neck_yaw": 3.0}, unit="deg", duration=3)
```

`owned_joints="all"`은 WALK_LOW full-frame authority를 명시적으로 요청합니다.

### 정책으로 overlay 반환

기본 context 종료는 vendor `Joint Position Hold`를 요청합니다. 보행 정책을
계속 실행해야 하는 경우에만 `exit_policy="release_overlay"`를 명시합니다.
이 옵션은 `WALK_LOW`에서만 가능하며, 종료 순간에도 fresh external policy LowCmd
frame이 관측될 때에만 이 프로세스의 publisher를 내립니다. 허리·하지·head target을
새로 쓰거나 vendor Hold를 보내지 않습니다.

```python
with Robot(config="profiles/ig17.toml") as robot:
    robot.prepare(mode="walk_low")  # active WALK_LOW면 service 없이 attach
    with robot.motion(
        owned_joints=["arms"],
        exit_policy="release_overlay",
    ) as motion:
        motion.servo({"right_shoulder_pitch": -0.17}, duration=1.0)
```

external policy frame이 없거나 stale이면 release는 거절되고 기존 Hold 경로가
사용됩니다. 따라서 이 옵션은 외부 정책의 실제 LowCmd 수신이 확인된 조합에서만
사용합니다.

## IK 결과

`igris-core`는 IK를 다시 풀지 않습니다. `q_sdk` 또는 31축 radian vector를
검증한 뒤 trajectory로 송신합니다.

```python
ik_result = planner_result  # q_sdk를 제공하는 외부 IK 결과

with robot.motion() as motion:
    result = motion.servo(ik_result.q_sdk, duration=3)
```

전체 31축 vector는 `owned_joints="all"`이 필요할 수 있습니다. WALK_LOW에서
부분 제어를 할 때는 joint mapping을 사용합니다.

## 명령 결과

`motion` 결과와 `robot.status()["last_motion_result"]`에서 적용 target,
projection 여부, 중단 이유를 확인합니다.

기본 context 종료 시 position hold를 시도하므로 예외가 발생해도 상태를 다시
읽어 종료 상태를 확인합니다. `WALK_LOW`의 명시적 `release_overlay`만 위의
정책 인계 규칙을 따릅니다.
