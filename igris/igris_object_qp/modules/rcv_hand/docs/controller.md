# 🎛️ Semantic controller

`rcv_hand.controller.HandController`는 모터 ID와 raw position count를 숨기고
RCV Hand의 이름 기반 API를 제공합니다.

## Joint mapping

| Joint | Motor ID |
| --- | ---: |
| `left_mcp` | 4 |
| `left_thumb_cmc` | 5 |
| `left_thumb_ip` | 6 |
| `right_mcp` | 1 |
| `right_thumb_cmc` | 2 |
| `right_thumb_ip` | 3 |

Pose 입력은 기본적으로 degree 단위의 mapping입니다.

```python
from rcv_hand import HandController

with HandController() as hand:
    hand.set_pose({"left_mcp": 136.0, "right_mcp": 60.0})
```

## 주요 sequence

- `configure()`: Torque OFF 상태에서 mode/current 설정 후 readback
- `activate()`: configure → named pose → Torque ON sequence
- `set_pose()`: 지정한 joint pose 적용
- `off()`: 지정 motor 또는 전체 Torque OFF
- `recover()`: 현재 오류가 있는 motor만 reboot하고 결과 state 반환

`recover()`는 Torque ON을 자동으로 수행하지 않습니다. 복구 후 다시 운용하려면
operator가 `activate()` 또는 별도의 Torque sequence를 명시적으로 실행해야
합니다.

## Hand modes and default pose

`HandController`는 손 상태를 다음 세 가지 의미로 구분합니다.

| API | Torque | 제어 파라미터 | 용도 |
| --- | --- | --- | --- |
| `free()` | OFF | 없음 | 안전 정지 또는 수동 조작 전 출력 해제 |
| `compliant(profile="mcc")` | MCP만 ON | 기존 MCC, 기본 100 mA | 박스 파지용 기존 세팅 |
| `hold()` | 6개 ON | 기본 P=1100, Current Limit=500 mA | 정상 위치 hold |

초기 자세를 잡을 때는 웹 GUI에서 `hold()`를 먼저 적용한 뒤 Target degree를
`set_pose()`로 명시적으로 전송합니다. 목표각은 GUI에서 joint별로 적용하거나
전체 적용할 수 있습니다. 실제 기구적 joint limit은 모델에 자동으로 추정하지
않으므로 operator가 각도를 확인해야 합니다. 웹 GUI의 `right_mcp`는 물리 joint
기준 signed angle을 사용하고, 현재 조립 기준 MCP 부호를 signed motor Goal
Position으로 그대로 전달합니다. 저수준 `HandController.set_pose()` API는 기존
motor-axis degree 계약을 유지합니다. `DEFAULT_MCP_AXIS_SIGNS`는 토크 추정용
URDF 축 부호이며 GUI 명령 변환과는 별개입니다.

```python
from rcv_hand import HandController

with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    hand.hold()
    # 명시한 목표각으로 이동:
    hand.set_pose({"left_mcp": 120.0, "right_mcp": 60.0})
    # 원하는 위치에서 현재 pose를 저장:
    hand.save_default_pose()

    # 다음 activate()부터 저장된 pose를 사용:
    hand.activate()
```

`save_default_pose()`에 pose를 주지 않으면 모든 joint의 현재 각도를 저장합니다.
기본 파일은 `~/.config/rcv_hand/default_pose.json`이며, SSH 사용 시 robot-PC의
daemon이 파일을 소유합니다. `activate()`는 명시적 `pose_deg`가 없을 때 저장된
pose를 사용하고, 저장 파일이 없으면 `HandConfig.target_pose_deg`를 사용합니다.

## MCP 보조 정보

`read_state()`는 MCP joint에 대해 goal/present position과 current를 이용한
actuator torque approximation을 추가할 수 있습니다. 이 값은 palm force가
아니며, 접촉력이나 payload 검증 결과로 해석하면 안 됩니다.

## SSH bus

```python
with HandController.over_ssh(
    host="igrisc@192.168.99.17",
    socket_path="/tmp/igris-hand.sock",
) as hand:
    print(hand.state)
```

`over_ssh()`는 local serial bus를 열지 않고 `SshHandTransport`를 사용합니다.
