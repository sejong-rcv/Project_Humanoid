# ✋ Dynamixel Hand

핸드는 몸체 DDS와 별도의 serial bus를 사용합니다.

## 설치

```bash
uv pip install -e '.[hand]'
```

몸체 DDS와 함께 사용하면:

```bash
uv pip install -e '.[dds,hand]'
```

## 로봇 PC daemon

serial port는 한 프로세스만 소유해야 합니다.

```bash
python -m igris_core.hand.agent \
  --daemon \
  --activate \
  --watchdog-interval 0.5 \
  --socket /tmp/igris-hand.sock
```

systemd 예시는 [`deploy/igris-handd.service`](../deploy/igris-handd.service)를
참조합니다. 기존 hand service가 같은 포트를 열고 있으면 중복 실행하지
않습니다.

## SSH controller

외부 PC에서 로봇 PC의 daemon을 사용합니다.

```python
from igris_core import HandController

with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    print(hand.state)
    hand.set_pose({"right_mcp": 60.0})
```

주요 메서드:

```python
hand.activate()
hand.set_pose({"right_mcp": 60.0, "right_thumb_cmc": 310.0})
hand.off()
hand.recover()
```

`recover()`는 오류가 확인된 모터만 재부팅하며 Torque ON을 자동으로 수행하지
않습니다. `activate()`, `set_pose()`, `off()`는 실제 핸드 상태를 변경합니다.

## CLI

```bash
python examples/hand_remote.py
python examples/hand_remote.py pose --joint right_mcp=60
python examples/hand_remote.py off --ids 1 2
python examples/hand_remote.py recover
```

인자를 생략하면 state 조회만 수행합니다.
