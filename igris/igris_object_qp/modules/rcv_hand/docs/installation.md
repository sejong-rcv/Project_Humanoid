# 📦 설치와 실행

## 설치

```bash
uv pip install -e .
```

실제 Dynamixel bus를 사용할 때만 SDK extra를 추가합니다.

```bash
uv pip install -e '.[hardware]'
```

`rcv_hand`는 Python `>=3.10`을 지원하며 기본 패키지에는 body DDS 의존성이
없습니다.

## 테스트

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -p no:cacheprovider
```

테스트는 fake bus/RPC를 사용하므로 실제 serial device가 필요하지 않습니다.

## Robot-PC daemon

```bash
python -m rcv_hand.agent \
  --daemon \
  --activate \
  --watchdog-interval 0.5 \
  --socket /tmp/igris-hand.sock
```

systemd 예시는 [`../deploy/igris-handd.service`](../deploy/igris-handd.service)에
있습니다. 실제 설치 전에는 `WorkingDirectory`, `PYTHONPATH`, Python runtime을
robot-PC 환경에 맞춰 확인해야 합니다.

## 외부 PC

외부 PC에는 `rcv_hand`를 설치하고, robot-PC에는 daemon을 실행합니다.

```python
from rcv_hand import HandController

with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    print(hand.state)
```

외부 PC의 controller는 SSH를 통해 JSON RPC를 전달하며 serial device를 직접
소유하지 않습니다.
