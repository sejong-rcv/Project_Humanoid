# ✋ rcv_hand

RCV Hand용 독립 Dynamixel 제어 모듈입니다.

- 몸체의 `igris_core`와 독립된 Python 패키지
- XC330 계열 Dynamixel 6개를 하나의 serial bus로 제어
- 로봇 PC daemon과 외부 PC용 SSH transport 제공
- 기본 명령은 state 조회이며, 상태 변경 명령은 명시적으로 실행

## ✨ 기능

| 기능 | 설명 |
| --- | --- |
| Bus device | 연결, ping, state, torque, operating mode, current, position, reboot |
| Semantic controller | Torque OFF / MCC / Hold, 이름 기반 pose, 기본 자세 저장 |
| Robot-PC agent | Unix socket daemon, newline-delimited JSON RPC, watchdog |
| SSH transport | 외부 PC에서 serial device를 직접 열지 않는 persistent SSH bridge |
| Hand control web | 브라우저 기반 상태 대시보드, joint 목표각 수동 적용, 현재 자세 기본값 저장 |
| Tests | Dynamixel SDK 없이 실행하는 fake-bus/RPC 계약 테스트 |

## 📦 설치

```bash
uv pip install -e .
```

실제 Dynamixel 장치에 연결하려면 SDK extra를 설치합니다.

```bash
uv pip install -e '.[hardware]'
```

테스트만 실행할 때는 `dynamixel-sdk`가 필요하지 않습니다.

## 🚀 빠른 시작

### Robot-PC daemon

serial port는 한 프로세스만 소유해야 합니다.

```bash
python -m rcv_hand.agent \
  --daemon \
  --activate \
  --watchdog-interval 0.5 \
  --socket /tmp/igris-hand.sock
```

설치된 entry point도 사용할 수 있습니다.

```bash
rcv-hand-agent --daemon --activate --watchdog-interval 0.5
```

### 외부 PC에서 SSH로 연결

```python
from rcv_hand import HandController

with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    print(hand.state)  # state 조회
    hand.set_pose({"right_mcp": 60.0})  # 명시적 상태 변경
```

### CLI

```bash
python examples/hand_remote.py                 # state 조회
bash scripts/run_hand_web.sh --host igrisc@192.168.99.17
```

손 모드, 기본 자세 저장, 수동 joint 조작은 [기능별 Docs](docs/README.md)에서
확인합니다. CLI 전체 명령은 [SSH transport와 CLI](docs/remote.md), 웹 GUI 실행과
각도 입력 규칙은 [Web dashboard](docs/web.md)를 참고합니다.

## 📚 Docs

- [설치와 실행](docs/installation.md)
- [Dynamixel bus device](docs/device.md)
- [모드와 기본 자세](docs/controller.md#hand-modes-and-default-pose)
- [Semantic controller](docs/controller.md)
- [Robot-PC agent와 RPC](docs/agent.md)
- [SSH transport와 CLI](docs/remote.md)
- [Hand control web dashboard](docs/web.md)
- [Safety boundary와 recovery](docs/safety.md)

## 🧪 테스트

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -p no:cacheprovider
```

테스트는 fake bus와 fake process를 사용합니다. 테스트 통과는 실제 모터,
serial bus, SSH, systemd 서비스의 동작을 증명하지 않습니다.

## ⚠️ 운영 경계

- 외부 PC는 `/dev/igris_c_hand`를 직접 열지 않습니다.
- daemon만 serial bus를 소유합니다.
- `activate()`, `set_pose()`, `free()`, `compliant()`, `hold()`, `off()`, `recover()`는
  실제 hand 상태를 변경할 수 있습니다.
- `save_default_pose()`는 robot-PC의 기본 자세 파일을 변경합니다.
- `recover()`는 오류 모터를 재부팅하지만 Torque ON을 자동으로 수행하지 않습니다.
- 실제 장치에서는 E-stop, 기존 hand service, serial bus ownership을 먼저 확인합니다.

## 📁 구조

```text
rcv_hand/
├── src/rcv_hand/
│   ├── device.py
│   ├── controller.py
│   ├── agent.py
│   ├── remote.py
│   ├── web.py
│   └── web_*.{html,js,css}
├── tests/
├── examples/
├── deploy/
└── docs/
```
