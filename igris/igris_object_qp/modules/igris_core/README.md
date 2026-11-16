# igris-core

IGRIS-C IG17을 위한 Python 제어 계층입니다.

- 실제 장비 통신: 직접 CycloneDDS
- 메시지 계약: 패키지에 포함된 `igris_c::msg::dds` IDL
- 공개 진입점: `Robot`, `Motion`
- 제조사 Python/C++ SDK, ROS 2: 필요 없음

`igris_core`를 import하는 것만으로는 DDS 연결, service request, `LowCmd`
publisher 생성이 일어나지 않습니다.

## 📦 설치

### uv

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e '.[dds]'
```

핸드까지 사용하려면 다음 extra를 함께 설치합니다.

```bash
uv pip install -e '.[dds,hand]'
```

### pip

```bash
python -m pip install -e '.[dds]'
```

의존성과 package metadata는 `pyproject.toml`에서 관리합니다. 별도의
`requirements.txt`나 `setup.py`는 사용하지 않습니다.

## ⚡ 상태 확인

`profiles/ig17.toml`은 real + direct CycloneDDS 설정입니다.

```bash
uv run python examples/shoulder.py --config profiles/ig17.toml
```

이 명령은 상태만 읽습니다. Torque, HOME, LOW 전환, `LowCmd` 송신은
수행하지 않습니다.

Python API도 같은 동작을 합니다.

```python
from igris_core import Robot

with Robot(config="profiles/ig17.toml") as robot:
    state = robot.status()
    print({
        key: state.get(key)
        for key in ("fresh", "mode", "torque_on", "estop", "backend_kind")
    })
```

## 🧭 실행 규칙

- `with Robot(...)`: DDS participant와 telemetry reader를 준비함. 명령은 보내지 않음
- `robot.status()`: LowState/RobotState 및 상태 telemetry 조회
- `robot.torque_on()`, `torque_off()`, `go_home()`: 명시적인 service 호출
- `robot.initialize()`, `prepare()`: 초기화와 제어 모드 전환
- `robot.motion()`: 안전 검사를 거친 `LowCmd` 세션
- motion context 종료 시 기본적으로 position hold를 시도함 (`WALK_LOW`의
  명시적 `exit_policy="release_overlay"`는 fresh external policy frame에만 반환)

실제 장비에서 service나 motion을 호출하기 전에 E-stop, 지지/호이스트,
작업 공간, 다른 LowCmd writer를 확인해야 합니다.

## 📚 기능별 문서

- [설치와 설정](docs/install.md)
- [Robot 상태와 service](docs/robot.md)
- [Motion, LOW, WALK_LOW](docs/motion.md)
- [안전 계층과 경계 정책](docs/safety.md)
- [관측 기록과 품질 검사](docs/recording.md)
- [Dynamixel Hand](docs/hand.md)
- [Simulation](docs/simulation.md)

기존 실행 파일별 예제는 [examples/README.md](examples/README.md)에 정리되어
있습니다. 세부 사용법은 기능별 문서를 기준으로 합니다.

## 📁 구조

```text
igris_core/
├── core/          # Robot, Motion, 설정, 관절/제어 계약
├── transport/     # transport interface와 CycloneDDS backend
├── safety/        # joint limit, safe-set, optional PyRoki layer
├── robot_spec/    # IG17 관절 순서, gain, limit
├── io/            # observation recording과 quality report
├── hand/          # Dynamixel hand와 SSH RPC
└── simulation/    # simulator backend와 deterministic test transport
```

## 🕹️ TOW3 Teleoperation

TOW3 teleoperation과 PyRoki/Viser integration은 별도 저장소인
[`igris_teleop`](igris_teleop/) submodule에서 관리합니다. `igris_core`에는
TOW3 runtime이나 TOW3 전용 DDS bridge가 포함되지 않습니다.

```bash
git clone --recurse-submodules https://github.com/sejong-rcv/igris_core.git
cd igris_core
git submodule update --init --recursive
```

세부 설치와 실행 방법은 [`igris_teleop/README.md`](igris_teleop/README.md)를
참조합니다.

## 🧪 테스트

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider
```

테스트는 기본적으로 fake backend와 deterministic transport를 사용합니다.
테스트 통과는 실제 로봇의 motion 안전성이나 접촉 성공을 의미하지 않습니다.

## ⚠️ 실기 주의

상태 조회와 motion command는 서로 다른 경로입니다. `status()`가 정상이어도
실제 command를 보내기 전에는 최신 telemetry, E-stop, writer 상태와 관절
작업 공간을 다시 확인해야 합니다.

CycloneDDS XML은 [resources/dds/README.md](resources/dds/README.md)를
참조합니다. namespace, domain, 네트워크 인터페이스가 로봇 설정과 일치해야
합니다.
