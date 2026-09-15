# igris-core

`igris-core`는 제조사 `igris_c_sdk`를 감싼 얇은 실행 계층입니다. 애플리케이션은
SDK 메시지나 DDS publisher를 직접 다루지 않고 `Robot`과 `Motion`만 사용합니다.
상태 확인은 읽기 전용이며, LowCmd 송신은 `initialize()`와 `prepare()` 이후의
`motion()` 블록 안에서만 시작됩니다.

## 설치

새 환경의 설치 절차와 클린 환경 재현성 검사는 [INSTALL.md](INSTALL.md)에
정리되어 있습니다. 실기에는 제조사 SDK의 Python 3.12 환경을 사용하고, 저장소의
`scripts/bootstrap.sh`로 고정된 SDK wheel과 `igris-core`를 설치합니다.
공개 함수와 메서드별 호출 예시는 [API.md](API.md)에 있습니다.

## 준비 조건

- Ubuntu 22.04 x86_64
- 제조사 Python 3.12 환경과 `igris_c_sdk` 호환 wheel
- 실제 장비에서는 로봇 네트워크에 연결된 CycloneDDS 인터페이스
- 기본 `ig17.hardware.toml`은 PyRoki FK/자기충돌 검사를 사용합니다. 이 검사를
  사용하려면 별도로 준비한 `igris_pyroki` source directory를 같은 Python 환경에
  설치합니다.

저장소를 받은 뒤 저장소 루트에서 실행합니다.

```bash
git clone https://github.com/sejong-rcv/igris_core.git
cd igris_core
export IGRIS_PYTHON=/path/to/igris_c_sdk_public/python/.pixi/envs/default/bin/python

# 공개 runtime 의존성 (제조사 환경에 이미 있으면 그대로 둡니다)
"$IGRIS_PYTHON" -m pip install "numpy>=1.26,<3" "websockets>=14,<17"

./scripts/bootstrap.sh

# PyRoki 안전 계층을 사용할 때
export IGRIS_PYROKI_ROOT=/path/to/igris_pyroki
"$IGRIS_PYTHON" -m pip install -e "$IGRIS_PYROKI_ROOT"
```

`IGRIS_PYTHON`을 생략하면 `python3.12`를 우선 찾고, 없을 때 `python`을
시도합니다. 실제로는 SDK wheel 때문에 Python 3.12만 사용할 수 있습니다.
bootstrap은 저장소의 `vendor/igris_c_sdk-*.whl` SHA256을 확인한 뒤 SDK와
`igris-core`를 설치합니다. bootstrap 자체는 외부 package index를 사용하지
않으므로 runtime 의존성 설치는 위 명령처럼 별도로 수행합니다.

## 설정

실기 전에 [config/ig17.hardware.toml](config/ig17.hardware.toml)의 다음 값을
장비에 맞게 확인합니다.

- `robot.namespace`와 `robot.domain_id`
- `robot.status_url`
- `robot.cyclonedds_xml`
- [vendor/cyclonedds.xml](vendor/cyclonedds.xml)의 네트워크 인터페이스와 peer

경로가 상대 경로이면 TOML 파일을 기준으로 해석됩니다. 기본 gain preset은
실측 안정값을 사용합니다.

```text
어깨 pitch  Kp 200, Kd 5
어깨 roll/yaw Kp 150, Kd 5
팔꿈치 pitch Kp 250, Kd 5
손목 yaw/roll Kp 90, Kd 3
손목 pitch Kp 400, Kd 3
목 yaw/pitch Kp 200, Kd 3
```

## 읽기 전용 상태 확인

```bash
"$IGRIS_PYTHON" examples/shoulder.py \
  --config config/ig17.hardware.toml
```

이 명령은 `status()`만 읽고 초기화, Torque ON, HOME, LOW 전환, publisher 획득,
LowCmd 송신을 수행하지 않습니다.

## 가장 단순한 실기 동작

실행 전에 호이스트 지지, 동작 공간, E-stop을 확인합니다.

```bash
"$IGRIS_PYTHON" examples/shoulder.py \
  --config config/ig17.hardware.toml \
  --execute --both-arms
```

위 예제는 `initialize()`로 BMS·모터 초기화, Torque ON, HOME 확인을 수행하고,
`prepare(mode="low")` 후 양쪽 어깨를 제한된 범위에서 왕복합니다.

같은 동작을 Python에서 직접 쓰면 다음과 같습니다.

```python
from igris_core import Robot

with Robot(config="config/ig17.hardware.toml") as robot:
    robot.initialize()          # BMS + Motor -> Torque ON -> HOME
    robot.prepare(mode="low")  # 명시적으로 Low-Level 진입

    with robot.motion() as motion:
        motion.move_by(
            {
                "left_shoulder_pitch": -10,
                "right_shoulder_pitch": -10,
            },
            unit="deg",
            duration=3,
        )
        motion.wait(1)
        motion.return_to_start(duration=3)

    # motion 블록을 빠져나올 때 Joint Position Hold가 한 번 요청됩니다.
    robot.torque_off()
```

`move_by()`는 현재 자세 기준 상대 이동이고, `servo()`는 절대 목표를 받습니다.
`duration`의 기본 단위는 초이며 quintic 궤적의 전체 시간입니다. LowCmd
송신 주기는 독립된 `control_rate_hz`이며 기본값은 실기에서 확인한 100 Hz입니다.
밀리초를 사용하려면 설정 또는 생성자에서 `duration_unit="ms"`를 지정합니다.
루프가 늦게 깨어나면 지나간 tick을 몰아서 송신하지 않고 monotonic 실제
경과시간에 해당하는 보간점으로 건너뜁니다.

```toml
[motion]
control_rate_hz = 100.0
duration_unit = "s"
```

상위 IK/VLA의 목표 생성 주기는 이 값과 같을 필요가 없습니다. 상위 목표를
연속으로 받는 실행기는 서버가 기록한 monotonic 수신 시각과 증가하는 sequence로
순서를 정하고, TTL이 지난 목표를 폐기해야 합니다. 서로 다른 프로세스의
monotonic timestamp나 브라우저의 시간대 값은 직접 비교하지 않습니다. LowCmd
writer는 최신의 유효한 목표 하나만 소비하고 목표가 만료되면 마지막 검증 명령을
유지합니다.

## IK 결과 전송

IK는 별도 solver가 계산하고, `igris-core`는 31축 목표를 검증한 뒤 송신합니다.

```python
from igris_core import Robot

ik_result = solver.solve(...)       # q_sdk: SDK 순서 31축, rad

with Robot(config="config/ig17.hardware.toml") as robot:
    robot.initialize()
    robot.prepare(mode="low")
    with robot.motion() as motion:
        motion.servo(ik_result.q_sdk, duration=3)
    robot.torque_off()
```

필요한 관절만 이름으로 보낼 수도 있습니다.

```python
motion.servo(
    {"left_elbow_pitch": -0.5, "left_wrist_pitch": 0.2},
    unit="rad",
    duration=2,
)
```

## Walkmode와 종료

`initialize()`는 자동으로 Low-Level Walkmode까지 넘어가지 않습니다. 보행 정책과
호이스트 조건이 준비된 시점에 애플리케이션이 명시적으로 다음 서비스를 호출합니다.

```python
robot.set_walkmode_standby()
robot.set_low_level_walkmode()
```

일반 Low-Level 종료는 `motion` 종료 후 `robot.torque_off()`를 호출합니다.
Low-Level Walkmode 종료 전에는 보행 정책을 멈추고 Joint Position Hold를 확인한
뒤 호이스트로 올리고 Torque OFF를 호출합니다.

## V1 Dynamixel 핸드

커스텀 핸드는 몸체 DDS와 별도의 직렬 버스를 사용합니다. 케이블이 연결된
로봇 PC에서 `hand_agent --daemon` 하나만 `/dev/igris_c_hand`를 소유하고,
외부 PC는 SSH를 통해 요청합니다. 하드웨어 의존성은 다음처럼 선택 설치합니다.

```bash
python -m pip install -e ".[hand]"
```

로봇 PC에서 기존 `hand-boot-pose.service`가 같은 포트를 사용하고 있으면 먼저
중지한 뒤 daemon을 실행합니다.

```bash
python3 -m igris_core.hand_agent --daemon --activate \
  --watchdog-interval 0.5 \
  --socket /tmp/igris-hand.sock
```

`--watchdog-interval`을 지정하면 daemon이 주기적으로 state를 읽고, 새 오류가
발생한 경우 전체 Torque OFF 후 오류 ID만 `recover()`합니다. 복구가 계속
실패하면 반복 REBOOT하지 않고 Torque OFF를 유지합니다. 상시 실행용
systemd 예시는 [`deploy/igris-handd.service`](deploy/igris-handd.service)입니다.

외부 PC에서 Python으로 연결할 수 있습니다.

```python
from igris_core import HandController

with HandController.over_ssh(host="igrisc@192.168.99.17") as hand:
    state = hand.state                 # read-only state
    hand.off()                         # explicit Torque OFF
    report = hand.recover()            # state 오류 ID만 REBOOT
```

동일한 동작을 하는 CLI는 [`examples/hand_remote.py`](examples/hand_remote.py)이며,
인자를 생략하면 state만 읽습니다.

```bash
python examples/hand_remote.py
python examples/hand_remote.py recover
python examples/hand_remote.py pose --joint right_mcp=60
```

`recover()`는 자동으로 Torque ON을 하지 않습니다. 오류가 없는 경우 모터
명령 없이 `action="none"`을 반환합니다.

## 시뮬레이션과 테스트

`config/ig17.sim.toml`은 제조사 DDS simulator 인터페이스를 선택하지만, 현재
공식 simulator runtime은 확인되지 않아 runtime이 주입되지 않으면 fail-closed
됩니다. 장비나 simulator를 만들지 않는 SDK-neutral 결정론 테스트는 다음으로
실행합니다.

```bash
cd igris_core
"$IGRIS_PYTHON" -m pip install -e ".[dev]"
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$IGRIS_PYTHON" -m pytest -q tests
```

이 테스트는 fake backend와 in-memory MIT transport만 사용합니다. 따라서 통과해도
제조사 simulator runtime 또는 실제 로봇의 동작 성공을 의미하지 않습니다.

## 제조사 simulator artifact (선택)

실행 파일과 model을 포함한 simulator archive는 별도 권한이 있을 때만 만듭니다.
`tools/package_manufacturer_sim.py`와 `tools/fetch_manufacturer_sim.py`는 README와
license에 재배포 허가가 명시된 source만 처리합니다.

```bash
python tools/package_manufacturer_sim.py \
  --source-dir /path/to/authorized-simulator \
  --output-dir /tmp/igris-manufacturer-sim \
  --version v1 --sdk-version 2.1.0 --simulator-version sim-1 \
  --ubuntu 24.04 --python 3.12 --domain 0 \
  --namespace igris_c_IG17 --timestep 0.001 --seed 0
```

현재 `config/manufacturer_sim.lock.toml`은 runtime과 artifact가 아직 검증되지
않았음을 기록합니다.
