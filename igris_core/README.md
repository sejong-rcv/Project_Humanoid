# igris-core

`igris-core`는 제조사 `igris_c_sdk`를 감싼 얇은 실행 계층입니다. 애플리케이션은
SDK 메시지나 DDS publisher를 직접 다루지 않고 `Robot`과 `Motion`만 사용합니다.
상태 확인은 읽기 전용이며, LowCmd 송신은 `initialize()`와 `prepare()` 이후의
`motion()` 블록 안에서만 시작됩니다.

## 준비 조건

- Ubuntu 22.04 x86_64
- 제조사 Python 3.12 환경과 `igris_c_sdk` 호환 wheel
- 실제 장비에서는 로봇 네트워크에 연결된 CycloneDDS 인터페이스
- 기본 `ig17.hardware.toml`은 PyRoki FK/자기충돌 검사를 사용합니다. 이 검사를
  사용하려면 Project_Humanoid에 함께 있는 `igris/igris_pyroki`를 같은 Python
  환경에 설치합니다.

저장소를 받은 뒤 `igris_core` 디렉터리에서 실행합니다.

```bash
cd Project_Humanoid/igris_core
export IGRIS_PYTHON=/path/to/igris_c_sdk_public/python/.pixi/envs/default/bin/python
./scripts/bootstrap.sh

# PyRoki 안전 계층을 사용할 때 (Project_Humanoid 레이아웃 기준)
"$IGRIS_PYTHON" -m pip install -e ../igris/igris_pyroki
```

`IGRIS_PYTHON`을 생략하면 `python3.12` 또는 `python`을 찾습니다. bootstrap은
저장소의 `vendor/igris_c_sdk-*.whl` SHA256을 확인한 뒤 SDK와 `igris-core`를
설치합니다. 외부 package index는 사용하지 않습니다.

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
`duration`의 기본 단위는 초이며 100 Hz quintic 보간 시간입니다. 밀리초를
사용하려면 설정 또는 생성자에서 `duration_unit="ms"`를 지정합니다.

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

## 시뮬레이션과 테스트

`config/ig17.sim.toml`은 제조사 DDS simulator 인터페이스를 선택하지만, 현재
공식 simulator runtime은 확인되지 않아 runtime이 주입되지 않으면 fail-closed
됩니다. 장비나 simulator를 만들지 않는 SDK-neutral 결정론 테스트는 다음으로
실행합니다.

```bash
cd Project_Humanoid/igris_core
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m unittest discover -s tests -v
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
