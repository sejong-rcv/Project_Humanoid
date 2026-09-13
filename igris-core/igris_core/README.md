# igris-core

`igris-core`는 제조사 Python 환경에서 사용하는 `igris_c_sdk` wheel을
transport로 사용하면서, 애플리케이션에는 `Robot`과 `Motion`만 노출하는
얇은 계층이다.
ROS 2를 설치하거나 ROS 메시지를 복사할 필요가 없다. `igris_c_sdk`는
`igris_core.sdk_backend` 안에서만 import되며, import 자체는 DDS 연결이나
publisher 생성을 수행하지 않는다.

31축 관절 순서와 그룹, `LowCmdSnapshot`, `LowStateSnapshot`, `CommandFrame`
같은 SDK-neutral 계약도 이 패키지가 소유한다. 이 계약 계층은 Python 3.10
이상에서 사용할 수 있지만, 제조사 SDK를 통한 실제 DDS 연결과 제어는 아래의
Python 3.12 환경에서만 수행한다.

## 제조사 환경 설치

호스트의 glibc와 맞는 SDK wheel 및 CycloneDDS 프로필을 이 저장소의
`vendor/`에 함께 보관한다. 현재 wheel은 Ubuntu 22 호환 CPython 3.12
Linux x86_64 빌드이므로 제조사가 제공하는 Python 3.12 환경을 그대로
사용한다. 기존 pixi 환경을 활성화한 뒤 다음 스크립트를 실행하면 외부
package index에 접근하지 않고 두 패키지를 설치한다.

```bash
cd /path/to/IGRIS-C/igris_core
IGRIS_PYTHON=/path/to/igris_c_sdk_public/python/.pixi/envs/default/bin/python \
  ./scripts/bootstrap.sh
```

`IGRIS_PYTHON`을 생략하면 `python3.12` 또는 `python`을 찾는다. 스크립트는
wheel SHA256을 확인하고, 먼저 `igris_c_sdk`를 설치한 다음 `igris-core`를
editable 설치한다. 새 환경을 만들 때는 제조사 배포물의
`python/pixi.toml`과 `pixi.lock`을 사용한다. 현재 저장소의 wheel 선택
근거와 glibc 제한은 `vendor/README.md`에 기록되어 있다.

`config/ig17.toml`의 `namespace`, `domain_id`, `status_url`을 실제 장비에
맞게 확인하고, `vendor/cyclonedds.xml`의 네트워크 인터페이스와 peer를
호스트에 맞게 편집한다. 설정 파일에서 지정한 상대 XML 경로는 TOML 파일
위치를 기준으로 해석된다. SDK가 사용하는 XML의 내용은 이 패키지가
재작성하지 않는다.

`config/ig17.hardware.toml`과 `config/ig17.toml`은 제조사 배포 프로필의
31축 `kp_stiff_real`/`kd_stiff_real`를 기본값으로 고정한 뒤, 실측으로 안정성이
확인된 양팔 preset과 목 Kp override만 덧씌운다. 어깨·팔꿈치는 다음 값을
사용한다.

```text
shoulder_pitch:  Kp 200, Kd 5
shoulder_roll:   Kp 150, Kd 5
shoulder_yaw:    Kp 150, Kd 5
elbow_pitch:     Kp 250, Kd 5
wrist_yaw/roll:  Kp 90,  Kd 3
wrist_pitch:     Kp 400, Kd 3
neck_yaw/pitch:  Kp 200, Kd 3 (manufacturer default)
```

코드에서 양팔만 적용하려면 `from igris_core import STABLE_ARM_GAINS` 후
`Robot(gains=STABLE_ARM_GAINS, gain_profile="manufacturer")`로 넘긴다. 목까지
포함한 기본 preset은 `STABLE_DEFAULT_GAINS`를 사용한다. 공식 제조사 배열
`MANUFACTURER_KP`/`MANUFACTURER_KD` 자체는 원본 비교·진단을 위해 변경하지 않고,
실제 기본 실행 프로필의 목 2축은 `Kp=200, Kd=3`으로 명시한다. 손목 값은 현재
양손에 동일하게 적용한 시험값이며, 커스텀 핸드 장착 상태에서 추가 튜닝할 수 있다.

이 프로필은 PyRoki의 FK·자기충돌 검사를 명령 발행 전에 켠다. PyRoki 패키지가
없는 제조사 환경에서 이 설정을 사용하려면 먼저 해당 환경에 `igris-pyroki`
wheel과 의존성을 설치한다. 추가 안전 계층을 끄고 제조사 command preflight만
사용하려면 코드나 설정에서 `safety = "none"`을 지정한다. 이 옵션은 PyRoki와
SDK-neutral safety layer를 끄지만, 제조사 scalar/polygon 검사는 계속 수행한다.

## 사용 예

```python
from igris_core import Robot

with Robot(config="config/ig17.hardware.toml") as robot:
    print(robot.status())       # SDK telemetry only
    robot.initialize()          # BMS+Motor -> Torque ON -> HOME 확인
    robot.prepare(mode="low")  # HOME -> LOW, after the explicit preconditions
    with robot.motion() as motion:
        motion.servo(
            {
                "left_shoulder_pitch": -0.17,
                "right_shoulder_pitch": -0.17,
            },
            unit="rad",
            duration=3,
        )

# PyRoki IK 결과를 그대로 넘길 수도 있다.
# motion.servo(ik_result.q_sdk, duration=3)
```

`initialize()`는 전원 인가 후 BMS와 모터를 초기화하고 Torque ON 및 HOME
완료를 확인한 뒤 `HIGH_MOTION_STANDBY`에서 반환한다. 이미 각 단계가 fresh
telemetry로 완료된 경우에는 해당 서비스를 건너뛰며, `status()`의
`initialization_actions`에서 실행·생략 내역을 확인할 수 있다. LOW 전환은
`prepare(mode="low")`로 명시한다. LOW-Level Walkmode는 호이스트와 보행
정책 조건이 별도로 필요하므로 자동으로 전환하지 않는다. `prepare()`도
BMS 초기화나 Torque ON을 몰래 수행하지 않는다. 필요한 경우 다음 서비스를
애플리케이션의 명시적인 단계로 호출한다.

```python
robot.initialize_bms_and_motors()
robot.initialize_bms()
robot.initialize_motors()
robot.initialize_hand()
robot.torque_on()
robot.go_home()
robot.set_walkmode_standby()
robot.set_low_level_mode()
robot.set_low_level_walkmode()
robot.set_high_level_mode()
robot.set_high_level_walkmode()
robot.motion_stop()
```

전체 31축은 `URDF_JOINT_NAMES`의 이름으로 명령할 수 있다. 예를 들어
`l_elbow_pitch`, `r_wrist_pitch`, `waist_yaw`를 함께 지정할 수 있으며,
기존 `left_*`/`right_*` 이름과 제조사 SDK 이름도 호환된다. `move_by()`는
상대 변위, `servo()`는 절대 target을 받는다. `servo()`에는 이름 mapping,
31개 SDK 순서 배열, 또는 `IKResult.q_sdk`를 넘길 수 있다.

각 trajectory는 100 Hz quintic position blend로 생성된다. 시작 자세, 목표
자세, 그리고 LowCmd로 내리기 직전의 모든 표본에 제조사 `params.yaml`의
31축 위치 제한을 적용한다. 범위를 넘으면 값을 잘라서 보내지 않고 즉시
거부한다. 병렬 링크 그룹이 MS이면 `motor_position_min/max`, PJS이면
`position_min/max`를 사용하며, 현재 `ig17.hardware.toml`은 IK/VLA와 같은
joint-space PJS 설정이다. 기본 0.5 rad/s 속도 제한은 제조사 프로필의
25 rad/s보다 보수적이다. `max_session_excursion_rad`를 설정하면 실험별
추가 이동 범위를 둘 수 있다. 이동축 외의 목표값은 시작 command를 유지한다.
종료 시 Joint Position Hold를 한 번 요청해 publisher를 정리한다.

제조사 프로필은 `MANUFACTURER_LIMIT_PROFILE`로도 읽을 수 있다. 독립 축별
범위와 별도로, 원본의 `safe_set_polygons` 10개도 wheel에 포함되어 모든
trajectory 표본에서 검사한다. 기본 hard 계수 0.95로 각 polygon 꼭짓점의
산술평균 중심을 향해 축소한 영역을 사용하며, 범위를 벗어나면 제조사
컨트롤러처럼 조용히 잘라 보내지 않고 이 계층에서 fail-closed 한다. 실제
컨트롤러의 CLIP/SATURATE·SOFT/HARD 처리는 LowCmd 이후에도 남아 있는 최종
게이트다. `safety = "pyroki"`를
사용하면 이 위치·polygon 검사에 FK·자기충돌 검사가 추가된다.
이 로컬 사전 검사는 기본 제조사 프로필(HARD x5)을 사용한다. WalkV5의
ankle `SATURATE/SOFT(0.8)`처럼 실행 모드별 투영·완화 동작은 복제하지
않고, LowCmd 뒤 제조사 컨트롤러의 최종 게이트에 맡긴다.

`motion.safety = "pyroki"`이면 PyRoki가 IK를 다시 풀지 않고, 각 trajectory
sample의 31축 target을 FK 모델에 넣어 자기충돌 거리만 계산한다. 기준 거리
(`safety_collision_margin_m`, 기본 5 mm)보다 가까우면 해당 sample은
LowCmd로 내려가지 않는다. PyRoki import·FK·충돌 계산 오류도 fail-closed로
처리된다. IK/VLA가 joint-space 값을 내는 경우에는 `kinematic_modes = [1, 1,
1, 1, 1]`처럼 PJS를 사용해야 FK가 같은 좌표계를 본다. motor-space 정책은
PyRoki 계층을 사용하기 전에 joint-space 변환 계층을 별도로 제공해야 한다.

## 확인

```bash
cd /path/to/IGRIS-C/igris_core
python3 -m unittest discover -s tests -v
```

테스트는 fake backend/SDK만 사용하며 로봇에 연결하거나 LowCmd를 보내지 않는다.
실기에서는 먼저 제조사 Python 환경에서 다음처럼 읽기 전용 상태를 확인한다.

```bash
cd /path/to/IGRIS-C/igris_core
export IGRIS_PYTHON=/path/to/igris_c_sdk_public/python/.pixi/envs/default/bin/python
"$IGRIS_PYTHON" examples/shoulder.py --config config/ig17.toml
```

`--execute`는 실제 HOME·LOW 및 기존 어깨 예제를 수행한다. 양팔 시험은
`--execute --both-arms`로 선택한다. 새 31축 명령은 같은 `Robot`/`Motion`
계약을 사용하며, 실제 실행 전에는 호이스트·E-stop과 현재 controller
kinematic mode를 확인한다.

## Calibration 단일-pose runner

기존 head-camera/left-wrist-board 실험은 프로젝트 루트의
`tools/run_igris_core_calibration.py`로 이어간다. `ig17.calibration.toml`은
왼손목만 PJS로 두고 나머지 병렬링크 그룹의 최종 MJS target을 보존한다.
runner는 제조사 base 위에 `STABLE_ARM_GAINS`를 적용하고 왼팔 7축과 목 2축만
`Motion.servo()`에 넘기며, 기존 read-only
RGB-D DDS worker의 `frame.packet`을 구독해 정지·코너·시각 게이트를 통과한
원본만 저장한다. 기본 실행은 plan-only라 하드웨어 명령을 보내지 않는다.

```bash
python tools/run_igris_core_calibration.py --pose left_info_05
```

실기 플래그는 현재 세션의 호이스트/보드 체결/E-stop 확인과 별도 명시적
승인 뒤에만 사용한다. 캡처는 계속 `valid_for_calibration=false`로 남으며,
여러 fit pose와 분리된 validation pose로 hand-eye 잔차를 평가해야 보정값을
승인할 수 있다.

## 관측 JSONL 기록

기록은 기본적으로 꺼져 있다. 기존 애플리케이션에서 필요할 때만 새 파일을
지정한다. 파일이 이미 있으면 덮어쓰지 않고 실패한다.

```python
with Robot(
    config="config/ig17.toml",
    record_path="run-001.jsonl",
    record_metadata={"trial": "run-001"},
    record_queue_size=4096,
) as robot:
    print(robot.status())
```

`LowState`와 수신 `LowCmd`는 snapshot polling이 아니라 SDK callback마다
기록된다. 기존 호출자가 LowCmd를 발행할 때는 로컬 publish 시도와 SDK
`write()` 반환/예외도 기록한다. 이 결과는 컨트롤러 수신 또는 적용 확인이
아니다. callback은 plain 값 복사와 bounded queue의 non-blocking enqueue만
수행하고 JSON 직렬화와 파일 I/O는 writer thread가 담당한다. queue overflow,
값 추출 오류, 직렬화/쓰기/flush 오류는 `robot.recording_health()`와 마지막
`health` record에서 확인한다.

실기 명령 없이 유한 시간 동안 관측만 하는 CLI:

```bash
python -m igris_core.capture run-001.jsonl \
  --duration 30 --config config/ig17.toml
```

이 명령은 `Robot`의 observation lifecycle(`connect`/`close`)만 사용하며
`prepare`, motion, publisher acquire, 서비스, torque/mode 변경을 호출하지
않는다. 양의 유한 duration만 허용하고 기존 파일을 거부한다. flush 뒤 출력한
`quality_status`가 `pass`이고 LowState가 하나 이상일 때만 exit 0이다. recorder
loss/error, malformed/schema-invalid record, end health 누락, LowState 0건은 exit 2다.
optional telemetry의 `null`만으로는 실패하지 않는다.

오프라인 recording-quality 보고서:

```bash
python -m igris_core.quality run-001.jsonl
```

Schema `igris-observation-jsonl` version 1의 sample에는 `stream`, `source`,
`source_header`(`sequence`, `timestamp.sec/nanosec`, `frame_id`)와 별도의
`host_receive_monotonic_ns` 또는 publish attempt/return 시간, writer의
`host_write_monotonic_ns`, `data`가 있다. LowState motor에는 가능한 경우
`q/dq/tau_est/temperature/status_bits`, joint에는 `q/dq`를 기록하며 없는
optional telemetry는 JSON `null`이다. LowCmd에는 31축 `q/dq/tau/kp/kd`와
kinematic modes를 기록한다.

소스 header timestamp와 host `CLOCK_MONOTONIC`은 좌표계/epoch가 다를 수
있으므로 서로 빼거나 정렬하지 않는다. joint와 motor 좌표의 물리적 의미,
축 순서, 단위는 제조사 SDK 정의를 그대로 따르며 이 기록기가 변환하지 않는다.
quality 보고서는 host stream별 interarrival, observed sequence gap/duplicate/wrap,
구분 불가능한 reset-or-reordering, null field와 recorder loss만 요약한다.
관측된 forward sequence gap은 불연속 증거이며 packet loss의 단정이 아니다.
물리 delay/deadband/slack 추정이나 모델 권고는 하지 않는다.
