# XC330 1-DoF Minimalist Compliance Control

XC330-M288-T 한 개로 구동되는 1-DoF 그리퍼를 위한 전류 기반
컴플라이언스 제어 프로젝트입니다.

모터의 Present Current와 무접촉 구동 기준선을 이용해 MCP 축의 외부
일반화 토크를 추정하고, 1차원 admittance 제어로 순응 Goal Position을
생성합니다.

이 프로젝트가 추정하는 값은 `external_mcp_torque`입니다. 개별 손가락,
PIP/DIP 관절, 손끝 또는 손바닥에 작용하는 힘을 분리해 추정하지 않습니다.

설계는 다음 자료의 센서리스 외력 추정 및 admittance 구조를 참고했습니다.

- [Minimalist Compliance Control 논문](https://arxiv.org/abs/2603.00913)
- [공식 참고 구현](https://github.com/real-stanford/minimalist_compliance_control)
- [ROBOTIS XC330-M288-T e-Manual](https://emanual.robotis.com/docs/en/dxl/x/xc330-m288/)

논문의 다자유도 Jacobian과 IK를 그대로 옮기지 않고, 현재 그리퍼에 맞게
MCP 1축 관절공간 제어로 축소했습니다.

## 빠른 시작

### 개발 환경 구성

이 프로젝트는 Python 3.10과 `uv`를 사용합니다.

```bash
uv sync --extra hardware
```

현재 실제 장치 설정은 다음과 같습니다.

- 장치: `/dev/ttyUSB0`
- 통신 속도: 57,600 bps
- 모터 ID: 1
- 사용 모드: Position Control Mode 3

### 일반 컴플라이언스 운전

일반 운전에서는 긴 실험 인자를 직접 입력할 필요가 없습니다.

```bash
uv run --extra hardware gripper-compliance run
```

기본 실행 프로파일은 다음 파일입니다.

```text
config/gripper_id001_runtime.json
```

이 프로파일에는 다음 값이 포함됩니다.

- 장치 및 제어기 설정 파일
- 전류-토크 교정 파일
- 무접촉 기준선 파일
- 전체 실행 제한시간
- 접촉 후 컴플라이언스 유지시간
- 최대 접근 거리
- 외부 토크 중단 한도
- 로그 경로 및 덮어쓰기 정책

실행시간이나 로그 경로만 임시로 바꿀 수도 있습니다.

```bash
uv run --extra hardware gripper-compliance run \
  --duration 30 \
  --output hardware_logs/compliance_test.csv
```

`--duration`은 이 간소화 명령에서 접촉 후 `COMPLIANT_GRASP`를 유지할
시간입니다. 전체 실행시간은 접근시간을 포함할 수 있도록 자동으로 여유를
둡니다.

## 기본 동작

정상 실행의 상태 흐름은 다음과 같습니다.

```text
OPEN
  → APPROACH
  → SLOW_CLOSE
  → CONTACT_DETECTED
  → COMPLIANT_GRASP
```

최초 접촉이 감지되면 접촉 위치를 `contact_anchor`로 저장합니다. 이후에는
고정 위치를 계속 밀어 넣지 않고 외부 토크에 따라 순응 목표 위치를
계산합니다.

일반 `run` 명령은 접촉 후 `COMPLIANT_GRASP`를 계속 유지합니다. 기존
실험 명령처럼 별도의 `--maintain-compliance` 인자를 지정할 필요가 없습니다.

## 제어 구조

전체 신호 흐름은 다음과 같습니다.

```text
Present Current / Position / Velocity
  → 방향별 전류-토크 변환
  → 무접촉 기준 토크 제거
  → 외부 MCP 토크 추정
  → EMA 및 deadzone
  → 1-DoF admittance
  → 순응 Goal Position
  → XC330 내부 Position Controller
```

### 전류-토크 변환

Raw current를 전류로 변환합니다.

```text
I = current_sign × present_current_raw × current_A_per_count
```

방향별 유효 토크 상수와 바이어스를 적용합니다.

```text
tau_motor = Kt_eff(direction) × I + bias(direction)
```

현재 임시 교정값은 다음과 같습니다.

- 닫힘 방향: 약 3.67661 Nm/A
- 열림 방향: 약 3.77580 Nm/A

### 무접촉 기준선 제거

위치와 이동 방향에 따른 무접촉 토크를 lookup table에서 보간합니다.

```text
tau_free = baseline(direction, position)
```

이 값에는 기어 마찰, 링크 마찰, 스프링 프리로드 및 무접촉 이동에 필요한
토크가 포함됩니다.

외부 MCP 토크는 다음처럼 계산합니다.

```text
tau_external_raw =
  external_torque_sign × (tau_motor - tau_free)
```

이후 추정 범위를 제한하고 EMA를 적용합니다.

```text
tau_filtered[k] =
  alpha × tau_external_raw[k]
  + (1 - alpha) × tau_filtered[k-1]
```

현재 접촉 히스테리시스는 다음과 같습니다.

- 접촉 시작: `|tau_external| >= 0.05 Nm`
- 접촉 해제: `|tau_external| <= 0.03 Nm`
- deadzone: `0.01 Nm`

### Admittance 제어

외부 토크를 가상 질량-스프링-댐퍼 모델에 입력합니다.

```text
M q_ddot =
  K(q_des - q_ref)
  - D q_dot_ref
  + tau_closing_bias
  + tau_external
```

현재 기본값은 다음과 같습니다.

- 가상 관성: `0.02`
- 활성 강성: `2.0 Nm/rad`
- 감쇠비: `1.0` (임계감쇠)
- 닫힘 토크 바이어스: `0.01 Nm`
- 제어주기: `0.02 s` (50 Hz)

Semi-implicit Euler 방식으로 기준 속도와 위치를 적분합니다. 출력에는 위치,
속도, 가속도, 컴플라이언스 변위 및 관절 한계가 순서대로 적용됩니다.

## Position Mode 3 자동 준비

일반 `run` 명령은 실행 전에 다음 상태를 확인합니다.

- 설정 ID와 실제 ID가 같은가
- Torque Enable이 0인가
- Hardware Error Status가 0인가
- Drive Mode의 Torque-On-by-Goal-Update 기능이 꺼져 있는가

안전 조건이 충족된 상태에서 Operating Mode가 3이 아니면 자동으로 Position
Mode 3으로 전환하고 read-back합니다.

Bus Watchdog가 만료되어 `-1`로 읽히거나 다른 값이 남아 있으면 0으로
초기화한 뒤 시험용 watchdog을 다시 설정합니다.

Torque가 켜져 있거나 하드웨어 오류가 있으면 자동 변경하지 않고 실행을
중단합니다.

## 안전 제한

일반 운전과 접촉 실험은 다음 독립 제한을 사용합니다.

- 실제 위치가 측정된 안전 범위 안에 있어야 함
- 접촉 시험 전류: 최대 0.12 A
- 접촉 시험 PWM: 최대 90 raw
- 접촉 시험 온도: 최대 40 °C
- 500 ms Bus Watchdog
- 외부 토크 한도
- 목표 위치, 속도 및 가속도 제한
- 통신 오류 및 제어주기 초과 감시

모든 처리 가능한 종료 경로에서 다음을 수행합니다.

```text
Torque Enable = 0
Bus Watchdog = 0
```

`Ctrl+C`, 외부 토크 초과, 전류/PWM/온도 초과, 통신 오류 및 위치 한계
초과도 정리 경로를 통과합니다. `Ctrl+C`가 Dynamixel 통신 도중 발생해
SDK 포트가 busy 상태로 남으면 포트 상태를 정리하고 Torque Disable을 최대
5회 재시도하며, Torque Enable 0 read-back으로 종료를 확인합니다.

소프트웨어 보호만으로 비상 정지를 대체할 수 없습니다. 실제 실험에서는
별도의 전원 차단 또는 비상 정지 수단을 준비해야 합니다.

## 런타임 프로파일

기본 프로파일 예시는 다음과 같습니다.

```json
{
  "controller_config": "gripper_id001_high_load_0p5.json",
  "torque_calibration": "gripper_id001_torque_calibration_provisional.json",
  "baseline": "gripper_id001_free_motion_baseline_provisional.json",
  "duration_s": 90.0,
  "compliance_duration_s": 60.0,
  "maximum_travel_counts": 500,
  "external_torque_limit_Nm": 0.5,
  "current_limit_A": 0.18,
  "pwm_limit_raw": 150,
  "goal_pwm_raw": 133,
  "temperature_limit_C": 40.0,
  "output": "../hardware_logs/compliance_latest.csv",
  "overwrite": true
}
```

프로파일 안의 상대경로는 프로파일 파일이 있는 디렉터리를 기준으로
해석됩니다.

`external_torque_limit_Nm = 0.5`는 소프트웨어가 허용하는 중단 한도입니다.
현재 전류-토크 교정은 0.07355 Nm의 단일 비영점 하중을 기반으로 하므로
0.5 Nm 측정값은 아직 검증되지 않은 외삽입니다. 전류 또는 PWM 제한이 먼저
작동할 수도 있습니다.

## 설정 및 교정 파일

### 장치 설정

```text
config/gripper_id001.json
```

측정된 엔드포인트는 다음과 같습니다.

- 완전 열림: raw 2065
- 완전 닫힘: raw 2966
- 시험용 안전 범위: raw 2095–2936

닫힘 방향으로 raw position이 증가합니다.

### 전류-토크 교정

```text
config/gripper_id001_torque_calibration_provisional.json
```

현재 교정은 25 mm 레버와 300 g 하중을 사용했습니다.

```text
known torque = mass × gravity × lever arm
             = 0.3 × 9.80665 × 0.025
             = 0.073549875 Nm
```

정식 운용 전에는 여러 하중점과 양방향 데이터를 이용해 교정해야 합니다.

권장 교정점:

```text
무하중
0.05 Nm
0.10 Nm
0.15 Nm
0.20 Nm
```

각 하중점은 양방향으로 최소 3회 반복하고 전압과 온도를 함께 기록합니다.

### 무접촉 기준선

```text
config/gripper_id001_free_motion_baseline_provisional.json
```

3회 무접촉 왕복 로그를 이용해 닫힘/열림 방향별 20-bin lookup table을
구성했습니다.

Held-out 결과:

- 잔차 표준편차: 약 0.00406 Nm
- 절대 잔차 95백분위: 약 0.00767 Nm
- 최대 절대 잔차: 약 0.01526 Nm

기구 마찰과 스프링 프리로드는 온도, 전압, 마모, 윤활 및 속도에 따라
변할 수 있으므로 실제 운용 조건이 달라지면 다시 측정해야 합니다.

## 다른 Python 코드에서 실행

CLI 대신 `run_compliance()`를 import해 동일한 안전 운전을 실행할 수 있습니다.

```python
from compliance_control import (
    ComplianceLimits,
    ComplianceTuning,
    run_compliance,
)


def on_torque(sample):
    print(sample.external_mcp_torque_Nm)


result = run_compliance(
    "config/gripper_id001_runtime.json",
    duration_s=60,
    limits=ComplianceLimits(
        external_torque_Nm=0.50,
        current_A=0.18,
        pwm_raw=150,
        temperature_C=40.0,
    ),
    tuning=ComplianceTuning(
        active_stiffness_Nm_per_rad=6.0,
        closing_torque_bias_Nm=0.03,
        damping_ratio=1.0,
        virtual_inertia=0.02,
        goal_pwm_raw=133,
    ),
    output="hardware_logs/python_api.csv",
    overwrite=True,
    on_torque=on_torque,
)

print(result.completion_reason)
print(result.peak_external_torque_Nm)
print(result.torque_enable_after)
```

`ComplianceTuning`의 의미:

- `active_stiffness_Nm_per_rad`: 값이 클수록 같은 외력에서 덜 움직여
  단단하게 느껴집니다. 현재 설정 파일 기본값은 2.0입니다.
- `closing_torque_bias_Nm`: 접촉 후 계속 유지하려는 닫힘 방향 일반화
  토크입니다. 값이 클수록 물체를 더 적극적으로 누릅니다.
- `damping_ratio`: 복귀 진동을 억제합니다. 1.0은 임계감쇠입니다.
- `virtual_inertia`: 값이 클수록 외력 변화에 천천히 반응합니다.
- `goal_pwm_raw`: XC330 내부 위치제어기가 실제로 사용할 수 있는 출력
  권한입니다. 값이 작으면 강성을 높여도 PWM 포화 때문에 반발력이 더
  커지지 않습니다. 반드시 `ComplianceLimits.pwm_raw` 이하로 설정합니다.

“너무 말랑하다”면 우선 `active_stiffness_Nm_per_rad`를 2.0에서 4.0 또는
6.0으로 올립니다. 물체 접촉이 너무 약하게 유지될 때만
`closing_torque_bias_Nm`를 작은 간격으로 올립니다. 두 값은 서로 다른
역할을 합니다.

`closing_torque_bias_Nm`의 절대값은 반드시 `external_torque_Nm` 한도보다
작아야 하고, `goal_pwm_raw`는 PWM 안전 한도 이하여야 하며 API가 이를
검사합니다.

`on_torque`에는 제어주기마다 `ComplianceTorqueSample`이 전달됩니다.

- `external_mcp_torque_Nm`
- `contact`
- `controller_state`
- `position_raw`
- `current_A`
- `pwm_raw`
- `temperature_C`
- `motor_id`
- `timestamp`

콜백은 50 Hz 제어 루프 안에서 동기적으로 호출되므로 파일 저장, 네트워크
전송 또는 긴 계산을 직접 수행하지 않는 것이 좋습니다. 필요한 경우
`queue.Queue`에 샘플을 넣고 다른 스레드에서 처리합니다. 콜백에서 예외가
발생하면 정상 안전 종료 경로를 거쳐 Torque Disable과 watchdog 해제를
수행합니다.

전체 예제:

```text
examples/use_compliance_api.py
```

실행:

```bash
uv run --extra hardware python examples/use_compliance_api.py
```

`run_compliance()`는 한 번의 컴플라이언스 세션이 끝날 때까지 대기하는
고수준 함수입니다. 이미 별도의 양손 제어 루프가 있다면 아래의
`GeneralizedTorqueSensor.update(raw_state)`를 각 제어주기에서 호출하는
non-blocking 방식을 사용합니다.

## 양손 협응용 토크 센서

`GeneralizedTorqueSensor`는 제어기와 독립적으로 재사용할 수 있는 교정된
MCP 토크 관측 인터페이스입니다.

```python
from compliance_control import (
    BaselineModel,
    ControllerConfig,
    GeneralizedTorqueSensor,
    TorqueCalibrationModel,
)

config = ControllerConfig.load("config/left_gripper.json")
torque = TorqueCalibrationModel.load("config/left_torque.json")
baseline = BaselineModel.load("config/left_baseline.json")

sensor = GeneralizedTorqueSensor(config, torque, baseline)
sample = sensor.update(raw_motor_state)

print(sample.external_mcp_torque_Nm)
print(sample.contact)
```

센서 출력:

- `external_mcp_torque_Nm`
- `contact`
- `position_rad`
- `velocity_rad_s`
- `current_A`
- `motor_id`
- `timestamp`

양손 협응에서는 좌우 raw current를 직접 비교하지 않습니다. 각 손에서
독립적으로 교정한 외부 MCP 토크를 사용합니다.

```text
common_load = (tau_left + tau_right) / 2
differential_load = tau_left - tau_right
```

- `common_load`: 전체 파지 강도의 근사값
- `differential_load`: 좌우 하중 불균형

`BimanualBalancer`는 differential load를 이용해 좌우 보정량을 계산합니다.
균형 제어는 기본적으로 비활성화되어 있으며, 양손을 각각 독립 검증한 뒤
활성화해야 합니다.

MCP 모터 전류만으로 양팔이 상자 전체에 가하는 힘이나 개별 접촉력을 모두
측정할 수는 없습니다.

## 로그

일반 운전의 기본 로그:

```text
hardware_logs/compliance_latest.csv
```

주요 필드:

- raw/SI 위치 및 속도
- Present Current
- Present PWM
- 입력전압 및 온도
- 원래 목표 위치
- 순응 목표 위치
- 모터 토크
- 무접촉 기준 토크
- 외부 MCP 토크
- 접촉 상태
- 제어기 상태
- 안전 플래그
- 실제 적용 Goal Position

프로파일의 `"overwrite": true`이면 같은 파일을 교체합니다. 고급 실험
명령에서는 `--overwrite`를 명시해야 기존 파일을 교체합니다.

### 그래프 생성

```bash
uv sync --extra plot

uv run gripper-compliance plot \
  --input hardware_logs/compliance_latest.csv \
  --output hardware_logs/compliance_latest.png
```

그래프에는 위치 목표/측정값, 전류, 모터 토크, 무접촉 토크, 외부 토크,
접촉 상태 및 온도가 포함됩니다.

## 상태 확인

읽기 전용 장치 확인:

```bash
uv run --extra hardware gripper-compliance \
  --config config/gripper_id001.json \
  inspect \
  --hardware \
  --confirm-hardware READ_ONLY
```

이 명령은 장치를 움직이거나 Torque Enable을 변경하지 않습니다.

## 고급 실험 CLI

일반 사용에서는 `run`을 권장합니다. 다음 명령은 교정, 진단 및 제한된
실험을 위한 고급 인터페이스입니다.

### 접촉 실험

```bash
uv run --extra hardware gripper-compliance \
  --config config/gripper_id001_high_load_0p5.json \
  contact-test-acquire \
  --torque-calibration config/gripper_id001_torque_calibration_provisional.json \
  --baseline config/gripper_id001_free_motion_baseline_provisional.json \
  --duration 45 \
  --hold-duration 30 \
  --maximum-travel-counts 500 \
  --external-torque-limit 0.20 \
  --maintain-compliance \
  --output hardware_logs/contact_test.csv \
  --overwrite \
  --hardware \
  --confirm-hardware RUN_SOFT_CONTACT_TEST
```

고급 명령에서:

- `--duration`: 접근을 포함한 전체 시험시간
- `--hold-duration`: 최초 접촉 후 유지시간
- `--maintain-compliance`: HOLD 대신 `COMPLIANT_GRASP` 유지

### 무접촉 기준선 측정

```bash
uv run --extra hardware gripper-compliance \
  --config config/gripper_id001.json \
  free-motion-acquire \
  --cycles 3 \
  --output hardware_logs/free_motion.csv \
  --hardware \
  --confirm-hardware RUN_NO_CONTACT_SWEEP
```

### Known-load 측정

```bash
uv run --extra hardware gripper-compliance \
  --config config/gripper_id001.json \
  load-point-acquire \
  --direction close \
  --hold-current-position \
  --approach-counts 0 \
  --known-torque-Nm 0.073549875 \
  --duration 2 \
  --repeats 3 \
  --output hardware_logs/load_close.csv \
  --hardware \
  --confirm-hardware RUN_KNOWN_LOAD_HOLD
```

### 오프라인 replay

```bash
uv run gripper-compliance replay \
  --input hardware_logs/compliance_latest.csv \
  --output hardware_logs/replayed.csv \
  --torque-calibration config/gripper_id001_torque_calibration_provisional.json \
  --baseline config/gripper_id001_free_motion_baseline_provisional.json
```

## 테스트

```bash
uv run gripper-tests
```

현재 테스트 범위:

- 방향별 전류-토크 변환
- 무접촉 기준선 선택 및 보간
- 외부 토크 부호
- EMA, deadzone 및 접촉 히스테리시스
- semi-implicit Euler
- 임계감쇠
- 위치·속도·가속도 및 변위 제한
- 통신 및 측정 timeout
- 제어주기 초과
- NaN/Inf 입력
- 상태 전이 및 FAULT latch
- 지속 `COMPLIANT_GRASP`
- Mode 3 및 watchdog 자동 복구
- 런타임 프로파일 경로
- 로그 덮어쓰기
- 오프라인 replay
- 양손 common/differential 계산
- 재사용 가능한 generalized torque sensor

표준 `unittest`를 사용할 경우 저장소 루트에서 실행합니다.

```bash
uv run python -m unittest discover -s tests -v
```

## 현재 검증 상태

완료된 항목:

- 장치/ID/통신속도 확인
- 위치, 닫힘 및 전류 부호 확인
- 양방향 외력 부호 확인
- 엔드포인트 및 안전범위 측정
- 3회 무접촉 왕복 기준선 측정
- 단일 known-load 전류-토크 교정
- 접촉 감지 반복성 확인
- 30초 지속 `COMPLIANT_GRASP`
- 외부 토크, 전류, PWM 및 watchdog 자동 중단
- 모든 처리 가능한 종료 후 Torque Off 확인

남은 핵심 검증:

- 다점 전류-토크 교정
- 외력 제거 후 복귀
- 명시적 RELEASE 운전
- 통신 단절 및 외부 비상 정지
- 장시간 온도/전압 drift
- 두 번째 그리퍼 독립 교정
- 실제 양손 협응

## 주의사항

- 현재 토크 교정은 임시 교정입니다.
- 입력 전류는 개별 접촉력을 직접 측정하지 않습니다.
- 고감속 기어의 마찰과 히스테리시는 완전히 제거되지 않습니다.
- Python 50 Hz 루프는 hard real-time 제어기가 아닙니다.
- stall torque 또는 stall current를 연속 운전 한도로 사용하면 안 됩니다.
- 실제 장치 실행 전에는 항상 손가락과 물체가 기구 사이에 끼이지 않는지
  확인해야 합니다.
