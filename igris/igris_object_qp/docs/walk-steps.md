# 클릭 기반 한 걸음 보행 (실험 기능)

## 실행

기존 통합 콘솔 명령에 `--allow-walk-steps`를 추가합니다. 기존 팔 설정은 그대로 유지합니다.

```bash
uv run python -m igris_object_qp.operator_gui \
  --config config/operator_8125.json \
  --allow-real-hold --allow-walk-steps --host 0.0.0.0 --port 8126
```

이미 실행 중인 서버에 자동 반영되지는 않습니다. 제어 종료를 현장에서 확인한 뒤
서버를 다시 실행하세요. 서버 시작/탭 표시/상태 연결만으로는 보행 DDS 송신을 만들지 않습니다.
`--allow-walk-steps` 없이도 탭은 보이지만 보행 입력은 비활성입니다.
기존 `--allow-real-walk-low` 전용 구형 패널이나 offline/mock/SIM과 이 플래그를 섞지 않습니다.

1. **상태 연결 (읽기 전용)** → 실제 `WALK_LOW`, Torque ON, E-stop 해제 상태를 확인합니다.
2. **🚶 한 걸음** 탭에서 평탄한 바닥 지지·주변 공간을 확인합니다.
   제조사 GUI의 **Publish cmd_vel**과 다른 보행 조이스틱 송신을 먼저 끕니다.
   DDS는 여러 writer의 명령을 자동 중재하지 않습니다. GUI 체크는 사용자 확인이며
   다른 송신기의 부재를 자동 검증하는 기능이 아닙니다.
3. 확인 체크 → **보행 버튼 입력 켜기**. 양발 높이가 안정되면 방향 버튼이 열립니다.
4. 방향 버튼 한 번은 한 걸음 요청입니다. 버튼을 누르고 있을 필요는 없습니다.
5. **■ 보행 ZERO · 예약 취소 / 입력 끄기**는 즉시 모든 예약을 취소하고
   0 속도를 약 1초 반복 송신한 후 이 보행 송신기만 종료합니다.

## 버튼과 종료 기준

키보드 모양의 윗줄은 `왼쪽 회전 / 앞으로 / 오른쪽 회전`, 아랫줄은
`왼쪽 / 뒤로 / 오른쪽`입니다. 물리 키보드 키 바인딩은 하지 않습니다.

- 전후 `±0.25 m/s`, 좌우 **`±0.5 m/s`**, 회전 `±0.4 rad/s`가 기본 송신값입니다.
  GUI와 송신기는 같은 `StepConfig` 기본값을 사용합니다. DDS 전송 단계에서 두 배로
  다시 보정하지 않습니다. 실제 로봇 이동 속도는 이 명령값과 다릅니다.
  좌우 값은 기존 `±0.4`에서 변경했습니다. 검토한 제조사 SIM에서는 `vy / 2`가 적용되어
  송신 `±0.5`가 내부 `±0.25`가 되었습니다. 해당 SIM 관측은 현장 펌웨어의 동일한
  스케일이나 한 클릭의 실제 이동 거리를 보장하지 않습니다. 실기에서는 별도 확인해야 합니다.
- 발 들림 전에는 선택한 방향만 추가 예약할 수 있습니다. 들림 후에는 다른 방향도
  예약할 수 있지만, 한 번에 하나의 방향 명령만 실행합니다. 최대 대기 20회입니다.
- **WAIT_LIFT → SWING** 동안 같은 `cmd_vel`을 **20 Hz**로 계속 보냅니다.
  기본 설정에서는 발을 들었다는 이유만으로 zero를 보내지 않습니다.
- 같은 발의 착지가 추정되면 완료 횟수를 증가시키고 **ZERO**로 전환합니다.
  zero 최소 0.4초 + 양발 높이 안정 확인 후 다음 예약을 시작합니다.
- 송신은 GUI 그리기/팔 제어와 분리된 프로세스입니다. 보행 입력을 켠 브라우저만
  방향 요청을 보낼 수 있고, 그 브라우저 연결이 끊기면 예약을 취소하고 zero를 보냅니다.
- 모드 변경·제어 종료 요청도 보행 입력을 끕니다. Arm Hold/TOW3 pause는
  보행 버튼을 대신하지 않습니다. 보행을 멈출 때에는 **보행 ZERO**를 사용하세요.

이 기능은 **WalkTwist `rt/cmd_vel`만 송신**합니다. 하지 관절 LowCmd, HOME/READY,
Torque, 모드 STOP, 전신 Joint Hold는 요청하지 않습니다. 제조사 보행 정책은 그대로입니다.
zero는 물리 E-stop이 아니며 정지 거리/추가 균형 발걸음이 있을 수 있습니다.

### API 전용 조기 zero 실험 설정

`StepConfig(zero_on_lift=True)`는 들림 확인과 동시에 명령을 zero로 바꾸고 SWING 동안
zero를 유지하는 실험용 설정입니다. 같은 발의 착지 판정, 걸음 timeout, 착지 시 완료 증가,
착지 시점부터 시작하는 기존 ZERO/양발 안정 대기는 그대로 유지됩니다. 들림만으로 완료
횟수를 늘리거나 예약 동작을 시작하지 않습니다.

이 값은 엄격한 boolean이며 기본값은 `False`입니다. 현재 GUI의 실험 설정은 숫자 값을
`float`로 변환하며 이 boolean 입력 항목은 없습니다. 따라서 아래처럼 Python API에서
명시적으로 구성한 경우에만 활성화됩니다. GUI와 기존 실행의 기본 동작은 변경되지 않으며
GUI 전달은 후속 작업입니다.

```python
from igris_object_qp.walk_step_engine import StepConfig, StepController

controller = StepController(StepConfig(zero_on_lift=True))
```

이 옵션은 API/CPU 상태 기계 수준의 실험 기능이며 실기에서 검증되지 않았습니다. 물리적
추가 발걸음 감소, 정지 성능 또는 안전 개선을 입증하는 설정으로 해석하지 마세요.

## FK와 튜닝

`LowState.joint_state[].q` (SDK31, 실측 관절값)와 같은 패킷의 IMU quaternion을 사용합니다.
Motor q나 목표 q로 발의 움직임을 추정하지 않습니다. URDF의 양쪽 발 collision mesh
바닥면을 네 꼭짓점으로 근사하고, 허리 관절 회전과 torso IMU 장착 변환
`R_T_I = Ry(+90°)`를 적용해 중력 방향 높이를 계산합니다. 현재 기존 모델의
장착 가정이며, 변경된 로봇 모델/IMU에는 반드시 다시 확인해야 합니다.

표시 높이는 **양발 중 낮은 발바닥을 0으로 둔 상대 높이**입니다. 수평 지면에 적어도
한 발이 지지된다는 가정이며, 절대 지면 높이 센서나 접촉 센서가 아닙니다.
미끄러짐·요철·양발 동시 체공·발바닥 변형과 몸 전체 이동 거리를 확인하지 못합니다.
제자리 발걸음도 들림/착지로 셀 수 있습니다. 완료 횟수는 **착지 추정 횟수**이지
정확한 물리 보행 성공 횟수가 아닙니다.

초기 설정 (실기 미검증): 들림 15 mm, 착지 6 mm, 들림 확인 40 ms,
최소 스윙 150 ms, 착지 확인 120 ms, zero 400 ms, 안정 확인 150 ms.
`걸음 감지 / 실험 설정`에서 입력을 끈 뒤 속도·높이·착지 확인·zero 시간을
수정하고 다시 켜면 적용됩니다. 첫 실험은 한 클릭부터 관찰하세요.

LowState 공백 0.3초, GUI heartbeat 공백 0.75초, 모니터 IPC 공백 0.5초,
RobotState/status 공백 2초는 **보행 입력 OFF가 아니라 `WAIT_INPUT` (입력 ON · ZERO 대기)**로
처리합니다. 이때 진행 중인 이동과 예약은 취소하고, 20 Hz zero 송신과 입력 세션은 유지합니다.
방향 버튼만 잠시 잠기며, 통신 회복 후 zero 최소 시간과 양발 안정 확인을 거쳐 다시 열립니다.
취소된 동작은 자동 재개하지 않으므로 **새로 클릭**해야 움직입니다.
최초 DDS 연결 이후 필요한 실측 데이터가 아직 없을 때에도 zero로 대기합니다.

`보행 허용 조건 검사`는 현재 차단 사유를 표시합니다. 바로 아래 `보행 허용 조건 상세`에서
현재 모드·실기 여부·Torque/E-stop 값과 IPC/RobotState/status 수신 경과 시간·기준값을
확인할 수 있습니다. 송신기가 실행 중이면 송신기 자체 heartbeat/RobotState/LowState도
별도로 표시합니다. GUI 모니터가 정상이어도 송신기 LowState가 늦으면 그 차이가 드러납니다.
`--allow-walk-steps` 누락, 현장 확인 미체크, 일시적인 ZERO 대기, 실제 허용 해제도
각각 구분합니다. 상세 값은 판정 시점의 기록이며 네트워크 장애 원인을 확정하는 것은 아닙니다.

반면 **신선한 상태에서 확인된 WALK_LOW 해제·Torque OFF·E-stop·실기 환경 해제**,
사용자 종료/브라우저 연결 해제, 실제 DDS/FK 오류는 송신 종료 대상으로 유지합니다.
한 걸음 미검출 4초, zero 후 안정 미확인 3초도 기존처럼 FAULT 처리합니다.
수신 공백 임계값 자체는 늘리지 않았습니다. GUI와 송신 프로세스 사이의 시각 비교를
고쳐, 읽는 도중 갱신된 정상 heartbeat/클릭을 미래 시각으로 잘못 거부하지 않도록 했습니다.
기존 팔 제어의 timeout/제약은 변경하지 않습니다. DDS 자체 고장이나 프로세스 강제
종료 시 zero 전달을 보장할 수 없으며, 제조사 watchdog/현장 E-stop은 별개입니다.

이 변경은 GUI의 heartbeat 내용도 바꾸므로, 적용할 때에는 현장에서 제어를 종료한 뒤
GUI를 기존 명령(`--allow-walk-steps` 포함)으로 다시 실행하세요.

## 실험 로그와 코드

각 실행은 `artifacts/operator_events/walk_steps_<시각>_<id>/`에 저장됩니다.

- `manifest.json`: 모델·DDS 대상·적용 설정
- `steps.jsonl`: 버튼 수락/거절, 20 Hz 송신값·시각, 상태/카운터, FK 높이,
  같은 시점의 실측 q/dq/추정 토크/IMU와 LowState 수신 시각,
  대기/종료의 구체적인 조건·heartbeat/모드 수신 경과 시간
- `processed/*.json`: 원본 클릭 요청
- `state.json`: 최종/최근 상태 및 오류

개선 요청 시 이 실행 폴더와 어느 방향/몇 번째 클릭이었는지 알려주세요.
`walk_step_engine.py`는 예약·걸음 판정, `walk_step_fk.py`는 측정 FK,
`walk_step_session.py`는 격리된 실행 루프, `walk_step_transport.py`는 DDS,
`walk_step_panel.py`는 GUI입니다. 기존 팔/손 모듈에는 새 보행 로직을 넣지 않습니다.

CPU 검증만 수행합니다 (DDS participant/실기/SIM 생성 없음):

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest -q \
  tests/test_walk_step_engine.py tests/test_walk_step_fk.py \
  tests/test_walk_step_session.py tests/test_walk_step_panel.py
```
