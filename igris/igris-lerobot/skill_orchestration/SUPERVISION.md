# Pick/place 감독기와 연결 스킬

`supervisor.SupervisedExecutor`가 ACT와 관절 이동 스킬을 선택한다. ACT가 개별 작업을 수행한다는
가정 아래, 호출 조건·연결 자세·완료 확인·정지·다음 작업 선택을 검증했다. 이전 `runtime.SkillExecutor`는
첫 실험 재현용으로 보존했다. 이 패키지에는 실제 로봇 송신 경로가 없다.

## 구현한 세 요소

| 요소 | 구현 | 동작 |
|---|---|---|
| 센서와 추론·명령 연결 | `realtime.py` | 17D 관절과 5개 영상의 시각·순서·최대 지연·skew 검사, 최신 관측만 추론, 이전 모델 결과 폐기, 독립 100 Hz 명령 감속 |
| 파지·해제 확인 | `evidence.py` | 교정된 양손 촉각과 같은 물체의 위치·동행·지지·손 분리 증거를 결합하고 dwell 적용 |
| 물체·공간·반복·정지 판단 | `supervisor.py` | 현재 물체·목적지 확인, 자세 정렬, ACT 선택, 결과 확인, 조건부 반복, 빈손/적재/불명 상태별 정지 분기 |

`SceneSignals`는 추적기나 시뮬레이터가 제공하는 측정 계약이다. RGB 영상만으로 물체를 검출하는
새 학습 모델은 포함하지 않는다. 원본의 촉각 RGB heatmap을 교정된 원시 촉각이나 힘으로 해석하지 않는다.
교정 또는 장면 근거가 없으면 `UNKNOWN`이고, ACT 시작이 차단된다.

## 호출 순서와 증거

```mermaid
flowchart LR
  W[물체·공간·빈손 확인] --> A[Pick 진입 자세]
  A --> P[Pick ACT]
  P --> G[파지 확인]
  G --> C[운반 자세 + yaw 이동]
  C --> L[Place ACT]
  L --> R[지지된 해제 + 빈손 확인]
  R --> H[중립 복귀]
  H --> W
```

- Pick yaw **+0.844 rad**, place yaw **−1.266 rad**, 중립 yaw **0 rad**. 운반 팔 자세는 training48
  원본에서 추출한 고정 14D 자세다. `JointMove`는 현재 발행 중인 명령에서 시작한다.
- Pick 진입은 새 물체·빈 목적지·빈손 증거와 측정 관절의 안정 조건을 모두 다시 확인한다.
  Place 진입은 파지 유지와 새 목적지 증거, 측정 관절의 안정 조건을 확인한다.
- 자세 완료 점수만으로 파지·해제 성공을 선언하지 않는다. ACT 호출을 멈추고 `VERIFY_GRASP` 또는
  `VERIFY_RELEASE`에서 결과를 확인한다. 원래의 작은 MLP와 threshold는 재학습·조정하지 않았다.
- 증거는 `cycle / instance / object_id / slot_id / acquired_at / expiry`에 묶인다.
  이전 작업·모델·물체·공간의 근거와 오래된 센서 프레임은 다음 호출을 허용하지 않는다.
- 물체가 들렸다는 이력은 **지지된 해제와 빈손 확인**으로만 해제한다. 정지 버튼과 물체 이탈이
  같은 프레임에 발생해도, 빈손이라는 이유만으로 자동 복귀하지 않는다.
- 이동 중 목적지가 잠시 가려지면 40초의 기존 예약 범위에서만 연결 이동을 허용한다.
  예약은 정적·사전 할당된 작업 공간을 전제로 한 논리적 계약이며 물리적 접근을 차단하는 기능은 아니다.
  목적지가 막혔다는 새 증거는 정지시키고, Place 시작에는 반드시 새 목적지 증거가 필요하다.

## 정지와 반복

| 상황 | 결과 |
|---|---|
| 원본 물체 없음 / 적재 공간 없음 | `WAIT_SOURCE` / `WAIT_SPACE`, ACT 호출 안 함 |
| 파지 미확인 | Carry·Place 금지, 감속 후 현재 적재 증거로 처리 |
| 물체 운반 중 정지 | 감속 완료 후 `HOLD_LOADED`, 현재 자세 유지 |
| 물체 이탈 또는 불확실한 적재 상태 | 감속 후 `RECOVERY_REQUIRED`, 자동 home 금지 |
| 확인된 빈손 상태에서 정지 | 감속 완료 → `GO_HOME` → `STOPPED_HOME` |
| 센서 정지 | 명령 감속, 새 센서가 없으면 `STOPPING` 유지 |
| 감독기·추론 중단 | 독립 명령 만료 감속; 과거 결과로 재시작 불가 |

`cycles=None`은 횟수 제한을 없앤다. 매 회차 `next_targets(cycle)`가 물체와 빈 목적지를 지정하고
새 증거를 얻어야 한다. 반환값이 `None`이면 `WAIT_TARGET`에서 기다리고 이후 다시 조회한다.
외부에서 `assign_targets(object_id, slot_id)`로 지정할 수도 있다. 같은 슬롯을 자동으로 재사용하지 않는다.
`request_stop()`은 정지를 유지한다. 빈손 복귀 후 `resume()`을 명시해야 다시 시작하며 증거를 새로 얻는다.

## 연결 API

```python
from skill_orchestration.act import PolicyBank
from skill_orchestration.evidence import EvidenceObserver
from skill_orchestration.progress import ProgressModel
from skill_orchestration.realtime import AsyncPolicyAdapter, CommandExecutor, SensorAssembler
from skill_orchestration.supervisor import SupervisedExecutor

# 두 정책은 기존 PolicyBank에 한 번 로드한다. 기존 학습을 변경하지 않는다.
bank = PolicyBank(checkpoints, frozen_runtime, device="cuda")
policies = AsyncPolicyAdapter(bank, clock=monotonic_clock)
supervisor = SupervisedExecutor(
    policies, ProgressModel.load(progress_json), anchors, joint_limits,
    cycles=None, next_targets=target_provider,
)
sensors = SensorAssembler(camera_shapes)
evidence = EvidenceObserver(left_calibration, right_calibration)
commands = CommandExecutor(joint_limits, initial_q, start_time=monotonic_clock())

# 센서 콜백: 모든 acquisition 시각을 같은 단조 시계로 변환한 뒤 push한다.
sensors.push(stream_name, sample, acquired_at, sequence)

# 감독 루프 약15Hz. SceneSignals와 촉각에도 acquisition 시각이 필요하다.
semantics = evidence.update(now, supervisor.scope, left_raw, right_raw, scene)
frame = sensors.assemble(now, semantics, command_q=commands.q,
                         execution_stopped=commands.stopped)
result = supervisor.tick(frame, now=now)
commands.submit(result.goal, now)

# 독립100Hz 타이머/시뮬레이터: 추론을 기다리지 않고 매 tick 호출한다.
q_command = commands.step(command_clock_now)
# q_command는 메모리 기록 또는 이번 실험의 MuJoCo에만 사용한다.
```

위 코드는 연결 계약을 보여주는 예시다. 원시 센서/장면 추적기를 대신 만들어내지 않는다.
실행 가능한 통합 프로그램은 `simulate_supervision.py`와 `replay_supervision.py`다.
`CommandExecutor.run(stop_event)`는 독립 Python 스레드에서 사용할 수 있는 best-effort 타이머이며
hard realtime 보장은 없다. 17→31 매핑은 소유한 `[0,1,2,15,…,28]`만 변경하고 나머지 축을 보존한다.

기본 소프트웨어 설정은 명령 속도 **0.5 rad/s**, 가속도 **1 rad/s²**, 명령 수명 **0.20초**,
센서 최대 나이 **0.25초**, 추론 무응답 제한 **0.50초**다. 하드웨어 허용치 인증이 아니며 실제 관절의
속도·가속도는 서보 추종 오차 때문에 명령과 다를 수 있다.

## 검증의 의미

결과 루트는 `/DATA/ykkim/lerobot/experiments/skill_supervision_20261101`이다.
`report.html`에서 영상과 표를, `report.json`과 각 하위 보고서에서 해시·이벤트·명령을 확인한다.

- **단위·통합 검사:** 실제 비동기 어댑터에서 추론을 막아도 감독기와 명령 실행기가 감속하는지 검사한다.
- **원본 재생:** 원본 6 validation + 139 external + 중립 음성1의 관측·시각을 그대로 사용한다.
  근거 누락 모드와 성공 가정 모드를 분리한다. 가정 모드에서는 현재 기록된 action이 ACT를 대신하고,
  현재 자세 완료 이후에만 촉각·장면 시험 입력을 생성한다. 미래 macro 구간은 실행 판단에 쓰지 않는다.
  명령이 다음 녹화 관측을 바꾸지 않으므로 폐루프 시험이 아니다.
- **실제 MuJoCo 관절 동역학:** 500Hz `mj_step`, 100Hz 명령, 약15Hz 감독기. 원래 IGRIS의
  링크·관성·관절을 사용하고 base/미사용 축을 고정했다. 이상적인 계산 토크 서보와 비충돌 모델이다.
  작업 스킬은 training source0 명령을 사용한 성공 ACT 대역, 물체/접촉은 명시적인 시험 입력이다.
  상자 접촉·균형·실제 모터 토크 한계·영상 인식을 검증한 결과는 아니다.

원본 시간 그대로의 검증6에서는 pick을 호출했지만 place 진입을 보류했다. 현재 제한의 5차 연결
이동은 약7.9초가 필요하고, 원본의 다음 진입 자세는 더 일찍 지나간다. 시뮬레이터는 실제로 연결 명령을
따라가며 다음 진입까지 기다리므로 반복이 가능하다. 이 차이를 숨기거나 원본 결과를 성공률로 바꾸지 않는다.

## 재실행

`igris/igris-lerobot`에서 새 출력 경로를 사용한다. 시뮬레이션에는 MuJoCo·NumPy·PyOpenGL·Pillow가 설치된 별도 Python 환경과 원본 로봇 자산이 필요하다.

```bash
"$IGRIS_SIM_PYTHON" skill_orchestration/simulate_supervision.py --output "$new_simulation_output"
bash run.sh -m skill_orchestration.replay_supervision \
  --output "$new_replay_output" --group all
```

검사는 LeRobot 모듈 폴더에서 실행한다.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --no-sync --with pytest python -m pytest \
  ../skill_orchestration -q
```

`report_supervision.py`의 그래프 생성에는 Matplotlib이 필요하다. 기존 환경을 변경하지 않으려면
LeRobot 모듈 폴더에서 `uv run --no-sync --with matplotlib python ../skill_orchestration/report_supervision.py`
로 실행하고 `--root`, `--simulation`, `--replay` 결과 경로를 지정한다.

원본 기록·이전 실험·학습 작업을 보존했으며 이번 검증에서 실제 로봇 명령은 0회다.
