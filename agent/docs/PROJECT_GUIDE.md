# Robot Agent Monitor 프로젝트 가이드

이 문서는 현재 checkout의 `robot-agent-monitor` 구현을 빠르게 이해하고 실행하기 위한
개발자용 안내서다. 프로젝트의 목적, 구성 요소, 데이터 흐름, 실행 방법, 검증 범위와
실제 로봇 연결 전에 남은 작업을 한곳에 정리한다.

> 현재 상태: 로컬 연구용 monitor-first 골격이다. 내장 데이터와 adapter는
> synthetic/replay이며, 로봇·ROS·DDS·카메라·실제 VLA·planner·controller·actuator에
> 연결되어 있지 않다. 모든 Stage-A adapter의 `actuation_authority`는 `NONE`이다.

## 1. 프로젝트 목적

Robot Agent Monitor는 로봇 작업을 직접 제어하는 프로그램이 아니다. 관측 또는 기록된
trace를 받아 다음 질문에 일관된 형식으로 답하는 관찰 계층이다.

- 지금 작업이 어느 단계인가?
- 단계가 진행 중인지, 정체됐는지, 실패했는지, 판단 불가능한지 알 수 있는가?
- 그 판정을 만든 관측값과 규칙은 무엇인가?
- 다음 단계로 전환해도 되는가?
- 자동 진행을 멈추고 Agent의 복구 판단을 기다려야 하는가?

현재 연구 루프는 고정된 박스 작업을 대상으로 한다.

```text
OBSERVE -> VLA_APPROACH -> GRASP -> LIFT -> HOLD -> SETDOWN -> DONE
```

`PREPARE_HANDS`는 명시적으로 활성화할 때만 `OBSERVE` 앞에 삽입되는 선택 단계다.

## 2. 핵심 설계 원칙

### Monitor-first

먼저 관측 계약, 판정 규칙, evidence와 실패 상태를 검증한다. 실제 동작 연결은 이 경계가
충분히 관찰 가능해진 뒤 별도 adapter로 추가한다.

### Deterministic executive

단계 전환, timeout, lifecycle stop과 복구 대기는 Python 상태 머신이 결정한다. Agent는
저지연 제어 루프를 대신하지 않고 `RECOVERY_REQUIRED` 상태에서 제한된 복구 결정을 고른다.

### Evidence-first output

각 snapshot은 `phase`, `status`, `primary_reason`, uncertainty와 함께 판정에 사용한
`evidence`를 보존한다. 대시보드와 API는 같은 snapshot을 표시한다.

### Uncertainty is not failure

관측 누락, stale 데이터, 카메라 비동기 또는 ingress timeout은 곧바로 로봇 동작 실패로
간주하지 않는다. 가능한 경우 `UNKNOWN` 또는 `RECOVERY_REQUIRED`로 분리한다.

### Authority separation

Monitor와 현재 adapter는 로봇 명령을 쓰지 않는다. 미래의 실제 동작 경로에서도 hardware
writer는 별도 safety arbiter 뒤에 위치해야 하며, monitor가 joint·torque·trajectory를
직접 발행해서는 안 된다.

## 3. 구현된 세 계층

### 3.1 작업 trace monitor

`RuleBasedMonitor`는 `TraceSample`을 순서대로 평가해 `MonitorSnapshot`을 생성한다.
현재 입력 신호는 다음과 같다.

- 공통: `run_id`, `data_origin`, `source_id`, `seq`, `t_s`, `active_skill`
- freshness: `sensor_age_s`
- 장면: `object_visible`
- 파지: `bilateral_grasp_confirmed`, `slip_detected`
- lift/hold: `lift_delta_m`, `vertical_speed_mps`
- setdown: `support_contact`, `grasp_released`

현재 monitor는 sensor stale, 필수 신호 누락, slip, grasp loss, lift stall, hold 미완료,
안정된 setdown과 작업 완료를 판정한다. `FAILED`와 `DONE` 같은 terminal 결과는 이후
sample에서도 유지된다.

### 3.2 VLA 접근 완료 monitor

`ApproachMonitor`는 좌우 손목 RGB 관측과 torso 장면 관측을 결합해 양손이 시각적
pre-grasp 위치에 도달했는지 판단한다.

좌우 손목 관측은 각 카메라에서 독립적으로 다음 정보를 제공한다.

- marker tracking 상태
- reference view 대비 normalized center 오차
- scale, rotation, perspective 오차
- capture timestamp와 quality flags

Torso 관측은 박스 가시성, 파지 전 박스 이동, 장면 가림과 timestamp를 제공한다.
`ApproachCoordinator`는 양손 readiness가 dwell을 만족하면 `VlaLifecycleAdapter`에 한 번만
stop을 요청하고, stop acknowledgement 뒤에도 자세가 settle dwell 동안 유지되는지 다시
검사한다.

```text
APPROACHING
    -> APPROACH_READY
    -> VLA_STOPPING
    -> READY_STABLE
```

`READY_STABLE`과 `transition_allowed=true`는 “VLA가 멈춘 뒤 시각적 pre-grasp 위치가
안정적으로 유지됐다”는 뜻이다. 접촉, 힘 전달, 하중 지지, 실제 파지 또는 lift 성공을
의미하지 않는다.

### 3.3 Stage-A executive

`StageAExecutive`는 각 단계를 동일한 lifecycle 계약으로 다룬다.

```text
start(run_id, t_s)
poll(t_s) -> StepResult
cancel(reason, t_s)
```

`StepResult`의 결과는 `RUNNING`, `SUCCEEDED`, `FAILED`, `UNKNOWN`, `TIMEOUT`,
`SAFETY_STOPPED` 중 하나다. 성공하면 다음 고정 단계로 이동한다. 실패, unknown 또는
timeout이면 현재 단계를 유지한 채 `RECOVERY_REQUIRED`로 멈춘다.

Agent가 선택할 수 있는 복구 결정은 다음 네 가지로 제한된다.

- `RETRY`: 현재 단계를 다시 시작한다.
- `REOBSERVE`: `OBSERVE`부터 다시 시작한다.
- `SETDOWN`: 안전한 내려놓기 경로로 이동한다.
- `ABORT`: 현재 adapter를 취소하고 run을 종료한다.

`SAFETY_STOPPED`는 일반 복구 선택을 열지 않는다.

## 4. 전체 데이터 흐름

```text
Built-in scenario / JSONL / future observation producer
                         |
                         v
              strict typed input contract
                         |
        +----------------+----------------+
        |                                 |
        v                                 v
RuleBasedMonitor                  ApproachMonitor
        |                                 |
        |                        ApproachCoordinator
        |                          |             |
        |                          |             +--> VlaLifecycleAdapter
        |                          |                  (currently simulated)
        |                          v
        +--------------------> StepResult
                                   |
                                   v
                           StageAExecutive
                                   |
                                   v
                           StageASnapshot
                                   |
                         +---------+---------+
                         |                   |
                         v                   v
                   loopback GET API      dashboard
```

현재 그림에는 hardware writer가 없다. `VlaLifecycleAdapter`도 synthetic replay에서 stop
상태를 재현하는 `SimulatedVlaAdapter`만 사용한다.

## 5. 주요 모듈

| 경로 | 책임 |
| --- | --- |
| `contracts.py` | 작업 trace 입력·출력 타입과 strict parser |
| `config.py` | 작업 monitor의 immutable demo 설정 |
| `monitor.py` | 작업 단계와 성공·실패·정체 규칙 |
| `sources.py` | trace source 계약, JSONL 읽기·쓰기와 run-level 검증 |
| `scenarios.py` | 작업 monitor의 deterministic synthetic scenario |
| `approach_contracts.py` | 손목 marker, torso, VLA 상태와 접근 snapshot 계약 |
| `approach_config.py` | 접근 monitor의 immutable demo 설정 |
| `approach_monitor.py` | bilateral reference-view readiness와 dwell 판정 |
| `approach_coordinator.py` | VLA stop ticket, acknowledgement, timeout과 evidence 조회 |
| `approach_sources.py` | 접근 JSONL transport와 검증 |
| `approach_scenarios.py` | 접근 성공·실패·경계 synthetic scenario |
| `stage_a_contracts.py` | fixed-path step, outcome, recovery와 snapshot 계약 |
| `stage_a_executive.py` | 단계 전환, terminal 상태, 복구와 abort 상태 머신 |
| `stage_a_adapters.py` | synthetic, replay, runtime observation ingress adapter |
| `stage_a_scenarios.py` | Stage-A orchestration scenario |
| `server.py` | loopback-only 정적 파일 및 read-only JSON API |
| `__main__.py` | CLI argument와 로컬 서버 lifecycle |
| `web/` | 세 monitor를 전환해 보는 replay dashboard |
| `tests/` | 계약, 규칙, source, coordinator, executive, API와 E2E 검증 |

`robot_agent_skill.md`는 이 저장소의 사용자 안내서가 아니라 IGRIS 로봇 Skill의 계산/API
계약과 향후 기능 기록을 보존하는 reference다. 현재 monitor 구현을 이해할 때는 이 문서를
먼저 보고, 로봇 Skill의 좌표계·IK·안전 전제는 `robot_agent_skill.md`에서 확인한다.

## 6. 입력과 출력 계약

### Run identity

한 run 안에서는 `run_id`, `data_origin`, `source_id`가 변하면 안 된다. `seq`와 `t_s`는
strictly increasing이어야 한다. JSONL은 실행 전에 전체 materialize 및 검증되며 잘못된
schema, 타입, 인코딩, 순서 또는 identity는 `TraceLoadError`로 거절된다.

`data_origin`은 데이터가 어떻게 생성됐는지를, `transport_kind`는 데이터가 어떤 경로로
들어왔는지를 나타낸다. synthetic 데이터가 JSONL로 재생될 수 있으므로 둘을 같은 개념으로
사용하지 않는다.

### Snapshot

모든 snapshot은 run/sequence/time identity와 함께 다음 판정 정보를 제공한다.

- 현재 phase와 status
- primary reason 및 원본 adapter의 source reason
- uncertainty 여부와 사유
- 판정 규칙 이름과 operand를 담은 evidence
- Stage-A의 경우 event ID, active skill과 허용된 recovery options

### Runtime observation ingress

`ObservationIngressAdapter`는 Stage-A가 시작된 뒤 실제 producer가 접근 관측을 넣을 수 있는
현재의 교체 지점이다.

```python
ingress.start(run_id, t_s)
ingress.push(approach_sample)
result = ingress.poll(t_s)
ingress.cancel(reason, t_s)
```

Adapter는 thread-safe queue를 사용하고 active run과 다른 `run_id`를 거절한다. `poll()`은
한 번에 관측 하나를 기존 `ApproachCoordinator`로 전달한다. 설정된 시간 동안 새 관측이
없으면 `UNKNOWN / APPROACH_OBSERVATION_TIMEOUT`을 반환하고 Stage-A는
`RECOVERY_REQUIRED`에서 Agent 결정을 기다린다.

이 ingress는 현재 Python 내부 API다. observation을 받는 HTTP endpoint나 ROS/DDS
subscriber는 아직 구현되어 있지 않다.

현재 scenario의 `0.5 s` ingress timeout은 `DEMO_ONLY` 값이다. 실제 카메라 frame rate,
transport jitter와 detector latency를 측정하기 전에는 실기 timeout으로 사용하면 안 된다.

## 7. 내장 scenario

### 작업 monitor

- `success`: 10 cm lift, 10 s hold와 안정된 setdown
- `lift_stall`: demo window 동안 lift 진행량 부족
- `slip`: lift 중 fresh upstream slip 신호
- `sensor_stale`: freshness 한계를 넘은 sensor observation

### VLA 접근 monitor

- `approach_success`: bilateral ready, stop 1회, settle 성공
- `left_marker_loss`: 왼손 marker loss
- `stale_right`: 오른손 관측 stale
- `camera_skew`: 좌우 카메라 timestamp skew 초과
- `box_displaced`: grasp 전에 torso가 박스 이동을 관측
- `vla_stop_timeout`: stop deadline 초과
- `vla_stop_failure`: VLA가 stop failure를 반환
- `pose_lost_after_stop`: stop acknowledgement 뒤 reference-view 자세 상실
- `dwell_boundaries`: ready/settle dwell의 inclusive boundary
- `stop_idempotency`: 반복 sample에서도 stop ticket이 한 번만 생성되는지 확인

### Stage-A executive

- `stage_a_success`: 기존 작업/접근 monitor를 합성한 전체 성공 경로
- `stage_a_retry`: lift 실패에서 멈춘 뒤 Agent `RETRY`로 재개
- `stage_a_ingress`: 실행 중 접근 observation 다섯 개를 push하는 성공 경로
- `stage_a_ingress_timeout`: 접근 입력이 없어 recovery로 전환되는 경로

모든 내장 scenario는 `SYNTHETIC` 또는 `SYNTHETIC_RUNTIME`이며 실제 로봇 성능의
evidence가 아니다.

## 8. 실행 방법

### 요구 사항

- Python 3.13 이상
- 런타임 외부 dependency 없음

개발 checkout에서는 `PYTHONPATH=src`로 실행한다.

### 전체 테스트

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=src \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python3 -m pytest -q
```

### 작업 trace 대시보드

```bash
PYTHONPATH=src python3 -m robot_agent_monitor --scenario success
```

### 접근 monitor 대시보드

```bash
PYTHONPATH=src python3 -m robot_agent_monitor \
  --approach-scenario approach_success
```

### Stage-A 대시보드

```bash
PYTHONPATH=src python3 -m robot_agent_monitor \
  --stage-a-scenario stage_a_ingress
```

서버가 출력한 `http://127.0.0.1:8765/`를 브라우저에서 연다. 서버는 항상 loopback
주소에만 bind된다. 다른 port가 필요하면 `--port`를 사용한다.

```bash
PYTHONPATH=src python3 -m robot_agent_monitor --port 8877
```

### JSONL replay

```bash
PYTHONPATH=src python3 -m robot_agent_monitor --jsonl path/to/run.jsonl
PYTHONPATH=src python3 -m robot_agent_monitor \
  --approach-jsonl path/to/approach.jsonl
```

Stage-A에는 아직 JSONL CLI 입력이 없다. 현재는 내장 orchestration scenario 또는 Python
API로 구성한다.

## 9. Loopback API

서버는 상태를 변경하지 않는 GET endpoint만 제공한다.

```text
GET /api/config
GET /api/scenarios
GET /api/scenarios/{scenario_id}

GET /api/approach/config
GET /api/approach/scenarios
GET /api/approach/scenarios/{scenario_id}

GET /api/stage-a/config
GET /api/stage-a/scenarios
GET /api/stage-a/scenarios/{scenario_id}
```

Scenario 상세 응답은 metadata, demo config, raw samples/actions, evaluated snapshots와 adapter
요약을 포함한다. `/api/approach/*`는 `VISUAL_PREGRASP_ONLY`, `/api/stage-a/*`는
`SYNTHETIC_ORCHESTRATION_ONLY` validity boundary를 명시한다.

## 10. Dashboard 사용법

상단 `Monitor`에서 다음 화면을 전환한다.

- `Task stage`: 일반 작업 trace 판정
- `VLA approach`: bilateral readiness, stop ticket과 transition 허용 여부
- `Stage-A executive`: fixed-path phase, active skill, recovery 대기와 adapter authority

각 화면에서 scenario를 선택하고 `Play`, `Pause`, `Step`, `Reset`으로 virtual-time trace를
탐색한다. Timeline sample을 선택하면 그 시점의 phase/status/reason, uncertainty, evidence와
raw sample을 함께 볼 수 있다.

## 11. Demo 설정

다음 수치는 테스트와 상태 머신 경계 검증을 위한 값이다. 실기 안전 한계나 detector의
검증된 operating point가 아니다.

### 작업 monitor `demo-v0`

| 항목 | 값 |
| --- | ---: |
| 목표 lift | `0.10 m` |
| lift tolerance | `0.005 m` |
| hold duration | `10.0 s` |
| sensor stale | `0.50 s` |
| stall window | `2.0 s` |
| 최소 height progress | `0.005 m` |
| setdown stability | `1.0 s` |
| settled vertical speed | `0.01 m/s` |

### 접근 monitor `approach-demo-v0`

| 항목 | 값 |
| --- | ---: |
| observation freshness | `0.20 s` |
| 최대 camera skew | `0.05 s` |
| 최대 center error U/V | `0.05 / 0.05` |
| 최대 scale error | `0.08` |
| 최대 rotation error | `0.10 rad` |
| 최대 perspective error | `0.08` |
| approach-ready dwell | `0.40 s` |
| settle dwell | `0.30 s` |
| VLA stop timeout | `2.00 s` |

## 12. 현재 검증 범위

자동 테스트는 다음 경계를 다룬다.

- strict sample parsing과 JSONL run identity/ordering
- 작업 monitor 규칙, timer boundary와 terminal latching
- bilateral approach readiness, freshness/skew, dwell과 lifecycle stop
- stop timeout/failure와 idempotent ticket
- Stage-A 고정 전환, recovery, abort와 adapter cancel
- 실행 후 observation push와 ingress timeout
- loopback API, CLI와 dashboard 정적 자원
- synthetic end-to-end scenario

2026-09-07 현재 checkout에서 전체 suite `125 passed`와 두 ingress scenario의 대시보드
표시를 확인했다. 이 결과는 synthetic/replay 소프트웨어 경로에 대한 검증이며 실제 카메라,
VLA 또는 로봇의 성능·안전 검증이 아니다.

## 13. 실제 입력 연결 순서

가장 짧은 다음 연구 루프는 `ObservationIngressAdapter` 앞에 실제 observation producer를
연결하는 것이다.

1. 고정된 박스/머리 자세에서 좌우 손목 RGB frame을 수집한다.
2. 각 frame을 `MarkerObservation`으로 바꾸는 detector를 구현한다.
3. torso 장면 판정을 `TorsoSceneObservation`으로 만든다.
4. 세 관측을 같은 `ApproachSample`로 묶어 active ingress에 `push()`한다.
5. 기록된 입력으로 freshness, camera skew, ready dwell과 timeout을 조정한다.
6. 그다음에만 `SimulatedVlaAdapter`를 실제 VLA lifecycle adapter로 교체한다.
7. 실제 grasp/lift/setdown adapter는 독립된 safety arbiter와 hardware writer 계약이 준비된
   뒤 연결한다.

초기 detector는 로봇-카메라 full extrinsic 없이 각 손목 카메라의 reference view 오차를
독립적으로 출력할 수 있다. 다만 이 가정은 실제 영상 수집으로 가시성, 반복성, 조명 변화와
근접 시 field of view를 확인해야 한다.

## 14. 현재 포함하지 않는 기능

- RGB/RGB-D frame 수집과 marker/object detector
- ROS 또는 DDS transport
- 실제 VLA start/stop/status 연동
- grasp, lift, hold, setdown motion 실행
- motion planning, WBC 또는 actuator command
- hardware writer, command ownership와 safety arbiter
- 실기용 threshold calibration
- 접촉력, motor current, MCP position 또는 load-transfer 판정

따라서 이 프로젝트의 snapshot만으로 “박스를 실제로 안전하게 파지했다”거나 “실제 로봇에
배포할 준비가 됐다”고 결론 내릴 수 없다.

## 15. 문서 유지 원칙

- 구현 상태가 바뀌면 먼저 이 문서의 현재 범위와 제외 항목을 갱신한다.
- 새 입력이나 adapter에는 provenance, deadline/timeout, cancel, typed failure와 evidence를
  함께 기록한다.
- 실기 검증 결과는 synthetic 결과와 분리하고 사용한 run, 설정과 telemetry artifact를
  명시한다.
- IGRIS Skill의 좌표계·IK·API 계약은 `robot_agent_skill.md`에 누적한다.
