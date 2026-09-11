# Robot Agent research workspace

이 디렉터리는 `Project_Humanoid/agent`의 독립 Python 프로젝트입니다.
명령은 저장소 루트에서 `cd agent` 후 실행합니다.

현재 주요 실행 경로는 다음과 같습니다.

- `src/robot_agent_monitor/`: 모니터 UI, 관측 계약, 단계 실행 골격과 인식/추론 adapter.
- `experiments/rolltainer_view/`: 팔레트·롤테이너 관측과 작업 사이클 재생.
  최신 진입점과 필요한 데이터는 [CYCLE_REPLAY.md](experiments/rolltainer_view/CYCLE_REPLAY.md)에 있습니다.
- `experiments/umi_progress/`: UMI 영상 진행도와 사람 검토 도구.
- `experiments/umi_box_grasp/`: UMI 박스 파지/트래커 실험.
- `tests/`: 모니터와 adapter의 CPU 테스트.

최신 물류 작업 판정은 LLM 호출 없이 인식·촉각 기록을 사용하는 상태 전이입니다.
`파지 확인 → 이송 → 릴리즈 → 홈복귀 → 접근`을 처리하며 원본 관측과 운영상 판정을
분리합니다. [기능별 스킬과 재사용 경계](docs/SKILL_CATALOG.md)에 호출 단위,
입출력과 도메인 의존성을 정리했습니다. `skills/`에는 재호출 절차가 있으며,
`tools/run_logistics_skill.py`는 기존 물류 계산을 JSON 기록으로 호출합니다.

```bash
python tools/run_logistics_skill.py --list-operations
python tools/run_logistics_skill.py --input ordered-records.json --output new-result.json
```

JSON 입력 예시는 `skills/robot-logistics-observe/references/json-interface.md`와
`skills/robot-logistics-cycle/references/json-interface.md`에 있습니다.
한 호출 안에서는 시간순 기록을 따라 상태가 유지되고, 새 호출은 독립적으로 시작합니다.

Python 3.13 이상에서 모니터와 테스트 의존성을 설치할 수 있습니다.

```bash
python -m pip install -e ".[test,replay]"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

모델, 가상환경, 외부 소스 checkout, 녹화 데이터 및 생성 영상은 Git에 포함하지 않습니다.
기존 로컬 파일은 삭제하지 않으며, 재생 입력은 별도 `--data-root`로 지정합니다.
실험별 GPU/외부 장치/추가 의존성은 각 README를 확인합니다.

아래 내용은 기존 모니터와 adapter의 사용법입니다.

## Robot Agent Monitor C-lite v0

로봇 작업 trace를 재생하고, 규칙 기반 phase/status/reason/evidence를
브라우저에서 확인하는 로컬 모니터링 골격입니다.

구현 구조, 데이터 계약, scenario, API와 실제 입력 연결 순서는
[`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md)에서 확인할 수 있습니다.

현재 버전은 observer-only입니다. 로봇, ROS, DDS, planner, controller,
actuator와 연결되지 않으며 로봇에 명령을 보낼 수 없습니다. 내장 시나리오는
모두 `SYNTHETIC`이고, `demo-v0` 임계값은 테스트용 `DEMO_ONLY` 값이지 실제
로봇의 안전 한계가 아닙니다.

## 테스트

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
```

## 내장 시나리오 대시보드

```bash
PYTHONPATH=src python3 -m robot_agent_monitor --scenario success
```

출력된 `http://127.0.0.1:8765/` 주소를 브라우저에서 엽니다. 서버는 항상
loopback 주소에만 바인딩됩니다. `success`, `lift_stall`, `slip`,
`sensor_stale` 시나리오를 UI에서 전환할 수 있습니다.

## VLA 접근 완료 모니터

```bash
PYTHONPATH=src python3 -m robot_agent_monitor --approach-scenario approach_success
```

대시보드의 `Monitor` 선택을 `VLA approach`로 바꾸면 좌우 손목 marker의
reference-view 오차, torso 장면 상태, freshness/skew, ready/settle dwell,
simulated VLA stop ticket과 `transition_allowed`를 확인할 수 있습니다.

접근 모니터의 입력과 VLA acknowledgement는 현재 모두 `SYNTHETIC`입니다.
실제 marker 검출, 카메라 transport, live VLA 종료 연결은 포함하지 않습니다.
`READY_STABLE`은 정지 후 시각적 pre-grasp 위치가 유지됐다는 뜻이며 접촉,
하중 지지, 실제 파지 또는 lift 성공을 의미하지 않습니다.

## Stage-A orchestration skeleton

```bash
PYTHONPATH=src python3 -m robot_agent_monitor \
  --stage-a-scenario stage_a_success
```

대시보드의 `Monitor`를 `Stage-A executive`로 바꾸면 고정 경로
`OBSERVE → VLA_APPROACH → GRASP → LIFT → HOLD → SETDOWN → DONE`과 현재 Skill,
전환 evidence, 복구 대기 상태를 확인할 수 있습니다. `stage_a_retry`는 lift 실패에서
멈춘 뒤 simulated Agent의 `RETRY`를 받아 재개하는 경로입니다.

`PREPARE_HANDS`는 `start_stage_a(..., prepare_hands=True)`로만 삽입되는 선택적
read-only 준비 Skill 자리입니다. 기본 경로에서는 실행되지 않습니다. 현재 adapter는
모두 synthetic/replay이며 actuation authority는 `NONE`입니다. 실제 Skill transport,
hardware command, safety arbiter 연결은 포함하지 않습니다.

실행 중 관측 주입 경계는 `ObservationIngressAdapter.push(ApproachSample)`입니다.
`stage_a_ingress`는 Executive가 시작된 뒤 다섯 개의 synthetic 관측을 차례로 주입해
`VLA_APPROACH → GRASP → DONE`을 재현합니다. `stage_a_ingress_timeout`은 관측이 없는
상태가 demo timeout을 넘으면 `UNKNOWN → RECOVERY_REQUIRED`로 전환되는 경로입니다.

```bash
PYTHONPATH=src python3 -m robot_agent_monitor \
  --stage-a-scenario stage_a_ingress
```

## Online box identity → VLM boundary

`RealtimeScenePipeline.push(SceneFrame)`은 video batch가 아니라 카메라 프레임 한 장씩
받습니다. 각 프레임의 box detection을 `box-001` 같은 지속 ID와 화면 표시 번호로
매핑한 뒤, 번호와 bbox를 포함한 구조화 payload를 advisory VLM adapter에 전달합니다.
검출 배열 순서 변경과 짧은 가림은 ID를 유지하며, IoU 매칭이 애매한 경우에는 번호를
추측하지 않고 `IDENTITY_UNCERTAIN`으로 VLM 호출을 막습니다.

현재는 알고리즘 경계를 검증하기 위한 IoU tracker, raster overlay renderer와 replay
VLM adapter를 포함합니다. 실제 DART detector, ByteTrack/ReID 및
OpenAI-compatible vLLM HTTP transport는 아직 연결하지 않았습니다.

두 장의 수동 기준 사진으로 pick/place 후보 overlay를 생성하려면 다음을 실행합니다.

```bash
PYTHONPATH=src python3 -m robot_agent_monitor.photo_baseline \
  --rolltainer path/to/rolltainer.jpg \
  --pallet path/to/pallet.jpg \
  --output-dir artifacts/photo_baseline
```

빨간 bbox는 관측된 박스 ID입니다. 적재 위치는 미리 만든 `slot-00#` 후보 중에서
고르는 방식이 아닙니다. VLM이 번호가 붙은 support box와 전체 장면을 보고
`support_object_id + normalized keypoint_uv`를 자유 좌표로 제안하며, 검증기가 존재하는
support ID인지와 화면 내부 좌표인지를 확인한 뒤 선호 순서대로 `slot-001...` 이름만
붙입니다. 현재 두 사진의 bbox는 수동 주석이며, 이후 DART 결과를 같은 입력 계약에
연결합니다.

VLM의 좌표도 `RGB_2D_HYPOTHESIS_ONLY`입니다. 향후 RGB-D backprojection 및 ReKep
constraint 입력으로 확장하기 위한 2D seed일 뿐, 사진만으로 depth, 실제 지지면 크기,
충돌 여유, 도달 가능성 또는 적재 안정성을 검증하지는 않습니다. 기존
`placement_candidates.py`의 상단 중앙 휴리스틱은 비교 baseline일 뿐 활성 VLM 경로에는
사용하지 않습니다.

### DGX Spark vLLM adapter

DGX Spark에서는 `eugr/spark-vllm-docker`의 공식 DFlash2 recipe를 loopback으로
실행합니다. 32k context는 현재 PICK/PLACE JSON 판단에 충분하며 초기화 및 KV cache
비용을 줄입니다.

```bash
cd ~/spark-vllm-docker
./run-recipe.sh recipes/qwen3.8-27b-nvfp4-dflash2.yaml \
  --solo -d \
  --name robot-agent-qwen38-dflash2 \
  --host 127.0.0.1 \
  --max-model-len 32768
```

Robot Agent가 다른 호스트에서 실행될 때는 vLLM 포트를 외부에 공개하지 않고 SSH
tunnel을 사용합니다.

```bash
ssh -N -L 18000:127.0.0.1:8000 Spark
```

`OpenAiCompatibleVlmAdapter`의 `base_url`을 `http://127.0.0.1:18000`으로,
`artifact_root`를 번호 영상 디렉터리로 설정합니다. adapter는 `artifact://` 아래의
이미지만 읽으며 endpoint 또는 JSON 오류를 `PickPlaceReasoner`가
`VLM_ADAPTER_ERROR`와 `UNKNOWN`으로 변환합니다.

## JSONL trace 재생

```bash
PYTHONPATH=src python3 -m robot_agent_monitor --jsonl path/to/run.jsonl
PYTHONPATH=src python3 -m robot_agent_monitor --approach-jsonl path/to/approach.jsonl
```

JSONL 입력은 시작 전에 전체 검증됩니다. 잘못된 schema, 타입, 순서 또는
run identity는 로봇 작업 실패로 오인하지 않고 `TraceLoadError`로 거절합니다.
