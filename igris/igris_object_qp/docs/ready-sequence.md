# 실측 READY 동작 연속 녹화

## 반복 작업용 통합 파이프라인 (권장)

저장소 루트에서 아래 명령 하나로 시작합니다.

```bash
uv run python scripts/ready_pipeline.py
```

1. 왼팔: Enter로 시작 → 손으로 움직임 → Enter로 저장.
2. 자동으로 오른팔 녹화로 전환: 동일하게 Enter로 시작/저장.
3. 자동으로 Viser 정렬 서버를 실행합니다. 터미널에 표시된 주소로 접속합니다
   (기본 `http://127.0.0.1:8131`, 포트는 `--port`로 변경 가능).
4. 양팔 시작 시간을 맞추고 **합쳐 저장 + READY 변환**을 누릅니다.
5. 합치기·관절/PJS 보정·속도 시간축 보정·정/역방향 검사 후 결과를 저장하고
   정렬 서버를 종료합니다. 터미널에 최종 READY와 보고서 경로가 표시됩니다.

`artifacts/ready_pipeline/<시각_ID>/`에 `raw/left`, `raw/right`, `merged`,
`session.json`을 모읍니다. 원본을 덮어쓰지 않으며, 이미 실행 중인 operator GUI의
READY를 바꾸거나 실로봇을 자동 재생하지 않습니다. 녹화기는 LowState 수신 전용입니다.
로봇을 손으로 움직일 수 있는 상태는 현장에서 별도로 준비해야 합니다.

중단 후에는 터미널에 출력된 세션 경로로 재개합니다.

```bash
uv run python scripts/ready_pipeline.py --session artifacts/ready_pipeline/<시각_ID>
```

저장된 팔은 다시 녹화하지 않습니다. 정렬 화면을 닫기만 하면 미완료 상태로 남습니다.
성공한 세션을 재실행하면 결과만 확인하며, 입력/출력 파일이 바뀌었으면 거부합니다.
다시 녹화하거나 시작 시간을 바꿔 새 결과를 만들려면 새 세션을 사용하세요.
`--dds-xml`, `--namespace`, `--domain`, `--rate-hz`는 첫 실행 시 지정할 수 있고
세션에 보존됩니다. 같은 세션을 동시에 두 프로세스로 실행할 수 없습니다.

이미 녹화한 좌·우 파일부터 시작할 수도 있습니다.

```bash
uv run python scripts/ready_pipeline.py \
  --left artifacts/ready_sequences/left/<왼팔파일>.json \
  --right artifacts/ready_sequences/right/<오른팔파일>.json
```

시작 시간을 알고 있다면 GUI 없이 처리합니다. 이 모드는 DDS 녹화를 시작하지 않습니다.

```bash
uv run python scripts/ready_pipeline.py \
  --left artifacts/ready_sequences/left/<왼팔파일>.json \
  --right artifacts/ready_sequences/right/<오른팔파일>.json \
  --headless --left-start 0.5 --right-start 1.2
```

아래는 각 단계를 개별 실행하는 기존 명령입니다.

`capture_ready_pose.py`는 **단일 자세** 저장입니다. 동작의 중간 경로까지
저장하려면 아래의 **`capture_ready_sequence.py`**를 사용합니다.
기존 `artifacts/ready_poses/` 파일은 변경하지 않습니다.

저장 대상은 TOW3가 아닌 로봇 `igris_c_IG17/rt/lowstate`의 `joint_state`입니다.
왼팔과 오른팔을 각각 녹화합니다. 이 프로그램은 DDS 수신만 하며 Torque,
모드, 로봇 움직임을 변경하지 않습니다. 손으로 조작할 수 있는 로봇 상태는
별도로 준비해야 합니다.

저장소 루트에서 실행:

```bash
uv run python scripts/capture_ready_sequence.py --side left
```

1. 로봇을 녹화 시작 자세로 맞춥니다.
2. **Enter → 녹화 시작**. 선택한 팔을 손으로 움직여 READY까지 이동합니다.
3. **Enter → 녹화 종료 및 저장**. `SAVED` 뒤에 파일 경로가 나옵니다.
4. `q`로 종료합니다. 녹화 중 `q`/Ctrl+C도 수신된 데이터가 2개 이상이면 저장합니다.

오른팔은 별도로 실행합니다.

```bash
uv run python scripts/capture_ready_sequence.py --side right
```

출력: `artifacts/ready_sequences/{left,right}/ready_*_sequence_*.json`.
약 100 Hz 상한으로 **실제로 수신한** q/dq 7개, 호스트 수신 시간,
DDS 원본 헤더를 저장합니다. 최대 녹화 길이는 600초입니다.
수신 공백(기본 0.25초 초과), 잘못된 샘플, 종료 시 수신 지연은 파일에 남깁니다.
`quality`는 기록 품질 표시이며 궤적 안전성 판정이 아닙니다.

## 오프라인 Viser 재생

새로 녹화한 파일 경로를 지정합니다.

```bash
uv run python scripts/replay_ready_sequence.py artifacts/ready_sequences/left/<녹화파일>.json --port 8130
```

`http://127.0.0.1:8130`에서 재생 체크박스, 시간 슬라이더, 배속을 조절합니다.
기록된 최초 자세부터 재생하며 **HOME 연결 동작을 생성하지 않습니다**.
선택하지 않은 관절은 시작 시점 값으로 표시하고, 손가락은 모델 기본값입니다.
수신 공백은 직전 자세로 대기한 다음 다음 실측 샘플로 전환합니다.
두 팔을 따로 녹화한 자료를 시간 동기화된 양팔 동작으로 간주하지 않습니다.

이 재생은 **관절 궤적의 운동학 시각화**이며 제조사 동역학 SIM, 접촉·충돌 검증,
실로봇 재생이 아닙니다. 기존 단일 자세 파일을 넣으면 시퀀스가 아니라는 오류로
거부합니다. 중간 경로를 임의로 만들어 원래 녹화처럼 보여주지 않습니다.

## 좌·우 시간축 정렬 및 합치기

```bash
uv run python scripts/align_ready_sequences.py \
  --left artifacts/ready_sequences/left/<왼팔녹화>.json \
  --right artifacts/ready_sequences/right/<오른팔녹화>.json \
  --port 8131
```

`http://127.0.0.1:8131`에서 한 로봇에 양팔을 함께 표시합니다.

1. **왼팔 원본 / 오른팔 원본 → 시작 시점**을 각각 조절합니다.
   예: 왼팔 2초, 오른팔 5초를 선택하면 이 두 자세가 공통 0초입니다.
2. **양팔 동시 재생** 또는 **공통 시간** 슬라이더로 합친 동작을 확인합니다.
   공통 1초에는 왼팔 원본 3초, 오른팔 원본 6초가 표시됩니다.
3. 필요하면 **현재 양팔 위치를 새 시작점으로**를 누릅니다.
4. **합쳐 저장**하면 `artifacts/ready_sequences/merged/ready_both_*.json`이 생성됩니다.
   원본 파일은 변경하지 않습니다. 저장한 파일은 `replay_ready_sequence.py`로 재생합니다.

시작 전 구간을 제외하고 **각 팔의 원래 속도는 유지**합니다. 미리보기 배속은
저장에 반영하지 않습니다. 먼저 끝난 팔은 마지막 자세를 유지합니다.
합친 파일은 양팔 q14와 공통 시간, 원본 경로·내용 해시, 선택한 시작 시간,
수신 공백을 보간하지 않기 위한 팔별 표시를 포함합니다.
원본 샘플 시간을 정렬한 합집합으로 저장하므로 한쪽 샘플을 버리지 않습니다.
가공된 궤적의 속도와 실측 속도를 혼동하지 않도록 원본 dq를 복사하지 않습니다.

이는 별도로 녹화한 동작을 편집해 합친 자료이며 동시 취득한 측정값이 아닙니다.
비상지 관절은 왼팔 원본의 시작 값을 표시용으로만 사용합니다.
양팔 사이의 충돌과 실제 작업장 간섭은 별도로 검증해야 합니다.

## 합친 궤적을 실기 GUI용 READY로 한 번에 변환

정렬 GUI의 **합쳐 저장 + READY 변환** 버튼은 합친 원본을 저장한 뒤,
아래 변환기를 호출해 별도 `_operator_ready.json`과 `.report.json`을 만듭니다.
기존 **합쳐 저장** 버튼은 보정 없이 q14 시퀀스만 저장합니다.
이미 합친 파일은 GUI 없이도 변환할 수 있습니다.

```bash
uv run python scripts/convert_ready_sequence.py \
  artifacts/ready_sequences/merged/ready_both_20260923_033813_9160754e.json
```

변환 내용:

- q14 → 기존 `igris-ready-workflow-v1` q31 형식. 실행 대상은 양팔 14개뿐입니다.
- 기존 `CoreArmLimits`의 관절 하한/상한에 맞추고, 손목 roll/pitch는 제조사 PJS
  허용영역 안의 가장 가까운 점으로 보정합니다. 제한 자체를 완화하지 않습니다.
- 샘플 수, 양팔 정렬 시작점, 원본 출처, 비상지 표시 좌표를 보존합니다.
  위치 보정 후 빠른 구간만 공통 시간축에서 늘려 **최대 0.95 rad/s**로 맞춥니다.
  경로 점을 삭제하거나 기하학적으로 평활화하지 않으며 HOME 동작도 삽입하지 않습니다.
- 실제 operator의 READY·GoTOHome 계획 함수로 각각 10ms 재샘플링/속도 검사를 합니다.
  변환 파일에 **1 rad/s** 실행 한도를 저장합니다. Core의 WALK_LOW 제한을 올리지 않습니다.
- 입력/출력 SHA256, 모든 보정 샘플의 전후 값, 관절별 보정량, 양방향 검사 결과를
  `.report.json`에 남깁니다. 원본/출력 타임스탬프와 늘어난 구간 수도 기록합니다.
  원본과 기존 출력은 덮어쓰지 않습니다.

기본 보정 예산은 **관절별 최대 5°**입니다. 더 큰 오차나 움직임 중 수신 공백,
잘못된 데이터는 변환 실패로 표시합니다. 수신 공백을 임의로 이어 붙이지 않습니다.
5°는 변환 허용 예산이지 로봇의 새로운 관절 제한이 아닙니다.
0.95 rad/s 이하인 구간은 원래 시간을 유지하고, 빠른 구간만 필요한 만큼 늘립니다.
양팔에 같은 시간축을 적용하므로 서로의 동작 정렬은 유지됩니다.
`--velocity-rad-s 0.8`처럼 더 낮은 한도도 지정할 수 있습니다(최대 1).
의도적으로 더 느리게 만들려면 `--time-scale 1.5`로 원본 시간을 1.5배로 늘린 뒤
국소 시간 보정을 수행할 수 있습니다.
`--output skills/my_ready.json`으로 새 파일 경로를 지정할 수 있습니다.
기존 파일을 다시 쓰려면 새 이름을 선택하십시오.

변환된 파일을 GUI에 지정하려면 (서버 시작만으로 동작하지 않음):

```bash
uv run python -m igris_object_qp.operator_gui \
  --config config/operator_8125.json \
  --ready artifacts/ready_sequences/merged/ready_both_20260923_033813_9160754e_operator_ready.json
```

실기 제어가 필요할 때만 기존처럼 `--allow-real-hold`를 명시적으로 추가합니다.
동일 포트의 기존 서버를 이 변환기가 종료/재시작하거나 궤적을 자동 교체하지 않습니다.
궤적 시작/끝점까지의 연결은 게인 전환 후 Core가 실제로 소유한 현재 명령 자세에서
다시 계산합니다. 계획 시점과 실행 시점 사이의 자세 차이를 20ms 안에 따라잡지 않습니다.
이 연결에는 세션의 기존 속도 한도를 적용하고, 비상지 좌표는 변경하지 않습니다.
이 검사는 **오프라인 위치/PJS/속도 호환성** 검사입니다. 양팔/환경 충돌,
가속도·토크·하중, 실측 추종 품질은 검증하지 않습니다.
변환된 자세가 조금 달라질 수 있으므로 실제 동작 전 Viser/SIM 검토가 필요합니다.

## operator_gui의 READY로 사용

기본 파일은 `skills/ready_20260923.json` (원본 `ready_both_20260923_183050_522a61a5_operator_ready.json`과 동일)
입니다. `config/operator_8125.json` 및 `--ready` 생략 시 사용합니다.
명시적인 `--ready`는 기본값보다 우선하며, 실행 중인 GUI에는 자동 반영되지 않습니다.

- **Init Pose**: 새 제어 세션의 최초 요청은 READY 궤적을 정방향 재생합니다.
- READY를 완료했거나 TOW3 조작을 시작한 뒤의 **Init Pose**는 현재 명령 자세에서
  READY 마지막 양팔 자세로만 보간합니다. 녹화 시작점으로 돌아가는 우회는 없습니다.
- **Ready → Home**: 기존 GoTOHome 역재생입니다. 완료 후 다음 Init Pose는 다시
  정방향 재생합니다. 제조사 HOME preset이나 전신 0 자세 명령과 다릅니다.
- 두 이동 모두 양팔만 대상으로 하며, 완료 후 TOW3는 자동 재개하지 않습니다.
  끝 자세로 직접 연결하는 경로는 원래 녹화 경로와 다르므로 장애물을 별도로 확인해야 합니다.

합친 `ready_both_*.json`을 기존 실행 명령의 `--ready`에 바로 지정할 수 있습니다.
로더가 q14를 기존 워크플로의 q31 표현으로 변환하며, 원본 시간과 출처를 유지합니다.
READY 실행 대상은 양팔 14개 관절뿐입니다. 허리·하지의 녹화 값을 명령하지 않습니다.
READY는 초기 연결 보간 후 원본 시간축을 10ms 주기로 재샘플링합니다.
초기 연결 시간은 별도이며, 녹화 본체의 명목 시간은 원본 샘플 수와 무관합니다.
지연을 누적하는 추종 필터 대신 시간축에서 선형 보간합니다. 추가 평활 필터는 적용하지 않습니다.
기존 속도 제한으로 원래 시간이 불가능하면 사전 거부하며 자동으로 시간을 늘리거나 제한을 풀지 않습니다.
10ms 재샘플 구간을 순서대로 송신합니다. 실행 지연 시 구간을 건너뛰어 따라잡지 않고
완료 시간을 늘립니다. 따라서 실제 완료 시간은 녹화 길이보다 길어질 수 있습니다.
20ms를 넘긴 송신 호출은 지연 경고를 최대 초당 1회 기록하며, 완료 시 녹화/실제 시간과
지연 통계를 기록합니다. 지연 자체로 재생기를 FAULT 처리하지 않지만 속도·관절·PJS 및
core의 기존 검사와 취소 처리는 유지하며, core가 경로를 보정하면 중단합니다.
자동 실행이나 연결 시 READY 동작은 추가하지 않습니다.
수신 공백에 따른 불연속이 있으면 GUI 로드는 허용하되 READY 실행은 거부합니다.

`GoTOHome — READY 역재생`은 연결된 LOW/WALK_LOW 세션에서 명시적으로 요청합니다.
현재 양팔에서 녹화의 끝 자세로 연결한 다음, 기록 시간을 뒤집어 시작 자세까지 재생합니다.
제조사 HOME preset, 관절 0 이동, 전신 명령이 아닙니다. 양팔만 명령합니다.
정방향과 역방향 모두 종료 후 TOW3는 자동 재개하지 않고 왼쪽 A 입력을 기다립니다.
별도 초기 연결 및 실제 관절의 추종 지연은 원본 길이와 구분해야 합니다.

변환된 READY/GoTOHome은 파일에 저장된 **1 rad/s 이하** 한도를 명령 단위로
적용합니다. 한도 메타데이터가 없는 기존 파일은 이전의 1.5 rad/s 정책을 유지하므로,
1 rad/s에 맞추려면 위 변환기를 다시 실행해 새 파일을 지정하십시오.
초기 연결 이동은 세션의 기존 속도 한도를 유지합니다. 전역 프로파일,
TOW3/QP 속도, 관절 위치 및 손목 PJS 제한은 변경하지 않습니다.

### READY 전용 PD (사용자 제공 TOW3 화면 기준)

양팔 동일: 어깨 pitch/roll KP=75 KD=0.5, 어깨 yaw·elbow pitch KP=45 KD=0.15,
손목 yaw/roll/pitch KP=20 KD=0.5. 화면의 axis 방향 토글은 적용하지 않습니다.
READY/GoTOHome 진입 시 현재 목표 자세에서 0.5초 동안 양팔 게인만 전환합니다.
이 전환과 초기 위치 연결 시간은 녹화 재생 길이와 별도입니다.
재생 완료 후 대기 중에도 전용 PD를 유지하고, 왼쪽 A로 TOW3 제어를 재개할 때
0.5초 동안 세션의 기존 게인으로 복구합니다. 허리·하지 게인은 보존합니다.
취소/오류 시 자동으로 높은 게인으로 복구하지 않습니다. 실제 처짐·추종 지연 및
모터 부담 감소는 하드웨어에서 별도 확인해야 합니다.

### 제조사 SIM에서 같은 재생 코드 검증

로컬 제조사 이미지·fixture가 있는 환경에서만 사용합니다. 새 컨테이너는
`--network none`, private IPC, ROS domain 223으로 실로봇과 분리됩니다.
아래 명령은 SIM 초기화와 WALK_LOW 진입 후 READY 정방향 및 GoTOHome 역방향을
자동 실행합니다. 기존 GUI 또는 실로봇에는 연결하지 않습니다.

```bash
uv run python scripts/run_vendor_sim.py \
  --session artifacts/sim_ready_review_NEW \
  --seconds 90 \
  --ready-replay skills/ready_8125.json \
  --replay-delay-ms 160 \
  --replay-entry-offset-rad 0.03
```

session 경로는 매번 새로운 이름으로 지정합니다. 역재생의 30/300/700번째 명령에만
지연을 주입합니다. `summary.json`과 `worker_exit.json`으로 성공 여부를 확인합니다.
`--replay-entry-offset-rad`는 계획에만 오른쪽 shoulder roll 오차를 넣는 회귀 시험입니다.
이 오차를 실제 목표로 송신하지 않고 실행 직전 연결을 다시 계산하는지 확인합니다.
SIM의 Core 세션 속도 한도도 1 rad/s로 설정합니다.
`samples.jsonl`에서 실제 송신 PD·목표·측정 관절값을 비교합니다. 추종오차/송신공백
종료 설정은 현재 operator 경로와 동일하게 비활성화하므로, 완료 여부만으로 추종
품질을 판단하지 않습니다. 이 시험에는 실제 박스 하중이나 작업대 충돌 검증이 없습니다.
