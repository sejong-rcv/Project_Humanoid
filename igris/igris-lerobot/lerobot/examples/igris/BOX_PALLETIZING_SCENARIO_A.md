# Box Palletizing Scenario A 학습 운영안

2026-10-30 기준 제안이며 학습을 실행하지 않았다. 통합 대상은 8개 세션, 200 episodes, 131,422 frames, 15 FPS다. 누적 master의 state/action은 허리 3축과 양팔 각 7축으로 구성한 17D이며 RGB 3개, tactile heatmap 2개와 기존 task 문구 3개를 보존한다. Tactile은 이미지로만 저장하고 raw 수치 필드와 관련 통계는 제거한다. joint/motor tau_est도 같은 SDK 슬롯의 17D로 선택하며 기존 timing과 별도 current 필드는 유지한다. 관절 토크는 관절명, 모터 토크는 실제 액추에이터명으로 저장한다. 이번 200개 원본은 joint/motor tau_est 각31D였고 별도 current 필드는 없다.

## 통합 저장과 재현

Record Web의 기본 저장소는 `kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse`다.
녹화 세션을 로컬에 보존하고 종료 후 `main`에 한 커밋으로 추가한다. `meta/ingest.json`의 파일 해시로
동일 세션 재전송을 생략하며, 기존 세션을 수정한 경우에는 중복 추가하지 않고 오류로 멈춘다.
동시 업로드가 충돌하면 로컬 세션을 유지하고 UI의 커밋 재시도로 최신 데이터에 다시 병합한다.
기존 31D 원본 세션은 별도 임시 디렉터리에서 이름 기준 17D로 변환하고 raw tactile을 제거한 뒤 병합한다.
이 변환은 state/action과 두 tau 배열의 값·feature names·global/episode stats를 17D로 맞추고 raw tactile을 제거한다. 별도 전류·timing·영상은 유지한다. 그 밖의 스키마/FPS 차이는 오류로 중단한다.

기본 `repo_id`만으로 로드하지 않고 **반드시 `revision`을 지정**한다. 누적 저장소에는 이동하는
`v3.0` 별칭을 만들지 않는다. LeRobot의 버전 자동 선택에 의존하지 않도록 학습에는 커밋 SHA,
최신 데이터 탐색에만 `revision="main"`을 쓴다. 위치·토크 17D 기준선은
`baseline-200-tau17-20261030` 태그로 고정한다. 이전 tau31 기준선 `baseline-200-20261030`도 보존한다.
저장소와 앞으로의 자동 누적은 사용자 요청에 따라 private이다.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(
    "kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse",
    revision="<Hub 커밋 SHA>",
    episodes=[...],  # split manifest의 train, validation, test 중 하나
)
```

현재 helper는 커밋마다 로컬에서 통합 메타데이터를 다시 계산한다. 영상은 재인코딩하지 않으며
Hub는 같은 내용의 파일을 재사용한다. 데이터가 커지면 병합 시간과 임시 디스크 공간을 확인한다.

## 데이터와 비교 기준

- 초기 split은 세션 1–6의 130 episodes를 train, 세션 7의 40개를 validation, 마지막 세션의 30개를 test로 고정한다. 시간 순서에 따른 첫 기준선이며 OOD 성능이 입증된 split은 아니다. 세션별 물체·위치·무게·수집일 정보가 확보되면 별도 평가 세트를 추가한다.
- `main`은 계속 늘리되 학습은 정확한 commit SHA와 split manifest에 고정한다. `source fingerprint + 원본 episode index`를 영구 ID로 삼고 새 데이터가 추가되어도 기존 test를 train으로 이동하지 않는다.
- 원본 31D의 관절 이름으로 허리3+양팔14를 선택해 별도 17D master를 만든다. 원본 녹화는 덮어쓰지 않는다. state/action과 joint/motor tau의 데이터·feature metadata·global/episode stats를 같은 SDK 슬롯 순서로 변환한다. normalization/quantile은 train에서만 계산해 checkpoint에 저장한다.
- run마다 dataset SHA, split SHA, 모델 base SHA, 코드 SHA, sensor keys, 17D 축 이름, 정규화·전처리, seed, 유효 batch, step 수를 기록한다. 과거 task-finetuned 모델이 test를 이미 봤다면 비교 실험의 초기 모델로 쓰지 않는다.

| 조건 | Head | Wrist 좌·우 | Tactile 좌·우 |
|---|---|---|---|
| H | 사용 | 제외 | 제외 |
| HW | 사용 | 사용 | 제외 |
| HT | 사용 | 제외 | 사용 |
| HWT | 사용 | 사용 | 사용 |

먼저 3모델 × 4조건 × 동일 seed 1개로 12개 run을 비교한다. 이후 3개 seed로 반복한다. 모델별 4조건은 학습 방식·유효 batch·데이터 노출량·checkpoint 선택 기준을 고정한다. Tactile 미사용 조건에서는 두 heatmap을 입력에서 제외한다. raw tactile은 master에 없으며 전류·torque는 비교 조건에 따른 혼입을 막기 위해 기본 policy state에 연결하지 않는다.

## 자원 배치

| 자원 | 우선 작업 | 방식 |
|---|---|---|
| H200 1장 | π0.5의 4조건 순차 실행 | BF16 full fine-tune + gradient checkpointing. HWT로 메모리 pilot 후 batch 확정 |
| PRO6000 1장 | GR00T N1.7의 4조건 순차 실행 | 먼저 vision/language backbone 고정, projector·diffusion·VLLN 학습. 좋은 조건만 backbone 일부 해제 실험 |
| A100 40GB 3장 | ACT의 4조건/seed 반복 | GPU당 독립 run 하나. 최초 4조건 분담 후 3seed 확장, 완료 후 π0.5 PEFT 또는 평가 작업 |

GPU별로 작업 하나씩 큐로 운영한다. 서로 다른 GPU를 하나의 분산 학습으로 묶기보다 독립 실험에 배정한다. A100 세 장의 메모리는 단일 GPU 120GB처럼 쓸 수 없으며, 분산 full fine-tune은 별도의 sharding 설정과 검증이 필요하다.

GR00T 공식 권고는 40GB 이상이다. 공개 속도표는 2-camera·backbone 고정·데이터 로딩 제외 조건이므로 5-sensor batch/속도로 그대로 사용하지 않는다. 현재 LeRobot N1.7의 옛 `lora_rank` 필드는 미연결이므로 GR00T LoRA를 기본 경로로 삼지 않는다. [NVIDIA 하드웨어 가이드](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/hardware_recommendation.md), [측정 조건](https://github.com/NVIDIA/Isaac-GR00T)

π0.5 full fine-tune은 H200에 우선 배정한다. OpenPI의 참고치는 full >70GB, LoRA >22.5GB지만 구현·영상 수에 따라 달라진다. 원본 OpenPI PyTorch LoRA는 미지원인 반면 현재 로컬 LeRobot π0.5에는 별도 PEFT target 구현이 있다. A100의 π0.5 LoRA는 실제 HWT 입력으로 pilot 후 사용한다. [OpenPI](https://github.com/Physical-Intelligence/openpi), [LeRobot π0.5](https://huggingface.co/docs/lerobot/pi05), [LeRobot PEFT](https://huggingface.co/docs/lerobot/peft_training)

## 평가와 증분 수집

Offline joint action error와 validation loss는 checkpoint 선택에 사용한다. 서로 다른 모델의 원시 loss를 직접 순위로 비교하지 않는다. 실제 강인성은 고정한 초기 조건에서 성공률, slip/drop, 재파지, 개입률, 완료시간과 추론 지연으로 비교한다. 조명·배경, box 위치·무게·표면, 시야 가림, tactile noise/dropout을 평가 조건으로 기록한다. 실물 평가는 해당 동작에 대한 별도 승인이 필요하다.

신규 25–50 episodes마다 데이터 snapshot과 같은 4조건 평가를 갱신한다. 초기에는 누적 train 전체에서 재학습해 새 세션만 학습할 때의 망각과 수집 시기 편향을 줄인다. 기존 test는 유지하고 신규 어려운 조건은 별도 holdout으로 추가한다. 데이터가 200개라는 사실만으로 일반적인 강인성을 결론내리지 않는다.

Tactile은 동일한 변환으로 생성된 8행 heatmap 이미지만 비교에 사용한다. RGB 색상 증강이나 임의 crop이 tactile 압력·위치 의미를 바꾸지 않도록 전처리를 확인한다. 현재 π0.5 배포 모델은 RGB 3개만 사용하므로 tactile 추가는 새 관측 계약이다. 과거 GR00T 모델의 12행 tactile과 이번 8행 tactile을 혼용하지 않는다.

읽기 전용 점검에서 PRO6000은 `nvidia-smi: Unknown Error / No devices were found`, A100은 SSH 인증 실패였고 H200 접속 정보는 확인하지 못했다. 하드웨어 복구·접속 확인 전에는 위 자원 배치를 실행 가능 상태로 간주하지 않는다. 학습, 다운로드, 실물 동작은 실행하지 않았다.

원본 로컬 31D 녹화는 복구용으로 그대로 보존했다. 새 공식 녹화는 처음부터 위치·토크17D와 촉각 이미지 규격으로 저장한다.
전류/tau는 보존용 계측이며 최초 센서 ablation에서 모델 입력에 추가하지 않는다. 별도 입력 실험을 할 때만 명시한다.

## 초기 스냅샷과 실행 계획 파일

- Dataset: https://huggingface.co/datasets/kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse
- Revision: `77b1f3e6d74c6fd3a2bb0001a5206d371f4661dc`
- Immutable tag: `baseline-200-tau17-20261030`
- Train/validation/test: 130/40/30 episodes (세션 단위 분리)
- 로컬 근거 디렉터리: `/home/rcv/workspace/Project_Humanoid/outputs/box_palletizing_scenario_a_20261030/tau17_named_v2/`
- `split_200_v2.json`: 기존과 같은 episode/source identity와 130/40/30 분할, 새 데이터 revision. `training_plan.json`: 12개 초기 실험, 입력 feature 명시.
- 학습 서버에는 split manifest도 함께 복사하고 `dataset_revision`과 `split_sha256`를 실험 기록에 남긴다.
- `publication_receipt.json`, `audit_tau17.json`, `privacy_receipt.json`: 게시·토크 전수 변환·private 전환 근거. 상위 디렉터리의 `source_verification.json`은 변경 없는 원본 영상의 전수 디코딩 근거다.

초기 기준선은 같은 환경에서 수집된 세션을 시간 순서로 분리했다. 강인성 평가는 별도 조건별 holdout을 추가해야 한다.

토크17 전환 검증: 131,422행과 global/episode stats의 두 tau 배열을 SDK 슬롯 선택값과 전수 비교했다. 다른 값·200개 episode/task/영상 참조와 원본 92개 파일은 그대로이며, 영상 52개 bytes도 동일하다. 원격 66개 파일 해시와 private·새 태그·기존 태그 보존을 확인했다. 실제 데이터 3개 프레임으로 68개 joint/motor series를 Rerun 파일에 기록했다.
새 snapshot의 66개 파일 해시와 600개 loader sample도 통과했다. 네트워크/DNS 장애로 비영상 8개만 다시 다운로드했고, 나머지 6개와 영상 52개는 이미 검증한 원격 해시와 동일한 로컬 파일을 재사용했다. 새 코드를 반영한 Record Web은 private·17D 설정으로 idle이며 재시작 후 DDS 쓰기는 0회다. 실제 새 녹화나 물리 동작은 수행하지 않았다.
명목 timestamp는 15 Hz 등간격이며 실제 lowstate 수신 평균은 14.9603 Hz, 최대 간격은 0.3353초다. 0.1333초 초과 간격 24회를 타이밍 품질 지표로 보존했다.
