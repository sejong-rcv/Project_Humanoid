# 1kg40 GoPro + tactile ACT

실행 위치는 `igris/igris-lerobot/lerobot/`이다. 준비 결과와 검증 파일은
`outputs/inference_ready_1kg40_tactile_20261016/`에 있다.

## epoch 10으로 초기 자세 이동 후 inference

`epoch_010.yaml`은 epoch 10 전용 체크포인트와 소켓을 사용한다.
epoch 5와 센서·관절·동작 제한 설정은 같으며, 체크포인트 7개 파일의 원격 SHA256과
episode 0/frame 0의 초기 관측 자세 출처를 검증했다.
서버가 실행 중이면 아래 서버 시작 명령은 생략한다.

```bash
uv run --no-sync python examples/igris/serve_act.py \
  --config outputs/inference_ready_1kg40_tactile_20261016/epoch_010.yaml
```

다음 명령은 **실제 로봇의 허리·양팔 17축을 움직인다**.
REAL/WALK_LOW, torque ON, 다른 LowCmd 송신 종료 상태에서 사용한다.
초기 자세로 8초 이동 후 3초 유지하고, 측정 자세 도달 확인에 성공하면
실시간 GoPro·좌우 tactile 입력으로 30초 inference와 Rerun 표시·로컬 기록을 시작한다.

```bash
CFG=outputs/inference_ready_1kg40_tactile_20261016/epoch_010.yaml
DISPLAY=:1 bash ../ros2/run.sh python examples/igris/run_act_from_start.py \
  --config_path "$CFG" \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --move-seconds 8 --hold-seconds 3 --seconds 30 \
  --output-dir "outputs/rollouts/act-1kg40-tactile-e010-$(date +%Y%m%d-%H%M%S)"
```

기존 `max_action_step=0.05` 제한은 유지한다. tracking-error/sender-gap gate는
기존 YAML대로 꺼져 있다. epoch 10에서도 sample/shadow 검사가 action-step 제한으로
중단되었다. 30초 실시간 구독 검사에서는 예측 440회와 tactile 변환 검사가 성공했지만
GoPro timeout 4회가 있어 전체 검사는 통과하지 못했다. 로봇 명령 송신은 0회다.
epoch 10 검증 결과는 `candidate_epoch_010/RESULTS.md`에 있다.

로봇 명령 없이 현재 센서의 epoch 10 예측만 표시하려면 다음 명령을 사용한다.

```bash
DISPLAY=:1 bash ../ros2/run.sh python \
  outputs/inference_ready_1kg40_tactile_20261016/probe_live.py \
  --config outputs/inference_ready_1kg40_tactile_20261016/epoch_010.yaml --seconds 30
```

## epoch 5로 실시간 예측 확인

2026-10-16 확인한 25-epoch 학습은 epoch 7 이후 CUDA OOM으로 중단되었다.
이 작업에서는 학습을 변경하지 않았다. 이후 별도 작업에서 재개된 상태도 감시에서 확인했다.
보존된 epoch 5 가중치와 정규화 파일 7개의 SHA256을
pro6000과 비교했고, 이 체크포인트만 별도 YAML로 실행한다.

상주 서버가 실행 중이면 첫 번째 명령은 생략한다. 서버는 센서나 로봇 제어를 열지 않는다.

```bash
uv run --no-sync python examples/igris/serve_act.py \
  --config outputs/inference_ready_1kg40_tactile_20261016/epoch_005.yaml
```

다른 터미널에서 아래 명령을 실행한다. GoPro·양쪽 tactile·LowState를 구독하고,
17D 예측을 Rerun에 표시한다. 매번 새 출력 폴더에 RRD, 입력 NPZ/PNG, 검사 결과를 저장한다.
**LowCmd writer 생성·명령 송신·mode/torque/hand 서비스 호출이 없다.**
센서 중복 구독을 피하기 위해 별도 port visualizer를 종료한 상태에서 실행한다.

```bash
DISPLAY=:1 bash ../ros2/run.sh python \
  outputs/inference_ready_1kg40_tactile_20261016/probe_live.py --seconds 60
```

현재 자세에서 첫 예측과 측정 위치의 최대 차이는 약 0.534rad였다.
sample/shadow sender 검사도 `max_action_step=0.05`에서 중단되었다.
입력·viewer 작동과 finite 예측이 물리 동작 준비 완료를 뜻하지 않는다.
안전 제한은 변경하지 않았다. 실제 로봇 동작은 별도 확인·승인이 필요하다.

실수신 검사에서 tactile은 오류 없이 왼쪽 약 49Hz, 오른쪽 약 47Hz로 수신됐다.
GoPro에는 약 0.31초 공백이 있었고, 60초 동안 오래된/새 프레임 없는 관측 5회가 거부됐다.
카메라만 구독해도 같은 공백이 재현되어 inference나 tactile 처리 없이도 발생한다.
수신 timeout은 늘리지 않았다. 연속적인 로봇 제어를 하기 전 GoPro 발행·전송 경로 안정화가 남아 있다.

## 모델 입력 계약

원본은 `kimyg119/box_palletizing_1kg_01_40`, revision
`389840cca6f8edefc50f478eda8873910ba86210`이다.

| 입력 | 실시간 처리 | 모델 형식 |
|---|---|---|
| `observation.state` | PJS 축 `[0,1,2,15..28]`, metadata 이름 순서 | float32 `(17,)`, rad |
| `observation.images.head_cam` | ROS2 JPEG 1280×720 → RGB → AREA resize | uint8 `(480,640,3)` |
| `observation.images.usb_tactile_left_heatmap` | `/sensors/tactile_0/pressure` | uint8 `(80,320,3)` |
| `observation.images.usb_tactile_right_heatmap` | `/sensors/tactile_1/pressure` | uint8 `(80,320,3)` |

사용자가 0=왼손, 1=오른손 매핑을 확인했다. 32FC1의 보정된 0..1 값에서
12×32이면 `[4:12,:]`를 선택하며, 8×32 입력은 그대로 사용한다.
새 source timestamp마다 EMA α=0.2 → uint8 고정 스케일 255 → VIRIDIS → RGB → nearest 10배 확대한다.
기준선/threshold/scale 보정은 송신기에서 수행하며 수신기에서 다시 보정하지 않는다.
실시간 viewer와 정책 입력은 같은 heatmap 값이다. 반복 timestamp는 EMA를 다시 적용하지 않는다.

원본의 120×320 heatmap에 대한 학습 전처리는 `crop=320:80:0:40`이다.
episode 0/frame 0 및 204를 원본과 현재 학습 데이터에서 다시 디코딩해 RGB crop과
17D state projection이 정확히 일치함을 확인했다. 전체 영상 crop 검증은 고정 revision의
기존 `prepared.json` 증거를 보존했다. 기록 영상의 codec 손실, EMA 초기 상태와
수신 누락/속도 차이까지 실시간 픽셀이 과거 프레임과 같다는 뜻은 아니다.

## 최종 모델 자동 준비

`fetch_final.py --wait` 감시 프로세스는 학습을 재시작하거나 수정하지 않는다.
학습이 수동으로 재개된 뒤 supervisor/run 양쪽의 `phase=complete`, 25 epochs,
source revision, variant를 확인해야만 최종 best 모델을 받는다.
전송 해시·metadata·두 실제 dataset 관측으로 CUDA inference를 검증한 뒤
`outputs/act_1kg40_ego_tactile_20261016/ready.json`을 쓴다.
현재 epoch 5 상주 서버는 자동 교체하지 않는다.

감시 상태: `outputs/act_1kg40_ego_tactile_20261016/status.json`.
감시 재실행은 아래 명령으로 한다. 중복 실행은 파일 잠금으로 거부한다.

```bash
uv run --no-sync python outputs/inference_ready_1kg40_tactile_20261016/fetch_final.py --wait
```

`ready.json` 생성 후 최종 모델은 다음 별도 설정을 사용한다.

```bash
uv run --no-sync python examples/igris/serve_act.py \
  --config examples/igris/act_inference_1kg40_ego_tactile.yaml
```

최종 YAML도 기본값은 `sample + shadow`이다. 현재 준비 작업에서 실제 로봇은 구동하지 않았다.
