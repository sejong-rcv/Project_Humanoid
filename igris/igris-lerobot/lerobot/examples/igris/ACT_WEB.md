# ACT / Pi0.5 / GR00T N1.7 정책 선택 웹

## 정책 선택 + 모델 입력 이미지 (8128)

`run_act_web.py`는 웹을 유지하며 여러 rollout을 실행한다. 등록한 열한 모델을 목록으로 보여주며,
시작할 때는 모델을 GPU에 올리지 않는다. 웹에서 필요한 모델만 로드하고,
로드된 모델 중 정책을 선택해 여러 rollout을 실행한다.

접속: 이 PC는 <http://127.0.0.1:8128>, 같은 유선 네트워크는 <http://192.168.50.12:8128>,
같은 Tailscale 네트워크는 <http://100.71.116.79:8128>을 사용한다. IP는 2026-10-25 확인값이다.

| 정책 | 대표 웨이트 | 모델 이미지 입력 |
| --- | --- | --- |
| 1kg40 Ego + Wrist | best epoch 20 | head_cam + left_cam + right_cam (각 640×480 RGB), tactile 없음 |
| 1kg40 Ego + Tactile | best epoch 25 | head_cam (640×480 RGB) + 좌우 tactile heatmap (각 320×80 RGB) |
| new200 Ego + Wrist + Tactile | epoch 50 | head_cam + left_cam + right_cam (각 640×480 RGB) + tactile_left_heatmap + tactile_right_heatmap (각 320×80 RGB) |
| 1kg40 RGB 증강 + 5센서 | best epoch 50 / 8,150 steps | head_cam + left_cam + right_cam (각 640×480 RGB) + 좌우 usb_tactile heatmap (각 320×80 RGB) |
| 1kg40 + v7 혼합 · 5센서 | epoch 30 / 4,890 steps | head_cam + left_cam + right_cam (각 640×480 RGB) + 좌우 usb_tactile heatmap (각 320×80 RGB) |
| 1kg40 Pi0.5 Ego + Wrist | best validation step 9,000 | head_cam + left_cam + right_cam (각 224×224, 비율 유지·검은 여백), tactile은 모니터링용 |
| 1kg40 GR00T N1.7 · 5센서 | step 18,220 / 계획 20,000 | head_cam + left_cam + right_cam + 좌우 usb_tactile (320×120, 12행 전체); 저장된 resize/crop 적용 |
| Box Pickup 261020 Ego + Tactile | best epoch 169 | head_cam (640×480 RGB) + 좌우 tactile heatmap (각 320×80 RGB) |
| Box Pickup 261020 Ego + Wrist + Tactile | best epoch 124 | head_cam + left_cam + right_cam (각 640×480 RGB) + 좌우 tactile heatmap (각 320×80 RGB) |
| Box Pickup merged60 · ACT 5센서 | 최신 저장 epoch 50 / step 34,250 | head_cam + left_cam + right_cam (각 640×480 RGB) + 좌우 tactile heatmap (각 320×80 RGB) |
| Box Palletizing Warehouse 01–20 ACT 17D | epoch 50 | head_cam (1280×720 → 저장된 전처리로 640×480) + left_cam + right_cam (각 640×480 RGB) + 좌우 tactile heatmap (각 320×80 RGB) |

기존 `new200/with_tactile`과 새 `1kg40 RGB 증강 + 5센서`는 서로 다른 학습 데이터의 모델이다.
모든 정책은 허리·양팔 17D PJS 관절 입력/출력을 사용한다. Warehouse의 다리·목은 모델 입력에서도 제외한다.
열한 정책은 `max_action_step: 0.25`,
`start_tolerance: 0.4`, 속도 3.5 rad/s, 가속도 3 rad/s², jerk 100 rad/s³ 등 공통 제어 설정을 쓴다.
Init Pose 도착 판정은 최대 0.2 rad 이내를 0.25초 연속 유지해야 하며, 도착 대기 제한은 5초다.
단, merged60 e50 항목만 `waist_yaw_step_gate: false`로 waist yaw의 연속 목표 변화량 검사를 제외한다.
다른 관절은 0.25 rad 초과 시 중단하고, 다른 정책은 waist yaw도 기존 제한을 따른다.
이는 속도를 낮추는 설정이 아니다. waist yaw의 관절 범위·시작 오차·속도·가속도·jerk 검사는 유지한다.
웹의 목표 변화량 제한 카드에도 선택한 정책에 따라 `waist yaw 제외`가 표시된다.
`tracking_error_gate`와 `sender_gap_gate`도 기존 `false` 설정을 따른다. 이 값이 실기 안전성 검증을 뜻하지 않는다.
모델/정규화/샘플/센서 입력과 모델별 `pregrasp_pose`는 각 모델 YAML에서 가져온다.
기존 Box Pickup 261020 두 정책은 `pre_grasp_pose.json`의 양팔 14축 자세로 시작·복귀하며 허리는 유지한다.
새 merged60 정책은 `init_pose_box_pickup_ep171_200.json`의 지정 데이터셋 episode 0 / frame 0
`observation.state`에서 추출한 허리 3축·양팔 14축 자세로 시작·복귀한다.
Warehouse 시리즈는 `init_pose_box_palletizing_warehouse.json`의 학습 데이터 episode 0 / frame 0
`observation.state`에서 추출한 허리 3축·양팔 14축 자세로 시작·복귀한다.
나머지 일곱 정책은 기존 `init_pose_8125.json`의 1kg40 허리·양팔 17축 자세를 사용한다.
정책을 선택하면 웹의 복귀 자세 표시도 해당 정책에 맞춰 바뀐다. 정책 목록은 `act_web_policies.yaml`,
공통 제어 설정은 그 파일의 `control_config`인 `act_inference_1kg40.yaml`에 있다.
정책 추가는 목록에 `이름 + 모델 YAML`을 명시하며, 임의 체크포인트를 자동 선택하지 않는다.
정책 목록과 웹 코드는 시작할 때 읽는다. 변경 후에는 **웹 종료 · GPU 해제** 또는 터미널 Ctrl+C로 종료하고 다시 실행해야 반영된다.

웹의 Model observations는 모델 입력과 좌우 tactile을 함께 표시한다. 모델 입력은 성공한 추론에
실제 전달한 RGB uint8 이미지로, 체크포인트 크기의 리사이즈와 촉각 변환 이후, 정규화 이전이다.
ACT/Pi0.5 Ego + Wrist 정책의 tactile은 같은 ROS2 bundle에서 읽어 **모니터링용 · 모델 미사용**으로 표시한다.
추론 입력이나 기록 데이터의 feature는 늘리지 않는다. tactile을 사용하는 아홉 정책은 각 모델
입력 heatmap을 **모델 입력**으로 표시한다. tactile이 없는 저장 샘플은 **샘플에 tactile 데이터 없음**으로
표시하며 가짜 heatmap을 만들지 않는다. 시작 전에는 수신 대기 카드만 표시한다.
Warehouse의 head_cam 표시는 저장된 processor의 torchvision resize를 적용한 640×480 이미지다.
대기 카드의 크기도 같은 전처리 설정에서 계산한다. 미리보기 변환은 웹 표시 스레드에서 수행하며,
카메라 원본 1280×720, 실제 추론 전처리, 기록 데이터와 제어 루프는 변경하지 않는다.
새 입력이 도착하면 shared-memory 이벤트로 JPEG 작업을
깨우며, 실행 중 웹 상태 조회는 50 ms 주기다. 기존 100 ms 프레임 제한과 200 ms 조회로 생기던
표시 병목을 제거했다. 100 Hz 송신 루프에서 이미지 인코딩·HTTP 전송을 하지 않는다.
느린 브라우저나 JPEG 작업이 밀리면 최신 표시 프레임만 유지한다. 순번·관측 나이·추론 시간을 표시한다.
일시정지/종료 및 오래된 영상은 마지막 수신 프레임으로 표시하며, 정책 변경/새 실행 시 지운다.
이미지 URL에 실행 세대와 순번을 넣어 서로 다른 관측 프레임이 같은 순번으로 표시되지 않게 한다.

센서 주기와 GPU 처리 시간은 구분한다. 현재 모델의 학습/정책 주기는 15 Hz(66.7 ms)이고,
추론에 10~20 ms가 걸려도 새 입력이 초당 50~100개 생기지는 않는다. 2026-10-25 구독 측정에서
원본 카메라는 약 30 Hz, tactile은 약 47~49 Hz, 동기화 bundle은 15.00 Hz(20초간 누락 0,
최대 수신 간격 70.9 ms)였다. 30 Hz 정책으로 바꾸려면 sender 동기화뿐 아니라 학습 action의
시간 간격과 temporal ensemble/보간을 함께 검증해야 하므로 현재 정책 속도와 안전 제한은 유지한다.
웹의 관측 나이는 로컬 수신 이후 시간이며 카메라 노출부터의 전체 지연을 뜻하지 않는다.

Pi0.5는 Pro 6000의 `box_palletizing_1kg_pi05_20261016` 실험에서 검증 점수가 가장 좋은
`step_009000`을 사용한다. 마지막 저장은 step 14,500이지만 검증 best는 step 9,000이다.
로컬 파일은 `outputs/pi05_1kg40_20261025/`에 있고, 원본 체크포인트는 원격에 보존한다.
4090에서는 언어/행동 모델의 BF16 웨이트와 FP32 vision·정규화·입출력 projection을 사용한다.
학습 문장 `Pick up the box in front with both hands and place it on the left container`를 매 추론에
전달하며, 저장된 정규화와 tokenizer를 함께 로드한다. task와 tokenizer도 서버 identity 검사에 포함한다.
Pi0.5는 매 관측에서 새 chunk의 첫 action을 사용한다(`n_action_steps=1` 런타임 설정).
학습 파일의 chunk 50 / 실행 horizon 15는 수정하지 않으며, 이전 관측의 action queue를 현재 관측으로
표시하지 않는다. ACT temporal ensemble은 Pi0.5에 적용하지 않는다.
CUDA 추론을 컴파일하므로 첫 시작에는 수 분이 걸릴 수 있다. warmup 후에만 GPU 상주 상태가 된다.
Pi0.5의 실제 예측 주기는 추론 지연에 따라 15 Hz보다 낮아질 수 있다. 100 Hz 송신과 기존 150 ms
freshness 검사·0.25 rad 목표 변화량 제한은 유지하며, 오래된 예측은 기존 hold/drop 처리에 따른다.
BF16 추론은 원본 FP32+AMP와 비트 단위 동일하지 않으며 실기 동작 검증을 대신하지 않는다.

GR00T N1.7 항목은 T5_EVO의
`/media/rcv/T5_EVO/dataset/box_palletizing_1kg_01_40_GR00T_N17_17D_FULL`을 읽는다.
T5_EVO가 분리되어 있으면 이 항목만 파일 없음으로 표시하며 기존 정책은 사용할 수 있다. 다시 연결한 뒤 웹을 재시작한다.
체크포인트를 옮겼다면 `act_inference_1kg40_groot17.yaml`의 `checkpoint` 경로를 수정한다.
학습 데이터는 `kimyg119/box_palletizing_1kg_01_40` revision
`389840cca6f8edefc50f478eda8873910ba86210`의 40 episode / 22,993 frame이며,
전체 3,144,016,000 parameter를 학습한 **18,220 / 20,000 step 중간 체크포인트**다.
패키지에 optimizer/scheduler 상태나 train/validation 분할 내역은 없으므로 학습 재개나 validation-best로 표시하지 않는다.

허리·양팔 17축 순서는 패키지의 `embodiment_contract.json`과 원본 31D의
`[0,1,2,15,...,28]` 인덱스를 대조한다. 단위·부호·영점 변환을 추가하지 않으며
실기 실행에는 기존 `pjs_provenance_confirmed` 조건이 적용된다.
공통 `init_pose_8125.json`과 제어 제한을 유지한다.

- state: 저장된 q01/q99를 min/max로 사용해 `2*(q-q01)/(q99-q01)-1`, [-1,1] clipping.
  범위가 0인 채널은 0으로 정규화한다. 실행 중 통계를 재계산하지 않는다.
- action: 학습 때의 `target-current_state`를 **스텝별 relative-action min/max**로 복원한다.
  `absolute[t] = (clip(pred[t],-1,1)+1)/2*(max[t]-min[t])+min[t]+state_at_prediction`.
  상대 행동에는 q01/q99를 대신 사용하지 않는다. 내부 40×132 padding 중 유효 16×17만 사용한다.
- 매 관측에서 청크 전체를 같은 원본 state로 복원한 뒤 첫 목표를 기존 보간기로 보낸다.
  상대 action 큐, ACT temporal ensemble, 중복 역정규화를 사용하지 않는다.
  저장된 `n_action_steps=16`과 달리 현재 웹 어댑터는 `chunk[0,0]`만 사용한다.
  16개 순차 실행을 구현한 상태가 아니며, 아래 feedback 검증에서 이 선택과 제어 지연의 영향을 비교했다.
- head 원본 1280×720을 전송하고 저장된 torchvision 전처리에서 640×480으로 변환한다.
  wrist는 640×480, 촉각은 sensor 0=left / sensor 1=right, 12×32·EMA 0.2·VIRIDIS·10배 확대를 유지한다.
  다섯 입력에 저장된 256×256 resize → 230×230 중앙 crop → 256×256 resize/VLM 처리를 적용한다.
  학습 시 augmentation 대신 저장된 평가 전처리를 사용한다. 웹 이미지는 공통 256×256 resize 직후,
  VLM 내부 중앙 crop 이전의 RGB를 표시한다.
- 로컬 architecture/tokenizer와 FP32 학습 가중치를 strict load한다. 현재 LeRobot과 다른
  `dtype`/`model_params_fp32` 설정만 호환 변환하며 원본 체크포인트 파일은 수정하지 않는다.
  모델 연산은 저장된 `use_bf16` 설정을 따른다. 기본 GR00T/Cosmos 가중치를 별도로 다운로드하지 않는다.
  서버 identity에는 하위 자산·통계·tokenizer merges와 task가 포함된다.

이 PC에는 누락됐던 `diffusers==0.39.0`, `dm-tree==0.1.10`을 설치했다. 다른 환경은 프로젝트 GR00T 의존성이 필요하다.
실제 체크포인트를 사용한 오프라인 검증과 **합성 입력** 생성:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync python examples/igris/verify_groot_web.py
```

출력은 `outputs/groot17_1kg40_18220/{verification.json,synthetic_sample.npz,prediction.npz}`다.
합성 입력은 학습 샘플이나 로봇 실행 trajectory가 아니다. 이 명령은 센서/DDS를 열지 않는다.
GPU 검증은 같은 명령에 `--device cuda --output outputs/groot17_1kg40_18220_cuda`를 붙인다.
GPU 여유 메모리와 추론 지연은 별도로 확인해야 한다. 15 Hz는 학습 데이터 시간 간격이며 달성된 추론 속도가 아니다.
기존 150 ms freshness 검사와 hold/drop 처리를 유지하므로 이를 넘는 결과는 로봇 목표로 채택되지 않는다.

2026-10-29 RTX 4090 오프라인 검증: GR00T 가중치 strict 로딩·39개 파일 해시·역정규화 검사를 통과했다.
원본 revision의 episode 0 전체 643프레임(42.87초)을 매번 새로 추론하고, 모든 `16×17` chunk의
역정규화와 첫 action 선택을 검사했다. 워밍업 제외 중앙값 92.31 ms / p95 94.23 ms로 약 10.8 Hz이며,
15 Hz 실시간 실행 검증은 아니다. 기록 action 대비 평균 오차는 0.00205 rad이나 학습 원본 에피소드이므로
일반화 성능으로 해석하지 않는다. 원본 head 1080×1920과 촉각 120×320을 저장 processor에 직접 입력했다.
고정 pelvis·하체의 관절 렌더링, 전체 결과와 재현 스크립트는
[GPU/렌더 검증 기록](../../outputs/groot17_gpu_render_20261029/VERIFICATION.md)에 있다.
센서/DDS·실기·박스 접촉·폐루프 성공은 검증하지 않았다.

2026-10-29 추가 검증: `Box_Pickup_pallete_261020_ep131-170_20261029_182801_160065`
episode 0의 초기 state만 사용하고 이후에는 적용한 관절값을 다음 추론에 되먹임했다.
첫 action 반복과 16개 순차 적용의 무지연·완전 추종 가정에서는 각각 평균 10.5748 / 0.6588 rad로
기록 target에서 이탈했다. 현재 `InterpolatedTarget`의 100 Hz 명령·실측 추론 지연·150 ms hold를
반영하면 평균 오차는 0.18435 rad이나, 45.13초 중 hold 틱이 74.12%이고 초기 자세 대비
최대 움직임이 0.001513 rad에 그쳐 사실상 정지 상태다. 초기 자세 고정 baseline도 0.18441 rad다.
이는 horizon 선택과 실행 타이밍을 함께 검토해야 한다는 근거이며, 실기 동작 성공 근거가 아니다.
카메라·촉각은 기록 영상을 계속 사용하므로 완전한 센서 폐루프가 아니고, 8행 촉각을 저장 processor에
직접 입력해 live 12행 입력 계약도 재현하지 않았다. 런타임 horizon과 공통 제어 제한은 변경하지 않았다.
[적용 상태 feedback 비교 영상·검증 기록](../../outputs/groot17_feedback_rollout_20261029/VERIFICATION.md)에
선택된 chunk row, 역정규화 anchor, 모든 100 Hz 적용 명령과 재현 스크립트를 보존했다.

2026-10-25 RTX 4090 저장 샘플 검증: 네 모델 동시 상주 약 12,412 MiB,
Pi0.5 155회 추론 중앙값 77.00 ms / 최대 81.24 ms, 웹 이미지 약 12.91 Hz.
기존 freshness hold 74회와 오른손목 범위에 따른 재계획 거부 2회가 기록됐으며 제한은 변경하지 않았다.
실물 ROS2 bundle은 수신되지 않아 live 센서와 실기 동작은 검증하지 않았다.
출처·해시·정밀도 차이·상세 결과는 [검증 기록](../../outputs/pi05_1kg40_20261025/VERIFICATION.md)을 참고한다.

Pi0.5 런타임 추가 의존성(이 PC에는 설치됨):

```bash
uv pip install --python .venv/bin/python 'transformers==5.5.4' 'accelerate==1.14.0'
```

모델별 **GPU에 올리기 / GPU에서 내리기**로 메모리를 관리한다. 로딩·해제 중에는 추론 시작을 막고,
추론·자세 복귀·정리 중에는 정책 선택과 GPU 변경을 잠근다. 로드 실패는 모델별 오류로 표시하며 재시도할 수 있다.
**추론 종료**는 해당 rollout만 종료하고 모델은 유지한다. **웹 종료 · GPU 해제** 또는 터미널 Ctrl+C는
rollout을 정리한 다음 이 웹이 띄운 모델 프로세스를 모두 종료한다. 브라우저 탭 닫기는 서버 종료가 아니다.
각 웹은 별도의 소켓과 GPU 프로세스를 사용한다. 기존 개별 서버나 다른 웹의 모델을 종료하지 않으므로,
여러 웹을 띄우면 같은 웨이트도 중복 메모리를 쓸 수 있다. 실제 송신은 한 rollout만 사용해야 한다.

새 증강 모델은 Pro6000 `box_replace_20261026/training_20261026/runs/job1/checkpoints/epoch_050`이다.
`BEST.json`의 best epoch 50, 검증 normalized L1 0.1918194를 확인했고 체크포인트 파일 8개의 SHA256을 대조했다.
RGB 밝기·대비·색조·회전·이동·스케일 증강은 학습에만 적용한다. 실행 중에는 증강하지 않는다.
이 모델과 아래 v7 혼합 모델은 tactile의 **12행 전체**를 VIRIDIS 120×320 heatmap으로 만든 후 학습과 같은 INTER_AREA로
80×320에 축소한다. 기존 정책의 아래 8행 사용은 유지한다. 입력 sender가 이미 8행으로 잘랐다면
누락 행을 만들어 넣지 않고 오류로 중단한다. 샘플은 원본 episode 5 / frame 0이며 공통 Init Pose와 동일하다.
원본·축 매핑·해시는 `outputs/act_1kg40_aug_e50_20261026/ready.json`과 `source_metadata/`에 보존한다.

v7 혼합 모델은 같은 실험의 `runs/job3/checkpoints/epoch_030`을 고정해서 사용한다.
원본 1kg40과 `box_palletizing_1kg_01_40_mov_rolltainer_v7`의 대응 RGB 프레임을 확률 0.5로 선택하고,
세 카메라를 같은 도메인으로 맞춰 학습했다. 관절·action·tactile과 정규화 통계는 원본 기준이다.
RGB 밝기·대비·색조 증강을 사용하며 이 run의 기하 증강은 꺼져 있다. 실행 시 혼합·증강은 적용하지 않는다.
전송 시점 epoch 30은 best였지만 이후 학습 결과와 관계없이 이 항목은 e30을 유지한다.
파일 8개와 experiment state 해시를 원격과 대조했고, 축·센서·전처리 구성이 e50과 같음을 확인했다.
`outputs/act_1kg40_v7_mix_e30_20261026/ready.json` 및 `VERIFICATION.md`에 출처와 검증 결과를 보존한다.


Box Pickup 두 모델은 `kimyg119/Box_Pickup_pallete_261020`의 100개 episode로 학습한
Pro6000 `box_pickup_pallete_act_20261021` 실험의 검증 최적 체크포인트다.
`head_tactile`은 epoch 169 / normalized L1 0.1814184,
`all_sensors`는 epoch 124 / normalized L1 0.1769974다. 두 run 모두 200 epoch 학습을 완료했다.
17D 허리·양팔, chunk 30, 저장된 temporal ensemble 0.01과 정규화 파일을 그대로 사용한다.
학습 당시 센서 매핑에 맞춰 **tactile_left=sensor 1, tactile_right=sensor 0**을 사용하며,
촉각은 아래 8행을 80×320 heatmap으로 만든다. 12행 전체를 쓰는 증강 모델과 혼동하지 않는다.
웹에서는 두 Box Pickup 정책의 `pre_grasp_pose.json`으로 Init Pose 이동과 일시정지 후 자세 복귀를 수행한다.
공통 속도·가속도·jerk·목표 변화량 제한과 `init_pose_on_start: true`는 유지한다.
원본 출처와 해시는 각 `outputs/act_box_pickup_*/source_receipt.json`에 있고,
e124의 오프라인 샘플은 해당 데이터셋의 validation episode 4 / frame 0이다.
2026-10-26 RTX 4090 웹 검증에서 두 정책 모두 5초 샘플 rollout, 3개/5개 입력 JPEG 표시,
GPU 로드·해제를 통과했다. 실기 명령 송신은 0회였다. 검증 결과는
`outputs/act_box_pickup_all_sensors_e124_20261026/web_verification.json`에 저장했다.

새 `Box Pickup merged60 · ACT 5센서` 항목은 이 PC의
`outputs/act_box_pickup_two_versions_20261029/runs/merged60/checkpoints/epoch_050/pretrained_model`
(Project_Humanoid 기준)을 사용한다. epoch 54 도중 중지한 학습의 **마지막 저장 epoch 50 / step 34,250**이며,
validation-best epoch 42와 구분한다. 60개 episode로 학습했고 후속 all100 학습은 시작되지 않았다.
가중치와 저장된 MEAN_STD 정규화·역정규화 processor를 수정하지 않고 로드한다.
chunk 30, `n_action_steps=1`, temporal ensemble 0.01도 저장된 설정을 유지한다.
세 카메라는 640×480 RGB, 촉각은 sensor 1=left / sensor 0=right의 아래 8행 80×320을 사용한다.
head 원본 1280×720은 학습 데이터 생성 때와 같이 면적 보간으로 640×480으로 줄인다.

이 항목의 Init Pose는
`kimyg119/Box_Pickup_pallete_261020_ep171-200_20261029_211605_060093`, revision
`03b4c66c145658b648ce79c4678b49a9b7be67f6`의 **episode 0 / frame 0 / timestamp 0**이다.
`action` 대신 `observation.state`의 허리·양팔 17축(`[0,1,2,15..28]`)을 이름과 함께 매핑했다.
샘플 추론 입력도 같은 프레임의 실제 state와 다섯 영상이다. 다른 정책의 Init Pose는 유지한다.
merged60의 waist yaw에만 위의 목표 변화량 검사 예외를 적용하며 나머지 제어 제한은 유지한다.
출처·해시·GPU 로드·추론·웹 선택 확인은
[merged60 검증 기록](../../outputs/act_box_pickup_merged60_e050_20261029/VERIFICATION.md)에 보존한다.

Warehouse 모델은 [kimyg119/BoxPalletizingPickWarehouse01_20_ACT_17D](https://huggingface.co/kimyg119/BoxPalletizingPickWarehouse01_20_ACT_17D)의
50 epoch / step 850 체크포인트를 revision `4bf8555d547f46a76cec5737d1738b575cb56bb6`로 고정한다.
기존 `box_palletizing_warehouse_20` 항목을 17D 모델로 교체했으며, 로컬 배포 파일은
`outputs/act_box_palletizing_warehouse_20_17d_e50_20261027/`에 있다. 이전 31D 파일은 원본대로 보존한다.
원본 웨이트·정규화·processor는 그대로 보존하고, 배포용 `config.json`만 다음처럼 맞췄다.
이 checkout에서 지원하지 않는 null 필드 `dtype`, `optimizer_fused`를 제외했다.
매 관측마다 새로 추론하도록 `n_action_steps=1`,
`temporal_ensemble_coeff=0.01`을 적용했다. 원본은 chunk 100 / action steps 100 / ensemble 없음이다.
원본의 `joint_mapping.json`에 따라 `observation.state`와 `action`의 이름·순서를
허리 3축 + 왼팔 7축 + 오른팔 7축으로 맞췄다(31D 원본 인덱스 `[0,1,2,15..28]`).
배포용 `dataset_info.json`과 샘플만 17D로 투영하며, 원본 데이터셋을 변경하지 않는다.
이전 실패 원인이었던 상수 목 pitch 입력은 포함되지 않고, 남은 state 17축의 표준편차는 모두 양수다.
head_cam의 외부 입력 크기는 원본 데이터의 1280×720으로 두고, 저장된 `image_keys` processor가
학습과 동일하게 head_cam만 640×480으로 줄인다. tactile은 sensor 1=left, sensor 0=right의 아래 8행이다.
카메라·촉각·bundle 설정은 `record_robot_local.yaml`의 실제 설정값과 일치한다.
Warehouse 시리즈의 Init Pose는 `kimyg119/BoxPalletizingPickWarehouse01_20`의 revision
`3866fffdc61bb2849601ceeee24748fb6fb8c06e`, episode 0 / frame 0의 `observation.state`다.
`init_pose_box_palletizing_warehouse.json`에 관절 이름으로 매핑한 허리 3축·양팔 14축 값과
원본 파일 해시를 저장했다. 새 17D 학습 매핑의 첫 프레임과 17개 값이 모두 정확히 같아 자세 파일은 유지했다.
Warehouse 정책을 추가할 때도 `pregrasp_pose`에 이 파일을 지정한다.
공통 제어 제한을 사용하며, Init Pose 이동과 추론 모두 다리·목은 기존 상태를 유지한다.
모델 YAML은 웹 catalog에 합쳐 쓰는 설정이므로 실행은 기존 `policy_web.sh`를 사용한다.

2026-10-27 RTX 4090 저장 샘플 및 이전 실패 관측의 JPEG 재구성 검증에서 원본과 배포본의
전처리 텐서 및 100×17 예측 chunk가 정확히 일치했다. 다리·목 피드백을 바꿔도 모델 입력이
같음을 검증하고, 20개 episode 시작 프레임과 reset 후 재현성을 확인했다.
소스 해시·설정 변환·샘플 출처는 `source_receipt.json`, CUDA 결과는 `offline_verification.json`에 있다.
격리된 sample/shadow 웹에서 아홉 정책 표시, Warehouse GPU 로드·원격 추론·해제와 정상 종료를
확인했다. 결과는 `web_verification.json`이며 DDS 명령 송신은 0회다.
같은 폴더의 `prepare.py`는 새 배포 디렉터리를 재구성하며 기존 디렉터리를 덮어쓰지 않는다.
실제 센서·로봇 동작 검증은 하지 않았다.

저장 샘플을 쓰는 오프라인 웹 확인 (실제 모델 추론, DDS participant/writer 없음):

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
uv run --no-sync python examples/igris/run_act_web.py \
  --web-host 0.0.0.0 --web-port 8128 \
  --no-init-pose-on-start --no-record-dataset --seconds 30 \
  --output-dir "/tmp/act-policy-web-sample-$(date +%Y%m%d-%H%M%S)"
```

실물 카메라/촉각과 실제 로봇 inference용 웹 (아래 실행 후 **웹에서 시작을 누르면 실기 동작**):

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
bash examples/igris/policy_web.sh
```

같은 웹의 샘플 프로세스가 8128을 쓰고 있으면 해당 터미널의 Ctrl+C 후 위 명령을 실행한다.
이 bash는 `IGRIS_DDS_INTERFACE`가 지정되어 있으면 유지하고, 없으면 `ip route get 192.168.50.247`의 NIC를 사용한다.
브라우저를 자동으로 열며, 웹에서 모델 로드 → 정책 선택 → 추론 시작 순서로 사용한다.
자동 열기를 끄려면 `--no-open-browser`, 로컬 접속만 허용하려면 `--web-host 127.0.0.1`을 붙인다.
기존 8127 ACT/Viser 등 다른 LowCmd 송신을 먼저 종료한 뒤 시작한다. 페이지 접속만으로는
센서 연결이나 실기 명령을 시작하지 않는다. 실행 중·자세 복귀 중·자세 유지 중에는 정책 선택이 잠긴다.
실행 종료 후 센서·writer·기록 정리가 끝나야 다음 선택/시작이 가능하다.
새 실행마다 `<output-dir>/0001-<policy>/`, `0002-<policy>/`처럼 별도 config/result/dataset을 저장한다.
Rerun은 이 런처에서 기본적으로 끄며 `--display-data`로 추가할 수 있다. live 기록은 기존대로 유지한다.

## 기존 단일 정책 웹

`act_inference_1kg40.yaml`의 `kg40/epoch_020`을 GPU 서버에 유지하고,
`run_act_direct.py`의 기존 100 Hz 송신 루프를 웹 버튼으로 제어한다.
실행 디렉터리는 `igris/igris-lerobot/lerobot`이다.

## 실행

터미널 1에서 GPU 서버를 한 번 실행한다. 같은 소켓의 서버가 이미 실행 중이면 재사용한다.
다른 모델 서버는 별도 소켓을 쓰므로 그대로 둘 수 있다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
uv run --no-sync python examples/igris/serve_act.py \
  --config_path examples/igris/act_inference_1kg40.yaml
```

`ready: true` 후 터미널 2에서 웹을 연다. 아래 명령은 YAML 기본값인 **sample + shadow**다.
먼저 모델 파일/정규화/device 일치를 확인하고, 브라우저에서 시작을 누를 때까지 센서를 연결하지 않는다.
YAML의 기록/Rerun 설정도 유지된다. 웹 제어만 검사하려면 `--no-display-data --no-record-dataset`을 추가한다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
uv run --no-sync python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference_1kg40.yaml \
  --web-host 0.0.0.0 --web-port 8126 \
  --output-dir "/tmp/act-web-1kg40-$(date +%Y%m%d-%H%M%S)"
```

같은 네트워크의 다른 기기: <http://192.168.50.12:8126> (유선) 또는
<http://192.168.50.182:8126> (Wi-Fi). 같은 Tailscale 네트워크: <http://100.71.116.79:8126>.
이 주소는 2026-10-25 확인값이며 IP가 바뀌면 `ip -brief address`로 다시 확인한다.
이 PC에서는 <http://127.0.0.1:8126>도 사용할 수 있다. 기존 Viser 8125는 그대로 유지된다.
`web_host: 0.0.0.0`이 1kg40 YAML에 저장되어 있다. 로컬 전용은 `--web-host 127.0.0.1`로 지정한다.
접속 가능한 기기는 버튼도 조작할 수 있다. 실행 모드나 안전 제한은 브라우저에서 변경하지 않는다.

| 버튼 | 동작 |
| --- | --- |
| Init Pose 이동 후 추론 시작 | 센서·로봇·송신 충돌 검사 후 episode 5 첫 프레임으로 이동. 도착 확인 후 새 관측으로 ACT 자동 시작 |
| 일시정지 → Init Pose | ACT 결과를 무효화하고 검증된 감속 구간을 마친 뒤 허리 3축·양팔 14축을 함께 목표로 이동. HOME 경유 없음 |
| 추론 재개 | 도착 확인 이후에만 활성화. 기존 gain 복원, temporal ensemble 초기화, 새 관측으로 재개 |
| 실행 종료 | 해당 rollout의 센서·writer·기록 종료. GPU 모델 서버는 유지. 비상정지/Torque OFF가 아님 |

한 웹 프로세스는 한 rollout을 실행하며 일시정지/재개는 반복 가능하다.
종료/오류 후 결과 화면을 유지한다. 새 rollout은 터미널 2에서 Ctrl+C 후 새 출력 경로로 실행한다.
페이지를 닫거나 새로고침하는 것은 정지 명령이 아니다.

## Init Pose와 제어 권한

`init_pose_8125.json`의 **허리 3축과 양팔 14축 모두** 1kg40 모델의 실제 학습 데이터
`without_tactile`에서 **episode_index=5, frame_index=0** (0부터 시작하는 번호, 전역 index 3001)의
`observation.state` 17개 값을 그대로 추출했다. 원본 데이터셋은 `kimyg119/box_palletizing_1kg_01_40`이다.
단위는 rad다. 파일명은 유지하지만 현재 목표는 Viser READY 자세가 아닌 해당 데이터셋의 첫 관측 자세다.

| 허리 축 | 목표 (rad) |
| --- | ---: |
| yaw | -0.20351696014404297 |
| roll | 0.006115061696618795 |
| pitch | 0.05663596838712692 |

`dataset_source`에 학습 서버 경로·parquet 해시·17축의 관측 feature 이름·프레임 번호를 기록했다.
데이터셋이 바뀌어도 이 저장 자세는 자동으로 변경되지 않는다.

기존 `PreGraspReset` 코드에서 `igris-init-pose-v1` 형식으로 허리·양팔 17축을 처리한다.
기존 `igris-pre-grasp-pose-v1`의 양팔 14축 동작도 유지한다.
감속 완료 자세에서 저장 목표로 C3 보간 한 구간을 생성하며, **HOME waypoint나 READY 전체 녹화를 거치지 않는다**.
최소 3초 이동 및 위치·속도·가속도·jerk 검사를 적용하고, 허리까지 도착을 확인한 후 재개 버튼을 활성화한다.
`init_pose_on_start: true`로 최초 시작에도 같은 목표를 사용한다. 최초 이동 중 ACT 예측은 일시정지되고,
실기에서는 17축 도착 오차가 `start_tolerance` 이내로 0.25초 유지된 후에만 자동으로 추론을 시작한다.
도착하지 못하면 종료하며, 이동 전 예측을 재사용하지 않는다. 이후 일시정지 버튼으로 복귀할 때는
기존처럼 수동 재개를 기다린다. `seconds`는 최초 이동 후 추론 시작 시점부터 계산한다.
양팔은 READY gain으로 전환하고 허리는 기존 gain을 유지한다. 다리·목은 감속 완료 목표를 유지한다.
손가락 개폐는 이 17축 목표에 포함되지 않는다. 기존 ACT writer 하나로 처리하며 Viser에 별도 명령을 보내지 않는다.

## Live 실행 전 확인

YAML의 `input_mode: sample`, `output_mode: shadow`, `pjs_provenance_confirmed: false`를 유지했다.
고정 샘플은 Init Pose 이동 후에도 저장 당시 관측을 반복한다. 따라서 재개 시 자세/보간 제한으로
중단될 수 있으며, 이는 실제 센서로 새 자세를 관측하는 live 실행과 다르다.

실물 입력은 [ACT_DIRECT.md](ACT_DIRECT.md)의 live 절차대로 ROS2 런타임을 사용한다.
GPU 서버가 실행 중이면 아래 웹 명령만 실행한다. 절대 PJS action 출처를 확인하고,
제조사 콘솔의 REAL WALK_LOW/토크/시작 자세를 준비한 뒤 다른 LowCmd 송신을 해제한다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
IGRIS_DDS_INTERFACE=enp3s0 bash ../ros2/run.sh \
  python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference_1kg40.yaml \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --web-host 0.0.0.0 --web-port 8126 \
  --output-dir "/tmp/act-web-1kg40-live-$(date +%Y%m%d-%H%M%S)"
```

웹의 **Init Pose 이동 후 추론 시작**을 누르면 실물 센서 연결과 검사를 거쳐 자세 이동부터 시작한다.
실행 시간은 YAML의 `seconds: 3000`이며 기록/Rerun도 유지된다.
절대 PJS action 출처, 현재 NIC/ROS2 bundle, LowState/RobotState freshness와 시작 자세를 확인해야 한다.
실기 송신은 `live + dds`에서만 가능하며 Viser/TOW3 등 다른 LowCmd writer와 동시에 실행할 수 없다.
기존 foreign-writer/3초 quiet/시작 오차/목표 변화량 검사는 그대로 적용된다.

Viser 8125의 **LowCmd 송신 정지** 후 송신 세션이 종료되면 ACT를 시작한다.
ACT의 **실행 종료** 후에는 Viser에서 주변 장애물 확인을 체크하고 **LowCmd 송신 재개 — 현재 자세**를 누른다.
Viser 재개는 fresh LOW/WALK_LOW와 다른 송신이 없음을 요구하며, 현재 자세에서 연결한다.
HOME/READY 동작이나 TOW3 추종을 자동으로 시작하지 않는다. 추종은 오른쪽 C로 별도 시작한다.

현재 YAML의 `tracking_error_gate: false`, `sender_gap_gate: false`, `start_tolerance: 0.2`도 유지했다.
웹 추가가 이 설정이나 충돌·실물 추종을 검증한 것은 아니다.

2026-10-25 요청으로 `max_action_step`을 `0.05`에서 기존 Box Pickup e169와 같은 `0.25` rad
(약 14.32도)로 늘렸다. 허리·양팔 17축의 연속 정책 목표 차이에 적용하며, 초과하면 계속 중단한다.
이번 waist yaw 변화 `0.085463` rad는 이 검사를 통과한다. 속도·가속도·jerk 제한은 그대로다.
변경값은 웹 클라이언트를 새로 실행할 때 적용하며 GPU 모델 서버는 재시작할 필요가 없다.

상태와 오류는 웹에 표시되고 `config.json`, `commands.jsonl`, `result.json`에 기록된다.
전환 이력은 기존 `pregrasp.events`, 세대 번호는 `policy_generation`을 확인한다.
실기 실행 여부는 `hardware_executed`와 `dds_write_attempts`/`dds_writes`로 별도 확인한다.
