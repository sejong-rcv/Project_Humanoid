# LeRobot — VR + Piper

VR teleoperation, record dataset with Piper


## 파이프라인

```
VR (publish)                           lerobot (subscribe)
─────────────                          ──────────────────
head-cam + left,right pose             lerobot-record-vr
  └─ ZMQ multipart  ───────────────▶   └─ VRReceiver → LeRobotDataset
     [JSON meta, raw pixels]
```

- 에피소드의 한 프레임 구성 (zmq 메시지 주요 구성):
  - `observation.images.head` — head-cam RGB 이미지
  - `observation.state` — 양손 pose 16개 (6D + gripper) float
  - `action` — **다음 timestamp**의 pose (`action[t] = pose[t+1]`)
  - `vr_seq` — VR publisher의 메시지 카운터 (통신 상태 디버깅용)
- state/action 16개 레이아웃(순서 고정):
  `left_ee.{x,y,z,qx,qy,qz,qw,gripper}` → `right_ee.{...}`.
---

## VR용으로 추가된 파일

### 핵심 모듈 — `src/lerobot/vr/`

| 파일 | 설명 |
|---|---|
| `vr_messages.py` | subscribe한 메시지 lerobot용으로 변환 코드 `decode_message`(2-part multipart → `VRFrame`), `decode_raw_image`(raw uint8 버퍼 → RGB, 알파 드롭/수직 반전 처리), `normalize_quat`, `poses_to_values`(양손 pose → 16-key dict), `build_vr_features`(데이터셋 feature 스키마), `VR_STATE_NAMES`(16개 이름). |
| `vr_receiver.py` | ZMQ SUBSCRIBER. `VRReceiver`/`VRReceiverConfig`. VR PUB에 connect하여 백그라운드 스레드로 최신 프레임을 유지(`get_latest`), 첫 프레임에서 해상도 자동 감지|
| `RUNBOOK.md` | **lerobot 측 실행 Runbook.** 연결 점검·본 녹화·업로드·키보드 조작·트러블슈팅까지 복붙 가능한 검증된 명령 모음. |


### 스크립트 — `src/lerobot/scripts/`

| 파일 | 설명 |
|---|---|
| `lerobot_record_vr.py` | **메인 녹화기.** `FrameShifter`(1-프레임 action 시프트), `vr_record_loop`(fps-paced 루프), `record_vr`(데이터셋 생성/저장/업로드), CLI 진입점. 콘솔 스크립트 **`lerobot-record-vr`**. |


---

## 설치

```bash
# pip  
pip install -e '.[dataset,viz,pyzmq-dep]'

# ffmpeg
conda install ffmpeg -c conda-forge

```


---


### 1. 연결 점검 (echo)

스트림이 살아있는지 확인:

```bash
python -m lerobot.scripts.lerobot_vr_echo --address <VR_머신_IP> --port 5557
```


### 2. 데이터 취득

데이터셋 이름을 정확히 유지하려면 로컬에 기록한 뒤 따로 push:

```bash
lerobot-record-vr \
  --dataset.repo_id=<USER>/<DATASET_NAME> \
  --dataset.single_task="<작업 설명>" \
  --dataset.fps=30 \
  --dataset.num_episodes=<N> \
  --dataset.episode_time_s=<초> \
  --dataset.reset_time_s=<초> \
  --dataset.push_to_hub=true \
  --dataset.private=true \
  --dataset.video=true \
  --vr.address=<VR_머신_IP> \
  --vr.port=5557 \
  --vr.warmup_s=5
```

Huggingface에 데이터 따로 업로드 하는 경우:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("<USER>/<DATASET_NAME>", root="~/vr_datasets/<DATASET_NAME>")
ds.push_to_hub(tags=["vr"], private=True)
```


### 주요 플래그

| 플래그 | 의미 |
|---|---|
| `--dataset.repo_id` | `{user}/{name}` |
| `--dataset.root` | 로컬 저장 경로 (생략 시 `$HF_LEROBOT_HOME`) |
| `--dataset.single_task` | 모든 프레임에 기록될 작업 설명 |
| `--dataset.fps` | 녹화 주기. **VR publish 주기 ≥ 이 값**이어야 함 |
| `--dataset.num_episodes` / `--dataset.episode_time_s` / `--dataset.reset_time_s` | 에피소드 수 / 에피소드당 초 / 에피소드 간 리셋 초 |
| `--dataset.video` | `true`면 MP4로 저장(권장, `ffmpeg` 필요) |
| `--dataset.push_to_hub` / `--dataset.private` | 종료 시 Hub 업로드 / 비공개 repo |
| `--vr.address` | **VR 머신 IP** (lerobot이 SUB로 connect). `tcp://`·`*`·포트 붙이지 말 것 |
| `--vr.port` | VR이 bind한 포트 (기본 `5557`) |
| `--vr.warmup_s` | 첫 프레임 대기 한도(초). 슬로우-조이너 여유로 `5` 권장 |
| `--vr.rcvhwm` | (선택) 수신 큐 상한. 기본 `4`, `1`이면 최신 프레임만 |
| `--display_data` | `true`면 Rerun에 obs/action 실시간 표시 |
---

