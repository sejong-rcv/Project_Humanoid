# vr-lerobot-recorder — VR → LeRobot v3 데이터 생성기

VR 텔레오퍼레이션을 subscribe 해 LeRobot v3.0 데이터셋으로 기록한다. lerobot 라이브러리는
소스 벤더링 없이 **의존성으로 설치**(pip)하고, 이 패키지는 VR 수신·변환·기록 코드만 담는다.

## 파이프라인

```
VR (publish)                           lerobot (subscribe)
─────────────                          ──────────────────
head-cam + left,right,head pose        lerobot-record-vr
  └─ ZMQ multipart  ───────────────▶   └─ VRReceiver → LeRobotDataset
     [JSON meta, raw pixels]
```

- 에피소드의 한 프레임 구성 (zmq 메시지 주요 구성):
  - `observation.images.head` — head-cam RGB 이미지
  - `observation.state` — 양손 pose 16개 + head pose 7개 = 23개 float
  - `action` — **다음 timestamp**의 23D pose (`action[t] = pose[t+1]`)
  - `vr_seq` — VR publisher의 메시지 카운터 (통신 상태 디버깅용)
- state/action 23개 레이아웃(순서 고정):
  `left_ee.{x,y,z,qx,qy,qz,qw,gripper}` → `right_ee.{...}` → `head.{x,y,z,qx,qy,qz,qw}`.
---

## 패키지 구성 — `vr_lerobot_recorder/`

| 파일 | 설명 |
|---|---|
| `vr_messages.py` | subscribe한 메시지 변환. `decode_message`(2-part multipart → `VRFrame`), `decode_raw_image`(raw uint8 → RGB, 알파 드롭/수직 반전), `normalize_quat`, `poses_to_values`(양손+head pose → 23-key dict), `build_vr_features`(데이터셋 feature 스키마), `VR_STATE_NAMES`(23개). |
| `vr_receiver.py` | ZMQ SUBSCRIBER. `VRReceiver`/`VRReceiverConfig`. VR PUB에 connect, 백그라운드 스레드로 최신 프레임 유지(`get_latest`), 첫 프레임 해상도 자동 감지. |
| `record_vr.py` | **데이터셋 작성.** `FrameShifter`(1-프레임 action 시프트), `vr_record_loop`(fps-paced), `record_vr`(생성/저장/업로드). 콘솔 스크립트 **`lerobot-record-vr`**. |
| `vr_echo.py` | 연결 점검(수신만, 기록 없음). 콘솔 스크립트 **`lerobot-vr-echo`**. |

lerobot 공개 API(`lerobot.datasets`, `lerobot.configs`, `lerobot.utils`)만 사용하고 upstream 을 수정하지 않으므로, lerobot 은 의존성으로 설치한다.

---

## 설치

```bash
# Python 3.12+ 필요(lerobot 0.6.0 요구). uv 권장:
uv venv .venv --python 3.12
# lerobot 은 pyproject 의존성으로 git 핀(@v0.6.0)에서 자동 설치된다. 이 패키지를 editable 설치:
#  ⚠ GIT_LFS_SKIP_SMUDGE=1 필수 — upstream v0.6.0 의 git-lfs 테스트 아티팩트 하나가
#    원격에서 누락돼, 스킵하지 않으면 clone 체크아웃이 실패한다(패키지 소스는 LFS 아님).
GIT_LFS_SKIP_SMUDGE=1 uv pip install --python .venv/bin/python -e .

#  lerobot 버전: v3.0 포맷 + 공개 API 기준. PyPI 는 아직 0.4.4 까지라 git 태그 @v0.6.0 으로 핀한다
#  (v0.5.2 태그는 upstream 에 없음). 0.6.0 은 init_keyboard_listener 가 lerobot.utils.keyboard_input 로 이동.

# ffmpeg (video 인코딩)
conda install ffmpeg -c conda-forge
```


---


### 1. 연결 점검 (echo)

스트림이 살아있는지 확인:

```bash
lerobot-vr-echo --address <VR_머신_IP> --port 5557
```


### 2. 데이터 취득


```bash
lerobot-record-vr \
  --dataset.repo_id=<USER>/<DATASET_NAME> \
  --dataset.single_task="<작업 설명>" \
  --dataset.fps=30 \
  --dataset.num_episodes=<N> \
  --dataset.episode_time_s=<초> \
  --dataset.reset_time_s=<초> \
  --dataset.push_to_hub=true \
  --vr.address=<VR_머신_IP> \
  --vr.port=5557 \
  --vr.rcvhwm=4 \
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
| `--dataset.single_task` | task instruction |
| `--dataset.fps` | 녹화 주기. **VR publish 주기보다 작아야함** |
| `--dataset.num_episodes` / `--dataset.episode_time_s` / `--dataset.reset_time_s` | 에피소드 수 / 에피소드당 초 / 에피소드 간 리셋 초 |
| `--vr.address` | **VR 머신 IP** |
| `--vr.port` | VR이 bind한 포트 (기본 `5557`) |
| `--vr.warmup_s` | 첫 프레임 수신 전 warmup (warmup중 zmq 수신 실패시 에러남) |
| `--vr.rcvhwm` | zmq 큐 사이즈. 기본 `4`, `1`이면 최신 프레임만 |
---
