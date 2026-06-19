# VR 녹화 실행 Runbook (lerobot 측)

> VR 담당자가 `ZMQ_PROTOCOL.md`대로 PUB로 발행하는 동안, lerobot 머신에서 실행하는 명령 모음.
> 아래 명령은 `lerobot-record-vr` CLI로 **실제 검증됨**.

## 0. 사전 준비 (1회)

```bash
conda activate lerobot
cd ~/workspace/Project_Humanoid/lerobot
```
- 의존성은 이미 설치돼 있음(`datasets`, `rerun`, `pyzmq`). 없으면: `pip install -e '.[dataset,viz]'`.
- ⚠️ **모든 명령 앞에 `env -u PYTHONPATH`** 를 붙입니다. (ROS Humble의 `PYTHONPATH`가 끼어들어 import가 깨질 수 있어 그 런만 비웁니다. 녹화 실행엔 보통 무해하지만 안전하게.)

## 1. 연결 점검 (본 세션 전, 짧게)

VR publisher를 켠 상태에서, 5초만 녹화해 연결·색상·pose를 확인:

```bash
env -u PYTHONPATH lerobot-record-vr \
  --dataset.repo_id=kimyg119/vr_conncheck \
  --dataset.root=/tmp/vr_conncheck \
  --dataset.single_task="connection check" \
  --dataset.fps=30 \
  --dataset.num_episodes=1 \
  --dataset.episode_time_s=5 \
  --dataset.reset_time_s=0 \
  --dataset.push_to_hub=false \
  --dataset.video=true \
  --vr.address=<VR_머신_IP> \
  --vr.port=5557 \
  --vr.warmup_s=5 \
  --display_data=true
```
- **Rerun 창**에 head cam 영상 + `observation.left_ee.*`/`right_ee.*` 스칼라가 뜨고, 컨트롤러를 움직이면 따라 움직이면 OK.
- 색이 뒤집혀 보이면 VR의 `image.order`를 확인(Unity면 `"RGBA"`, `flip_v:true`).
- 끝나면 `/tmp/vr_conncheck` 삭제해도 됨.

## 2. 본 녹화 (로컬 저장 → 나중에 업로드) — 권장

데이터셋 이름을 **정확히** 원하는 값으로 유지하려면 로컬 기록 후 별도 push:

```bash
env -u PYTHONPATH lerobot-record-vr \
  --dataset.repo_id=kimyg119/<DATASET_NAME> \
  --dataset.root=~/vr_datasets/<DATASET_NAME> \
  --dataset.single_task="<작업 설명: 예) Pick the cube and place in the box>" \
  --dataset.fps=30 \
  --dataset.num_episodes=<에피소드 수, 예 30> \
  --dataset.episode_time_s=<에피소드당 초, 예 20> \
  --dataset.reset_time_s=<리셋 시간 초, 예 10> \
  --dataset.push_to_hub=false \
  --dataset.video=true \
  --vr.address=<VR_머신_IP> \
  --vr.port=5557 \
  --vr.warmup_s=5 \
  --display_data=true
```

녹화 후 Hub 업로드(이름 그대로, private):
```bash
env -u PYTHONPATH python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('kimyg119/<DATASET_NAME>', root='$HOME/vr_datasets/<DATASET_NAME>')
ds.push_to_hub(tags=['vr'], private=True)   # 공개하려면 private=False
print('pushed')
"
```

## 3. 본 녹화 (녹화 직후 자동 업로드) — 간편

```bash
env -u PYTHONPATH lerobot-record-vr \
  --dataset.repo_id=kimyg119/<DATASET_NAME> \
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
  --vr.warmup_s=5 \
  --display_data=true
```
> ⚠️ 이 경로는 `repo_id`에 **자동으로 타임스탬프가 붙습니다** → 실제 Hub 이름은
> `kimyg119/<DATASET_NAME>_YYYYMMDD_HHMMSS`. 이름을 정확히 고정하려면 §2 방식 사용.

## 4. 녹화 중 키보드 조작 (디스플레이 있는 경우)

| 키 | 동작 |
|---|---|
| **→ (오른쪽 화살표)** | 현재 에피소드 **즉시 종료**(저장) |
| **← (왼쪽 화살표)** | 현재 에피소드 **재녹화**(버리고 다시) |
| **Esc** | 전체 세션 **정지** |

- 헤드리스(디스플레이 없는 SSH 등)에서는 키보드 입력이 비활성 → 각 에피소드는 `episode_time_s`만큼 돌고 자동으로 다음으로 넘어감.

## 5. 플래그 레퍼런스

| 플래그 | 의미 |
|---|---|
| `--dataset.repo_id` | `{user}/{name}` (예 `kimyg119/vr_pickplace`) |
| `--dataset.root` | 로컬 저장 경로 (생략 시 `$HF_LEROBOT_HOME` 기본) |
| `--dataset.single_task` | 모든 프레임에 기록될 작업 설명 문자열 |
| `--dataset.fps` | 녹화 격자 주기(예 30). **VR publish 주기 ≥ 이 값**이어야 함 |
| `--dataset.num_episodes` | 녹화할 에피소드 수 |
| `--dataset.episode_time_s` | 에피소드당 녹화 시간(초) |
| `--dataset.reset_time_s` | 에피소드 사이 환경 리셋 시간(초). 0이면 생략 |
| `--dataset.push_to_hub` | `true`면 종료 시 Hub 업로드 (타임스탬프 붙음) |
| `--dataset.private` | `true`면 비공개 repo |
| `--dataset.video` | `true`면 MP4로 저장(권장) |
| `--vr.address` | **VR 머신 IP** (lerobot이 SUB로 connect) |
| `--vr.port` | VR이 bind한 포트 (기본 `5557`) |
| `--vr.warmup_s` | 첫 프레임 대기 한도(초). 슬로우-조이너 여유로 `5` 권장 |
| `--vr.rcvhwm` | (선택) 수신 큐 상한. `1`로 주면 가장 최신만(혼잡 시 더 공격적 드롭). 기본 4 |
| `--display_data` | `true`면 Rerun에 obs/action 실시간 표시 |
| `--play_sounds` | (선택) `false`면 음성 안내 끔 |

## 6. 트러블슈팅

- **`yaml.scanner.ScannerError: while scanning an alias` (값이 `*`로 시작)**
  → `--vr.address`에 `*`나 `tcp://*:5557`를 넣었을 때 발생. draccus가 `*`로 시작하는 값을 YAML alias로 해석해서 터짐. **`--vr.address`에는 VR 머신의 IP/호스트명만** 넣으세요(`tcp://`·`*`·포트 X). `*`(bind-all)는 VR(PUB) 쪽 전용이고, lerobot(SUB)은 VR의 실제 IP로 connect합니다. 같은 머신이면 `--vr.address=127.0.0.1`.
- **`ConnectionError: received no frame during warmup`**
  → VR publisher가 안 켜졌거나, `--vr.address`/`--vr.port`가 틀림, 또는 방화벽. VR 쪽 PUB이 `tcp://*:5557` bind 중인지 확인. `--vr.warmup_s`를 늘려도 됨.
- **색이 뒤집힘 (파랑↔빨강)** → VR의 `image.order` 확인. Unity `GetRawTextureData()`는 `"RGBA"` + `flip_v:true`.
- **이미지 상하 반전** → `image.flip_v` 값 확인.
- **`Record loop running slower than target FPS` 경고** → 네트워크/대역폭 부족 또는 fps 과다. 해상도↓ 또는 fps↓. (640×480 RGB@30 ≈ 28MB/s, 유선 1GbE 권장 — `ZMQ_PROTOCOL.md` §6 대역폭 표 참고)
- **gripper 값이 다 0** → v1 정상(컨트롤러 6-DoF만 기록, gripper는 placeholder 0).

## 7. 업로드한 데이터셋 다시 불러오기

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("kimyg119/<DATASET_NAME>")   # Hub에서 다운로드
print(len(ds), ds.features)
```

---

**관련 문서:** VR 발행 규약은 `src/lerobot/vr/ZMQ_PROTOCOL.md`, 설계 배경은 `src/lerobot/vr/DESIGN.md`.
