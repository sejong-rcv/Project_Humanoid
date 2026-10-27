# Task Decomposition (IGRIS-C 박스 물류)

IGRIS-C가 양 손바닥으로 박스를 조여 잡아 옮기는 작업을 관절 토크·tactile·머리 카메라로 판정하는 코드다.
사람이 라벨을 달지 않아도 아래를 자동으로 알아내는 것이 목표다.

- 언제 박스를 잡고 놓았는지 (GRASP / FREE)
- 어떤 박스를 잡았는지, 놓은 곳이 롤테이너 안인지
- 작업 사이클(잡음 → 놓음)과 프레임별 단계 (APPROACH / TRANSPORT / MOVE_TO_NEXT), 성공 여부

## 지금 상태 (2026-10-27)

- **offline**: stage1~6 전체 파이프라인이 동작한다. 텔레옵 녹화 ep1~4에서 끝까지 돌렸다.
- **online**: 로봇에 붙여 관절 판정(GRASP/FREE)과 DART 검출 화면까지 확인했다.
- **자동 라벨링 (online의 다음 단계)**: 녹화하면서 라벨을 LeRobot 데이터셋에 바로 넣으려다 **잠시 멈춘 상태**다. 설계만 했고 코드는 아직 없다. → [자동 라벨링](#자동-라벨링-잠시-멈춤)

## 폴더 구성

| 폴더 | 실행 위치 | 입력 | 내용 |
|---|---|---|---|
| `offline/` | A100 서버 | 녹화된 LeRobot v3 데이터셋 | 단계별 판정 파이프라인 (stage1 → 3 → 4 → 5 → 6) |
| `online/` | 로봇 옆 4090 / Mac | 로봇 DDS 실시간 토픽 | 관절 판정 + tactile + GoPro 화면, DART 검출 발행·보기 |

판정 규칙(`events/*.py`, `grasp_fusion.py`, `cycle.py`)은 과거 값만 쓴다. 그래서 녹화 데이터와 실시간 입력에 같은 코드를 그대로 쓸 수 있다.
`online/src/joint_live/events/`의 `grasp.py`, `sudden_slip.py`는 offline 파일을 그대로 복사한 것이다.

## 기본 원리: 관절 토크로 잡음 판정

IGRIS-C는 손가락으로 쥐지 않고 양 손바닥으로 박스 양옆을 눌러 잡는다. 그래서 그리퍼 열림/닫힘 같은 신호가 없다.

- 텔레옵은 위치 명령이다. 손을 박스 안쪽까지 넣으라고 명령해도 박스에 막혀 못 들어가면, 모터가 계속 안쪽으로 밀어서 토크가 커진다.
- 이 조이는 힘은 팔을 안쪽으로 모으는 **어깨 roll/yaw 토크**에 나타난다. 좌우 부호를 맞춰 평균한 값을 **조임 점수(Nm)** 라고 부른다.
- 잡기 전·놓은 뒤에는 약 -2~0 Nm, 조이는 동안에는 약 +5~12 Nm다. 조작자마다 세기가 달라서(2~18 Nm) 낮은 기준(1.0 Nm)으로 "확실히 양수인가"만 본다.
- 무엇을 조이는지는 토크로 알 수 없어서, 머리 카메라 검출(DART)과 합쳐 잡은 박스를 정한다.

자세한 설명은 `offline/src/stage1_perception/joint/events/grasp.py` 맨 위에 있다.

## offline (A100)

### 폴더 구조

`offline/`은 A100 작업 폴더(`/home/wjson/workspace/task_decomposition`)와 같은 구조다. 아래에서 `(git 밖)` 표시는 직접 준비해야 한다.

```
offline/
├── configs/        단계별 설정 (OmegaConf yaml)
├── src/            단계별 코드, 결과는 각 폴더의 output/ (git 밖)
├── datasets/       LeRobot v3 데이터셋 (git 밖)
├── third_party/    DART, tapnet (git 밖)
└── checkpoints/    BootsTAP 가중치 (git 밖)
```

### 환경

A100에서는 도커 컨테이너 `wjson_task_decomposition` 안의 conda 환경(같은 이름)에서 실행한다. 새로 만들 때 아래 버전에 맞춘다.

| 항목 | 버전 |
|---|---|
| Python | 3.12.15 |
| torch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 (CUDA 12.8) |
| numpy | 1.26.4 (DART가 numpy<2 필요) |
| pandas / pyarrow | 2.2.3 / 23.0.0 (데이터셋 parquet 읽기) |
| opencv-python-headless | 4.11.0.86 |
| omegaconf | 2.3.0 |
| scipy / matplotlib / pillow / tqdm | 1.17.1 / 3.11.2 / 12.3.0 / 4.70.1 |
| DART 의존성 | timm 1.0.30, ftfy 6.1.1, iopath 0.1.10, pycocotools 2.0.11, decord 0.6.0, einops 0.8.2, huggingface_hub 1.33.0, safetensors 0.8.0 |
| ffmpeg | 4.4.2 (확인 영상 만들기) |

DART와 tapnet은 패키지로 설치하지 않는다. 코드가 `third_party/` 경로를 직접 추가해서 불러온다. DART 의존성만 설치하면 된다 (`third_party/DART/pyproject.toml`의 dependencies).

### 외부 코드와 가중치

| 무엇 | 받는 곳 | 넣는 곳 | 쓰는 단계 |
|---|---|---|---|
| DART (SAM3 기반 다중 클래스 검출 + ByteTrack) | https://github.com/mkturkcan/DART @ `6a32cab77784c0d8786ca29332fefcf74374e99f` | `offline/third_party/DART` | detection, fusion, zone |
| tapnet (BootsTAPIR 점 추적) | https://github.com/google-deepmind/tapnet @ `730cda1c730877cfedbe01bf87fb1cadb78a565d` | `offline/third_party/tapnet` | scene |
| SAM3 `sam3.pt` | Hugging Face `facebook/sam3` (접근 승인 필요), snapshot `3c879f39826c281e95690f02c7821c4de09afae7` | `detection_probe.py`, `zone_probe.py`의 `CHECKPOINT` 경로 | detection, zone |
| BootsTAP | https://storage.googleapis.com/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt | `offline/checkpoints/causal_bootstapir_checkpoint.pt` | scene |

`CHECKPOINT`는 지금 A100의 HF 캐시 경로(`/data7/hf_cache/...`)로 적혀 있다. 다른 서버에서는 이 줄을 고친다.

### 장소 기준 이미지 (scene 단계만)

scene 단계는 "지금 머리 카메라가 어느 장소를 보는지"를 미리 찍어 둔 장소 사진과 비교해서 판정한다. 그래서 **장소마다 기준 jpg를 미리 준비해야 한다.**

- 넣는 곳: `src/stage1_perception/scene/references/<장소>/` (폴더 이름 = 장소 이름)
- 지금은 2kg 녹화에서 뽑은 두 장뿐이다: `PALLET/2kg_16.6s.jpg`, `ROLLTAINER/2kg_46.8s.jpg`
- 장소나 물건 배치가 바뀌면 그 환경에서 다시 찍어 넣는다. 한 장소에 거리·방향별로 여러 장을 넣을 수 있다.
- 기준 이미지가 없으면 실행이 바로 멈춘다.

stage4 zone은 기준 jpg가 필요 없다. 잡음·놓음 순간 프레임에서 DART로 롤테이너를 직접 검출한다.

### 데이터셋 설정

`configs/data.yaml`에서 고른다. 지금은 2kg ACT 데이터로 되어 있다.

- `data`: 데이터셋 폴더 (`datasets/<이름>`, LeRobot v3)
- `joint`: 텔레옵 녹화는 `configs/joint.yaml`, ACT 추론 녹화는 `configs/joint_act.yaml` (토크 컬럼 위치가 다름)
- `gpu`: DART에 쓸 GPU 번호. 연구실 공용이라 `nvidia-smi`로 빈 GPU를 보고 정한다.

### 실행 순서

각 파일이 있는 폴더에서 `python <파일>.py`로 실행한다.
결과는 `<단계 폴더>/output/<데이터셋 이름>/`에 쌓이고, 같은 폴더의 `visualize.py`가 확인 영상을 만든다.

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 1 | `src/stage1_perception/joint/joint_probe.py` | 어깨 토크 조임 점수 → GRASP/FREE, SUDDEN_SLIP(꽉 쥔 채 빠짐), LIFT(들어올림), RELEASE_START(놓기 시작) |
| 2 | `src/stage1_perception/detection/detection_probe.py` | DART로 손·박스·롤테이너 검출 (3프레임마다, GPU) |
| (선택) | `src/stage1_perception/scene/scene_probe.py` | 배경 점 추적으로 카메라가 보는 장소 (PALLET / ROLLTAINER). 장소 기준 jpg가 미리 있어야 함 |
| 3 | `src/stage3_fusion/fusion_probe.py` | 관절 GRASP + 손·박스 추적으로 잡은 박스 판정 |
| 4 | `src/stage4_zone/zone_probe.py` | 잡음·놓음 순간 박스가 롤테이너 외곽선 안인지 (GPU) |
| 5 | `src/stage5_cycle/cycle_probe.py` | 사이클(잡음 → 놓음), 프레임별 단계, 성공 여부 |
| 6 | `src/stage6_task/final_video.py` | 전체 결과를 합친 영상 |

```bash
# A100: 컨테이너 안에서
docker exec -it wjson_task_decomposition bash
cd /home/wjson/workspace/task_decomposition/src/stage1_perception/joint && python joint_probe.py && python visualize.py
```

설정은 `configs/<단계>.yaml`에 있다. 결과 폴더가 이미 있으면 지우기 전에 묻는다.

### 단계별 예시 (각 단계 `visualize.py` 결과)

scene을 뺀 나머지는 텔레옵 ep1이다. ep1에서는 13.2초에 박스를 잡고 32.4초에 롤테이너 안에 놓았다. 그래프의 빨간 세로선은 위 화면이 몇 초인지를 가리킨다.

**stage1 joint: 박스를 조이고 있는가 (GRASP / FREE)**

![stage1 joint](docs/images/stage1_joint.jpg)

- 아래 그래프는 어깨 토크로 만든 조임 점수(Nm)다. 잡기 전에는 0 아래에 있다가 박스를 조이는 동안 약 8 Nm로 올라간다.
- 초록 점선(1.0 Nm)을 넘는 상태가 이어지면 GRASP(초록 구간), 빨간 점선(0.5 Nm) 아래로 내려가면 FREE(회색 구간)다. 두 기준 사이에서는 상태를 바꾸지 않아 경계에서 깜빡이지 않는다.

**stage1 detection: 화면에서 손·박스·롤테이너 찾기**

![stage1 detection](docs/images/stage1_detection.jpg)

- DART가 찾은 물체를 종류별 색으로 칠한다. 분홍은 손, 초록은 박스, 노랑은 롤테이너다.
- 3프레임마다 검출하고, 그 사이 프레임은 직전 결과를 그대로 쓴다.

**stage1 scene (선택): 카메라가 지금 어느 장소를 보는가 (2kg ACT 데이터)**

![stage1 scene](docs/images/stage1_scene.jpg)

- 점은 미리 찍어 둔 장소 사진(기준 jpg)에서 고른 점을 지금 화면에서 추적한 것이다. 장소 색(파랑 PALLET, 초록 ROLLTAINER) 점은 기준 사진과 배치가 맞는 점이고, 회색 점은 보이지만 맞지 않는 점이다.
- 아래 그래프는 장소별로 맞는 점의 수다. 가장 많은 장소가 검은 점선(10개)을 넘고 두 번째보다 충분히 많으면 그 장소로 판정한다. 이 화면은 PALLET 35개, ROLLTAINER 4개라서 PALLET다.

**stage3 fusion: 어떤 박스를 잡았는가**

![stage3 fusion](docs/images/stage3_fusion.jpg)

- 관절이 GRASP인 동안 두 손 사이에 붙어 있는 박스를 잡은 박스로 정하고 초록으로 칠한다. 이 화면에서는 ID 224다.
- 띠 색의 뜻은 다음과 같다.
  - 회색: 잡지 않음
  - 초록: 잡은 박스가 보임
  - 빨강: 관절은 잡고 있는데 화면에서 그 박스를 놓침 (UNKNOWN_VISUAL)
  - 주황: 놓은 순간

**stage4 zone: 잡은 곳·놓은 곳이 롤테이너 안인가**

![stage4 zone](docs/images/stage4_zone.jpg)

- 왼쪽은 잡은 순간(13.2초)이다. 박스가 롤테이너 외곽선 안에 없어서(inside 0.00) OTHER다.
- 오른쪽은 놓은 순간(32.4초)이다. 노란 영역이 롤테이너 외곽선이고, 박스가 100% 안에 있어 ROLLTAINER다.
- 잡을 때와 놓을 때 박스 ID가 다르다(25 → 224). 추적 ID는 바뀔 수 있어서 성공 판정에는 쓰지 않는다.

**stage5 cycle: 작업 사이클과 단계**

![stage5 cycle](docs/images/stage5_cycle.jpg)

- 파랑 APPROACH는 시작부터 잡을 때까지다(박스로 접근).
- 초록 TRANSPORT는 잡은 뒤 놓을 때까지다(들고 옮김).
- 회색 MOVE_TO_NEXT는 놓은 뒤부터 다음에 잡을 때까지다(다음 박스로 이동).
- `#1 O`는 사이클 1이 성공했다는 뜻이다. 놓은 곳이 롤테이너이고 집은 곳이 롤테이너가 아니면 성공이다.

**stage6 final: 전체 결과를 한 화면에**

![stage6 final](docs/images/stage6_final.jpg)

- 위 화면 글자는 사이클 번호, 작업 단계, 잡은 박스 ID, 조임 점수다. 손은 보라, 잡은 박스는 초록으로 칠한다.
- 아래는 같은 시간축으로 그린 세 칸이다. 위에서부터 작업 단계 띠, 관절 조임 점수, 손바닥 tactile(좌우 합)이다.

### 출발·도착 위치를 정하는 방법

| 무엇을 | 단계 | 방법 |
|---|---|---|
| 언제 잡고 놓았나 | stage1 joint | GRASP 시작 = 잡음, FREE 시작 = 놓음 |
| 어떤 박스인가 | stage3 (`fusion_visual_tracks.py`) | DART 박스를 ByteTrack으로 이어 ID를 매기고, 두 손 사이 박스를 잡은 박스로 정한다 |
| 어디인가 | stage4 (`zone_probe.py`) | 잡음·놓음 순간 박스 마스크가 롤테이너 외곽선 안에 50% 넘게 들어가면 ROLLTAINER, 아니면 OTHER |
| 사이클 기록 | stage5 (`cycle.py`) | 사이클마다 `pick_location`(출발), `place_location`(도착), `success` |

알아 둘 한계:

- 출발은 "롤테이너가 아님(OTHER)"까지만 안다. 팔레트는 박스 더미에 가려 검출되지 않는다.
- 도착은 "놓은 순간의 위치"다. 들고 가다 롤테이너 위에 도착한 시점(ARRIVED)은 아직 없다.
- 위치는 머리 카메라 화면 기준이다 (공간 좌표가 아님).
- 추적 ID가 바뀔 수 있다 (ep1: 잡을 때 25, 놓을 때 224). 그래서 성공 판정에 박스 ID는 쓰지 않는다.
- scene(점 추적)으로 PALLET를 알 수 있지만 아직 stage4·5에 연결하지 않았다.

## online (로봇 옆)

### 환경

- **4090**: `cd online && uv sync --locked` → `online/.venv` (Python 3.12, torch 2.11 cu128, cyclonedds 11.0.1, DART)
  - 버전은 `pyproject.toml`, `uv.lock`에 고정돼 있다.
  - lerobot `.venv`(numpy>=2)와 DART(numpy<2)가 충돌해 따로 만든다. **lerobot `.venv`에 설치하지 않는다.**
  - SAM3 가중치는 `online/checkpoints/sam3.pt`로 링크한다 (A100 파일과 같은 sha256).
- **Mac**: conda Python 3.12 + `cyclonedds==11.0.1 numpy omegaconf opencv-python`. DART 없이 관절 판정·화면 보기만 한다.

### 네트워크 (17호기 기준)

| 기기 | 주소 | 역할 |
|---|---|---|
| NUC 유선 | 192.168.50.247 | `igris_c_IG17/rt/lowstate` (관절 31개 위치·토크) |
| NUC Wi-Fi | 192.168.50.142 | 센서 스택 ROS2 토픽 (GoPro, tactile). 멀티캐스트 발견이 실패해서 이 주소를 Peer로 직접 지정 (`sensor_host`) |
| 4090 | 192.168.50.12 | DART 검출 화면 발행 (`publisher_host`) |

- 호기가 바뀌면 `configs/joint_live.yaml`의 `namespace`, `robot_ip`를 바꾼다.
- 랜카드는 `IGRIS_DDS_INTERFACE`로 지정한다 (4090 유선 `enp3s0`, Mac Wi-Fi `en0`).
- 토픽
  - GoPro: `rt/sensors/gopro/image_raw/compressed` (어안 1280×720, 약 24fps)
  - tactile: `rt/sensors/tactile_{0,1}/pressure` (12×32, 0~1). 17호기는 tactile_1 = 왼손, tactile_0 = 오른손
  - D435: `sensor/d435_color`, `sensor/d435_depth` (depth는 uint16 mm)
  - 검출 화면: `rt/task_decomposition/detection/compressed`

### 실행

| 파일 (`online/src/`) | 어디서 | 하는 일 |
|---|---|---|
| `joint_live/check_connection.py` | 4090 / Mac | 연결 점검: 같은 대역인지, ping, DDS 관절 수신 |
| `joint_live/joint_live.py` | 4090 / Mac | GRASP/FREE·SUDDEN_SLIP 실시간 판정 + GoPro·조임 그래프·tactile 화면. 끝내면 `output/<시각>/report.json` |
| `detection_live/detection_live.py` | 4090 | 최신 GoPro 프레임을 DART로 검출해 마스크 화면을 JPEG로 발행 (약 6Hz) |
| `viewer/viewer.py` | Mac | 4090 검출 화면을 받아서 보기 (Hz, 지연 표시) |
| `depth_view/depth_view.py` | 4090 / Mac | D435 color + depth 확인 |

```bash
# 4090
cd online/src/detection_live && IGRIS_DDS_INTERFACE=enp3s0 ../../.venv/bin/python detection_live.py
cd online/src/joint_live && DISPLAY=:1 IGRIS_DDS_INTERFACE=enp3s0 ../../.venv/bin/python joint_live.py
# Mac
cd online/src/viewer && IGRIS_DDS_INTERFACE=en0 python viewer.py
```

`third_party/igris_io.py`, `messages/`는 `igris/igris-lerobot/`의 사본(d5a00dc)이다. 다른 점은 랜카드 기본값(`en0`)뿐이다.

## 자동 라벨링 (잠시 멈춤)

online 작업의 다음 목표였다. 설계까지 하고 **잠시 멈춘 상태**이며, 코드는 아직 바꾸지 않았다.

- **목표**: 텔레옵으로 녹화하는 동안 프레임마다 작업 구간 라벨이 LeRobot 데이터셋에 같이 저장되게 한다. 녹화가 끝나면 사람이 라벨을 달 필요가 없다.
- **라벨**: APPROACH(= FREE, 박스로 접근 중) / GRASPING(= GRASP, 박스를 조이고 있음)
- **방법 (설계)**: online에서 쓰는 `grasp.py`의 `SqueezeObserver`를 lerobot 녹화 코드에 넣는다.
  - `robots/igris_c/igris_c.py`의 `get_observation()`, `observation_features`에 컬럼 2개를 추가한다: `phase`(0 = APPROACH, 1 = GRASPING), `squeeze_Nm`(조임 점수)
  - `config_igris_c.py`에 켜고 끄는 옵션을 둔다.
- **멈춘 지점**: 팀 녹화 코드(lerobot `igris_c.py`)를 고치기 직전이다. lerobot 쪽은 아무것도 바꾸지 않았다.
- **다시 시작할 때**: 위 두 파일을 고치고, 짧게 녹화해서 `phase`가 offline `joint_probe.py` 결과와 같은지 비교한다.

## 진행 상황 (2026-10-27)

### offline: 단계별로 돌린 데이터

| 단계 | ep0 | ep1~4 | ep1-4_concat | ACT_inference_2kg |
|---|---|---|---|---|
| stage1 joint | O | O | O | O |
| stage1 detection | | O | (ep1~4 결과 사용) | O |
| stage1 scene (선택) | | | | O |
| stage3 fusion / stage4 zone | | O | O | O |
| stage5 cycle / stage6 영상 | | O | O | 안 돌림 |

stage5 결과: ep1~4는 각각 사이클 1개, concat은 사이클 4개이고 모두 성공이다 (출발 OTHER → 도착 ROLLTAINER).
예를 들어 ep1은 13.2초에 잡고 32.4초에 놓았다.

### online: 로봇에 붙여 확인한 것

- `joint_live`: 로봇에서 관절·GoPro·tactile을 받아 GRASP/FREE 판정과 화면 표시까지 확인했다.
- `detection_live`: 4090에서 약 6~6.6Hz로 검출했고, Mac viewer에 약 7Hz로 들어왔다. 촬영부터 Mac 도착까지 약 0.2초다 (두 PC 시계가 맞을 때 기준).

### 남은 일

- 자동 라벨링 재개 (위 절)
- online은 stage1(관절 판정, 검출)까지만 있다. fusion·zone·cycle 실시간 버전은 아직 없다.
- 2kg ACT 데이터의 stage5·6 실행
- scene 결과를 출발 위치(PALLET)에 연결, 도착 시점(ARRIVED) 판정

### 알려진 문제

- 4090에서 SSH로 실행하면 `cv2.imshow` 창이 안 뜬다 (`~/.Xauthority` 문제). 검출은 발행하고 Mac viewer로 보고, 관절 화면은 `DISPLAY=:1`(4090 모니터)로 띄운다.
- ACT 추론과 DART 검출을 4090에서 같이 돌리면 GPU를 나눠 써서 제어가 늦어질 수 있다.
