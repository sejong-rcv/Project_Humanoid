# igris-lerobot

IGRIS-C(31 DOF 휴머노이드) 실기에서 DDS 로 상태·카메라를 받아 **LeRobot v3 데이터셋**으로
기록하는 워크스페이스. 업스트림 [huggingface/lerobot](https://github.com/huggingface/lerobot)
(0.6.2, 8b256a6) 에 `igris_c` robot/teleoperator 가 추가된 형태다.

## 구성

```
igris-lerobot/
├── igris_io.py                  # 관측 수신기 (cyclonedds 직접 구독) — 17호기 고정 설정 소유
├── messages/                    # DDS 타입 (SDK IDL 에서 idlc 생성 — 손수 수정 금지)
├── igris_c_sdk-*.whl            # 제어/lowcmd 구독용 SDK (cp312 네이티브 확장)
└── lerobot/                     # lerobot 포크. 추가분:
    ├── src/lerobot/robots/igris_c/          # 관측(lowstate+카메라), 제어는 기본 무장해제
    └── src/lerobot/teleoperators/igris_c/   # rt/lowcmd 를 액션으로 읽음
```

## 데이터 흐름 (record)

```
사람 → 마스터암 → (로봇 NUC 내부 제어) → rt/lowcmd 발행 → 로봇 구동
LeRobot record:
  teleop(igris_c).get_action()      ← rt/lowcmd   (SDK LowCmdSubscriber)
  robot(igris_c).get_observation()  ← rt/lowstate (관절 31 PJS) + sensor/* (JPEG)
  robot.send_action()               → no-op (allow_control=False 기본 — 안전장치)
```

관측·액션 모두 같은 31관절 좌표계: `waist 0-2 / left_leg 3-8 / right_leg 9-14 /
left_arm 15-21 / right_arm 22-28 / neck 29-30`. feature 이름은 `{part}_{i}.pos`.

## DDS 네트워크 전제 (17호기 고정)

`igris_io.py` 상단이 소유하는 설정 — 다른 호기/머신이면 여기만 고치면 된다:

| 항목 | 값 | 비고 |
|---|---|---|
| 인터페이스 | `enx00051bc21a5b` | 로봇 직결 USB 랜카드 (192.168.99.x 전용선) |
| Domain | 0 | |
| 네임스페이스 | `igris_c_IG17` | NUC bridge_real 이 호기별 prefix 자동 부여 |
| lowstate | `igris_c_IG17/rt/lowstate` | LowState (joint_state=PJS 검증기준, motor_state=MS) |
| lowcmd | `igris_c_IG17/rt/lowcmd` | teleop 액션 소스 |
| 카메라 | `igris_c_IG17/sensor/eyes_stereo` (240×640) → `cam_egoview` · `…/rcv_wrist_left` (480×640) → `cam_wrist_left` · `…/rcv_wrist_right` (480×640) → `cam_wrist_right` | JPEG(CompressedMessage), 각 30 fps 실측. feature 매핑은 `robots/igris_c/igris_c.py` 의 `CAM_FEATURE` |
| tactile | `igris_c_IG17/sensor/rcv_tactile_left` · `…_right` — ImageFrame 12×32 `32FC1`, 값 0~1, 100 Hz 실측 | 각 채널이 `observation.tactile_{left,right}_raw`(float32 384, row-major 12×32) + `observation.images.tactile_{left,right}_heatmap`(TURBO 120×320 영상) 두 feature 가 된다. 매핑은 `TACTILE_FEATURE` |
| QoS | BestEffort + KeepLast | 실기 구독은 best_effort 필수 |

카메라 토픽 위치는 실기 DDS 디스커버리로 확정(2026-09-01): **`igris_c_IG17/sensor/*`,
Domain 0** (igris_io 방식이 정답). `messages/igris_c_msgs.py` 의 `TopicNames` 카메라
상수(`igris_c/sensor/*`, Domain 1)는 현 17호기 sw 와 안 맞는 구식 정보다.
d435_color/left_hand/right_hand/d435_imu 발행자도 같은 위치에 존재한다.

### CompressedMessage wire-fix (2026-09-01)

`messages/igris_c_msgs_generated.py` 의 `image_data` 가 `sequence[uint8]` 로 생성돼
있었는데, 실기 wire 타입(`cyclonedds typeof`)은 `sequence<byte>` 다. cyclonedds 11
의 엄격한 XTypes 매칭은 BYTE≠UINT8 이라 **매칭 거부 → 카메라만 0 sample** 이었다
(lowstate 는 byte 필드가 없어 정상). `types.byte` 로 교정 후 30 fps 수신 확인.
구 idlc python 백엔드의 octet→uint8 emit 이 원인이므로, 타입 재생성 시 재발 주의.

## 환경 세팅 (2026-09-01 이 머신에 구축 완료)

다른 머신에서 이번 IGRIS/GoPro 코드를 복원하려면 먼저
[패치 적용 안내](patches/README.md)를 따른다. 로컬 `lerobot/`은 상위 저장소에서
제외되어 있으며, 기준 커밋과 전체 변경분은 `patches/lerobot-igris-gopro.patch`로 관리한다.
`gopro-webcam` 설치 패키지의 저지연·종료 충돌 수정도 같은 폴더에 포함돼 있다.

Python 3.12 필수 (lerobot >=3.12). 재현 절차:

```bash
cd lerobot
uv sync --locked --extra core_scripts --python 3.12   # lerobot + record 의존성 (torch cu128 포함)
uv pip install 'cyclonedds>=11.0.1,<12'               # DDS (manylinux 휠, libddsc 번들)
# igris_io/messages 를 import path 에 등록
echo "$(cd .. && pwd)" > .venv/lib/python3.12/site-packages/igris_ws.pth
```

- **igris_c_sdk whl 은 이 머신에서 못 쓴다**: 네이티브 확장이 glibc 2.38 을
  요구하는데 호스트(Ubuntu 22.04)는 2.35 다 (`dist/` 의 2.1.0 도 동일). 그래서
  teleop 의 lowcmd 구독을 SDK → cyclonedds 직구독으로 바꿨다
  (`teleoperators/igris_c/igris_c.py` — LowCmd 타입은 어차피 SDK IDL 생성본).
  whl 은 glibc ≥2.38 머신/컨테이너용으로 레포에 유지. `robots/igris_c` 의
  제어 발행부(`allow_control=True`, 어차피 TODO 무장해제 상태)만 SDK 의존이 남아있다.
- cyclonedds **11.0.1** 은 이 프로젝트에서 실기 구독 검증된 버전
  (`igris_c_pixi_env` 와 동일). idlc 0.10.4 생성 타입과 런타임 호환 확인됨.
- **`uv run` 함정**: 인자 없이 쓰면 암묵적 sync 가 돌아 lock 에 없는
  cyclonedds 를 **제거**한다. 반드시 `uv run --no-sync ...` 로 실행하고,
  sync 가 필요하면 `uv sync --locked --extra core_scripts --inexact` (extraneous 유지).

## 사용

수신 확인 (로봇 켜진 상태, 관절/카메라 fps 1초마다 출력):

```bash
cd lerobot && uv run --no-sync python ../igris_io.py
```

기록 (마스터암 텔레오퍼레이션이 돌고 있어야 함 — lowcmd 없으면 시작 거부):

```bash
cd lerobot
uv run --no-sync lerobot-record \
  --robot.type=igris_c \
  --teleop.type=igris_c \
  --dataset.repo_id=<user>/<dataset_name> \
  --dataset.fps=30 \
  --dataset.num_episodes=5 \
  --dataset.single_task="<task description>" \
  --dataset.push_to_hub=false
```

- lowcmd 없이 파이프라인만 점검: `--teleop.require_lowcmd=false` (액션 전부 0 기록됨).

### 양팔만 수집·학습: `igris_c_upper`

위 기록 명령에서 **두 옵션 모두** 다음과 같이 바꾼다:

```bash
--robot.type=igris_c_upper --teleop.type=igris_c_upper
```

MasterArm의 LowCmd wire 형식은 여전히 31칸이다. 이 중 실제 양팔 명령인
DDS 인덱스 15–28만 선택하여 `observation.state`와 `action`을 각각 float32
`(14,)`로 저장한다. 순서는 `left_arm_0.pos`부터 `left_arm_6.pos`, 이어서
`right_arm_0.pos`부터 `right_arm_6.pos`이다. 허리·다리·목·손가락은 두 벡터에
포함하지 않는다. 카메라와 tactile raw/heatmap feature는 기존과 동일하다.

State는 `lowstate.joint_state.q`, action은 `lowcmd.motors.q`이다. PJS 기준이며
MasterArm의 MS 손목 명령은 오류로 거부한다. 기존 전신 `igris_c`는 31차원을 유지한다.
학습에는 새 upper 데이터셋을 사용한다. 데이터셋에서 변환되는 policy state/action
feature도 14차원이며, 기존 31차원 데이터셋·체크포인트를 그대로 혼용하면 안 된다.

`lerobot-rollout`에도 타입을 등록했으며 upper `send_action()`은 정확히 14개의
유한한 양팔 위치만 받는다. **실제 DDS 제어 발행은 기존 IGRIS 구현부터 미구현**이다.
upper에서 `allow_control=true`는 `NotImplementedError`로 중단하므로 이 옵션만으로
실기 배포가 완료되는 것은 아니다. 기록에는 기본 `allow_control=false`를 사용한다.

하드웨어 없이 인터페이스 검사:

```bash
uv run --no-sync python tests/robots/test_igris_upper.py
```

- 카메라 채널 변경: `--robot.cam_channels='["d435_color"]'`.
- `--robot.allow_control=true` 는 정책 rollout 전용 — lowcmd 발행부(TODO)가 아직
  무장해제 상태라 켜도 실제 제어는 안 나간다. 로봇 옆 검증 후 채울 것.
  (이 경로는 igris_c_sdk 필요 → glibc ≥2.38 환경에서만.)

## 검증 상태 (2026-09-01)

### GoPro USB 카메라 (2026-09-09 추가)

GoPro를 수집 PC에 USB로 연결하고, 기존 record 명령에 다음 옵션을 추가한다:

```bash
--robot.cameras='{cam_gopro: {type: gopro, ip_address: "172.28.170.51", width: 1280, height: 720, fps: 30}}'
```

`ip_address`는 카메라의 USB 네트워크 IP다(위 주소는 이 머신의 HERO13).
기존 DDS 카메라에 **추가**되며 `observation.images.cam_gopro`로 기록된다.
DDS 카메라를 대체하려면 `--robot.cam_channels='[]'`도 지정한다.
관절 DDS 연결은 여전히 필요하다. tactile도 끄려면 `--robot.tactile_channels='[]'`를 쓴다.
1080p 출력은 `width: 1920, height: 1080`으로 설정한다. FPS는 30이다.
640×480 출력은 `width: 640, height: 480`으로 설정한다. 전체 16:9 영상을
640×360으로 축소하고 위아래에 검은 여백을 각각 60픽셀 추가한다(자르기·왜곡 없음).
이 변환은 PC에서 수행하므로 카메라의 전송 대역폭은 줄지 않는다.

- GoPro HTTP API로 시작/종료하고 OpenCV로 MPEG-TS를 받아 RGB uint8 H×W×3을 반환한다.
  새 의존성 설치나 `gopro-webcam` 동시 실행은 필요 없다.
- **HERO13 펌웨어 H24.01.02.10.00은 `res=7`/`res=12`를 error=6으로 거부한다.**
  이 경우 경고를 출력하고 기본 1080p 스트림을 받는다. 720p 출력은 PC에서 축소하므로
  USB 전송 해상도/대역폭은 줄지 않는다. 해상도 인자를 지원하는 모델에는 원래 값을 보낸다.
  [공식 API 명세](https://gopro.github.io/OpenGoPro/http/http.html)의 `webcam/start` 참고.
- `status=4` 때문에 SDK 파싱이 실패하는 문제는 직접 HTTP 응답을 처리해 피하지만,
  `error=7`(웹캠 사용 불가) 등 실제 카메라 오류는 실패로 처리한다. 렌즈 설정은 변경하지 않는다.
- 연결 시 BUSY/ENCODING 해제를 기다리고 첫 정상 프레임을 확인한다.
  수신 단절 시 읽기가 실패하며, 과거 프레임을 계속 기록하지 않는다.
- `port` 기본값은 8554. 여러 카메라는 서로 다른 IP와 UDP 포트를 지정해야 한다.
  다른 뷰어가 같은 카메라/UDP 포트를 점유하지 않도록 종료한다.
- 프레임 도착 기준으로 최신 이미지를 제공한다. DDS와 GoPro의 하드웨어 시간 동기화는 하지 않는다.

지연 수정(2026-09-09): OpenCV/FFmpeg 자동 설정은 이 PC에서 디코딩 스레드를 16개 사용해
약 500ms의 프레임 대기를 추가했다. `CAP_PROP_N_THREADS=1`을 카메라 open 파라미터로
지정해 수정했다. 같은 USB 5Gbps 연결·640×480 출력·마커 300표본 비교에서 중앙값은
681ms → 184ms, 5~95백분위는 659~702ms → 159~207ms로 줄었다.
이는 화면 마커 표시 요청부터 RGB 프레임 준비까지의 측정이며, 마커 갱신 간격에 따른
약 0~50ms가 포함되고 최종 뷰어의 화면 출력 지연은 제외된다.
[FFmpeg 프레임 스레딩 설명](https://ffmpeg.org/doxygen/8.0/multithreading_8txt.html).

지연 재측정(마커 창 전체를 GoPro로 촬영):

```bash
uv run --no-sync python examples/igris/measure_gopro_latency.py --ip-address=172.28.170.51
```

측정 창은 GUI OpenCV가 있는 `/usr/bin/python3`에서 실행하고, 카메라 수신은 LeRobot
환경을 사용한다. 각 실행 결과는 `outputs/gopro_latency_*/summary.json`과 `samples.csv`에 저장된다.

로봇 없이 GoPro만 검사(각 실행에서 연결→60프레임→종료를 두 번 반복):

```bash
cd ~/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
uv run --no-sync python examples/igris/check_gopro.py --ip_address=172.28.170.51
uv run --no-sync python examples/igris/check_gopro.py --ip_address=172.28.170.51 --width=1920 --height=1080
uv run --no-sync python tests/cameras/test_gopro.py
```

검증: HERO13에서 720p 출력(호스트 축소)·1080p 출력 각각 2회 연결/종료,
매회 60프레임 RGB uint8 수신 및 30fps 확인. 단위 검사 4개는 CLI/설정,
관측→데이터셋 feature, 해상도 호환 처리, 실패 시 종료를 검사한다.
현재 머신에 로봇 직결 인터페이스가 없어 DDS와 함께 record하는 실기 검증은 미실시.

### 기존 DDS 검증

| 항목 | 결과 |
|---|---|
| venv 임포트 (lerobot/igris_c, messages, igris_io, cyclonedds) | ✅ |
| `lerobot-record --help` 에 robot/teleop `igris_c` 등록 | ✅ |
| `rt/lowstate` 실수신 (17호기, seq 증가·실관절값, ~1.3 kHz) | ✅ |
| 카메라 3채널 (eyes_stereo·rcv_wrist_left/right) 각 30 fps | ✅ (byte wire-fix 후) |
| `IgrisC.connect()`→`get_observation()` — 관절 31 + 이미지 3, features 누락 0 | ✅ |
| `IgrisCTeleop.connect()` (cyclonedds 직구독) | ✅ 연결 OK |
| tactile 2채널 100 Hz + raw/heatmap 데이터셋 기록·재로드 (2026-09-01) | ✅ record 실주행으로 확인 |
| 타임스탬프 정합 (state·카메라·tactile, 동일 CLOCK_REALTIME) | ✅ 30 Hz tick 기준 소스 간 skew 중앙값 ≤25 ms, 최악 ~38 ms (카메라↔tactile 은 ~5 ms) |
| `rt/lowcmd` 실데이터 | ⏳ 마스터암 텔레옵이 안 돌고 있어 미검증 — 액션 0 경고 정상 동작 확인 |

남은 확인은 마스터암 텔레옵을 켠 상태의 lowcmd 액션값과 record 1회 실주행뿐.
robot.connect() 는 카메라 첫 프레임이 10초 안에 안 오면 에러로 멈춘다
(조용히 빈 데이터가 쌓이는 것 방지).
