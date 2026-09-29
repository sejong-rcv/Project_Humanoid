# igris-lerobot

IGRIS-C(31 DOF 휴머노이드) 실기에서 DDS 로 상태·카메라를 받아 **LeRobot v3 데이터셋**으로
기록하는 워크스페이스. 업스트림 [huggingface/lerobot](https://github.com/huggingface/lerobot)
(0.6.2, 8b256a6) 에 `igris_c` robot/teleoperator 가 추가된 형태다.

[용도별 실행 명령어](README_COMMANDS.md)

## USB Port Visualizer

USB 카메라 2대, GoPro 1대, Arduino tactile 2개를 **하나의 창**에서 확인하는
[Python 도구](lerobot/examples/igris/port_visualizer.py). 각 패널에 영상/12×32 heatmap,
USB 물리 경로, 장치 경로, 시리얼 번호, 관측 수신 Hz, 마지막 수신 후 경과 시간을 표시한다.
별도 GUI 패키지 설치 없이 Tkinter/Pillow와 기존 LeRobot 센서 어댑터를 사용한다.

```bash
# 센서 없이 가상 입력 5개로 실행
bash /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/port_visualizer.sh --demo

# 센서를 연결하고 켠 뒤 실행
bash /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/port_visualizer.sh
```

- 3초마다 USB 목록을 갱신하고 빈 패널에 발견한 장치를 자동 배정·시작한다.
  `--no-autostart`는 목록만 찾고 **Start all** 또는 개별 **Start**로 시작한다.
- 포트 선택을 바꾸려면 해당 패널을 **Stop**한 뒤 드롭다운에서 선택한다.
  두 패널을 교환할 때는 먼저 한쪽을 `(unassigned)`로 비운다. 번호 01/02는
  화면 슬롯이며 왼손/오른손을 자동 판별한 결과가 아니다. 매핑은 실행 중에만 유지된다.
- **Stop all**은 새 장치의 자동 시작도 멈춘다. **Start all**로 다시 활성화한다.
  동일 USB 소켓으로 재연결하면 `/dev/*/by-path`를 통해 재시도한다.
  허브나 소켓을 옮기면 이전 경로를 해제하고 새 경로로 다시 연결한다.
- `USB 1-7.2`는 USB bus 1 → root port 7 → hub port 2이다.
  케이스에 인쇄된 포트 번호와는 다를 수 있다. 포트 텍스트를 클릭하면 경로를 복사한다.
- tactile은 기존 `AA 55` + little-endian uint16 `12×33`, **2,000,000 baud**
  펌웨어용이다. 연결/재연결마다 **처음 30프레임 동안 손을 뗀다**.
  Stop → Start로 baseline을 다시 잡는다. 색은 보정된 접촉 크기 0~1이며 Newton 단위가 아니다.
- 수신이 끊기면 과거 이미지를 지우고 상태·오류를 표시한다. 연결 정리 후 3초 간격으로
  재시도하며 다른 센서 화면은 계속 동작한다. Hz는 프로그램이 관측한 새 프레임 수이며,
  `age`는 호스트에서 디코딩/보정된 시점 이후 시간이다. 노출·전송 지연은 포함하지 않는다.

GoPro는 USB 네트워크와 IP를 자동 탐색한다. 필요하면 `--gopro-ip 172.28.170.51`
처럼 **현재 카메라의 IP**를 지정한다. 위 주소는 예시다. USB HTTP 주소 규칙은
[Open GoPro 공식 답변](https://github.com/gopro/OpenGoPro/discussions/282)을 따른다.
GoPro가 V4L2 장치로 제공되면 GOPRO 패널에서 해당 `/dev/video*`를 선택할 수도 있다.
일반 카메라 기본값은 640×480, 30 fps, MJPG이며 `--width`, `--height`,
`--camera-fps`, `--fourcc`로 바꾼다. 장치 기본 코덱을 쓰려면 `--fourcc ''`.
tactile 감도는 `--tactile-scale`, `--tactile-threshold`, 통신 속도는 `--baud`로 조정한다.
권한 오류가 뜨면 현재 사용자의 `video`/`dialout` 접근 권한과 다른 프로그램의 포트 점유를 확인한다.

`PERMISSION` / `Permission denied`가 뜨는 경우, 현재 연결된 두 포트에 즉시 접근권한을
주고 다음 로그인부터 사용할 `dialout` 그룹을 추가한다. 아래 장치 번호는 먼저 현재
화면의 포트와 대조한다. 관리자 비밀번호는 터미널에서 입력한다.

```bash
sudo setfacl -m "u:$(id -un):rw" /dev/ttyUSB0 /dev/ttyUSB1
sudo usermod -aG dialout "$(id -un)"
```

ACL은 현재 연결된 장치에 즉시 적용되지만 재연결하면 사라질 수 있다.
`dialout` 그룹은 로그아웃 후 다시 로그인하면 적용되며 USB 재연결 후에도 유지된다.
권한 복구 후 패널이 자동 재시도할 때 tactile을 누르지 않는다.

GoPro의 `rejected resolution selection`은 HERO13의 지원하지 않는 해상도 옵션을
건너뛰고 기본 1080p를 호스트에서 축소하는 정상 대체 동작으로, INFO 로그에 남긴다.
GoPro 수신은 **RTSP over TCP**를 사용한다. HTTP `webcam/start?protocol=RTSP`로 시작하고
`rtsp://카메라IP:554/live`를 PyAV의 `rtsp_transport=tcp` 옵션으로 연다.
[Open GoPro 공식 SDK](https://github.com/gopro/OpenGoPro/blob/main/demos/python/sdk_wireless_camera_control/open_gopro/features/streaming/webcam_stream.py)의 주소 규칙을 따른다.
`--gopro-port`는 카메라의 RTSP 서버 포트이며 기본 554다. 이전 UDP 버퍼 옵션은 제거했다.
HTTP 시작 응답 뒤에도 RTSP 서버가 준비되지 않을 수 있다. 연결 거부/스트림 404는 웹캠을
종료하지 않고 250ms 간격으로 최대 10초 재시도한다. 계속 실패하면 준비 시간 초과를
표시하고 정리한다. 해상도 대체 시에도 RTSP를 유지한다.
가상 검증에서는 UDP를 비활성화한 로컬 RTSP 서버의 1080p 영상을 약 30fps로 수신하고
720p RGB 출력, 송신 종료·정지 후 재연결, 오래된 화면 제거와 종료를 확인했다.
서버를 1.5초 늦게 시작하는 추가 검사에서도 실제 연결 거부 7회 후 정상 수신했다.
위 가상 검사에서 GoPro HTTP 응답은 모의 응답이다.
2026-09-17 실물 HERO13(`H24.01.02.10.00`)에서는 USB 재연결 후 RTSP/TCP 연결·종료를
2회 반복해 총 360프레임을 29.94fps로 수신했고 FFmpeg 디코딩 오류는 없었다.
PC와 카메라 사이 `TCP :554` 연결도 확인했다. 실제 촬영 시점부터의 지연은 별도 측정이 필요하다.

실행기는 기존 `lerobot/.venv`를 사용한다. 이 PC의 구형 uv Python 3.12.10은
[정적 Tk/X11 충돌](https://github.com/astral-sh/python-build-standalone/issues/503)이 있어,
같은 Python 3.12 ABI의 기존 `$HOME/miniconda3/envs/lerobot/bin/python`에서
LeRobot 의존성을 재사용한다. 기존 환경 파일은 변경하지 않는다.
다른 PC에서는 GUI와 LeRobot 의존성이 준비된 Python을 `PORT_VISUALIZER_PYTHON`으로 지정할 수 있다.

가상 검증은 실제 센서를 열지 않는다. 가상 USB/sysfs, Xvfb의 실제 Tk 창,
가상 Arduino 두 대(PTY 시리얼), 카메라 mock으로 포트 구분·프레임 분할·baseline·
단절·재연결·종료를 검사한다. 데모는 카메라 영상과 tactile 접촉을 합성한다.

```bash
xvfb-run -a -s '-screen 0 1600x1100x24' \
  bash /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/port_visualizer.sh \
  --self-test --artifacts /tmp/port-visualizer-check
```

결과는 `validation.json`, GUI 캡처는 `demo.png`에 저장한다.
실물 카메라 3대와 tactile 2대의 동시 `5 / 5 LIVE`도 확인했다.
진단 시작 때는 커널에 GoPro USB 제거 기록이 있었고 USB 네트워크도 사라져 있었다.
USB 재연결 뒤 기존 RTSP 코드로 정상 수신됐다. 이전 연결 거부의 카메라 내부 원인은 확정하지 않았다.
같은 증상이면 도구를 종료하고 GoPro 전원·USB 재연결 후 재실행한다.
장시간 안정성과 USB 대역폭 한계는 별도 검증이 필요하다.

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

DDS 랜카드는 로봇과 연결된 인터페이스로 지정한다. `ip -brief address`로
실제 이름과 연결 상태를 확인한 뒤, 예를 들어 내장 유선 연결이면
`export IGRIS_DDS_INTERFACE=eno1`을 실행한다. Wi-Fi로 로봇에 연결한 경우에는
해당 Wi-Fi 인터페이스 이름을 사용한다. 이 설정은 `rt/lowstate`와
`rt/lowcmd` 수신에 공통 적용된다. 생략하면 현재 기록용 노트북의
`eno1`을 사용하므로 랜카드 이름이 다른 PC에서는 지정이 필요하다.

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

### Vive UMI pose action 수집

`lerobot/` 디렉터리에서 실행한다. ZMQ PUB의 JSON 단일 프레임 또는
`[topic, JSON]` multipart를 SUB로 수신한다. `pyzmq`가 없으면 저장소의
선택 의존성을 설치한다: `uv pip install --python .venv/bin/python 'pyzmq>=26.2.1,<28'`.

```bash
uv run --no-sync lerobot-record \
  --robot.type=igris_c_umi \
  --teleop.type=vive \
  --teleop.endpoint=tcp://223.195.39.197:5555 \
  --teleop.timeout_s=1.0 \
  --dataset.repo_id=local/vive_umi \
  --dataset.fps=30 \
  --dataset.num_episodes=5 \
  --dataset.single_task="UMI demonstration" \
  --dataset.push_to_hub=false
```

이 모드는 `igris_c_umi`와 `vive`를 함께 지정한다. robot은 이미지/tactile을,
teleop은 현재 Vive pose를 제공한다. `LeftUMI`/`RightUMI`는 각각
`left_ee`/`right_ee`로 매핑하며 기존 `role=left_ee/right_ee`도 지원한다.
각 pose 순서는 `[x,y,z,qx,qy,qz,qw]`, 위치 단위는 m이며, 기존 Vive 좌표는
송신측 OpenVR `standing` 프레임 그대로다. 로봇 좌표 변환이나 tracker→tool
오프셋 적용은 수행하지 않는다. 기록 시 미래 pose를 기다리지 않는다.

`observation.state`와 `action`은 같은 샘플의 `[left_ee pose, right_ee pose]`
float32 `(14,)`이며, HMD yaw를 켜면 마지막에 `head.yaw`를 붙인 `(15,)`다.
`meta/info.json`의 두 feature에 동일한 `names`를 저장한다.
**이 state는 VR pose이며 `rt/lowstate`, `rt/lowcmd` 모두 구독하지 않는다.**
UMI의 기본 DDS 채널은 모두 꺼져 있다. 카메라는 `--robot.cameras=...`, 로컬 USB
tactile은 `--robot.tactile=...`로 지정한다. 원격 DDS 센서를 의도적으로 사용할
때만 `cam_channels`/`tactile_channels`를 지정한다.
기존 관절 action 데이터셋과
벡터 길이가 같아도 의미와 feature names가 다르므로 별도 데이터셋으로 기록한다.

최초 연결에서는 `teleop.timeout_s` 동안 양손의 첫 정상 pose를 기다리며, 확보하지
못하면 기록을 시작하지 않는다. 이후 disconnected/invalid/non-OK tracking이나
role 누락은 해당 손의 마지막 정상 pose를 복사해 observation과 action에 기록한다.
정상인 손은 계속 갱신하며, ZMQ 메시지가 끊겨도 양손의 마지막 값을 유지한다.
트래킹이 복구되면 새 pose로 자동 복귀한다. 끊김·복구 로그는 상태가 바뀔 때만 남기며,
새 sequence가 `teleop.timeout_s` 동안 없으면 끊김으로 알린다. 이 시간은 로컬
수신 기준이며 두 PC 간 시계 동기화나 이미지·DDS와의 timestamp 정렬은 아니다.
`Unassigned`는 무시한다. 잘못된 메시지 형식, role 중복, 정상이라고 표시된 pose의
잘못된 수치/quaternion은 여전히 오류로 중단한다.
Vive pose로 실제 로봇을 구동하는 IK/제어 발행은 포함하지 않는다.

#### HMD yaw 함께 저장

`--robot.record_hmd_yaw=true`를 추가하면 `observation.state`와 `action` 양쪽에
`head.yaw`를 저장한다. 입력은 Quest ZMQ JSON의 `schema="igris_ee_pose_v1"`,
`ee_frame="robot_base"`, `head.quat=[qx,qy,qz,qw]`이다. Quaternion을 정규화하고
`atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))`로 계산한 **robot_base Z축 yaw,
라디안 [-π, π]**을 기록한다. 시작 방향을 빼거나 unwrap/IK 매핑을 적용하지 않는다.
`robot_base`는 입력 좌표계 이름이며 별도의 base 위치·자세 측정값은 아니다.

로컬 `record_umi_local.yaml`에는 이 옵션을 켰으며 기존
`teleop.endpoint=tcp://223.195.39.197:5555`를 사용한다. Publisher가 위 Quest
형식을 보내야 한다. 별도 설정에서 실행할 때는 다음 옵션을 추가한다:

```bash
--robot.record_hmd_yaw=true
```

같은 메시지의 `left/right` pose도 송신측 `robot_base` 좌표 그대로 기록한다.
저장 구조는 다음과 같으며, 양쪽 `names`와 값의 순서가 일치한다:

| 인덱스 | state/action 공통 이름 | 단위 |
|---|---|---|
| 0–2 | `left_ee.x`, `left_ee.y`, `left_ee.z` | m |
| 3–6 | `left_ee.qx`, `left_ee.qy`, `left_ee.qz`, `left_ee.qw` | quaternion xyzw |
| 7–9 | `right_ee.x`, `right_ee.y`, `right_ee.z` | m |
| 10–13 | `right_ee.qx`, `right_ee.qy`, `right_ee.qz`, `right_ee.qw` | quaternion xyzw |
| 14 | `head.yaw` | rad |

[참고 데이터셋의 metadata](https://huggingface.co/datasets/kimyg119/umi_cam_aligned_ee_pose_head/blob/main/meta/info.json)와
같은 `observation.state` / `action` + `names` 구조다. 참고 데이터셋은 gripper와
전체 head pose를 포함해 23차원이지만, 여기서는 입력에 있는 양손 pose와 요청한 yaw만 기록한다.
기존의 `observation.left_ee/right_ee/hmd_yaw` 개별 배열은 state 벡터로 통합했다.
카메라·tactile·센서 타이밍은 기존 observation feature를 유지한다.
HF 기본 데이터 표는 벡터를 숫자 배열로 표시하며, 차원 이름은 `meta/info.json`에
보존된다. [LeRobot viewer](https://huggingface.co/spaces/lerobot/visualize_dataset)에서 이름으로 확인한다.

Yaw는 해당 기록 tick에서 읽은 HMD 샘플을 사용하며 중복 수신하지 않는다.
ZMQ와 카메라 사이의 하드웨어 시간 동기화는 수행하지 않는다.
첫 정상 HMD pose가 없으면 기록하지 않으며, 이후 head 누락/통신 끊김은 마지막
정상 yaw를 유지하고 경고한다. 수치가 잘못된 quaternion은 오류로 중단한다.
옵션 기본값은 false이며, HMD가 없는 기존 Vive 모드는 그대로 사용할 수 있다.
구조가 변경되었으므로 이전 분리형 observation 데이터셋에 resume하지 말고 새 데이터셋에 기록한다.

학습 loader에는 `--dataset.action_offset_frames=1`을 지정할 수 있다. 기본값 0은
기존 정책의 action chunk 시점을 유지하며, 1은 각 action 시점을 `1 / dataset.fps`초
앞으로 이동한다. 예를 들어 ACT `chunk_size=3`, 30 FPS에서 observation(t)에 대응하는
정답은 `[pose(t+1/30), pose(t+2/30), pose(t+3/30)]`이다. Diffusion처럼 과거 action도
포함하는 정책은 그 정책의 기존 인덱스 전체에 offset을 더한다. 길이는 정책의
`chunk_size`/`horizon` 설정을 따른다. Episode 경계를 넘는 위치는 기존 loader가
마지막 값을 반복하고 `action_is_pad`로 표시한다. 학습 시 이 mask를 처리해야 한다.

이 변경은 수집 및 시간축 샘플링 인터페이스다. 현재 EE 기준 상대 SE(3) 변환,
rotation-6D 변환은 자동으로 수행하지 않는다. 정책은 이름이 붙은 `observation.state`를
입력받고 같은 순서의 `action`을 출력한다. 원본 UMI 설정의 상대 pose 표현과 proprioception 옵션은
[공식 task 설정](https://github.com/real-stanford/universal_manipulation_interface/blob/main/diffusion_policy/config/task/umi.yaml)을 참고한다.

이전 `--robot.vive_endpoint` 옵션은 제거했다. 위의 `--teleop.endpoint`를 사용한다.

#### Quest `igris_ee_pose_v1` 입력

같은 `teleop.type=vive`에서 `schema: igris_ee_pose_v1` 메시지도 자동 판별한다.
이 형식은 `ee_frame: robot_base`, 증가하는 정수 `seq`, 그리고
`left/right` 각각의 `pos: [x,y,z]`, `quat: [qx,qy,qz,qw]`를 요구한다.
양손 모두 유한한 위치와 단위 quaternion이어야 하며, `head`와 `seed_qpos`는 무시한다.
양손은 기존 `observation.left_ee/right_ee` 및 14차원 action으로 저장된다.

**좌표 변환 없이 송신값을 보존한다.** Quest의 `robot_base`를 Vive의 `standing`으로
재명명하지 않으며, 연결 중 두 좌표계가 섞이면 오류로 중단한다. 선택된 좌표계는
시작 로그에 출력된다. 기존 데이터셋 feature 이름에는 좌표계가 포함되지 않으므로
`robot_base` 수집은 별도 repo_id를 사용하고 작업 설명에도 좌표계를 명시한다.
실제 원점/축이 올바르게 보정되었는지는 송신기에서 확인해야 한다.

Quest 형식에는 추적 유효성 플래그와 stream_id가 없으므로 숫자 검사만 수행하며,
숫자가 정상인 오래된 pose의 재발행은 식별할 수 없다. 같은/작은 seq는 무시한다.
송신기를 재시작해 seq가 초기화되면 recorder도 다시 연결한다.
메시지가 끊길 때 마지막 정상 pose를 유지하는 동작은 기존과 같다.

### 로컬 USB tactile + 카메라 + 원격 Vive

첨부 `Tactile 2.zip`의 `multi_thread_contact.py` 수신/보정 계산을
`lerobot/src/lerobot/robots/igris_c/tactile.py`에 GUI 없이 옮겼다.
로컬 카메라는 기존 GoPro/OpenCV 어댑터를 그대로 쓴다. DDS publisher는 필요 없다.

`lerobot/examples/igris/record_umi_local.yaml`에 두 tactile 보드의 USB 물리 경로를
설정했다. 2026-09-10 실제 눌림 측정에서 신호가 큰 USB 위치 `1-1.1`을 왼손,
`1-1.2`를 오른손에 매핑했다. 당시 장치 번호는 각각 ttyUSB1/ttyUSB0이었다.
양쪽이 USB serial `A50285BI`, FTDI chip ID `7f9ccfdd`를 동일하게 보고하므로
`/dev/serial/by-id`는 구분에 사용할 수 없다. `by-path`는 ttyUSB 번호 변경을
견디지만 허브 소켓을 바꾸면 역할을 다시 확인해야 한다. 다른 보드로 교체할 때
실제로 고유한 USB serial이 있으면 해당 `by-id` 경로를 사용할 수 있다.
카메라 경로/IP도 확인한 뒤 실행한다.
카메라는 2026-09-10 확인한 허브 안쪽 3번을 left_cam, 4번을 right_cam으로 임시 지정했다.
17:15에 허브의 PC 연결 위치가 바뀌어 현재 경로는 `7.1/7.2`(tactile), `7.3/7.4`(카메라)다.
허브를 다른 PC USB 포트로 옮기면 by-path 설정도 다시 확인해야 한다.
보드가 하나면 사용하지 않는 tactile 항목을 지운다. 여러 손가락 보드는
`tactile_left_index` 등 고유 이름으로 항목을 추가하면 된다.

```bash
cd lerobot
uv run --no-sync lerobot-record --config_path=examples/igris/record_umi_local.yaml
```

카메라 3대·tactile 2대·Vive 양손을 Rerun으로 보며 120초 한 episode를 기록하려면:

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
umi_run="/home/rcv/workspace/Project_Humanoid/outputs/UMI_test_v0_$(date +%Y%m%d_%H%M%S)"
uv run --no-sync lerobot-record \
  --config_path=examples/igris/record_umi_local.yaml \
  --dataset.root="$umi_run" \
  --dataset.repo_id=kimyg119/UMI_test_v0 \
  --dataset.private=false \
  --dataset.push_to_hub=true \
  --dataset.fps=30 \
  --dataset.episode_time_s=120 \
  --dataset.num_episodes=1 \
  --dataset.reset_time_s=0 \
  --display_data=true \
  --display_mode=rerun \
  --warning_fps=27
```

기본 날짜 접미사로 새 public repo를 만든다. `kimyg119/UMI_test_v0` 자체에는 기존
데이터가 있으므로 `--dataset.no_stamp=true`를 추가하면 같은 이름의 원격 파일을 덮어쓸 수 있다.
`--warning_fps=27`은 느린 루프의 WARNING 기준만 바꾼다. 기록 목표와 종료 시 통계 기준은
30 Hz이며, 27 Hz 이상에서는 해당 속도 경고가 없고 27 Hz 미만이면 경고한다.
추적 불량·센서 단절 오류는 계속 검사한다. 트래커 pose는 Rerun observation 그래프의
left_ee/right_ee와 action 그래프로, 카메라·heatmap은 각각 영상 뷰로 표시된다.

기존 명령에 직접 지정할 수도 있다:

```bash
--robot.tactile='{tactile_left: {port: /dev/serial/by-path/pci-0000:00:14.0-usb-0:7.1:1.0-port0}, tactile_right: {port: /dev/serial/by-path/pci-0000:00:14.0-usb-0:7.2:1.0-port0}}'
```

연결마다 **처음 30프레임 동안 센서에 힘을 가하지 않는다.** 시리얼 접근에는
`dialout` 그룹 권한 등이 필요하다. 현재 장치에
부여한 임시 ACL은 재연결 시 사라질 수 있다. 지속 접근을 설정하려면 관리자가
`sudo usermod -aG dialout rcv` 실행 후 사용자가 다시 로그인한다.
각 보드가 독립적인 median baseline을 만들고, 다음 보정 프레임이 수신되어야 기록을 시작한다.
보드에는 첨부 sketch와 같은 펌웨어가 필요하다. 원본 `.ino`는
`lerobot/examples/igris/tactile_firmware/sketch_nov27a/sketch_nov27a.ino`에 보존했으며
자동 업로드/플래시는 하지 않는다. 원본 GUI 프로그램과 recorder가 같은 포트를
동시에 열면 안 된다.

선로 형식은 2,000,000 baud, `AA 55` + little-endian uint16 `12×33`이다.
앞 32열은 ADC, 마지막 열은 16회 ALL-HIGH ADC 합이다. 수신 후 합을 16으로 나누고
`denom=max(1023-raw_all,2)`, denominator EMA α=0.3,
`g=raw/denom`, `norm=clip((g-baseline-0.05)/3,0,1)`을 계산한다.

| 저장 키 (`tactile_left` 예시) | 내용 |
|---|---|
| `observation.tactile_left_raw` | 원본 코드의 `contact_data_norm`, float32 `(384,)`, 행 우선 12×32. ADC 정수 원본은 아님 |
| `observation.images.tactile_left_heatmap` | 화면용 EMA α=0.2 후 VIRIDIS RGB uint8 `(120,320,3)` |

화면용 EMA는 GUI의 반복 출력 시점 대신 **새 센서 프레임마다 한 번** 적용한다.
`*_raw`에는 화면용 EMA를 적용하지 않는다. 원본에서 호출되지 않던 Gaussian blur도
적용하지 않는다. heatmap은 nearest 보간으로 10배 확대한다.

포트별 `baud`, `init_frames`, `denom_min`, `denom_alpha`, `threshold_g`, `g_scale`,
`heatmap_alpha`, `timeout_s`(기본 1초), `startup_timeout_s`(기본 10초)를 설정할 수 있다.
첫 보정 프레임 미수신, 시리얼 오류, stale timeout은 오류로 중단하여 누락/과거 데이터를
계속 기록하지 않는다. 원본 프로토콜에는 checksum이 없으므로 ADC 범위 검사를
통과하는 모든 전송 오류까지 탐지할 수 있는 것은 아니다.

검사: `uv run --no-sync python tests/robots/test_serial_tactile.py`.

Vive 없이 카메라 3대와 tactile 2대의 30 Hz 기록을 검사하려면:

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
sensor_run="/home/rcv/workspace/Project_Humanoid/outputs/sensors_$(date +%Y%m%d_%H%M%S)"
uv run --no-sync lerobot-record \
  --config_path=examples/igris/record_sensors_30hz.yaml \
  --dataset.root="$sensor_run"
uv run --no-sync python examples/igris/check_sensor_timing.py "$sensor_run"
```

이 설정은 `record_vive: false`로 EE pose/state/action을 제외하고 `teleop`도 생략한다.
GoPro 1920×1080 1대와 USB 640×480 카메라 2대, tactile raw 2개와 heatmap 영상 2개를
60초 1 episode로 저장한다.
카메라는 현재 연결 위치에 따라 video0(허브 7.3)를 왼쪽, video2(허브 7.4)를 오른쪽으로
임시 지정했다. 시작 시 tactile 기준값을 잡는 동안 두 센서에서 손을 뗀다.

`record_timing: true`는 각 센서의 `observation.<name>_receive_time_s`와
`observation.sensor_bundle_time_s`를 동일한 host `perf_counter` 기준 상대 초로 저장한다.
카메라는 RGB 디코딩 완료, tactile은 한 프레임 보정 완료 시각이며, 데이터와 같은 lock에서
읽는다. 검사기는 저장 행의 실제 기록 Hz, 반복 샘플 수, 수신 시각 차이와 sample age를 출력한다.
데이터셋 기본 `timestamp=frame_index/fps`나 영상 FPS만으로 실제 취득 속도를 판정하지 않는다.
수신 시각 차이는 GoPro/USB 전달·디코딩 지연과 tactile 스캔·필터 지연을 보정하지 않으므로
**물리적인 동시 촬영/측정의 증거가 아니다**. 실제 시점 정합에는 공통 사건을 이용한 지연 측정이
추가로 필요하며, 이 검증 모드는 프레임 지연 보정이나 하드웨어 동기화를 수행하지 않는다.
Linux 가상 시리얼(PTY)로 첨부 펌웨어 형식의 프레임을 보내 검증한다.

검사: `uv run --no-sync python tests/robots/test_vive_umi.py`.

### MasterArm 양팔 관절 action 수집: `igris_c_upper`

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
--robot.cameras='{cam_gopro: {type: gopro, ip_address: "172.28.170.51", width: 1920, height: 1080, fps: 30}}'
```

`ip_address`는 카메라의 USB 네트워크 IP다(위 주소는 예시이며 카메라마다 다르다).
기존 DDS 카메라에 **추가**되며 `observation.images.cam_gopro`로 기록된다.
DDS 카메라를 대체하려면 `--robot.cam_channels='[]'`도 지정한다.
관절 DDS 연결은 여전히 필요하다. tactile도 끄려면 `--robot.tactile_channels='[]'`를 쓴다.
현재 출력은 원본 1920×1080, 30 FPS다. 리사이즈·크롭·패딩 없이 저장하며,
640×480 및 1280×720 설정은 허용하지 않는다. 이전 해상도의 데이터셋을 이어 쓰지 말고
새 데이터셋으로 기록한다.

- GoPro HTTP API로 RTSP를 시작/종료하고 PyAV로 TCP 수신해 RGB uint8 H×W×3을 반환한다.
  이 PC에는 PyAV가 이미 설치되어 있다. 다른 환경에서 없으면 `lerobot[av-dep]`가 필요하다.
- **HERO13 펌웨어 H24.01.02.10.00은 `res=7`/`res=12`를 error=6으로 거부한다.**
  현재 코드는 해상도 인자를 생략하고 기본 1080p 스트림을 받는다.
  [공식 API 명세](https://gopro.github.io/OpenGoPro/http/http.html)의 `webcam/start` 참고.
- `status=4` 때문에 SDK 파싱이 실패하는 문제는 직접 HTTP 응답을 처리해 피하지만,
  `error=7`(웹캠 사용 불가) 등 실제 카메라 오류는 실패로 처리한다. 렌즈 설정은 변경하지 않는다.
- 연결 시 BUSY/ENCODING 해제를 기다리고 첫 정상 프레임을 확인한다.
  수신 단절 시 읽기가 실패하며, 과거 프레임을 계속 기록하지 않는다.
- `port` 기본값은 RTSP 서버 포트 554다. 여러 카메라는 각각의 USB IP를 지정한다.
  다른 뷰어가 같은 카메라의 웹캠 모드를 제어하지 않도록 종료한다.
- 프레임 도착 기준으로 최신 이미지를 제공한다. DDS와 GoPro의 하드웨어 시간 동기화는 하지 않는다.

지연 수정(2026-09-09): OpenCV/FFmpeg 자동 설정은 이 PC에서 디코딩 스레드를 16개 사용해
약 500ms의 프레임 대기를 추가했다. `CAP_PROP_N_THREADS=1`을 카메라 open 파라미터로
지정해 수정했다. 같은 USB 5Gbps 연결·640×480 출력·마커 300표본 비교에서 중앙값은
681ms → 184ms, 5~95백분위는 659~702ms → 159~207ms로 줄었다.
이는 화면 마커 표시 요청부터 RGB 프레임 준비까지의 측정이며, 마커 갱신 간격에 따른
약 0~50ms가 포함되고 최종 뷰어의 화면 출력 지연은 제외된다.
[FFmpeg 프레임 스레딩 설명](https://ffmpeg.org/doxygen/8.0/multithreading_8txt.html).
현재 RTSP/PyAV 경로도 디코더 스레드를 1개로 제한한다. 위 실측 수치는 이전 UDP 경로이며,
RTSP 전환 후 실물 지연은 다시 측정해야 한다.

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

이전 버전 실기 검증: HERO13에서 720p 출력(호스트 축소)·1080p 출력 각각 2회 연결/종료,
매회 60프레임 RGB uint8 수신 및 30fps 확인. 현재 통합본은 GoPro 단위 검사 12개로
원본 해상도, CLI/설정, 관측→데이터셋 feature, RTSP 재시도와 종료를 검사했다.
현재 통합본의 물리 카메라 재검증은 수행하지 않았다.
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
