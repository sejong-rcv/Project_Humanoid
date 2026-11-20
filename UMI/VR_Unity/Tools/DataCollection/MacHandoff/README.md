# Quest UMI 데이터 수집 — 다른 MacBook에서 실행

대상: **Apple Silicon(M 시리즈) MacBook**, 기존 앱과 보정값이 들어 있는 같은 Quest.
2026-11-20 현재 수집 코드와 Mac용 설정을 함께 담았다. Unity 설치, APK 재빌드,
GitHub 로그인, 전체 저장소 복제가 필요하지 않다. 최초 도구·Python 환경 설치에는 인터넷이 필요하다.

Git checkout에서는 이 `MacHandoff` 폴더에서 같은 명령을 실행한다.
폴더 안의 `lerobot` 심볼릭 링크가 저장소의 `igris/igris-lerobot/lerobot` 소스를 참조한다.

## 1. 최초 설치

ZIP을 풀고 폴더를 최종 사용할 위치에 둔다. 터미널에서 `cd `를 입력한 뒤
압축을 푼 폴더를 Finder에서 터미널로 끌어다 놓고 Enter를 누른다.
[Homebrew](https://brew.sh)가 없다면 먼저 설치한 뒤 아래 명령을 실행한다.

```bash
bash umi_macos.sh setup
```

설치되는 항목은 Node/npm, socat, uv, FFmpeg, Android platform-tools,
프로젝트 전용 hzdb 1.10.0 및 Python 3.12 LeRobot 환경이다.
Python 패키지는 동봉된 `uv.lock`의 버전으로 설치한다.
ROS2, DDS, 로봇 SDK는 이 USB 수집 경로에 필요하지 않다.
hzdb 실행 파일도 설치 단계에서 한 번 실행하여 준비한다. 연결할 때 npm 다운로드를 하지 않는다.
기존 전역 Python 환경 대신 이 폴더의 `lerobot/.venv`를 사용한다.
설치 후 폴더 위치를 바꾸면 `setup`을 다시 실행한다.

## 2. 장비 연결과 좌우 설정

Mac에 Quest, 손목 카메라 2개, 촉각 보드 2개, GoPro를 연결한다.
Quest는 데이터 전송이 되는 USB 케이블로 연결하고, 개발자 모드와 USB 디버깅을 켠다.
헤드셋에 뜨는 **새 Mac의 USB 디버깅 허용** 창을 승인한다.
macOS에서 터미널의 카메라·로컬 네트워크 접근을 요청하면 허용한다.
VIVE는 기존처럼 SteamVR가 실행 중인 Windows에서 송신한다.

수집과 센서 미리보기는 **같은 `record_umi_macos.yaml`**을 사용한다.
원본 Mac의 현재 설정을 복사했으므로 다른 Mac에서 아래 항목을 확인한다.

| 입력 | YAML 위치 | 동봉된 현재 값 |
|---|---|---|
| 왼쪽 손목 카메라 | `robot.cameras.left_cam.index_or_path` | `1` |
| 오른쪽 손목 카메라 | `robot.cameras.right_cam.index_or_path` | `0` |
| 왼쪽 촉각 | `robot.tactile.tactile_left.port` | `/dev/cu.usbserial-BG003OWW` |
| 오른쪽 촉각 | `robot.tactile.tactile_right.port` | `/dev/cu.usbserial-A50285BI` |
| GoPro | `robot.cameras.head_cam.ip_address` | `172.28.170.51` |

이 Mac용 카메라 설정은 **AVFoundation 인덱스**다. Linux의 USB port 경로가 아니다.
내장 카메라나 연결 순서 때문에 새 Mac에서는 인덱스가 달라질 수 있다.
카메라 목록과 촉각 포트는 다음으로 확인한다. FFmpeg 목록 명령은 목록 출력 후
입력 종료 오류를 표시할 수 있으며, 이 명령은 녹화를 시작하지 않는다.

```bash
ffmpeg -hide_banner -f avfoundation -list_devices true -i ""
uv run --project lerobot --no-sync python -m serial.tools.list_ports -v
```

손목 카메라를 한쪽씩 가려서 좌우를 확인하고, 촉각도 한쪽씩 눌러 확인한다.
좌우가 뒤집혀 있으면 해당 두 값만 교환한다. 촉각 `rows: 8`, `cols: 32`는 유지한다.
다른 보드를 쓰면 실제 `/dev/cu.*` 포트로 바꾼다. GoPro는 USB 네트워크가 잡혀 있어야 한다.

## 3. Windows ↔ Quest 연결 — 터미널 A

Windows에서 SteamVR와 기존 VIVE ZMQ 송신기를 실행하고, 양손·고정 기준 트래커가
추적되는지 확인한다. Windows와 Mac은 서로 접속 가능한 같은 네트워크에 연결한다.
Windows의 **현재 IPv4 주소**를 확인해 아래 예시 IP를 바꾼다.

```bash
WINDOWS_HOST=192.168.50.195 bash umi_macos.sh connect --wifi
```

`--wifi`는 **Mac ↔ Windows 구간**에 Wi-Fi를 사용한다는 뜻이다. Quest는 계속 USB다.
유선 LAN을 사용하려면 `--wifi`를 생략한다.
이 명령은 Quest 앱을 재시작하므로 진행 중인 작업이 없을 때 실행한다.
`Connection setup complete`가 표시되면 **터미널 A를 계속 열어 둔다**.
Ctrl+C로 연결을 종료한다. 앱 데이터와 저장된 캘리브레이션 파일은 지우지 않는다.

```text
Windows VIVE ZMQ :5555 → Mac socat :5555 → USB reverse → Quest localhost:5555
Quest EE ZMQ :5557     → USB forward                 → Mac localhost:5557
```

기본 Quest serial은 `2G0YC5ZH2D01TD`다. 다른 Quest를 사용한다면 설치·보정을 별도로
준비하고, 장치 목록에서 serial을 확인해 `QUEST_SERIAL`을 함께 지정한다.

```bash
.quest-tools/node_modules/.bin/hzdb device list
WINDOWS_HOST=192.168.50.195 QUEST_SERIAL=실제_SERIAL bash umi_macos.sh connect --wifi
```

Quest 앱에서 **Coordinate Calibration** 씬의 화면 절차에 따라 고정 기준과 마커
정합을 적용한 뒤 **Data Collection** 씬으로 이동한다.
앱의 VIVE 수신·좌표 적용·EE 송신 상태를 확인한다.
`NOT APPLIED`, `WAIT CALIBRATION`, `ZMQ paused`이면 좌표 정합부터 적용한다.
앱 UI는 설치된 APK 버전에 따라 달라질 수 있으므로 화면의 버튼 이름에 맞춰 진행한다.
같은 Quest의 저장된 Tracker→EE 보정값은 남지만, 착용자나 트래커 장착 위치가 바뀌면
UMI trim/auto calibration을 새 장착 상태에 맞춰 적용한다.

## 4. 센서 확인 후 수집 — 터미널 B

새 터미널을 열어 같은 폴더로 이동하고 센서 미리보기를 실행한다.

```bash
bash umi_macos.sh preview
```

브라우저에서 **http://127.0.0.1:8130**을 열어 GoPro, 손목 카메라 2개,
촉각 2개가 모두 LIVE이고 좌우가 맞는지 확인한다.
촉각 초기 기준값을 잡는 동안 센서를 누르지 않는다.
확인 후 **터미널 B에서 Ctrl+C**로 미리보기를 종료한다.
브라우저 탭만 닫으면 카메라·촉각 포트를 계속 점유한다.

같은 터미널 B에서 먼저 5초짜리 1에피소드를 수집한다.

```bash
bash umi_macos.sh record --dataset.num_episodes=1 --dataset.episode_time_s=5
```

EE와 모든 센서 연결이 끝나면 바로 녹화를 시작한다. 별도 3초 카운트다운은 없다.
이 경로는 **Mac LeRobot 수집**이며 Quest 자체 RGB 녹화 씬의 X/Y 시작·종료와 다르다.
Mac 수집 터미널에 초점을 두고 `Esc`로 저장 후 종료한다.
`→`는 현재 구간을 일찍 끝내고, `←`는 현재 에피소드를 버리고 다시 찍는다.
일반 종료는 타이머 또는 `Esc`를 사용한다. 마지막 저장 로그가 끝날 때까지 기다린다.
키가 안 잡히면 터미널의 입력 모니터링/손쉬운 사용 권한을 확인한다.

짧은 기록을 확인한 후 YAML 설정대로 본 수집을 실행한다.

```bash
bash umi_macos.sh record
```

`record_umi_macos.yaml`의 `dataset`에서 수집량을 바꾼다.

```yaml
dataset:
  repo_id: local/Box_palletizing_UMI_macos
  fps: 15
  num_episodes: 2
  episode_time_s: 30
  reset_time_s: 10
  push_to_hub: false
```

`single_task`는 실제 작업 설명으로 수정한다. 위 블록은 편집할 항목 예시이므로
기존 YAML의 `video`, `streaming_encoding`, 인코더 설정은 유지한다.
기본은 **2에피소드 × 30초, 사이에 재배치 10초, 15Hz**다.
카메라 입력은 30Hz지만 저장 샘플링은 15Hz다.

## 5. 저장 경로와 데이터 의미

기본 저장 위치는 **이 전달 폴더 안의 `datasets/local/Box_palletizing_UMI_macos_YYYYMMDD_HHMMSS/`**다.
실행할 때마다 시간 접미사가 붙어 새 데이터셋을 만든다.
환경변수 `HF_LEROBOT_HOME`을 지정하면 그 디렉터리가 저장 기준이 된다.
YAML의 `dataset.root`를 직접 추가했다면 그 경로가 우선한다.
`push_to_hub: false`이므로 Hugging Face에 업로드하지 않는다.

| 저장 항목 | 형식 |
|---|---|
| 양손 EE와 머리 yaw | `observation.state`, `action`의 15개 값 |
| 각 손 EE | `x,y,z,qx,qy,qz,qw`, `robot_base` 기준, 위치 m |
| 머리 | `head.yaw` 1개, rad; 머리 전체 6D pose가 아님 |
| 촉각 | 양쪽 각각 8×32=256개 보정값, 히트맵 영상 |
| 영상·메타데이터 | `videos/`, `data/` Parquet, `meta/info.json` 등 |

EE는 Quest에서 계산한 보정 pose를 기록하며 이 Mac에서 IK를 풀거나 로봇을 움직이지 않는다.
카메라·촉각의 Mac 수신/준비 시각도 기록하지만 **센서 간 하드웨어 동기화는 아니다**.
추적이 끊기면 EE 수신기는 마지막 유효 pose를 유지할 수 있으므로, 기록 중 트래커를
움직이고 Quest의 LIVE/hold 상태를 확인한다. TCP 연결 성공만으로 pose 갱신을 판단하지 않는다.
이 설정에는 Quest 왼쪽 RGB 영상이나 카메라 pose 저장이 포함되지 않는다. 영상 입력은 GoPro와 손목 카메라다.

| 증상 | 확인·조치 |
|---|---|
| Windows TCP 5555 연결 실패 | 현재 Windows IP, 송신기 실행, 네트워크 접근 및 방화벽 확인 |
| Quest USB not ready / unauthorized | 헤드셋에서 새 Mac 승인, 데이터 케이블, serial 확인 |
| EE timeout / head pose 없음 | Data Collection 진입, 좌표 정합 적용 및 Quest EE/HMD 송신 확인 |
| GoPro busy / serial busy / 카메라 열기 실패 | 미리보기 터미널을 Ctrl+C로 종료하고 YAML 포트·인덱스 확인 |
| 촉각 8×32 프레임이 안 옴 | 보드 펌웨어 8×32 출력, 포트, 2,000,000 baud 및 전원 확인 |

전달물은 기존 수집 코드의 소스 스냅샷이다. APK·인증 정보·기존 데이터셋·다른 사람의
Mac용 가상환경은 포함하지 않는다. 새 Mac과 실장비를 사용한 최종 확인은
위의 **5초 기록 → 저장된 영상·좌우 촉각·EE 확인**으로 진행한다.

전달 전 현재 Mac의 기존 Python 환경에서 Bash 구문, 실행 도움말, YAML 설정 해석과
설치 의존성 계산을 확인했다. OpenCV/PyAV를 함께 불러올 때 FFmpeg의 `AVFFrameReceiver`
클래스 중복 경고가 있었으며 도움말·설정 검사는 완료됐다. 새 Mac에서의 최초 설치와
실장비 녹화는 아직 확인하지 않았다.
