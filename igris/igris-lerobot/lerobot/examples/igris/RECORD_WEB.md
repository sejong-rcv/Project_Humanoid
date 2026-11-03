# Robot Record Studio

`record_robot_local.yaml`의 기존 `lerobot-record` 기록 루프를 웹에서 제어한다.
Vive/UMI 입력을 사용하지 않는다. DDS state/action은 31D로 읽고, 저장할 때 허리 3축과
양팔 14축만 선택해 17D로 만든다. 촉각은 이미지 2개만 저장하며 raw 배열은 제외한다.
관절·모터 추정 토크도 같은 SDK 슬롯 17개를 저장하며 기존 타이밍은 보존한다.
관절 토크는 관절명, 모터 토크는 실제 액추에이터명으로 구분한다. RGB 4개(RealSense 포함)와
촉각 이미지 2개의 topic 매핑은 해당 YAML을 그대로 따른다.

## 6센서 RealSense 수집 (2026-11-03)

Igrisc 송신기가 기존 5개 입력과 `igris_c_IG17/sensor/d435_color` 원본 timestamp를
함께 매칭한 `/sensors/bundle6`를 받는다. `CameraTactileBundle6`는 RGB 4개 + 압력 2개이며,
`observation.images.realsense`는 RGB 640×480, 저장 주기는 15fps다.
송신 매칭 한도 30ms, USB1 +90ms 보정, 최신 완성 bundle 1개 정책을 유지한다.
수신기는 6개 원본 timestamp·순서·중복·보정 후 span을 검사하며 누락 입력을 채우지 않는다.
이는 소프트웨어 timestamp 매칭이며 RealSense 광학 지연은 아직 측정하지 않았다.

기존 5센서 모델·뷰어는 기존 메시지와 토픽을 계속 사용한다. 새 수집의 누적 대상은
비공개 `kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse_Realsense`다.
이전 Warehouse 영상에 RealSense를 만들어 넣거나 새 데이터와 혼합하지 않는다.
이 YAML로 직접 `lerobot-record`를 실행하면 로컬 저장만 하며, 누적 업로드는 Record Web에서 수행한다.

새 Record Web 실행 (기존 8131 세션이 idle일 때 전환):

```bash
cd /home/rcv/worktrees/igris-record-realsense-dds
FIVE_SENSOR_MSGS_PREFIX=/home/rcv/worktrees/igris-six-sensor-sender/ros2_ws/install/five_sensor_msgs \
IGRIS_RUNTIME_LEROBOT=/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot \
  bash examples/igris/record_web.sh --web-port 8131
```

카메라 설정은 새 worktree에서 읽고 pose·저장 위치·기존 환경은 runtime에서 읽는다.
현재 웹은 user unit `igris-record-realsense.service`, Igrisc 동기화기는
`six-sensor-sync.service`로 실행한다. 웹은 브라우저 Start 전까지 idle이다.
이전 실행 경로 `/home/rcv/worktrees/igris-record-phase-annotations`는 rollback용으로 남긴다.
rollback은 수집 종료 후 새 웹 unit을 중지하고 이전 worktree의 launcher를 같은 runtime으로 실행한다.
Igrisc의 새 unit만 중지해도 기존 `five-sensors.service`는 계속 동작한다.
송신 소스와 메시지 빌드 절차는 `/home/rcv/worktrees/igris-six-sensor-sender/README_SIX_SENSOR.md`에 있다.

## 공식 실행 — 2026-10-28 채택

`tow-live-20261028`의 제어 코드 `77f821b`를 기본 Viser 경로에 반영했다.
루트 Git의 `release/tow-live-20261028` 브랜치에서 관리한다. 모션 채택 시점은
`official/tow-live-20261028` 태그이며, 이후 아래 취득 완료 후 Hub 자동 업로드를 추가했다.
기존 테스트 브랜치·worktree와 테스트 기록은 유지한다. 기본 실행에는 worktree 경로가 필요 없다.
두 앱의 기존 제어 세션을 종료한 뒤 아래 명령을 사용한다.

터미널 1 — Viser:

```bash
cd /home/rcv/workspace/igris_operator_20261007
export PYTHONPATH="$PWD/src:$PWD/modules/igris_core:$PWD/modules/igris_pyroki/src:$PWD/modules/igris_teleop:$PWD/modules/rcv_hand/src"
env -u IGRIS_TEST_PARALLEL_HANDOVER -u IGRIS_TEST_TOW_OFFSET \
  PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m igris_object_qp.operator_gui \
  --config config/operator_8125.json \
  --host 0.0.0.0 --port 8127 --allow-real-hold
```

터미널 2 — Record Web:

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
bash examples/igris/record_web.sh --web-port 8131
```

Viser: <http://127.0.0.1:8127>, Record Web: <http://127.0.0.1:8131>.
동일 LAN에서는 `127.0.0.1` 대신 이 PC의 IP로 접속한다.
`--web-port`를 생략한 기존 단독 실행의 기본 포트는 8129로 유지한다.
기본 pose 파일은 채택한 버전과 동일하며, 기본 mailbox는 위 Viser 경로를 사용한다.
새 기록은 이 LeRobot 디렉터리의 `outputs/recordings/`에 저장한다.
실행기는 기존 `../ros2/run.sh`로 ROS2/Pixi/LeRobot 환경을 로드한다.
`IGRIS_DDS_INTERFACE`가 설정되어 있으면 유지하며, 없으면 로봇 IP까지의 현재 경로로 결정한다.
ROS2 fragment buffer 전제조건도 기존 실행기가 검사한다.
웹 실행/새로고침만으로 센서 연결, 기록, 로봇 이동이 시작되지는 않는다.

브라우저를 자동으로 열지 않고 실행하려면:

```bash
IGRIS_DDS_INTERFACE=enp3s0 bash ../ros2/run.sh python examples/igris/run_record_web.py
```

## 취득

### 프레임별 phase annotation

Web Record의 모든 새 프레임에 `complementary_info.phase` (`int64`, shape `[1]`)가 저장된다.
단계 이름은 `meta/info.json`의 해당 feature `info.phase_labels`에도 포함된다.

| 값 | 구간 |
|---|---|
| 1 | 에피소드 시작 → Pre Pick 이동 및 TOW 인계 완료 |
| 2 | 수동 집기 → Post Grasp/적재 버튼 클릭 직전 |
| 3 | Post Grasp/적재 버튼 클릭 → 팔 동작 완료 |
| 4 | 적재 위치로 허리 회전 → TOW 인계 완료 |
| 5 | 수동 내려놓기·놓기 → Home 클릭 직전 |
| 6 | Home 클릭 → 에피소드 종료 |
| 0 | phase 정보가 없는 기존 데이터 |

버튼 입력을 수락한 시점에 phase 3/6이 시작된다. 팔 동작 이후 두 번째 모션 구간에서
phase 4가 시작된다. phase 2/5는 해당 모션 ID·lease와 일치하는 최신 Viser 상태가
`TOW3_CONTINUOUS_TRACKING`으로 확인될 때 시작된다. 자동 추종 요청 수락이나 blend 진행 중에는
아직 인계 완료로 표시하지 않는다. 상태 확인은 프레임 시작 시 수행하므로 Viser 상태 갱신 주기
및 기록 프레임 주기만큼 경계 확인이 지연될 수 있다. 센서·로봇 제어 속도 설정은 바뀌지 않는다.

Home 이후 phase 6은 에피소드 끝까지 유지된다. 새 에피소드와 Reset 후 재취득은 phase 1부터
시작한다. 중단/실패한 모션은 완료된 것으로 넘기지 않는다. Viser 인계를 사용하지 않는 직접
Init Pose 경로는 TOW 완료를 추정하지 않는다.

phase가 없는 이전 세션과 누적 업로드할 때는 기존 프레임에 `0=미표기`를 넣은 임시 사본을
합친다. 원본 로컬 세션은 변경하지 않는다. 최초 누적 스키마 전환 시 기존 parquet/통계가
새 column을 포함해 업로드되며 영상 내용은 그대로 유지된다. 과거 동작의 phase를 추정하지 않는다.

검증된 phase 버전을 별도 worktree에서 실행하려면, 기존 Record Web을 종료한 뒤 다음을 사용한다.
Viser는 기존 버전을 그대로 사용한다. 설정·pose·센서 환경·저장 경로는 기존 runtime에서 읽는다.

```bash
cd /home/rcv/worktrees/igris-record-phase-annotations
IGRIS_RUNTIME_LEROBOT=/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot \
  bash examples/igris/record_web.sh --web-port 8131
```

기존 실행 경로는 rollback용으로 보존된다. 위 작업 디렉터리와 runtime을 섞지 않고, 런처가
worktree의 `src`를 ROS2 환경보다 먼저 import하도록 설정한다.

1. 로컬 취득 세션 이름, 에피소드 수, language instruction을 입력한다.
   이름은 영문·숫자로 시작하는 1~72자의 영문·숫자·`_`·`-`이다.
2. 외부 마스터암/텔레오퍼레이션의 `rt/lowcmd`를 수신할 수 있는 상태에서 **취득 시작**을 누른다.
3. **Next**는 현재 에피소드를 저장하고 준비 상태로 전환한다.
   환경을 정리한 뒤 **Next**를 다시 누르면 다음 에피소드를 기록한다.
4. **Reset**은 현재 미저장 에피소드만 폐기하고 준비 상태로 전환한다.
   저장된 이전 에피소드는 유지한다. 다시 **Next**를 눌러 같은 에피소드 번호를 재취득한다.
5. **취득 종료**는 현재 프레임이 있으면 저장하고 데이터셋을 finalize한 뒤 센서를 해제한다.
   준비 중 종료는 에피소드를 추가하지 않는다. 지정한 에피소드 수에 도달하면 자동 완료한다.
6. 정상 종료 후 저장된 에피소드가 있으면 **Hub 저장 중 → Hub 저장 완료**로 자동 진행한다.
   기본 대상은 `kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse_Realsense`이며 세션을 누적 커밋한다.
   완료되면 **데이터셋 열기**, 커밋 revision, 누적 에피소드·프레임 수를 표시한다.
   Hub 저장 중에는 새 취득을 시작하지 않는다.

YAML의 `episode_time_s`는 한 에피소드의 최대 시간으로 유지한다. 시간이 지나면 자동 저장한 뒤
준비 상태에서 기다린다. 웹은 `reset_time_s` 카운트다운 대신 명시적인 Next를 기다린다.

저장: `outputs/recordings/<입력한_이름>_<날짜_시각_마이크로초>/`.
`--output-dir`로 부모 경로를 지정할 수 있다. 기존 로컬 기록은 덮어쓰지 않는다.
로컬 세션은 YAML의 repo owner를 유지하며 이름·시각을 붙인다. 각 에피소드의 `task`는 입력한
instruction이다. Hub에는 세션별 저장소를 만들지 않고 누적 대상에 추가한다.
`--cumulative-repo-id OWNER/NAME`으로 누적 대상을 바꿀 수 있다. 공개 설정이 없으면 비공개로
생성하고, 기존 대상의 공개 설정과 다르면 오류로 중단한다. 기존 Hugging Face 로그인 또는
`HF_TOKEN`의 업로드 권한을 사용한다. 기존 세션별 업로드가 필요한 경우에만
`--cumulative-repo-id ''`로 명시적으로 선택한다. 이 모드에서 기존 `dataset.tags`도 유지한다.

웹 실행기가 `record()`의 정상 반환 후 `lerobot.datasets.cumulative.append_dataset()`을 호출한다.
MP4/Parquet/메타데이터 마무리와 센서 해제가 끝난 후 커밋하며, 내부 CLI 업로드는 꺼서 중복을 막는다.
`display_data=false`, `play_sounds=false`를 유지한다. 공식 YAML의 `igris_warehouse_schema: true`는
웹과 단독 CLI 모두 위치·토크 17D와 촉각 이미지 전용 스키마로 기록한다. 단독 CLI에서도
`dataset.push_to_hub=true`이면 동일 누적 대상에 커밋한다. `false`이면 로컬 저장만 한다.
저장된 에피소드가 없거나 취득·finalize가 실패하면 자동 업로드하지 않는다.
네트워크·인증 등 오류는 웹에 표시하며 로컬 데이터는 보존한다. **Hub 커밋 재시도**는 센서를
다시 연결하거나 취득하지 않고 같은 완료 세션을 재전송한다. 자동 재시도는 하지 않는다.
새 취득을 시작하거나 서버를 재시작한 뒤에는 보존된 로컬 경로로 수동 재시도한다.
이미 반영된 동일 세션은 누적 helper에서 중복 추가하지 않는다.

```bash
uv run --no-sync python -m lerobot.datasets.cumulative \
  --source-root outputs/recordings/LOCAL_SESSION_DIRECTORY \
  --repo-id kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse_Realsense
```

정상 Ctrl+C 종료도 저장 후 업로드를 마치고 서버를 닫는다. 프로세스 강제 종료 시에는 이를 보장하지 않는다.

웹에는 센서 영상, observation/action 수치, 자세 영상 미리보기를 표시하지 않는다.
웹용 JPEG 인코딩도 수행하지 않는다. 데이터셋의 카메라·촉각·관절·action 저장은 유지한다.
브라우저 탭을 닫아도 서버와 기록은 계속되므로 종료 버튼이나 터미널 Ctrl+C로 마무리한다.

## 박스 이동 3개 버튼

상단 한 줄의 **각 버튼을 누르면 해당 동작을 즉시 실제 로봇에서 실행**한다.
별도 선택/실행 버튼은 없다. **동작만 중단**은 취득을 계속하면서 자동 송신을 중단한다.

| 버튼 | 저장된 목표 q / 순서 | 다음 작업 |
| --- | --- | --- |
| ① Pre Pick | Home 양팔 유지, waist yaw만 +0.844 rad | 자동 TOW → 사람이 접근·파지 |
| ② Post Grasp → 적재 위치 회전 | 허리를 유지하며 Post Grasp 목표로 궤적 송신 → 송신 완료 즉시 waist yaw −1.266 rad → 허리 실측 도착 확인 | 자동 TOW → 내려놓기·파지 해제 |
| ③ Home → 정면 | 양팔 Home 도착을 실측 확인한 뒤 waist yaw 0 rad | Next로 에피소드 저장 |

처음 Home 준비가 필요하면 ③을 사용한다. 이후 ① → 사람 접근·파지 → ② → 사람 내려놓기·해제 → ③ 순서다.
②의 두 구간 사이에는 TOW 재연결이나 추가 클릭 없이 같은 writer로 순서대로 이동한다.
개별 Home/Post Grasp/적재 회전 명령은 제거되어 이전 웹 화면의 명령도 거절한다.

Home은 `l_shoulder_pitch=-1.1158707199`, `r_shoulder_pitch=-1.0216467438` rad이다.
이전 Home에서 양쪽 shoulder pitch만 추가로 40° 올린 값으로, Viser pre grasp 기준 총 70°다.
나머지 팔 12축은 그대로이며, ③ Home → 정면 복귀에 이 목표를 사용한다.
Post Grasp는 `/home/rcv/workspace/igris_operator_20261007/config/post_grasp_pose.json`의
원본 positions를 그대로 사용한다. 손끝 접촉/27 cm 박스용 보정은 제거했다.
원본 SHA-256은 `029e86c3a19f111445c1233113315e9fb5b48cc6945429e20e80eca94562ee24`이며,
자세 원본과 해시는 `examples/igris/record_poses.json`에 기록되어 있다.
Viser의 원본 파일과 기존 Init Pose는 수정하지 않는다.

목표 q는 고정하지만 **경로는 매번 현재 실측 q에서 online trajectory로 만든다**.
①은 Home 팔 자세에서만 허리 회전을 허용한다(현재 허용 오차 0.2 rad).
waist roll/pitch·다리·목 목표는 유지한다. 관절/coupled/미분 제한,
외부 writer 배제, freshness, READY 게인 전환, 실측 도착 검사를 재사용한다.
②와 ③은 두 구간 모두 송신 전에 검증한다. ③은 팔 실측 도착 실패 시 허리 회전으로 넘어가지 않는다.
②의 Post Grasp는 Viser와 같이 궤적 송신 완료로 다음 구간에 진입한다.
박스 접촉으로 팔이 목표 q에 도달하지 못해도 파지 목표 q를 계속 유지하면서 허리를 회전한다.
회전 완료는 허리 3축만 기존 0.2 rad / 0.25초 기준으로 판정하며, 5초 초과 시 중단한다.
이 완료 판정은 파지 성공이나 접촉력을 검증하지 않는다. Home·Pre Pick·Init Pose·ACT 복귀의
실측 도착 검사와 기존 위치·궤적·telemetry·writer 검사는 유지한다.
Post Grasp 파일의 게인은 복사하지 않고 기존 Record Studio READY 게인을 유지한다.
시도별 q, 구간, 송신 결과는 `outputs/recordings/_pose_moves/<시각>/`에 남는다.

## Viser / TOW 전환 — 같은 Core 송신기 유지

기존 취득을 마친 뒤 업데이트한 Viser와 Record Studio를 한 번 재시작한다.
Viser에서 LowCmd/TOW3를 **한 번 연결**하고 연결된 Viser 세션은 하나만 유지한다.
그 뒤 세 모션 버튼과 기존 Init Pose는 같은 Viser worker / Core Motion / LowCmd 송신기를 사용한다.
Record Studio는 목표 자세와 순서를 로컬 mailbox로 전달하며 별도 DDS writer를 만들지 않는다.

1. 버튼을 누르면 TOW 목표 반영을 일시정지하고, 기존 worker가 허리·양팔 실측을 읽는다.
2. 모든 구간의 관절/PJS 한계와 궤적을 검사한 뒤 실측 시작 q로 기준을 맞춘다.
   기존 READY 게인 전환(0.5초)과 7차 rest-to-rest 궤적을 사용한다.
   궤적은 현재 자세에서 생성하며 기존 속도/가속도/jerk 상한과 Core 속도 상한을 함께 지킨다.
   송신이 지연돼도 샘플을 건너뛰어 따라잡지 않는다.
3. ① Pre Pick은 Home 팔 자세를 확인하고 허리만 회전한다.
   ②는 Post Grasp 팔 궤적 완료 즉시 적재 위치 회전을 시작하며 허리 도착만 확인한다.
   ③은 Home 실측 도착을 확인한 뒤 정면으로 회전한다.
4. ①/②는 모션 완료 **0.2초 이후**, 최신 TOW 입력(0.5초 이내)이 있으면 C 없이 활성화한다.
   마지막 송신 q를 유지한 채 기존 추종 게인을 복원한다. Post Grasp 팔 명령과 완료된
   허리 yaw를 시작점으로 사용하며 실측 q로 재설정하지 않는다.
   첫 planning tick부터 최신 TOW 목표를 반영하며, 활성화 순간의 목표에 도착할 때까지 기다리지 않는다.
   처음 0.8초는 어깨 보간 OFF여도 감쇠·가속도 완화를 적용하고 이후에는 기존 ON/OFF 설정을 따른다.
   이 0.8초는 입력 대기가 아니다. Core에는 10ms 명령 두 개를 송신하며 어깨/팔꿈치/손목 속도 상한은
   각각 0.6/0.8/1.0 rad/s다. 입력 오류·정지 복구 및 READY의 기존 보간과 검사는 유지한다.
   TOW 허리 yaw 절대값은 적용하지 않고 기존 joystick yaw 조작을 유지한다.
   ③과 기존 Init Pose는 연결을 유지한 **WAIT_TOW3_ENABLE**에서 C를 기다린다.

성공한 전환에는 송신기 종료/재생성과 3초 writer 정숙 + 2초 WALK_LOW 재연결 대기가 없다.
최초 Viser 연결과 오류 후 명시적 재연결은 기존 초기화 검사를 수행한다.
0.2초는 자동 활성화 요청의 최소 지연이며, 게인 전환/보간과 실제 모터 반응 시간은 별도다.

전환 중 C와 이전 GUI 조작은 버린다. 자동 활성화 뒤 오른쪽 C를 새로 누르면 일시정지한다.
③→① 연속 실행에는 중간 C 입력이 필요 없다. 구버전 Viser는 이동 요청 전에 거절하며
기존 별도 writer 방식으로 자동 우회하지 않는다.

**자동 이동과 사람 조작은 모두 같은 에피소드에 기록한다.** 전환 중 녹화를 종료하거나
Next를 누르지 않는다. LowCmd 파일 잠금은 기존 Core 세션이 계속 소유한다.
별도 정책/마스터암 writer는 자동 종료하지 않으며 다른 writer가 관측되면 중단한다.
Core의 mode/Torque/E-stop/관절/속도 검사는 유지한다. 모션 실행에는 기존 Record Studio
LowState 0.15초, RobotState/status 2초 freshness 기준도 적용한다.
기본 Core 설정은 관절/PJS 한계 검사이며 환경과 박스의 충돌 검증 결과는 아니다.

동작 중단, planning/도착 실패, client heartbeat 단절 시 sender를 중단하고 자동 TOW 재개를 막는다.
최신 TOW 입력이 없으면 연결된 자세 유지 상태로 기다리다가 30초 후 중단한다.
오류를 해결한 뒤 Viser에서 다시 연결한다. 녹화 루프 자체는 모션과 독립적으로 유지된다.

같은 호스트의 비공개 mailbox와 단일 client lock을 사용한다.
기본 경로는 `igris_operator_20261007/artifacts/operator_events/record_handoff/`이며
다른 Viser 로그 경로를 쓰면 `--tow-handoff-root`로 맞춘다.

- Record Studio: `outputs/recordings/_tow_handoffs/<lease>.json`에 요청/확인 시각과 worker 결과를 저장한다.
- Viser: 해당 세션의 `record_motions/<id>/request.json`, `result.json`에 실측 시작 q, 목표,
  구간별 시작/완료, 첫 송신 반환 시각과 성공한 Core 송신 수를 저장한다.
- `tow3_enable_origin.jsonl`에 마지막 명령/실측/적용 시작 q와 활성화 당시 TOW 입력을 기록한다.
  기본 경로는 `live_target_entry=true`, `entry_target_q=null`이다. `tow3_source_q`는 진단용 입력이며 고정 전환 목표가 아니다.
- `enabled`는 TOW 활성화 요청 전달 확인이며 실제 로봇 추종 완료 판정은 아니다.

Viser는 문서 상단의 공식 명령을 사용한다. offset/평행 실험 플래그를 해제한 최신 목표 추종 버전이다.

로봇·센서 연결 없이 웹 배치만 확인하려면 아래 읽기 전용 모드를 사용한다.
이 모드는 취득/실기 명령을 서버에서도 거절한다. 과거 영상은 웹에서 제공하지 않는다.

```bash
uv run --no-sync python examples/igris/run_record_web.py --preview-only \
  --web-host 127.0.0.1 --web-port 8130
```

## 기존 Init Pose

**Init Pose**는 실제 로봇을 움직인다. 최초 취득 전 또는 에피소드 사이 준비 상태에서만 사용한다.
기록 중에는 Next로 저장하거나 Reset으로 폐기한 후 사용한다. 복귀 움직임은 데이터에 기록하지 않는다.

기본 `--init-config=examples/igris/act_inference_1kg40.yaml`의
`pregrasp_pose=examples/igris/init_pose_8125.json`을 그대로 사용한다.
자세를 다른 파일로 교체하거나 새 좌표를 만들지 않는다. 현재 이름은
`1kg40 episode 5 / frame 0 (waist + arms)`이며 허리 3축·양팔 14축이다.
기본 웹 실행에서는 이 목표를 Viser에 전달하여 같은 Core 송신기에서 이동한다.
정책 모델/GPU는 로드하지 않는다. 기존 READY 게인, 관절·PJS 한계와 궤적 미분 제한을 적용한다.
실측 도착을 확인한 뒤 연결된 WAIT_TOW3_ENABLE 상태로 복귀한다.

별도 마스터암/정책 writer를 함께 실행하지 않는다. 웹은 모드 전환·Torque ON·서비스 재시작을
하지 않는다. `취득 종료`/Ctrl+C는 복귀도 중단하지만 비상정지나 Torque OFF가 아니다.
복귀 결과도 위 Viser `record_motions/<id>/result.json`과 Record Studio 인계 로그에 남긴다.
`hardware_executed`는 명령 시도를 뜻하며 성공 송신 수와 도착 판정은 별도로 확인한다.

Viser 연계 없이 `InitPose`를 직접 구성하는 내부 호출만 기존 `PreGraspReset` / `DirectDDS`
경로와 3초 writer 검사를 유지한다. 기본 웹에서 이 경로로 자동 우회하지 않는다.

기본 bind는 기존 policy_web처럼 `0.0.0.0`이며 신뢰하는 LAN/Tailscale에서 사용한다.
다른 Origin, 임의 DNS Host, 토큰 없는 POST는 거절한다. 별도 사용자 로그인은 없다.
로컬만 허용하려면 `--web-host 127.0.0.1`을 지정한다.

## 오프라인 검증

```bash
uv run --no-sync python tests/robots/test_igris_record_handoff.py
uv run --no-sync python tests/robots/test_igris_record_web.py
uv run --no-sync python tests/cameras/test_camera_only_record.py
uv run --no-sync python tests/robots/test_igris_act_pregrasp.py
```

웹 검증은 실제 HTTP와 합성 입력, 실제 MP4/Parquet 저장 및 LeRobot 재로딩을 사용한다.
기존 단독 경로는 모의 DDS로, Viser 경로는 실제 Core와 모의 피드백 및 두 프로세스 IPC로 검증한다. 실제 센서 수신과 실기 이동 검증은 별도다.

## 누적 데이터셋 학습

센서 4조건, 고정 세션 분할, GPU별 큐와 평가 기준은 [Scenario A 학습 운영안](BOX_PALLETIZING_SCENARIO_A.md)을 따른다.
학습에는 변하는 `main` 대신 Hub 저장 완료 화면의 정확한 커밋 SHA를 지정한다.
