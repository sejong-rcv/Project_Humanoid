# IGRIS Object-Centric QP

TOW3 양손 입력을 object-centric QP로 변환하고 IGRIS-C에 전달하는 조합
프로젝트입니다. 기능 구현을 복제하지 않고 다음 Git submodule의 공개 API를
연결합니다.

## 가장 빠른 실행: 같은 망 실기 GUI

다른 PC에서도 조작 콘솔을 열려면 Viser를 모든 네트워크 인터페이스에 바인딩한다.
아래는 **8126 포트**로 여는 실기 호이스트 콘솔 예시다. 서버 시작만으로는 로봇
명령을 보내지 않으며, 실기 명령은 GUI의 명시적 버튼에서만 arm 된다.

```bash
uv run python -m igris_object_qp.operator_gui \
  --config config/operator_8125.json \
  --ready artifacts/ready_sequences/merged/ready_both_20260923_033813_9160754e_operator_ready.json \
  --allow-real-hold \
  --host 0.0.0.0 \
  --port 8126
```

같은 LAN의 PC에서는 `http://<이 PC의 LAN IP>:8126`으로 접속한다. 예를 들어
현재 유선 LAN IP가 `192.168.50.7`이면 `http://192.168.50.7:8126`이다.
`0.0.0.0`은 **서버 바인딩 주소**이므로 브라우저 접속 주소로 사용하지 않는다.
이 콘솔에는 별도 인증이 없으므로, 신뢰된 내부망에서만 사용한다.

**클릭 기반 보행 실험:** 위 명령에 `--allow-walk-steps`를 추가하면
`🚶 한 걸음` 탭에서 명시적으로 보행 입력을 켤 수 있습니다. 이동·착지 추정까지
`cmd_vel`을 20 Hz로 보내고 zero 구간 뒤 다음 클릭을 처리합니다.
서버 시작은 명령을 보내지 않으며 기존 팔 제어와 별개입니다.
[실행 조건·버튼·FK 한계·실험 로그](docs/walk-steps.md)를 먼저 확인하세요.

- `modules/igris_teleop`: TOW3 `MasterArmState` CycloneDDS subscriber
- `modules/igris_pyroki`: object command, contact capture, live QP
- `modules/igris_core`: Robot/Motion lifecycle, interpolation and safety
- `modules/rcv_hand`: optional remote hand owner

의존 방향은 한쪽입니다.

```text
igris_teleop ─┐
igris_pyroki ─┼─> igris_object_qp ─> igris_core
rcv_hand ─────┘
```

각 submodule은 서로를 다시 import하지 않습니다. 이 저장소만 네 모듈을 함께
import합니다.

## Setup

```bash
UV_CACHE_DIR=/tmp/igris-object-qp-uv-cache uv sync --locked --extra gui --extra dev --extra dds
```

Python 3.13 (`.python-version`)과 `uv.lock`을 사용합니다.
이 Project_Humanoid 게시본의 네 의존 모듈은 `modules/`에 일반 소스로 포함되어 있습니다.
통합 취득 실행은 [COLLECTION_PIPELINE.md](../COLLECTION_PIPELINE.md)를 따릅니다.

## Command-free check

다음 명령은 DDS participant, robot backend, hand transport를 열지 않습니다.

```bash
uv run igris-object-qp --check
```

## Control contract

- Left A (buttons[2]): TOW3 waist-IMU reset input; it is not the app start/pause toggle.
- Left B rising edge (buttons[1]): arm-only HOLD. 허리 조이스틱은 별도로 사용할 수 있습니다. HOLD 해제는 기존 전환 보간을 사용합니다.
- Left C rising edge (buttons[0]): 양팔만 저장된 READY 자세로 복귀합니다.
- Right A (buttons[6]): unassigned in the real operator flow; it does not enter Object-QP.
- Right B rising edge (buttons[5]): selects TOW3 tracking; the real worker is TOW3-only.
- Right C rising edge (buttons[4]): app tracking start/pause/resume.
- Left joystick horizontal (`axes[0]`): waist yaw, at most `0.4 rad/s`.
- Right joystick horizontal (`axes[3]`): affects only standalone QP preview; it is not a real TOW3 command.
- Vertical axes (`axes[1]`, `axes[4]`) and lower analog buttons (`axes[2]`, `axes[5]`) do not control waist or width.
- The real TOW3/READY worker does not create or switch to Object-QP. QP
  handover remains in the standalone preview/offline-analysis path only.

`CoreMotionBridge` sends only waist yaw and fourteen arm joints through the public
`Motion.servo()` API. It does not publish LowCmd directly. `rcv_hand` construction
does not activate torque or send a pose; the caller must explicitly own that lifecycle.

## 통합 실기 조작 콘솔

반복 녹화는 `uv run python scripts/ready_pipeline.py`로 시작합니다.
왼팔 → 오른팔 녹화 → Viser 정렬 → 저장·전처리를 이어서 수행하며,
`--session <세션폴더>`로 중단한 작업을 재개합니다. 실기 재생은 자동 실행하지 않습니다.

양팔 READY는 [연속 녹화 → 시간축 정렬 → 실기 GUI용 변환](docs/ready-sequence.md)
순서로 준비합니다. 합친 파일은 `uv run python scripts/convert_ready_sequence.py <합친파일.json>`
한 번으로 관절/PJS 보정, 빠른 구간의 1 rad/s 한도 시간 보정(목표 0.95 rad/s),
READY·GoTOHome 오프라인 검사를 수행할 수 있습니다. 원본은 보존합니다.
정렬 GUI의 **합쳐 저장 + READY 변환** 버튼도 같은 코드를 사용합니다.

기본 프리뷰와 서버 시작은 명령을 보내지 않습니다. `--allow-real-hold`는 통합
콘솔의 명시적 버튼만 실기 동작으로 arm 합니다. 실행 자체로 초기화, Torque ON,
HOME, LOW 또는 관절 목표를 보내지 않습니다.

```bash
uv run python -m igris_object_qp.operator_gui \
  --config config/operator_8125.json \
  --allow-real-hold
```

로컬에서만 열 경우 `--host 127.0.0.1`(기본값)을 사용한다. Open
`http://127.0.0.1:<port>`, then click `상태 연결 (읽기 전용)`. 현장 작업자는
물리 E-stop과 작업 공간을 확인합니다. 이 GUI의 `Joint Hold`는 명시적인 제조사
전신 Hold 요청이지 물리 E-stop이 아닙니다.

이 체크아웃의 preview와 실기 profile은
`config/preview_tow3_ig17.xml`, pinned to local USB Ethernet
`enx9c69d390ae51` (`192.168.50.7`) with discovery peers `192.168.50.247`
(robot Ethernet) and `192.168.50.8` (TOW3 Ethernet). TOW3 Wi-Fi
`192.168.50.9` is not configured as an active peer. Both real profiles use
`ws://192.168.50.247:18765`를 사용합니다. `eth0`은 TOW3 원격 인터페이스이며
이 PC의 NIC 이름과 다릅니다. XML 변경은 새 DDS participant부터 적용됩니다.

### Hoist

`초기화 + Torque ON + HOME`은 HOME만 준비하며 LOW를 자동으로 켜지 않습니다.
`LowCmd`는 LOW의 현재 자세에서 TOW3 인계를 기다리고, `READY 이동 (선택)`만
저장된 READY 경로를 사용합니다. 장애물 확인은 각 움직임 전 현장 작업자가 수행합니다.

### WALK_LOW

`Walk Standby — preset 이동`을 먼저 완료하고, 그 뒤에만 **바닥 확인**을 한 뒤
`Walk LowCmd`를 누릅니다. 이 버튼은 WALK STANDBY에서 제조사 `walk` 전환을
명시적으로 요청합니다. 기존 WALK_LOW에서도 `TOW3 연결`을 사용할 수 있습니다.
제조사 내부 보행 정책의 외부 LowCmd frame 수신을 요구하지 않으며,
양팔·허리 yaw 목표를 호이스트와 같은 방식으로 보냅니다. 하지는 제조사 정책이
처리합니다. 연결은 현재 자세에서 대기하며 READY를 자동 실행하지 않습니다.

허리 **roll/pitch를 저장된 HOME 값으로 고정하지 않습니다**. 해당 기준 파일의 유무나
현재 허리 자세와의 차이로 팔 연결을 막지 않으며, 기존 yaw 조이스틱 제어는 유지합니다.
Operator에서는 연결 시 roll/pitch 목표를 유지하고 TOW3 roll/pitch를 추종하지 않습니다.
허리에서는 yaw만 조이스틱으로 누적하며, 두 10 ms 송신 샘플의 추가 보간도 yaw만 적용합니다.
실기 목표 생성기의 yaw 상한은 `min(0.4, velocity / 1.875)`이며 기본 velocity=0.5에서 약 0.267 rad/s입니다.
Core 내부 보간과 검증은 유지합니다. Arm Hold 중에는 허리를 조작할 수 있고, 입력 단절·일시정지 및
READY 궤적 재생 중에는 허리 목표를 유지합니다. Core의 기존 제한은 유지합니다.
이 경로는 오프라인 명령 구성 테스트로 검증했으며 실제 TOW3 허리 좌표의 부호·범위와
PJS 기구의 물리적 연속성은 실기 검증이 필요합니다.
이는 제조사의 HOME 완료/LOW 진입 조건과 별개입니다. 기존 HOME 기록과 명시적 opt-in
API는 보존하지만 operator 연결에서는 적용하지 않습니다.
[HOME 허리 기준의 적용 범위 및 모터 토크 참조값](docs/home-waist-reference.md)을 참고하세요.

양손 손목의 추가 부하를 억제하는 [TOW3 부하 필터](docs/tow-load-governor.md)는
통합 GUI에서는 **기본 ON**입니다 (억제 시작 4.8 / 차단 5.6 / 복원 4.0 N·m).
상승 예측은 기본 OFF이며, standalone CLI는 별도 opt-in입니다.
양손 PJS 연동과 양팔 공통 감속을 사용하며, QP/gain은 변경하지 않습니다.
이 임계값은 실제 토크 상한을 보장하지 않습니다.
GUI의 `⚙️ 고급 → TOW3 양손 부하 필터`에서 사용 여부와 임계값을 입력하고
`다음 세션 설정 적용`을 누릅니다. 실행 중에는 설정이 잠기며 다음 제어 세션부터
적용됩니다. 양손 추정 모터 토크·허용률·억제 이유와 worker의 실제 적용값을 표시합니다.

Hoist 오류는 fresh telemetry가 남아 있을 때 양팔 안전 HOLD를 시도하고, 불가능하면
우리 publisher를 해제합니다. WALK_LOW 오류/종료는 overlay publisher만 해제합니다.
자동 전신 Joint Hold/STOP은 보내지 않습니다. 수동 `Joint Hold`만 전신에 개입합니다.

자세한 상태 전이와 제한은 [operator GUI 문서](docs/operator-gui.md)를 따릅니다.
오프라인 테스트는 코드 계약만 검증하며 DDS 수신, 현재 작업장, 물리 안전을 보증하지 않습니다.

### 8125 재현에 포함된 설정

`config/operator_8125.json`의 경로는 config 파일 기준으로 해석합니다. 포트 등
개별 CLI 옵션으로 덮어쓸 수 있습니다. 실기 권한은 config에 넣지 않고
`--allow-real-hold`를 명시해야 합니다. 이 플래그의 통합 콘솔은 LOW와 WALK_LOW를
구분하여 연결합니다. 이름과 달리 호이스트 상태만 가정하여 자동 움직이지 않습니다.

- 기본 READY: `skills/ready_20260923.json` (2,330개 샘플, 12.810447초).
  기존 `ready_both_20260923_183050_522a61a5_operator_ready.json`의 동일한 사본이며
  원본 해시는 옆의 `.provenance.json`에 기록합니다. `skills/ready_8125.json`은 이전 녹화로 보존합니다.
- **Init Pose**: 최초 정방향 READY 재생, 작업 중에는 현재 양팔에서 마지막 READY 자세로만 복귀.
  **Ready → Home**은 기존 GoTOHome 역재생이며 제조사 HOME 명령과 다릅니다.
  10ms 재샘플, 지연 시 시간 연장 및 전용 TOW3 PD는 유지합니다.
- GUI와 프로파일, 입력 보정 코드, `uv.lock`, 네 서브모듈 commit을 함께 보존합니다.
  기본 READY도 Git에 포함하므로 별도 `artifacts/` 복사가 필요하지 않습니다.
  다른 녹화는 `--ready`로 지정합니다. 기존 로그나 개인 PC의 `outputs/`는 필요하지 않습니다.
- 새 실행은 DISABLED/명령 미연결로 시작합니다. 실시간 Torque·LOW·HOLD·통신 연결
  상태를 자동 복원하지 않습니다. 기존 서버가 떠 있으면 같은 포트를 중복 실행하지 마세요.

현재 두 프로파일의 양팔 PD는 같지 않습니다. 기존 실험 설정을 보존합니다.
WALK_LOW는 어깨 `150/5`, 팔꿈치 왼쪽 `100/5`·오른쪽 `100/3`, 손목 `20/3` (KP/KD)입니다.
HOIST는 어깨·팔꿈치 `150/5`, 손목 yaw/roll `90/3`, pitch `100/3`입니다.
READY 전용 PD는 두 모드 모두 별도 적용하며, 이번 정리에서 게인 값은 변경하지 않았습니다.

### 핸드 웹서버 — 반드시 서브모듈 사용

로봇 PC `Igris-c`에서 부팅 시 자동 실행하도록 설정했습니다.
브라우저에서 `http://192.168.50.247:8765`로 접속합니다 (`0.0.0.0:8765` bind).
`igris-hand-web.service`는 사용자 서비스이며, 기존 system 서비스인
`igris-handd.service`의 Unix socket에 연결합니다. 장치 소유는 handd 하나로 유지합니다.

```bash
ssh Igris-c 'systemctl --user status igris-hand-web.service --no-pager'
ssh Igris-c 'systemctl --user restart igris-hand-web.service'
```

조작 PC에서 기존 SSH 방식으로 실행하려면 **이 저장소 루트**에서:

```bash
uv run python -m rcv_hand.web --config config/hand_web.json
```

`http://127.0.0.1:8765`로 접속합니다. `rcv_hand`는 `uv`의 editable source인
`modules/rcv_hand`에서 import합니다. 별도 `IGRIS-C/rcv_hand` 체크아웃을 사용하지 않습니다.
웹서버 시작은 SSH 연결·Torque ON·초기 자세 이동을 하지 않습니다. 웹의 연결 버튼은
로봇 PC에서 실행 중인 `/tmp/igris-hand.sock` daemon에 접속합니다. serial bus를
중복으로 열거나 새 daemon을 자동 시작하지 않습니다.

설치 위치 확인(하드웨어 접근 없음):

```bash
uv run python -c 'import rcv_hand; print(rcv_hand.__file__)'
```

`저장된 자세 불러오기 (Torque ON)`은 로봇의
`/home/igrisc/.config/rcv_hand/default_pose.json`을 읽고, Torque ON/readback 확인 후
목표를 보냅니다. 현재 로봇에서 읽은 파일을 `config/hand_default_pose.json`에
백업했습니다. 이 로컬 파일은 서버 시작 시 자동 업로드/적용하지 않습니다.
복원·새 로봇 설치 절차와 주의 사항은 [핸드 설정](docs/hand-setup.md)을 참고하세요.

### 재현 검증 (2026-09-23)

미추적 파일 없는 새 clone + 고정 submodule + 새 uv 환경에서 설치와 오프라인 GUI
기동을 확인했습니다. 본 저장소 405 passed / 3 skipped, 핸드 61 passed / 1 skipped,
Core Robot/gain 관련 68 passed입니다. 핸드 config API는 해당 host/socket과 미연결
상태를 확인했습니다. DDS 실수신·실기 제어·로봇 daemon 재배포는 이 검증에 포함하지
않으며, 기존 8125/8765 서버와 로봇 서비스를 재시작하지 않았습니다.

## 실측 READY 동작 녹화 / 오프라인 재생

손으로 움직인 좌·우 팔을 별도 시퀀스로 저장하려면
[실측 READY 연속 녹화 안내](docs/ready-sequence.md)를 참고하세요.
`scripts/capture_ready_sequence.py --side left`는 연속 녹화이고,
`scripts/capture_ready_pose.py`는 단일 자세 저장입니다.
둘 모두 로봇 명령을 보내지 않습니다.

## Optional palm +Z roll leveling (offline verified)

Read-only live preview with virtual palm Z leveling (no robot commands):

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m igris_object_qp.live_preview --dds-xml config/preview_tow3_ig17.xml --igris-imu --rate-hz 100 --port 8120
```

Subscribes to TOW3 IG18 at peer 192.168.50.8 and IG17 LowState at peer
192.168.50.247. No Robot/Motion/backend/service client/DataWriter is constructed.
Uses the explicit legacy torso IMU mount assumption; this is not physical
calibration verification. Missing/stale IMU holds the leveling QP.
Start paused; Right C enables/pauses/resumes. In this standalone preview, Right A
or the on-screen `Object-QP preview only` control enters preview QP; Right B returns
to TOW3. The separate integrated operator panel leaves physical Right A unassigned.
Left B toggles arm-only HOLD. Preview checks five samples of each small waist
yaw step against the existing sphere model before accepting it; this is not
continuous-path or hardware collision certification. Torque display remains live
in both pause modes. No emergency-stop semantics are implied by these buttons.
100 Hz is the requested loop rate, not a measured end-to-end performance claim.
Yellow virtual Z is orthogonal to box Z; actual physical Z remains separate.

The existing `[arm qdot, widthdot, object twist]` QP can enable a scalar soft
task that levels the common physical palm +Z by rolling about the grasp axis.
It does not level the grasp normal. See [frame contract and verification](docs/palm-horizontal.md).
The existing preview has no IGRIS LowState receiver, so it does **not** assume
an upright robot or enable leveling from TOW3 IMU data.

```python
from igris_pyroki.object_live import LiveObjectController
from igris_pyroki.palm_horizontal import PalmHorizontalConfig
from igris_object_qp.controller import ObjectTeleopController
from igris_object_qp.gravity import IgrisGravityAdapter, LEGACY_TORSO_IMU_WXYZ

qp = LiveObjectController(horizontal_config=PalmHorizontalConfig())
controller = ObjectTeleopController(
    qp, gravity_adapter=IgrisGravityAdapter(LEGACY_TORSO_IMU_WXYZ)
)
# In an already-owned update loop, supply a fresh robot.status() snapshot
# (or recorded equivalent) alongside the existing adapted TOW3 command:
# state = controller.update(adapted, now=now, dt=dt, igris_snapshot=snapshot)
# state.qp_state["horizontal"]        # QP internal FK
# state.qp_state["output_horizontal"] # final transition-blended target FK
```

Command-free CPU A/B evidence (output directory must be new):

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 uv run python examples/verify_palm_horizontal.py --output outputs/horizontal
```

Replay those traces side by side in Viser (no DDS or robot connection):

```bash
JAX_PLATFORMS=cpu uv run python examples/preview_palm_horizontal.py --data outputs/horizontal --port 8119
```

Blue is the existing QP; green adds palm +Z roll leveling. `Start / replay`, `Final pose`,
and the frame slider select the same time in both traces. The display rotates
both model roots so recorded gravity is vertical; small grids show horizontal.
