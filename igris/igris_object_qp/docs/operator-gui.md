# IGRIS-C hoist operator console

클릭 기반 `cmd_vel` 보행 입력은 별도 **🚶 한 걸음** 탭입니다.
기존 통합 콘솔 명령에 `--allow-walk-steps`를 추가하고 명시적으로 켜야 동작합니다.
팔 TOW3/Arm Hold와 독립이며 자동 HOME/READY/Joint Hold를 요청하지 않습니다.
[보행 버튼 실행·설정·로그](walk-steps.md)를 참고하세요.

세 실행 모드가 있습니다.

- 기본 모드: 상태 조회·Viser 프리뷰만 수행하며 로봇 명령을 보내지 않습니다.
- `--allow-real-hold`: 명시적으로 누른 hoist 시험 버튼에 한해서만 `igris_core`
  `Motion` 명령을 보냅니다. 서버 시작이나 `Connect monitor` 자체는 명령을 보내지
  않습니다.
- `--allow-real-walk-low`: 별도 WALK_LOW 전용 패널입니다. 현재 권장 8125는
  `--allow-real-hold` 통합 콘솔이며 LOW/WALK_LOW에서 양팔·허리 yaw를 연결합니다.
  제조사 내부 정책의 외부 LowCmd를 받아야 한다는 조건은 없습니다.

모든 실기 버튼은 물리 E-stop을 대체하지 않습니다. hoist 고정, E-stop 접근성, 작업
공간 정리는 현장 작업자가 확인합니다.

두 실기 프로파일의 수신 공백 기준은 LowState 0.25초, DDS RobotState 2초,
WebSocket status 2초입니다. RobotState는 모드·환경 정보이며 관절 피드백과
별도로 검사합니다. 2초 허용은 오래된 모드 정보를 그만큼 유지할 수 있다는 뜻입니다.
설정 변경은 GUI 및 수신/제어 worker를 다시 시작해야 적용됩니다.

HOIST·WALK_LOW 실기 TOW3/READY 세션은 `tracking_error_gate=False`로 실행합니다.
하중으로 목표 관절각과 실측 관절각 사이에 0.15 rad 이상의 오차가 생겨도
추종오차만으로 FAULT를 발생시키지 않습니다. 오차는 Core motion trace에 계속
기록됩니다. 이 경로에서는 큰 추종오차로 인한 걸림도 자동 중단하지 않습니다.
또한 이 두 세션은 `sender_gap_gate=False`로 실행하여 송신 간격이 100 ms를
넘어도 그 이유만으로 FAULT 종료하지 않습니다. Core의 다른 사용처는 기본적으로
100 ms 중단 검사를 유지합니다. 지연은 motion trace의 `sender_gap_s`,
`sender_gap_exceeded`, `sender_wait_s`, `sender_deadline_late_s`에 기록됩니다.
이 변경은 실제 송신 공백을 없애거나 제조사 watchdog을 해제하지 않습니다.
PD 게인, 관절 범위, 적용 중인 충돌 검사와 telemetry 검사는 그대로입니다.

## 오프라인 화면 확인

### 호이스트 오류 정책

호이스트 motion의 추종오차·비명령 관절 drift·송신 간격 초과는 기록용입니다.
LowState 250ms 초과는 경고이고, 2초 초과 완전 단절은 송신 종료 대상입니다.
RobotState/status의 기존 2초 기준 및 NaN/형식 오류·관절/PJS 제한·제어권 검사는 유지합니다.
복구 가능한 경계 투영은 해당 구간만 제한하고 다음 입력을 받을 수 있습니다.
통합 hoist console은 fresh LOW telemetry가 남아 있으면 자동 오류에서
`ARM_SAFETY_HOLD`를 시도합니다. 이 hold는 양팔만 대상으로 하며 자동 Joint Hold
서비스는 호출하지 않습니다. telemetry/mode가 유효하지 않으면 우리 publisher만
해제합니다. WALK_LOW는 외부 policy에 overlay를 반환하거나 publisher만 해제합니다.
송신 종료 후 제조사 watchdog의 실물 동작은 별도 검증 대상이며, 이 변경은
제조사 쪽 정지·모드 전환이 발생하지 않는다는 보장이 아닙니다.

통합 operator console은 `🎮 조작` / `🚶 한 걸음` / `📊 모니터링` / `⚙️ 고급` 탭으로 나뉩니다.
초기 준비, READY/Walk Standby/LowCmd, TOW3 연결, Arm Hold, Joint Hold와 제어 종료는
조작 탭에 있습니다. 관절값·명령과 실측 차이·추정 토크·TOW3 원본 입력은 모니터링 탭,
시험·수신 진단·부하 필터·상지 telemetry 녹화는 고급 탭에 있습니다.
클릭 보행 설정과 사용 경계는 [한 걸음 문서](walk-steps.md)를 참고하세요.

### 고정 TOW3 어깨 입력 매핑

ARM HOLD 중 GUI에서 값을 편집하는 동적 팔 오프셋 보정은 미사용으로 제거했습니다.
반면 `tow3_calibration.py`의 pitch/roll 매핑은 매 TOW3 입력에 적용되는 활성 변환이므로
운영 동작 보존을 위해 유지합니다.

2026-09-21 사용자 승인 기준으로 양수 입력만 선형 확대합니다. 양쪽
`+0.170 rad` (약 `9.74°`)를 각각 로봇 목표 `+55°`에 대응시키며,
`+55°`에서 포화시킵니다. 기존 Core 상한 `1.047 rad`보다 작은 값입니다.
계수는 양쪽 모두 약 `5.6467`입니다. 입력이 기준 최대값을 넘어도
출력 상한을 더 늘리지 않습니다. 이 기준은 사용자가 지정한 입력 최대값이며
TOW3의 기계적 최대각이나 모든 사용자의 최대각을 의미하지 않습니다.

Pitch의 0°와 음수 구간은 그대로입니다.

Roll은 TOW3 0° (팔을 가장 덜 벌린 자세)를 왼쪽 `+1°`, 오른쪽 `−1°`에
대응시킵니다. 바깥쪽 입력 크기 `r`을 기존 최대 크기 `R=3.140 rad`
(약 `179.909°`)까지 `1° + (R − 1°) × r/R`로 선형 보간하고, 오른쪽은
부호를 반대로 적용합니다. 입력이 안쪽으로 0°를 넘으면 시작각 ±1°로,
바깥쪽 최대를 넘으면 기존 상한 ±3.140 rad로 제한합니다. 대기 로그의
관측 최대 roll을 새로운 최대각으로 사용하지 않습니다.

Pitch/roll 외 관절 및 저장된 HOME/READY 경로는 그대로입니다.
통합 GUI의 TOW3·QP·SIM·REAL 경로와 별도 live preview adapter에서 원본
입력에 한 번만 적용하며, handover/worker에서는 다시 확대하지 않습니다.
DDS 원본과 skill recorder는 수정하지 않습니다. 별도 live preview의 입력
고스트는 원본이므로 보정된 출력과 차이가 납니다. 기존 시간축 보간과
관절·충돌 검사는 유지되며, 보정은 GUI 재시작 후 적용됩니다.

### 실행

```bash
uv run python -m igris_object_qp.operator_gui \
  --config config/operator_8125.json --port 8132 --offline --mock-robot
```

http://127.0.0.1:8132 에서 `상태 연결 (읽기 전용)`을 누르면 별도 프로세스의
가상 상태가 표시됩니다. 가상 토크는 만들지 않고 N/A로 표시합니다. 이 모드에서
`--allow-real-hold`는 사용할 수 없습니다.

## Hoist 실기 실행

```bash
uv run python -m igris_object_qp.operator_gui \
  --config config/operator_8125.json \
  --allow-real-hold
```

`Connect monitor (read-only)`는 IG17 상태를 별도 프로세스로 읽습니다. TOW3도
수신하려면 `--offline`을 넣지 않습니다. 실기 버튼은 다음 조건이 동시에 만족될
때만 활성화됩니다.

현재 미리보기와 hoist/walk-low 실기 프로파일은 공통으로
`config/preview_tow3_ig17.xml`의 USB Ethernet `enx9c69d390ae51`
(`192.168.50.7`)를 사용합니다. Discovery peer는 로봇 유선 `192.168.50.247`,
TOW3 유선 `192.168.50.8`이며, status URL은 `ws://192.168.50.247:18765`입니다.
IG17 namespace는 유지하며 TOW3 Wi-Fi `192.168.50.9`는 활성 peer로 넣지 않습니다.
TOW3의 `eth0`과 이 PC의 NIC 이름은 별개이므로, 호스트 NIC가 바뀌면
`ip -br addr`로 확인한 뒤 XML의 `NetworkInterface`를 바꿉니다.
변경한 XML은 GUI/수신 프로세스를 재시작해야 적용됩니다.

1. fresh REAL telemetry
2. LOW mode, torque ON, E-stop clear
3. 다른 LOW writer 없음

`Prepare REAL: Init + Torque ON + HOME + LOW`는 HOME 이동을 포함하므로
`Hoist secured / HOME path clear` 확인 후에만 사용합니다. 이미 LOW라면
`현재 LOW에 연결 / 재개`는 이미 LOW인 상태에서 현재 실측 자세로만
시작할 수 있습니다.

LOW가 아니면 HOME preset 준비를 먼저 수행해야 하며, 연결 버튼은 비활성화됩니다.
`🔴 바디 Torque OFF`에서 로봇·물체 지지를 확인한 뒤 OFF를 요청할 수 있습니다.
현재 제어 worker 정상 종료 → 송신 정지 확인 → 제조사 Torque OFF 요청 →
실측 torque OFF 확인 순서입니다. 종료 대기 10초 또는 확인 실패 시 오류를 표시하며
강제 종료·자동 재시도는 하지 않습니다. 별도 핸드 모터 OFF는 포함하지 않습니다.
토크 해제로 팔·허리·하지 지지력을 잃을 수 있으므로 물리 E-stop과 구별하여 사용합니다.

`REAL READY → wait for TOW3 handover`는 READY 궤적 실행 후 READY 자세를 유지하며
오른쪽 C를 기다립니다. 오른쪽 C는 앱 추종 시작/일시정지/재개, 왼쪽 A는 TOW3
waist-IMU 초기화, 왼쪽 B는 팔 HOLD/해제, 왼쪽 C는 릴리즈 후 양팔 READY 복귀입니다.
오른쪽 A는 실기 경로에서 미할당이며 Object-QP로 전환하지 않습니다. 오른쪽 B는
실기에서 기본 TOW3 추종을 선택하는 동작입니다. 왼쪽 수평 스틱은 허리 yaw를 조작하고,
오른쪽 수평 스틱은 실기 QP 입력이 아닙니다. Object-QP는 별도 오프라인 분석/프리뷰에
유지됩니다. `End REAL hold / Joint Hold`는 현 자세에서 끝내며 HOME 복귀를 요청하지 않습니다.
기존 GUI 프로세스는 재시작해야 변경된 버튼 매핑이 적용됩니다.

- 녹색: 프리뷰 목표, 파란색: 관측 관절 자세. 실제 로봇이 움직였다는 의미가 아닙니다.
- 피드백/IPC가 오래되면 실제 자세를 숨기고 토크도 N/A로 표시합니다.
- 관절별 q, joint/motor tau_est, 로봇 모드, 토크 ON 여부, E-stop, 수신 age를 표시합니다.
- `PAUSE preview`는 프리뷰 정지이지 실제 비상정지가 아닙니다. 실기 TOW3 중
  오른쪽 C pause는 양팔 목표를 유지하는 제어 상태 전이이며 수동 전신 Joint Hold가 아닙니다.
  왼쪽 A는 TOW3 waist-IMU 초기화입니다.
- 상태 전이는 `artifacts/operator_events/operator_*.jsonl`에 남깁니다.
- DDS/core는 별도 프로세스입니다. 수신 프로세스가 죽어도 GUI는 종료되지 않습니다.

READY 경로와 현재 자세→READY 경로의 충돌 적합성은 실행 당시 작업장 배치에 따라
별도로 확인해야 합니다. GUI의 버튼 활성화와 오프라인 테스트는 물리 충돌 안전성을
보증하지 않습니다.

## WALK_LOW 실기 실행

현재 8125 통합 콘솔은 같은 실행 명령에서 LOW와 WALK_LOW를 구분합니다.
제조사 보행 정책은 제조사 환경에서 설정하며, 하지를 위한 외부 정책 LowCmd를
읽어 복사하지 않습니다. 양팔·허리 yaw 입력은 호이스트와 같은 명령 경로를 사용합니다.

```bash
uv run python -m igris_object_qp.operator_gui \
  --config config/operator_8125.json --allow-real-hold
```

`상태 연결 (읽기 전용)` 이후 WALK_LOW 연결에는 다음이 필요합니다.

1. fresh REAL `RobotState`/`LowState`, torque ON, E-stop clear
2. `WALK_LOW` 상태
3. 별도 실기 sender가 이 GUI에서 동작 중이지 않을 것

이미 WALK_LOW이면 `WALK_LOW TOW3 연결`로 현재 실측 양팔에서 대기하고 오른쪽 C로 추종을
시작합니다. 연결 시 HOME/READY/Torque 동작을 자동 요청하지 않습니다.
모드 준비가 필요하면 통합 콘솔에서 Walk Standby 뒤 `WALK_LOW 전환`을 누르고 확인창의
`실행`을 선택합니다. telemetry로 WALK_LOW를 확인한 뒤 TOW3 연결은 별도로 수행합니다.
중간에 일반 LOW를 넣지 않으며 READY/GoTOHome도 별도 요청입니다.

attachment 완료 뒤 물리 오른쪽 C는 TOW3 팔 제어의 시작/정지/재개, 왼쪽 A는 TOW3
waist-IMU 초기화, 왼쪽 B는 팔 HOLD입니다. 오른쪽 A는 미할당이며 실기 QP 전환을 하지
않습니다. 오른쪽 B는 기본 TOW3 추종을 선택합니다. 허리 yaw는 왼쪽 수평 조이스틱으로
조작하고, 오른쪽 수평 조이스틱은 실기에서 사용하지 않습니다. 실제 프레임은 31축 형식이며
하지 처리는 제조사 내부 정책에 맡깁니다.

`End arms overlay (no Joint Hold / STOP)`는 이 프로세스의 publisher만 종료합니다.
FAULT·수신 지연·정리 오류에서도 global Joint Hold/STOP fallback은 사용하지 않습니다.
제조사 정책 복귀 성공을 의미하지는 않습니다. 현재 패킷은 팔 전용이 아니라
31축 LowCmd 형식이며, 외부 보행 정책 프레임의 복사본이 아닙니다.
사용자가 제조사 WALK_LOW의 하지 명령 제외를 실험으로 확인했습니다.
이 코드의 오프라인 검증은 비소유 축 값 보존과 global Hold 미호출을 확인하며,
제조사 정책의 물리적 안정성을 별도로 검증한 것은 아닙니다.

### 통합 조작 콘솔 (2026-09-21)

`--operator-panel --allow-real-hold` 실행은 새 통합 콘솔을 엽니다. 기본은 호이스트이며
조작 탭에서 보행 모드를 선택할 수 있습니다. 실행 중에는 모드 변경이 잠깁니다.

- **초기 준비:** 호이스트/HOME 공간 확인 후 초기화 + Torque ON + HOME. LOW는 켜지 않습니다.
- **Ready:** 주변 장애물을 먼저 확인합니다. 호이스트는 LowCmd로, 보행은
  `Walk Standby — preset 이동`을 먼저 완료합니다. **Walk Standby 완료 뒤에만**
  바닥 확인 checkbox와 `WALK_LOW 전환` 버튼이 활성화됩니다. 장애물/바닥 지지를 확인한 뒤 버튼을 누르고,
  해당 브라우저에 표시되는 확인창에서 `취소` 또는 `실행`을 선택합니다. 보행 중간에 일반 LOW는 없습니다.
  **호이스트 LowCmd는 READY 이동 없이 현재 자세를 유지하며 TOW3 인계를 기다립니다.**
  `READY 이동 (선택)`을 별도로 누를 때만 저장된 READY로 이동합니다.
  **보행 순서는 HOME → Walk Standby → 장애물/바닥 지지 확인 → `WALK_LOW 전환` → `실행` → telemetry의 WALK_LOW 확인입니다.**
  이 전환은 제조사 보행 정책만 활성화하며 TOW3/LowCmd overlay를 시작하지 않습니다.
  WALK_LOW가 실제로 관측된 뒤 `WALK_LOW TOW3 연결`을 별도로 눌러 연결합니다.
  제조사가 완료 모드를 `HIGH_MOTION_STANDBY`로 보고하는 경우에는 현재 GUI 세션의
  `WALK_STANDBY_READY` 완료 기록도 함께 확인합니다. HOME 완료만으로는 전환할 수 없습니다.
  GUI 재시작 시 이전 완료 기록을 자동 복원하지 않으며, 새 세션에서 Walk Standby를 확인해야 합니다.
- **TOW3 연결:** 현재 자세에서 오른쪽 C 입력을 기다립니다. 기존 세션 재연결은 전환 보간을 유지하며 DDS 재시작이 아닙니다.
- **Arm Hold:** 양팔 HOLD를 켭니다. 반복 클릭해도 해제되지 않으며 TOW3 재연결로 해제합니다.
- **Joint Hold:** 로컬 송신 종료 확인 후 제조사 전신 Hold를 명시적으로 요청합니다.
  사용자가 두 모드 모두에서 허용한 기능이며 물리 E-stop이 아닙니다. 자동 오류 처리와 분리합니다.
- **제어 종료:** 확인 체크 후 로컬 송신 해제. 자동 전신 Hold/STOP은 없습니다.

시험/진단, 부하 필터와 telemetry 녹화는 고급 탭에 있으며 실기 콘솔의 프리뷰/DDS/QP 상세
패널은 표시하지 않습니다. QP/충돌 계산 자체를 제거한 것은 아닙니다.
별도 `--allow-real-walk-low` 레거시 콘솔은 기존 제조사 전환 대기 동작을 유지합니다.
새 통합 콘솔에서는 확인창의 `WALK_LOW 전환` 실행만 `walk` 전환 명령을 보내며,
`WALK_LOW TOW3 연결`은 이미 관측된 WALK_LOW에만 연결됩니다. 이 변경은 코드/오프라인 테스트만 수행하며 GUI를 재시작하지 않습니다.

### Hoist 안전 대응: 양팔 HOLD

Hoist GUI의 실기 세션은 자동 오류 처리·종료에서 제조사 전신 Joint Hold/STOP을
호출하지 않습니다. 마지막 송신 성공 프레임이 있고 fresh telemetry·LOW·torque·E-stop
조건이 유효하면 `ARM_SAFETY_HOLD`로 양팔 목표를 유지합니다. 팔 `dq`만 0으로 만들고
허리·하지·머리의 기존 q/dq/tau/kp/kd는 변경하지 않습니다. 현재 전송은 31축 프레임이므로
비소유 축의 송신 자체를 없앤다는 뜻은 아닙니다. 자동 TOW3 재개는 하지 않습니다.

통신·모드 이상 또는 송신 실패에서는 `ARM_HOLD_UNAVAILABLE`로 표시하고 publisher를
해제합니다. 마지막 송신 프레임이 없는 초기 준비 실패에서도 자세를 만들어 보내지 않습니다.
GUI의 `제어 종료 → 송신 해제 (전신 Hold 없음)`는 송신 해제입니다.
활성 TOW 세션의 GUI heartbeat 지연은 아래의 경고/HOLD 정책을 사용합니다.
송신 해제는 물리적 자세 유지 보장이 아니며 제조사 동작 취소나 비상정지가 아닙니다.
명시적으로 승인하는 HOME/LOW 준비·Torque OFF 기능은 유지합니다. Preset 취소는
완료 감시를 중단할 뿐 제조사 동작에 STOP을 보내지 않습니다.
상태 전이는 세션 폴더의 `lifecycle.jsonl`, 최종 대응은 `status.json`에 기록됩니다.

### TOW 복구 가능한 오류: 세션 유지

활성 WALK_LOW/호이스트 TOW 세션은 다음 상황에서 기존 LowCmd 송신자를 유지합니다.

- Core가 PJS/관절 목표를 보정하면 보정된 목표를 다음 명령의 기준으로 사용합니다.
  나머지 10ms 구간에는 안전 목표를 유지하므로 계획 주기가 빨라지지 않습니다.
- 현재 목표가 유효하지만 경계 밖으로 더 진행할 수 없으면 그 목표를 유지합니다.
  입력이 허용 범위로 돌아오면 다시 추종합니다. 현재 목표 자체가 유효하지 않으면 기존 오류 처리입니다.
- Record의 도착/전체 실행/입력 대기 시간 초과, heartbeat 단절, 보정 또는 사전검증 실패는
  해당 자동 동작과 예약된 후속 동작만 취소합니다. 마지막 목표에서 대기하며 새 재개 입력이 필요합니다.
  취소 IPC는 해당 요청 ID와 lease에만 적용됩니다.
- GUI 서버 heartbeat가 0.5초 이상 지연되면 일반 TOW는 INPUT_HOLD로 유지합니다.
  입력과 heartbeat가 정상화되면 기존 보간으로 복귀합니다. 자동 자세 이동 또는 gain 전환 중이었다면
  그 동작은 취소하고 재개 입력을 기다립니다. 준비/연결 단계의 기존 제한은 유지합니다.

경고는 콘솔 상태 표시와 세션 `status.json`의 `error` 필드에 나타납니다.
`재개 입력 대기`에서 TOW 추종을 켜려면 물리 오른쪽 C를 놓았다가 다시 누르거나
GUI의 `▶ TOW3 추종 시작 / 재개`를 클릭합니다. 필요한 tracking gain 복원이 먼저 수행됩니다.
취소된 자동 궤적은 이어서 실행하지 않습니다. 그 이동을 다시 하려면 해당 Record/READY
동작 버튼으로 새 요청을 보내야 합니다.
Record 세부 원인은 `record_motion_status.json` 및 `record_motions/<id>/result.json`에 남습니다.
WALK_LOW의 반복 경계 로그는 초당 최대 1회 기록하고 `boundary_count`로 누적 횟수를 표시합니다.
명시적인 제어 종료/Record abort/서버 종료, 잘못된 로봇 상태, 통신 단절, E-stop,
다른 LowCmd 송신자 및 실제 발행 실패에 대한 처리는 유지합니다.

## 사용자가 선택하는 상지 telemetry 녹화

`상지 telemetry 녹화` 폴더의 **녹화 시작 — 상태/명령** / **녹화 중지 / 저장**
버튼으로 선택합니다. GUI/TOW3/제어 세션을 켜는 것만으로 자동 녹화하지 않습니다.
독립된 읽기 전용 DDS 프로세스가 core의 비동기 기록기를 사용하며 initialize,
Torque ON/OFF, HOME, LOW 전환, motion/LowCmd 송신을 실행하지 않습니다.
녹화 중지는 녹화 프로세스만 정리하고 로봇 제어는 유지합니다.
`artifacts/operator_events/telemetry_<id>/robot_telemetry.jsonl`에 저장하며 경로와
상태·누락/오류 수를 패널에 표시합니다. 버튼 추가는 다음 GUI 시작부터 적용됩니다.

- LowState 관절 실측: `q`(pos, rad), `dq`(vel, rad/s), `tau_est`(추정 Nm),
  `status_bits`(원본 err 비트).
- LowState 모터 실측: 위 항목 및 `temperature`(°C). 관절과 모터 좌표는 별도 보존합니다.
- LowCmd: `q/dq/tau/kp/kd` → `pos*/vel*/τ*/kp/kd` 및 `kinematic_modes`.
  `τ*`는 명령 feedforward이며 총 PD 토크나 파지력 실측값이 아닙니다.
- 이 읽기 전용 녹화의 명령값은 `lowcmd_in`(관측한 DDS 명령)이며 송신하지 않으므로
  `lowcmd_out`은 생성하지 않습니다. 원본 frame_id로 다른 writer를 구분할 수 있습니다.
  DDS 수신은 모터 적용 증명이 아닙니다. CSV 도구는 기존 `lowcmd_out` 파일도 지원합니다.
- DDS 원본 전체 31축을 저장하고 양팔 14축(indices 15–28)만 CSV로 내보낼 수 있습니다.
  허리 등 나머지 축은 원본 JSONL에 유지됩니다. 손가락/별도 핸드 데몬 데이터는 미포함입니다.
- source header 시각과 host monotonic 수신/송신 시각을 따로 남깁니다. 측정과 명령을
  임의로 같은 행에 붙이거나 손목 PJS 모터 좌표와 관절 좌표를 빼지 않습니다.
- 없는 필드는 `null`/CSV 공백으로 저장하며 0으로 대체하지 않습니다. `err`는
  제조사 상태 비트 원문으로, 특정 비트의 오류 의미를 임의로 해석하지 않습니다.

기록 프로세스 내 별도 thread에서 파일로 저장하고 queue가 가득 차면 수신을 기다리게 하지
않고 누락 수를 기록합니다. 녹화 폴더 `status.json`의 `recording`에 경로/queue/오류 수가 있으며,
정상 종료 시 JSONL 마지막 `health`가 최종 기록 품질입니다. 강제 종료·디스크 오류·
queue 손실 가능성이 있으므로 파일 존재만으로 완전한 기록이라고 판단하지 마세요.
DDS 원래 수신 빈도로 저장하므로 장시간 시험은 디스크 용량에 유의하세요.
GUI heartbeat가 3초 이상 끊기면 녹화만 종료합니다. 같은 호스트의 CPU/디스크/네트워크
부하는 공유하므로 실기 제어 주기 영향은 별도로 확인해야 합니다.

```bash
# SESSION_DIR은 패널에 표시된 artifacts/operator_events/telemetry_<id>로 지정합니다.
uv run python -m igris_object_qp.upper_body_recording \
  "$SESSION_DIR/robot_telemetry.jsonl" --csv "$SESSION_DIR/arms.csv"
uv run python -m igris_core.io.quality "$SESSION_DIR/robot_telemetry.jsonl"
```

CSV는 stream별 이벤트 행이며 서로 동시인 샘플이라고 가정하지 않습니다.
기존 CSV는 덮어쓰지 않습니다. 원본 JSONL과 녹화 `status.json`을 함께 보관하세요.

### 재사용 가능한 기록·진단 도구

현재 세션의 `tow3_input.json`이 신선하게 3회 갱신되면 읽기 전용 녹화를 한 번 시작합니다.
예전 임시 스크립트에 고정돼 있던 세션 경로 대신 `--input`으로 지정합니다.
Ctrl+C로 녹화 종료/최종 기록을 확인하세요. 로봇 명령이나 모드 전환은 보내지 않지만,
녹화가 시작되면 별도 DDS 구독과 디스크 기록이 발생합니다.

```bash
uv run python scripts/capture_on_tow3.py --input "$SESSION_DIR/tow3_input.json"
```

`scripts/watch_lowstate_delivery.py --server-pid <GUI_PID> --duration 90`은 기존
Core fault·모니터 IPC·UDP socket 통계를 관찰합니다 (DDS participant 생성 없음).
`scripts/verify_tow_load_prediction.py --help`는 실기 연결 없는 합성 부하 필터 검증의
출력 경로 옵션을 보여줍니다. 합성 토크 결과는 실제 토크 감소를 증명하지 않습니다.
