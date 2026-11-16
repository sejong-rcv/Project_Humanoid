# TOW3 양손 부하 governor (통합 GUI 기본 ON)

실제 토크 상한 제어가 아니라 **추정 부하에 따른 추가 위치 요구량 억제**다.
기존 파지/지지 오프셋, PD gain, feedforward, DDS 송신 주기는 바꾸지 않는다.
현재 실행 중인 실기 세션에 자동 적용하거나 재시작하지 않는다.

## 적용 위치와 범위

- `ready_tow3_trial`의 선택적 context가 `Motion.set_tow_load_filter`에 연결한다.
- Motion의 매 최종 보간 sample에서, 같은 snapshot의 원본 LowState를 읽고
  **기존 scalar/PJS/collision 검사 전에** 양팔 q만 수정한다.
- 명시적인 fresh/normal TOW3/TRACKING provenance가 있을 때만 개입한다.
  QP, READY, HOLD, 인계 blend 등 기존 비정상추종 경로는 변경하지 않는다.
- 양손 SDK 0-based wrist `[19,20,21,26,27,28]`를 감시한다. 사용자 모터
  표기로는 왼쪽 #20–22, 오른쪽 #27–29다. 19/26은 yaw,
  [20,21]/[27,28]은 논리 roll/pitch와 모터 Front/Back 간 연동 쌍이다.
- 허리, 하지, 목 목표는 필터가 수정할 수 없다. 실제 정지는 기존 E-stop/
  제조사 오류 처리에 의존하며 이 필터가 이를 완화하지 않는다.

## 판정과 보정

1. onset/full 사이에서 추가 부하 방향의 허용 비율을 1→0으로 줄인다.
   release 미만으로 부하가 내려온 후에는 recovery 시간에 걸쳐 비율을 복원한다.
   모두 **실측 torque를 물리적으로 clamp하는 값이 아니다.**
2. 연동 쌍은 WBC와 대조한 NumPy PJS로 이전/후보 reference의 실제 모터
   목표 차이를 구한다. 현재 torque 부호와 기존 모터 위치 오차가 고부하에서
   불일치하면 방향을 추측하지 않고 양팔의 추가 진행을 hold한다.
3. 2D 목표 변화량을 보정해, 각 모터의 signed PD-increment 대용치가
   `[min(요청값,0), max(요청값,0)*허용비율]`에 있도록 한다.
   따라서 요청하지 않은 하중 해제 방향을 새로 만들거나, 사용자가 요청한
   해제량을 증폭시키지 않는다. 해당 조건은 비선형 PJS를 다시 계산해 확인한다.
   영점이 아닌 자세의 곡률은 최대 8회 국소 재투영으로 다룬다.
4. 부하가 onset 이상에서 일정 시간 동안 계속 상승하거나 full에 이르면
   양팔 어깨/팔꿈치에 **공통 진행 비율**을 적용한다. 부하 감소 방향의 손목
   조작은 별도로 허용한다. 양팔 공통 비율은 물체의 강체 파지를 보장하지 않는다.
5. 원본 LowState 누락/오래됨/비정상 상태, 기구학 불능 등은 양팔의 이전
   송신 reference를 유지한다. 명령 송신을 끊거나 측정 q로 reference를
   재설정하지 않는다. zero 증분은 지지 오프셋을 그대로 둔다.

### 선택적 상승 예측 (기본 OFF)

`prediction_enabled=true`는 정상 TOW3 최종 q sample에만 적용하는 실험적
early/smooth preview다. 힘/토크 제어, 동역학 모델, ML 또는 추가 solver가 아니다.
기존 실측 부하 scale과 상승/full escalation은 그대로 계산하며, 최종 손목 scale은
`min(기존 실측 scale, 예측 scale)`이다. 양팔 shoulder/elbow 공통 scale은 오직
기존 실측 판정으로 계산한다. full, stale, status, PJS/sign 오류의 즉시 반응을
smooth하지 않는다.

- 같은 원본 LowState의 6개 `abs(tau_est)`에 최근 60 ms causal linear fit을 한다.
  최소 4개 고유 sample과 30 ms span이 필요하다. 50 ms를 넘는 sample gap은
  history를 지우고 다시 획득한다.
- source header의 sequence 및 sec/nanosec는 순서와 fit의 로컬 시간차에만 쓰고,
  `receive_monotonic_s`는 수신 freshness/연속성에 쓴다. 서로 다른 clock 값을
  빼지 않는다. sequence가 건너뛰는 것은 transport sampling에서 정상일 수 있어
  연속 증가만 요구하고 `+1`은 요구하지 않는다. 중복 packet은 evidence나
  attack/recovery 시간을 진행시키지 않는다. reorder/time reset은 history를 지운다.
- window 전체 상승량이 0.05 N·m 미만이면 잡음 후보로 보고 forecast 제한을
  만들지 않는다. 이 0.05 N·m band는 **탐색 초기값**이며 실기 보정값이 아니다.
  양의 slope만 사용하고 horizon 80 ms의 uplift는 `(full-onset)*0.50`으로 제한한다.
- 예측 scale은 0.60보다 작아지지 않으며 attack 40 ms/recovery 100 ms의 비대칭
  1차 smoothing을 고유 sample의 유효 elapsed time으로 계산한다. catch-up burst는
  source elapsed보다 실제 receive elapsed를 더 많이 소비할 수 없다. 상승이
  사라지면 raw release와 독립적으로 1을 향해 복원한다.
- onset 아래에서 예측 제한을 적용하려면 해당 모터의 torque와 기존 위치 오차의
  방향이 명확해야 한다. 불명확하면 그 모터의 추가 예측만 끄며 기존 raw guard는
  우회하지 않는다. metadata 누락/오류도 legacy raw guard로 fallback한다.

초기 offline 후보는 window 0.060 s, horizon 0.080 s, attack 0.040 s,
prediction recovery 0.100 s, floor 0.60, uplift fraction 0.50이다. 이는 live calibrated
limit가 아니며 설정 기본값만으로 기능이 켜지지 않는다.
첫 버전의 config 검증은 `0.60 <= prediction_scale_floor <= 1`과
`0 < prediction_uplift_fraction <= 0.50`을 강제한다. 더 낮은 floor나 더 큰
uplift는 설정으로 우회할 수 없다.

## 실제 송신 reference / 누적 방지

- 기준은 직전 **성공적으로 backend.publish에 전달한 q**다. 실측 q 또는
  보내지 않은 후보 q가 아니다. DDS 수신/모터 적용까지 확인한다는 뜻은 아니다.
- 보정 발생 시 bridge/tracker를 실제 송신 q로 동기화하고 아직 송신하지
  않은 batch의 양팔 목표를 버린다. 남은 10ms 시간 슬롯에는 양팔 유지값을
  보내 20ms 계획 주기를 보존하고, 허리 yaw는 원래 슬롯 목표를 유지한다.
  이후 최신 TOW3 입력으로 새 목표를 계산한다.
- 이때 reanchor/인계 상태를 새로 만들지 않아, 부하 억제가 기존 인계 경로로
  우회되는 것을 방지한다. 누적 목표를 나중에 한꺼번에 보내지 않는다.
- 기존 command velocity 상한은 유지한다. 급격한 부하 차단은 정상 추종의
  acceleration ramp보다 우선하므로 전체 가속도/jerk 연속성을 보장하지 않는다.

## 활성화

### GUI (호이스트 / 보행 공통)

`⚙️ 고급 → TOW3 양손 부하 필터`를 펼친다. 통합 GUI의 호이스트 / 보행 모드는
**기본 ON**, 억제 시작 **4.8 N·m**, 부하 증가 차단 **5.6 N·m**,
복원 시작 **4.0 N·m**다. 별도 적용 버튼을 누르지 않아도 새 제어 세션에 전달된다.
제어 세션이 종료된 상태에서 사용 여부와 억제 시작/차단/복원 값을 변경하고
`다음 세션 설정 적용`을 누른다. 이 버튼 자체는 제어를 시작하지 않는다.
그 다음 기존 LowCmd/TOW3 연결 절차로 시작한 세션에 스냅샷이 전달된다.
실행 중에는 설정을 잠그며 hot reload/즉석 ON·OFF는 하지 않는다.
일시정지·재개나 Arm Hold 해제는 새 세션이 아니다. 변경하려면 제어를 종료하고
설정을 적용한 뒤 새 세션을 연결한다. 변경값은 같은 GUI 프로세스에서 유지되고,
GUI를 재시작하면 위 기본값으로 돌아간다. 기존 실행 중인 GUI에는 코드 변경이
자동 적용되지 않는다.
`다음 세션에 상승 예측 사용 (실험값)`도 별도 기본 OFF이며 같은 snapshot/잠금을
따른다. 현재 세션의 active config를 바꾸거나 자동 재시작하지 않는다.

`다음 세션 설정`과 실제 worker가 보고한 `현재 세션 적용값`을 구분한다.
양손 6개 모터 추정 토크 절댓값, 부하 증가 방향 허용률, 양팔 공통 허용률,
모터 온도(°C, 원본 LowState `motor_states[].temperature`, 미수신은 N/A),
대기/억제/목표 유지 이유를 표시한다. 1초 넘게 상태가 갱신되지 않거나 세션이
종료되면 이전 수치를 숨긴다. GUI 상태 수신 기준은 기존 제어 안전 기준을 바꾸지 않는다.
온도는 표시 전용이며 온도 기반 제한이나 기존 부하 필터 판단을 변경하지 않는다.

GUI의 명시적인 OFF도 `tow_load_filter_config.json`으로 세션에 전달되므로,
상속된 셸 환경변수가 GUI 표시와 다르게 필터를 켜지 않는다. 설정 파일과
`tow_load_filter_status.json`은 각 세션 폴더에 남는다.

### 독립 CLI

자동 기본 임계값은 없다. 미래 세션 시작 전에 `IGRIS_TOW_LOAD_GOVERNOR_CONFIG`
환경변수로 JSON 설정 파일의 절대 경로를 지정해야 한다. 미지정이면 기존 동작이다.
기존 실행 명령 앞에 이 환경변수만 붙이며, 프로세스가 뜬 뒤의 hot reload는 없다.

필수 수치는 `release_nm`, `onset_nm`, `full_nm`이며
`0 < release < onset < full <= 8` 관계가 필요하다. 8은 사용자 제공 모터
참고값이며 지속/피크 정격이 확인된 안전 운용값이라는 뜻은 아니다.

추가 설정의 초기값은 `max_state_age_s=0.1`, `rise_nm=0.15`,
`rise_dwell_s=0.1`, `recovery_s=0.5`다. age는 웹 RobotState가 아닌
원본 DDS LowState의 수신 나이를 뜻한다. 기존 telemetry 제한값은 변경하지 않는다.
예측 설정과 진단은 JSON-safe 값으로 남고, `motor_scales`는 계속 최종 effective
출력을 뜻한다. 추가로 raw/predictive/effective scale, trend, forecast, validity,
reason/sample count, raw escalation/common scale을 기록한다. 이전 status packet에
새 필드가 없어도 GUI는 기존 표시를 유지한다.

**오프라인 재검증에서만** onset=6, full=7.5, release=5 N·m를 사용했다.
어느 운영 config나 실기 프로세스에도 이 값을 설정하지 않았다.
실기 적용 전 임계값을 명시적으로 선택하고 현장 시험을 수행해야 한다.

상태는 Motion trace의 `tow_load_filter`와 세션 디렉터리의
`tow_load_filter_status.json`(기존 보고 주기에 맞춰 약 0.2초마다 갱신)에 남는다.
계산 중에는 파일을 쓰지 않는다. 선택적 기존 load observer와 함께 사용할 수 있다.

## PJS 출처

Torch 없는 기존 제어 환경을 유지하기 위해 손목 IK/Jacobian만 NumPy로 옮겼다.
WBC `src/wbc_pjs/{geometry,wrist,kinematics}.py`, checkout
`a968fae3561d6eedd64632a9fdadbaa1cf792212`에서 읽은 내용에 근거한다.

- geometry SHA: `da986c94eac39971e45464b6509f776e9cc51cae48a7f4266972dfc3363f2da2`
- wrist SHA: `ae7c1d92e80d958c5a5456c5ea54ff53d6d9b30e8eabcdc9dc63a43410426493`
- kinematics SHA: `49d17e14941eabcc91edfb9750704268bf4533aa5a631c8cc6ae035f93393857`

손목 additional four-bar와 해 분기를 유지한다. 상수 배율로 치환하지 않는다.
공유 WBC 코드/제조사 파일/로봇 모델은 변경하지 않았다.

## 검증 범위

- `tests/test_tow_load_governor.py`: 제조사 command oracle 26개,
  PJS 연동 방향, static support, 요청하지 않은 unload 금지,
  비영점 자세의 곡률, 양팔 공통 감속, 복원, fake publisher/anti-windup.
- 기존 QP/TOW3/hoist/WALK_LOW/core 경로 회귀 테스트도 실행했다.
- `scripts/verify_tow_load_governor.py`: 기존 `intervals.npz`의 802구간,
  1,604개 손목 target pair에 대한 WBC Jacobian 및 중앙차분 대조,
  보정 결과의 비선형 motor-increment 상/하한 확인.
- `scripts/verify_tow_load_prediction.py`: 작은 고정 synthetic prescribed-torque
  scenario의 denominator, onset 이전 lead, scale step/variation, false suppression,
  invariant failure, predictor/전체 함수 CPU p50/p95/max를 JSON과 재현 보고서로 남긴다.
  false suppression 분모는 명시적으로 표시한 static/bounded-noise control만 포함한다.
  raw/effective step과 variation을 따로 기록하며, abrupt-full의 즉시 legacy step은
  smooth-preview 통계에서 분리한다. hold/unavailable row는 scale=1로 대체하지 않는다.
- 각 replay 구간은 이전 **기록된** reference에서 시작한다. 필터 출력에
  고정된 실측 torque를 누적하는 가짜 closed-loop 결과를 만들지 않는다.
- 계산 시간은 governor 함수만의 로컬 CPU 시간이다. DDS, snapshot 수집,
  보간, GUI 및 전체 시스템의 최악 지연을 포함하지 않는다.

실제 토크 감소/온도/잡음/박스 유지/힘 조절 성능은 아직 검증하지 않았다.
어깨/팔꿈치의 어느 방향이 접촉 부하를 줄이는지는 PJS만으로 판별하지 못한다.
고부하로 양팔 진행을 막으면 필요한 팔 이동도 막힐 수 있다. 이미 유지 중인
자세 자체가 과부하라면 추가 진행 억제만으로는 부하가 내려가지 않는다.
자동 압착 해제는 없으며 이 경우에는 작업자의 별도 복구 조작이 필요하다.
