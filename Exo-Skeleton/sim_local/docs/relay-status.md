# 중계기 개발 상태 — 2026-09-12

## 이번 정리의 범위

현재 소스·YAML·launcher·테스트를 확인하고 문서를 정리했다. Python/SH 제어 동작, 설정값,
기존 파일 배치·실험 기록은 변경하지 않았다. Sim/로봇/DDS를 실행하거나 기존 프로세스를 종료하지 않았다.
[코드 안내](../tow3_relay/README.md)가 현재 경로의 입구다.

## 구현되어 있는 것

- 두 Domain/namespace 간 LowCmd 순방향, LowState 역방향 중계.
- 단일 Target Sim + SDK/PyRoki runtime, RCV-hand 모델 mount, low-level walkmode 기동 경로.
- PyRoki와 DDS 분리: 같은 runtime 컨테이너 내 Unix socket IPC.
- Right A/AA/B/C 및 joystick의 로컬 기능, C 양방향 2초 보간.
- 현재 팔 자세 PALM_HOLD 후 손목 전용 Facing 호출(`elbow_pitch_rad=None`).
- IK 진입 대기/실패에도 HOLD 송신 유지, PyRoki 권한에서 TOW3 콜백과 별도 주기 송신.
- 팔 gains 캡처·tau=0, B 복귀 보간, stale 감시, Twist best effort.
- Mock 입력과 launcher 종료/GUI 감시 경로.

위는 코드와 로컬 테스트로 확인한 구현 상태다. 최신 코드가 실제 Sim/실기에 성공했다는 표시는 아니다.

## 아직 끝나지 않은 항목

### 1. 활성 PyRoki에서 느린 IK와 생존 확인의 결합 — 코드상 확인

`PalmAuthorityController.output_fresh()`는 PALM_HOLD만 worker freshness 검사에서 제외한다.
Facing/Approach/Twist는 마지막 유효 응답으로부터 기본 0.5초 또는 링크 단절 시 stale이다.
`RelayRuntime.watchdog_tick()`는 이 경우 `PyRoki output stale`로 종료한다.
worker `serve()`는 한 루프에서 state 수신과 `session.handle()` 계산을 수행하므로,
계산 중에는 새 state/refresh 처리가 지연된다. 최초 HOLD 문제와 활성 모드 중의 느린 solve 문제는 다르다.

다음 최소 확인: fake IK로 Facing 성공 후 Approach/Twist 계산만 0.5초 이상 지연시켜
송신 간격·stop reason을 측정한다. 이때 마지막 목표 HOLD로 남길지, 현 종료 정책을 유지할지 결정한다.
이번에는 정책을 바꾸거나 지연 임계값을 늘리지 않았다.

### 2. 최신 PALM_HOLD → 실제 Facing → AA → B 전체 경로 — 최신 통합 검증 미완

과거 Mock Sim 조작 성공 기록은 `MOCK_TOW3.md`에 있다. 그러나 9월 11일 HOLD/손목 전용 변경 후의
실제 solver + 최신 Target Sim + TOW3를 결합한 추종 성공은 이번에 재검증하지 않았다.
목표 q, LowState q, 첫 이동량, 송신 간격, mode/stop reason을 함께 기록해야 원인을 나눌 수 있다.
API 호출 테스트 통과는 손바닥 정렬·추종 성공을 증명하지 않는다.

### 3. 제조사 HOME/Hold와 추종 오차 종료 — 원인/운영 계약 미완

`on_control_request()`는 제조사 모드 요청을 무조건 중계한다. `dummy()`나 로컬 A 처리가
TOW3 내부 모드 발행을 막는 구조는 아니다. 업데이트/재부팅 뒤 제조사 버튼 로직이 다시 활성화되면
영향을 받을 수 있다. 사용자 마지막 보고에서는 HOME/Hold가 사라졌지만 현재 장비를 조회하지 않았다.

Relay watchdog에는 관절 추종 오차 기반 종료 판정이 없다. 하지만 제조사 TOW3/컨트롤러가
어떤 오차·시간 조건에서 종료하는지는 이 Python 소스만으로 확정할 수 없다.
다음 실험에서 button edge, control_mode request/response, LowCmd/LowState, 제조사 로그를 함께 확인한다.
`graphs: []`만으로 런타임 버튼 동작 차단을 완료 처리하지 않는다.

### 4. solve 결과·송신 연속성·실제 추종의 구분 — 계측 미완

루프는 `watchdog_tick()` 뒤 `sleep(0.01)`이므로 실시간 100 Hz 보장이 아니다.
`SdkBridge.write_lowcmd()`는 SDK write 반환값을 검사·집계하지 않는다.
`retcode -1`만으로 Python 프로세스 종료 원인을 확정할 수 없으며, DDS/SDK 쓰기 실패와
watchdog 종료를 구별할 실행 기록이 필요하다. worker refresh는 살아 있음의 응답이지 재계산·추종 증거가 아니다.

### 5. 좌표계·목표 의미와 복합 조작 — 검증 미완

Facing은 손목만 푸는 API 계약을 호출하지만, 릴레이의 비팔 명령과 C는 계속 별도 적용된다.
Facing 캡처 후 허리/하지를 움직이면 캡처 기준 손바닥 목표의 공간적 의미가 달라질 수 있다.
C의 구현은 joint 0 목표 보간이지 torso 공간 목표를 FK/IK로 재계산하는 제어기가 아니다.
Approach/Twist의 새 목표는 기존 진입/복귀 보간과 달리 별도의 매-step 궤적 보간이 없다.
실제 조합에서 원하는 공간 기준·목표 변화·추종을 확인할 필요가 있다.

### 6. 배포판이 아니라 개발 checkout 의존 — 의도된 상태, 재현 정보 보완 필요

`pyroki.checkout`은 다른 프로젝트의 절대 worktree 경로다. 현재 경로는 존재하고 Facing API도 확인했다.
다른 PC로 복사할 때는 경로/의존성을 맞춰야 한다. wheel 도입은 보류했던 선택이며 필수 미완 기능으로 취급하지 않는다.
PyRoki 소스의 배치 계산 경로 존재와 실제 GPU 실행·지연 개선은 별개다. runtime에서 사용한
PyRoki revision/dirty 상태, import 경로, backend, warmup/solve 시간을 묶은 최신 비교는 없다.
중계기 작업 디렉터리는 현재 Git 저장소가 아니므로 본격 코드 정리 전 원본 저장소/격리 기준도 정해야 한다.

### 7. 남아 있는 코드 정리 후보 — 삭제하지 않음

- `waist.py`의 과거 `press/release`, HOLD/BLEND_BACK: 현재 Right-C 경로에서는 사용하지 않지만 테스트가 있다.
- `dual-sim`, 과거 GMR/ROS2/SONIC 실행기: 주 경로와 분리해 안내했으며 유지/별도 이관 여부는 미결정.
- `relay_runtime._find_key`: 현재 소스 검색상 외부 호출 없는 helper.
- `buttons.on_side0_sel/on_side1_sel`: alias가 있으나 Runtime은 generic `dummy()`를 직접 호출한다. alias만 고쳐서는 버튼별 기능이 바뀌지 않는다.
- `operator_timeout`: 첫 LowCmd 대기의 자동 종료가 아니라 명시적 `simctl wait relay` 제한에 남아 있다.
- detached PyRoki worker 로그를 통합 실행 로그로 모으는 흐름이 명확하지 않다. 기존 README의 터미널 통합 출력 설명은 제거했다.

삭제/공통화보다 위 동작 경계를 먼저 고정하고, 이후 작은 단위로 정리한다.

## 이번 직접 검증

cwd: `sim_local/tow3_relay`, Python 3.13.12, pytest 9.1.1.

1. 기본 pytest: ROS `launch_testing` 자동 플러그인의 `lark` 누락으로 수집 전 실패.
2. 자동 플러그인 비활성화·sandbox 안: 202 passed / 8 failed / 2 skipped, exit 1.
   실패·skip은 Unix socket bind 권한 제한과 연결 실패였다.
   원본: `/tmp/tow3-relay-review-20260912.xml`.
3. 동일 테스트, 임시 Unix socket 실행 권한 확보 후: **212 passed in 5.77s, exit 0**.
   원본: `/tmp/tow3-relay-review-20260912-unix.xml`.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu \
  python3 -m pytest -q -p no:cacheprovider --ignore=tests/container \
  --junitxml=/tmp/tow3-relay-review-20260912-unix.xml
```

공식 SDK container/DDS, GPU IK, 동적 Sim, 실로봇 검증은 실행하지 않았다.
9월 11일 167회/1.7초·최대 11.19ms HOLD 결과는 과거 기록이며 이번 실측값으로 재사용하지 않는다.

## 다음 한 단계 제안

먼저 **활성 Approach/Twist의 느린 solve 중에도 명령 송신을 어떻게 유지할지**를 CPU 재현으로 결정한다.
그 다음 TOW3 없는 Mock Sim에서 최신 HOLD/Facing/AA/B를 확인하고, 마지막에 TOW3+Sim으로 검증한다.
실로봇 재개는 별도 단계다.
