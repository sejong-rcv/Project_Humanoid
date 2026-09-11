# TOW3 relay 코드 안내

기준: 2026-09-12 현재 소스. 기능 변경 없이 실행 경로와 책임을 정리했다.
남은 작업과 검증 범위는 [개발 상태](../docs/relay-status.md)를 먼저 확인한다.

## 현재 실행 경로

- TOW3 + 단일 Target Sim: `../start_single_sim.sh <TOW3_IP>`.
- TOW3 없는 개발: `../start_single_sim.sh --mock-tow3`. 실제 Sim/IK가 실행되는 경로이며 CPU unit test가 아니다.
- 실로봇: `../start_real_relay.sh <TOW3_IP>`, 별도 실기 실행 승인·준비 필요.
- `../start_dual_sim.sh`, `dual-sim` 모드: 과거 비교 경로. 현재 기본이 아니며 삭제하지 않았다.
- `../up.sh`, `start_stack.sh`, `start_policy.sh`, `host/`, `tools/sonic/`: 기존 GMR/ROS2/SONIC 실험 경로. 현재 TOW3 launcher와 혼용하지 않는다.

TOW3 IP는 인자다. 문서에 남은 `.25`, `.26`, `.30`은 과거 예시이지 현재 장비 주소 확인 결과가 아니다.

## 설정의 기준

- Sim용 `../relay.yaml`: TOW3 `0 / igris_c_IG18` → Target `201 / igris_c_IG18_sim`.
- 실기용 `../relay-real.yaml`: TOW3 `0 / igris_c_IG18` → Target `0 / igris_c_IG17`.
- Mock: `mock_stack.prepare_mock_config()`가 loopback 전용 Domain 220/221, `igris_c_mock_tow3`/`igris_c_mock_sim`을 만든다.
- `../.runtime/`은 실행 시 생성되는 설정·로그다. 원본 YAML 대신 편집하지 않는다.
- PyRoki 소스는 `pyroki.checkout`을 절대 경로로 해석하여 `/opt/igris_pyroki:ro`로 마운트한다. 업로드 설정의 상대 경로는 cwd 기준이므로 `Exo-Skeleton/sim_local`에서 실행한다. wheel 없이 개발 소스를 사용하는 구조다.

## 데이터 흐름과 제어권

```text
TOW3 -- LowCmd / cmd_vel / control_mode request --> Relay -- DDS --> Target
TOW3 <-- LowState / control_mode response -------- Relay <-- DDS -- Target
TOW3 -- WebSocket controllerProc.sides ----------> Relay 버튼 처리

SDK runtime 컨테이너 안:
  Relay <-- Unix socket, protocol v2 --> PyRoki worker --> 로컬 IK 라이브러리
```

`validation`이라는 컨테이너 역할명은 단일 Sim 경로에서 SDK runtime을 의미한다.
그 안에 Relay와 PyRoki worker가 별도 프로세스로 실행되며, 두 번째 물리 Sim은 없다.
PyRoki worker 자체는 DDS endpoint를 만들지 않는다. DDS 처리는 `SdkBridge` 담당이다.

- TOW3 권한: 수신 LowCmd 콜백에서 팔 명령을 통과시키고, 활성화된 허리 변환을 적용한다.
- PyRoki 권한: 수신 TOW3 LowCmd는 최신 template으로 저장한다. CLI의 `watchdog_tick()` 루프가 별도로 최종 LowCmd를 발행한다.
- 팔 motor 15~28: PyRoki/HOLD 목표 q/dq, 진입 시 캡처한 kp/kd, tau=0을 사용한다.
- 나머지 관절: 최신 TOW3 명령을 사용하고 C 허리 변환을 나중에 적용한다. TOW3 입력이 stale이면 dq/tau를 0으로 만든다.
- PyRoki 주기 명령에서는 header seq/time도 갱신한다. 따라서 모든 필드를 그대로 통과시키는 구조가 아니다.
- 모든 `cmd_vel`은 PyRoki/HOLD/요청 대기 중 차단된다. 출처 버튼별 필터는 아니다. B 복귀 보간 중에는 차단이 해제된다.
- `control_mode` request/response는 현재 통과한다. 로컬 버튼 처리가 제조사 측 HOME/Hold 발행을 차단한다는 뜻은 아니다.

## 모듈별 책임

모든 Python 경로는 `src/tow3_relay/` 기준이다.

### 실행·환경

- `simctl.py`: preflight, runtime/Target 생성, 모드 요청, worker 실행을 연결하는 CLI.
- `docker_stack.py`: Docker 명령, RCV-hand 모델 mount, bringup, GUI 종료 감시.
- `runtime_files.py`: Domain/NIC/namespace를 반영한 실행용 robot YAML·DDS XML 생성.
- `config.py`: 원본 설정 로딩·검증. `preflight.py`: HTTP/WS `get_config`, Domain/namespace 일치와 NIC route 확인.
- `mode_control.py`: `low-walk`를 `LOW_LEVEL_WALKMODE_ON`으로 요청. 일반 WALK와 구분한다.
- `cli.py`: SDK·상태기계 조립, LowState/첫 LowCmd 대기, 10 ms sleep 송신 루프, 종료 처리.

### 중계·입력·권한

- `sdk_bridge.py`: 서로 다른 Domain/namespace의 ChannelFactory 두 개, SDK 메시지 변환, DDS 입출력.
- `messages.py`: DDS 바인딩에 의존하지 않는 LowCmd/LowState snapshot.
- `relay_runtime.py`: 최신 상태, 버튼 라우팅, 최종 명령 병합, 역중계, watchdog/stop reason.
- `buttons.py`: 양쪽 sw1/sw2/sw3/sel edge, trigger, joystick 추출. `sel` dummy는 현재 no-op.
- `waist.py`: C의 yaw 0/+90도, 양방향 2초 minimum-jerk. 과거 HOLD/BLEND_BACK API도 남아 있다.
- `palm_authority.py`: A 단일/더블 클릭, HOLD/Facing/Approach/Twist/복귀 상태, 응답 수락, 보간.

### PyRoki 연결·계산

- `pyroki_protocol.py`: State/Control/Target JSON v2, sequence·timestamp·유효성 규약.
- `pyroki_link.py`: Unix socket reader/writer thread, 최신 state 보관, control 순서와 재연결.
- `pyroki_state.py`: SDK 없이 31축 상태 유지. torso IMU·허리를 보정한 pelvis quaternion을 IK에 전달.
- `pyroki_worker.py`: 외부 `igris_pyroki`의 Facing/Approach/Twist API 연결, 고정 목표 refresh, Twist best effort.
- `mock_stack.py`, `mock_tow3.py`: 격리된 개발용 Sim 스택과 텍스트 버튼 입력. [Mock 사용법](../MOCK_TOW3.md).

## 오른쪽 버튼 계약

제조사 표기: A=sw3, B=sw2, C=sw1. side0=left, side1=right.

- A: 0.35초 클릭 판정 → 최신 측정 팔 자세 HOLD → 0.8초 진입 보간 → Facing 요청.
- HOLD에서 A: 실패/timeout 후 Facing 재요청. 성공 전에는 HOLD 유지.
- 활성 상태에서 AA: Facing → Approach ↔ Twist.
- Approach joystick X: 목표 palm gap 증감, 2 cm/s. 최소 10 cm~Facing 시점 간격. 실제 측정 손 간격이 아니다.
- Twist joystick X: 목표 각도 증감, 30 deg/s, -90~+90도. 한 요청당 최대 3도, 실패 시 반감 재시도 1회, 불가능하면 마지막 유효 목표 유지.
- B: fresh TOW3 LowCmd가 있을 때 0.8초 복귀 보간. 이는 팔 제어권 복귀이며 C의 yaw 토글을 해제하지 않는다.
- C: 측정 joint 0에서 0/+90도로 2초 보간. 과거 waist HOLD 버튼이 아니다.
- sel: dummy. trigger와 joystick Y는 읽지만 현재 별도 로컬 기능은 없다. 왼쪽 제조사 기능은 이 코드에서 재할당하지 않는다.

Facing은 현재 31축 상태와 `elbow_pitch_rad=None`으로 손목 정렬을 요청한다.
이는 **Facing IK가 비손목 축을 바꾸지 않는 계약**이며, 릴레이가 허리·하지를 별도로 고정한다는 뜻은 아니다.

## 테스트 실행

이 디렉터리에서:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu \
  python3 -m pytest -q -p no:cacheprovider --ignore=tests/container
```

현재 호스트 환경 기준 212개. 임시 Unix socket 사용 권한이 필요하다.
`test_pyroki_state.py`의 일부 비교는 호스트에 import 가능한 `igris_pyroki`도 필요하다.
호스트 package 의존성만 설치한 새 환경에서 그대로 재현된다는 뜻은 아니다.
`tests/container/`는 공식 SDK·DDS 별도 검증이므로 위 명령에서는 제외한다.

핵심 회귀 위치: `test_relay_runtime.py`(송신/HOLD/stale/버튼),
`test_palm_authority.py`(상태·보간), `test_pyroki_worker.py`/`test_pyroki_link.py`(solver adapter/socket),
`test_waist.py`, `test_start_single_sim.py`, `test_docker_stack.py`.
