# TOW3 없이 개발하기

현재 코드 구성·미완료 항목은 [코드 안내](tow3_relay/README.md), [개발 상태](docs/relay-status.md)를 참고한다.
아래 날짜별 검증 수치는 당시 결과이며 최신 HOLD/손목 전용 변경의 Sim 재검증 결과가 아니다.

```bash
./start_single_sim.sh --mock-tow3
```

기존 `igris-c-pyroki-dev:0.1` 이미지가 필요합니다. 의존성이 바뀌었을 때만
`./build_pyroki_runtime.sh`로 다시 빌드합니다.

Target GUI → 실제 LowState → mock LowCmd → relay → `LOW_LEVEL_WALKMODE_ON`
순서로 실행합니다. `[MOCK ACTIVE]` 이후 터미널에 다음 명령을 입력하고 Enter를 누릅니다.

- `a`: 오른쪽 A 단일 클릭, 측정 팔 자세 PALM_HOLD → 0.8초 보간 → 손목 전용 Palm-facing 요청. 실패 시 HOLD 유지.
- `aa`: 오른쪽 A 더블 클릭, facing → approach → twist → approach 전환.
- `b`: 오른쪽 B, TOW3 mock의 최초 캡처 자세로 0.8초 복귀.
- `c`: 오른쪽 C, 허리 0°/+90° 토글(2초).
- `left`, `right`: 오른쪽 조이스틱 X를 -1/+1로 유지. approach 거리 또는 twist 각도 조절.
- `center`: 조이스틱 해제.
- `status`: 현재/요청 모드, 거리, 각도, LowState 나이, 발행 수 확인.
- `quit`: 전체 mock 세션 종료. Ctrl+C 또는 MuJoCo GUI 닫기도 종료합니다.

LowCmd는 역중계된 첫 실제 LowState에서 자세를 한 번 캡처하고 약 100Hz로 발행합니다.
LowState가 끊기면 명령 발행도 멈춥니다. 버튼은 기존 `controllerProc.sides` 판별 경로를
사용하며 HTTP/WebSocket 네트워크와 제조사 내부 버튼 로직은 이 테스트의 대상이 아닙니다.
mock joystick은 보행 velocity를 발행하지 않습니다.

자동 종료할 짧은 실행:

```bash
./start_single_sim.sh --mock-tow3 --duration 10
```

종료 시간은 relay 활성화 및 low-level walkmode 전환 이후부터 계산합니다.
별도 터미널에서도 입력을 보낼 수 있습니다.

```bash
docker exec igris-c-mock-runtime python3 -m tow3_relay.mock_tow3 --send status
```

설정은 `.runtime/mock/relay.yaml`, relay 로그는 `.runtime/mock/relay.log`에 생성합니다.
기존 `relay.yaml`은 유지합니다. mock은 loopback 전용, Domain 220/`igris_c_mock_tow3`와
Domain 221/`igris_c_mock_sim`을 사용합니다. 컨테이너 이름은 `igris-c-mock-runtime`,
`igris-c-mock-target`입니다. 기존 mock 세션이 있으면 덮어쓰지 않고 알려줍니다.

### Twist best effort

Twist는 마지막 유효 각도에서 요청 방향으로 최대 3°씩 계산합니다. 실패하면
간격을 절반으로 줄여 한 번 더 계산하고, 둘 다 실패하면 마지막 유효 목표를 유지합니다.
경계에서는 다음 요청의 시도 간격도 줄어듭니다. 반대 방향은 마지막 수락 각도에서
시작합니다. 충돌·위치·방향 오차 판정은 그대로 사용합니다.

`status` 추가 필드:

- `twist_requested_deg`: 최근 worker에 보낸 요청 각도.
- `twist_applied_deg`: relay가 수락한 유효한 목표 각도. 실제 손의 측정 각도가 아닙니다.
- `twist_limit_reason`: `self_collision`, residual 등 제한 사유.
  `step_limit`은 한 번의 최대 증분(3°)에 따른 부분 이동입니다.

실패한 요청 각도는 계속 누적하지 않습니다. `center`는 새 입력을 중지하며,
이미 계산 중인 한 단계는 완료될 수 있습니다. 업데이트는 스택을 재시작하면 적용됩니다.

검증: 호스트 196 tests passed. 실제 solver의 기본 자세에서는 10/15/20cm approach가
self_collision으로 거절됐고 25cm가 유효했습니다. 이 25cm 자세에서 +90° 요청을 반복해
유효 후보 3° → 3.188° → 3.328°까지 진행한 후 collision 경계에서 유지함을 확인했습니다.
반대 방향 1° 요청은 2.328°로 성공했습니다. 요청별 계산 약 31–73ms.
이는 명령 발행 없이 계산한 결과이며 현재 시뮬레이터 자세의 회전 한계나 실측 추종을
의미하지 않습니다. 실행 중인 사용자 세션은 재시작 전까지 이전 코드를 사용합니다.

## 2026-09-09 실행 확인

- 호스트 회귀: `190 passed`.
- 실제 target bringup, reverse LowState, mock DDS LowCmd, relay ACTIVE,
  `LOW_LEVEL_WALKMODE_ON accepted`, 시간 제한 종료: exit 0.
- `a` → PALM_FACING, `aa` → PALM_APPROACH, 다시 `aa` → PALM_TWIST,
  `b` → TOW3를 실제 worker 응답으로 확인.
- 조이스틱 거리 설정 49.36 → 15.49cm, twist 설정 0 → 1.571rad 확인.
  연속 입력 중 일부 PyRoki 응답은 기존 freshness/sequence 판정에서 거절됨.
  이는 설정값/모드 검증이며 양손의 정확한 추종 검증은 아님.
- C 허리 목표 1.570796rad에서 실측 1.570837rad, 0rad 복귀 후 실측
  0.0000144rad 확인. 터미널 `quit`으로 exit 0.
- 해당 실행에서 Motor SHM stale은 재현되지 않았고 MotorStatus/IMU 300Hz 관측.

## aa / 연속 조이스틱 수정 확인

모드 전환 요청은 조이스틱 입력이 덮어쓰지 않습니다. 진행 중인 조이스틱 요청은
응답까지 유지하고, 그동안 변경된 거리/각도는 최신 값으로 모아 다음 요청에 반영합니다.
center 이벤트를 전달하며, 중립 대기 시간은 다음 입력의 이동량에 포함하지 않습니다.

- 호스트 회귀 `194 passed`.
- 실제 mock에서 left 유지 중 aa로 approach → twist → approach 전환 확인.
- center 후 2초 대기, right 0.15초 입력 시 거리 변화 0.2cm.
- left/right 1초 입력에서 거리 감소/증가 확인. 해당 구간 approach/twist 응답 거절 없음.
- 외부 터미널 quit 요청 후 worker 종료가 지연돼 이번 테스트 컨테이너 두 개를
  명시적으로 제거함. 조작 검증은 통과했지만 이 실행의 정상 종료는 통과로 기록하지 않음.
