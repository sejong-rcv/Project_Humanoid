# 실로봇 relay

현재 공통 구현과 한계는 [코드 안내](tow3_relay/README.md), [개발 상태](docs/relay-status.md)를 참고한다.
아래 IP는 예시이며 실제 실행 전 현재 주소를 확인한다.

설정: `relay-real.yaml`. TOW3 192.168.99.25, Domain 0 / igris_c_IG18 →
실로봇 Domain 0 / igris_c_IG17. 기존 시뮬레이터 설정은 `relay.yaml`에 유지됩니다.

```bash
bash start_real_relay.sh 192.168.99.25
```

이 명령은 실제 LowCmd를 로봇에 중계합니다. 시뮬레이터·HOME·토크 ON·제어 모드
변경은 시작 스크립트에서 실행하지 않습니다. 상지를 LowCmd로 제어할 로봇 모드는
운영자가 준비해야 합니다. Ctrl+C는 relay 컨테이너와 명령 발행을 종료합니다.
로봇 자체의 정지 동작은 해당 로봇 watchdog/정지 수단에 따릅니다.

전용 runtime 이름은 `igris-c-real-relay`입니다. 준비된 runtime에 relay만 연결하려면:

```bash
./simctl --config relay-real.yaml relay relay --hardware-target --tow3-ip 192.168.99.25
```

실로봇 경로 역시 arm-only PyRoki 병합, B 복귀, C 허리 회전을 포함합니다.
처음 연결할 때는 제어 모드와 초기 자세를 확인한 후 명령 중계를 시작합니다.

PyRoki 제어권 분리 (2026-09-12 코드 기준, 최신 실기 검증 아님):
- A는 fresh LowCmd/Target LowState에서 측정 팔 자세를 캡처하고 PALM_HOLD에 먼저 진입합니다.
  0.8초 보간 후 최신 상태로 손목 전용 Facing을 요청합니다. 실패/timeout이면 HOLD 유지,
  A로 재요청하거나 fresh TOW3 LowCmd가 있을 때 B로 복귀합니다.
- 진입/복귀 보간 자체는 충돌 검증된 경로가 아닙니다.
- PyRoki 모드는 TOW3 LowCmd 콜백과 별개인 10 ms sleep 루프에서 발행합니다. 100 Hz 보장은 아닙니다.
  팔 q/dq는 PyRoki 출력, 팔 kp/kd는 진입 시 고정, 팔 feed-forward tau는 0입니다.
- 나머지 관절은 최신 TOW3 명령을 사용합니다. TOW3가 끊기면 마지막 q를 유지하고
  dq/tau를 0으로 하며, 허리 C 변환은 계속 적용합니다. 로봇 정책/제어 모드는 변경하지 않습니다.
- worker에 고정 목표 응답을 주기적으로 요청합니다. 이 응답은 worker와 최신 LowState의
  신선도를 확인할 뿐, IK 재계산이나 실제 추종/충돌 검증을 뜻하지 않습니다.
- PyRoki 모드에서는 TOW3 LowCmd stale만으로 종료하지 않습니다. target LowState stale이면
  발행을 중단합니다. PALM_HOLD는 worker 출력이 없어도 유지하지만, Facing/Approach/Twist는
  worker 출력 stale이면 중단합니다. TOW3 모드/복귀 중에는 기존 LowCmd 감시 유지.
- B는 최신 TOW3 LowCmd가 있을 때 현재 팔 출력에서 0.8초 복귀합니다.
  명령이 오래됐으면 PyRoki를 유지하며, TOW3 수신 복구 후 B를 다시 눌러야 합니다.
- 활성화 전 5분 자동 종료는 제거했습니다. 최초 TOW3 LowCmd를 계속 기다립니다.
- Palm-facing의 axis_residual/orientation_residual 판정은 완화하지 않았습니다.

2026-09-10 읽기 전용 확인: TOW3 get_config 0/igris_c_IG18 확인,
실로봇 LowState 5초 6,660개(약 1,332.8 Hz), 관절 31개 finite 및 IMU 수신.
LowState의 공개 필드는 header/imu_state/joint_state/motor_state이며 제어 모드를
확정할 필드는 없었습니다. 모터 온도 관측 범위 27–46°C. 상태 해석상 정상/안전
판정을 의미하지 않으며 아직 실로봇 명령 중계는 실행하지 않았습니다.
