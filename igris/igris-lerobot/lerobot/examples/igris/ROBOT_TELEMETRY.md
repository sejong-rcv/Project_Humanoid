# 로봇 토크를 함께 녹화하기

`record_robot_local.yaml`에는 `robot.record_joint_torque: true`가 적용돼 있다.
기존 명령으로 새 녹화를 시작하면 카메라 3개, 촉각 2개, 관절 위치 state/action과
아래 관측값을 함께 저장한다.

```bash
uv run --no-sync lerobot-record \
  --config_path=examples/igris/record_robot_local.yaml
```

| 데이터셋 키 | 크기 | 의미 |
|---|---|---|
| `observation.state` | 31 | 실측 관절 위치(rad), 기존 형식 유지 |
| `action` | 31 | 수신한 위치 명령(rad), 기존 형식 유지 |
| `observation.joint_tau_est_Nm` | 31 | `LowState.joint_state[].tau_est`, 관절 좌표 추정 토크 |
| `observation.motor_tau_est_Nm` | 31 | `LowState.motor_state[].tau_est`, 모터 좌표 추정 토크 |
| `observation.lowstate_receive_time_s` | 1 | 로봇 연결 시작 기준, 호스트 monotonic 수신 경과 시간 |
| `observation.lowstate_source_time_s` | 1 | 처음 보관한 LowState의 source timestamp 기준 경과 시간 |
| `observation.lowstate_age_s` | 1 | 관측을 꺼낼 때 LowState 수신 이후 경과 시간 |

토크는 전류(A)나 명령 feedforward `LowCmd.tau`가 아니다. 원본 `tau_est`를
N·m 단위로 보존한다. 관절 좌표와 모터 좌표는 특히 손목 PJS에서 구분해야 한다.
관절 위치와 두 토크 배열은 같은 LowState 메시지에서 원자적으로 가져온다.
MCP/손가락 Dynamixel 값은 포함하지 않는다.

31축 인덱스는 허리 0–2, 왼다리 3–8, 오른다리 9–14, 왼팔 15–21,
오른팔 22–28, 목 29–30 순서다. `igris_c_upper`에 이 옵션을 켜면
위치와 토크 모두 15–28에 해당하는 14개 값만 저장한다.

호스트 수신 시각과 source 시각은 서로 다른 시계다. 이 값은 촬영 시각이나
액션 적용 시각을 보장하지 않는다. 전체 녹화는 각 스트림의 최신 값을 사용하는
설정된 FPS 목표 수집(현재 예제는 15 FPS)이며 하드웨어 동기화가 아니다. 수신 이후 기본 0.5초를 넘긴
LowState는 `robot.lowstate_timeout_s` 검사에서 중단한다. 누락·잘못된 크기·비유한
토크는 0으로 대체하지 않고 오류로 중단한다.

새 필드가 생기므로 이전 스키마의 데이터셋에 `--resume=true`로 이어붙이지 말고
새 데이터셋을 시작한다. 이전 위치 전용 형식이 필요하면
`--robot.record_joint_torque=false`로 실행한다.

검증: 31축/14축 토크의 실제 데이터셋 저장·재로딩, stale/invalid 거부,
기존 mixed-sensor 스키마 테스트 통과. 실기에서 두 토크 배열 각 31개의 유한값과
수신 경과 시간 확인. 카메라·촉각을 포함한 전체 녹화는 이 변경 후 재검증하지 않았다.

```bash
uv run --no-sync python tests/robots/test_igris_torque.py
uv run --no-sync python tests/robots/test_igris_local_sensors.py
uv run --no-sync python tests/robots/test_igris_upper.py
```
