# 로봇 토크를 함께 녹화하기

`record_robot_local.yaml`에는 `robot.record_joint_torque: true`가 적용돼 있다.
기존 명령으로 새 녹화를 시작하면 카메라 3개, 촉각 2개, 관절 위치 state/action과
아래 관측값을 함께 저장한다.

```bash
bash ../ros2/run.sh python -m lerobot.scripts.lerobot_record \
  --config_path=examples/igris/record_robot_local.yaml
```

| 데이터셋 키 | 크기 | 의미 |
|---|---|---|
| `observation.state` | 17 | 실측 관절 위치(rad), 허리 3축 + 왼팔 7축 + 오른팔 7축 |
| `action` | 17 | 수신한 위치 명령(rad), state와 같은 축 선택 |
| `observation.joint_tau_est_Nm` | 17 | `LowState.joint_state[].tau_est`, 선택 관절의 추정 토크, 관절명 포함 |
| `observation.motor_tau_est_Nm` | 17 | `LowState.motor_state[].tau_est`, 같은 SDK 슬롯의 추정 토크, 실제 모터명 포함 |
| `observation.lowstate_receive_time_s` | 1 | 로봇 연결 시작 기준, 호스트 monotonic 수신 경과 시간 |
| `observation.lowstate_source_time_s` | 1 | 처음 보관한 LowState의 source timestamp 기준 경과 시간 |
| `observation.lowstate_age_s` | 1 | 관측을 꺼낼 때 LowState 수신 이후 경과 시간 |

토크는 전류(A)나 명령 feedforward `LowCmd.tau`가 아니다. 원본 `tau_est`를
N·m 단위로 보존한다. 관절 좌표와 모터 좌표는 특히 손목 PJS에서 구분해야 한다.
관절 위치와 두 토크 배열은 같은 LowState 메시지에서 원자적으로 가져온다.
MCP/손가락 Dynamixel 값은 포함하지 않는다.

31축 인덱스는 허리 0–2, 왼다리 3–8, 오른다리 9–14, 왼팔 15–21,
오른팔 22–28, 목 29–30 순서다. 공식 `igris_warehouse_schema: true`는 위치와 두 토크 배열을
`[0, 1, 2, 15, ..., 28]`로 선택해 각각 17D로 저장한다.
위치의 순서는 허리 yaw/roll/pitch, 왼팔 shoulder pitch/roll/yaw, elbow pitch,
wrist yaw/roll/pitch, 오른팔도 같은 순서다. 촉각은 heatmap 이미지 2개만 저장하며
raw feature, raw 값 열, raw 통계는 저장하지 않는다. 센서 내부의 raw 판독·이미지 변환과
31D DDS 수신 및 기존 명령 처리 계약은 유지한다.

관절 토크의 `names`는 `.pos` 없는 관절명이다. 모터 토크는 coupled 축에서 다른 이름을 쓴다.
허리 슬롯 1/2는 `waist_left_motor`/`waist_right_motor`, 손목 슬롯 20/21은
`left_wrist_front_motor`/`left_wrist_back_motor`, 슬롯 27/28은 오른손의 같은 front/back 모터다.
이 값에 roll/pitch 관절명을 붙이거나 관절 토크로 변환했다고 해석하지 않는다.

데이터셋 Rerun 재생기는 `joints/<관절명>/` 아래 `action`, `state`, `joint_tau_est_Nm`를
같이 표시한다. `motors/<실제모터명>/motor_tau_est_Nm`는 별도 카테고리다.
기본 화면의 `joints`/`motors` 탭에서 축을 고를 수 있고 기존 전체 action/state 그래프도 유지한다.
위치는 rad, 토크는 N·m이므로 값의 단위를 구분해서 읽는다.

`igris_c_upper`의 기존 독립 설정은 여전히 위치와 토크 모두 14D이며 공식 스키마와 다르다.

호스트 수신 시각과 source 시각은 서로 다른 시계다. 이 값은 촬영 시각이나
액션 적용 시각을 보장하지 않는다. 전체 녹화는 각 스트림의 최신 값을 사용하는
설정된 FPS 목표 수집(현재 예제는 15 FPS)이며 하드웨어 동기화가 아니다. 수신 이후 기본 0.5초를 넘긴
LowState는 `robot.lowstate_timeout_s` 검사에서 중단한다. 누락·잘못된 크기·비유한
토크는 0으로 대체하지 않고 오류로 중단한다.

새 필드가 생기므로 이전 스키마의 데이터셋에 `--resume=true`로 이어붙이지 말고
새 로컬 세션을 시작한다. 공식 YAML은 정상 완료 시
`kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse`에 누적 커밋하며,
`--dataset.push_to_hub=false`이면 로컬 저장만 한다.
과거 비누적 스키마를 명시적으로 사용해야 할 때만 `--igris_warehouse_schema=false`로 끈다.
토크도 제외하는 과거 형식은 이때 `--robot.record_joint_torque=false`를 함께 사용한다.

새 저장 스키마는 합성 31축 DDS 입력으로 녹화·저장·재로딩하여 위치·토크17D,
촉각 이미지 보존과 raw 열·통계 제외를 확인했다. 실제 로봇에서 새 스키마 녹화는 미실행이다.
기존 telemetry의 별도 검증은 31축/14축 저장·재로딩과 stale/invalid 거부를 포함한다.

```bash
uv run --no-sync python tests/robots/test_igris_torque.py
uv run --no-sync python tests/robots/test_igris_local_sensors.py
uv run --no-sync python tests/robots/test_igris_upper.py
```
