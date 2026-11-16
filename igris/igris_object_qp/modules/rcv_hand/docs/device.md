# 🔌 Dynamixel bus device

`rcv_hand.device.DynamixelHand`는 XC330 계열 모터가 연결된 하나의 serial bus를
감쌉니다.

## 기본값

| 항목 | 기본값 |
| --- | --- |
| Device | `/dev/ttyUSB0` (다른 장치 또는 고정 udev 별칭은 `device` / `--device`로 지정) |
| Baud rate | `2_000_000` |
| Motor IDs | `1, 2, 3, 4, 5, 6` |
| Max current | `910 mA` |
| Position P Gain | control-table address `84`, default `1100` |

생성자는 I/O를 수행하지 않습니다. `connect()`가 port를 열고 설정된 모든 ID를
ping한 뒤 bus ownership을 유지합니다. 공개 연산은 직렬화됩니다.

## 제공 연산

- `state`: 모터별 torque, mode, current, position, voltage, temperature, error
- `torque(enabled, ids=...)`
- `operating_mode(mode, ids=...)`
- `current_limit(current_mA, ids=...)`
- `position_p_gain(p_gain, ids=...)` — Torque OFF 상태에서만 변경
- `goal_current(current_mA, ids=...)`
- `goal_position(position, ids=...)`
- `reboot(ids=...)`

쓰기 연산은 가능한 경우 readback으로 결과를 확인합니다. 통신 오류, device
error, readback 불일치, parameter 오류는 구분된 exception으로 반환합니다.

## SDK 의존성

`dynamixel_sdk`는 lazy import됩니다. 따라서 fake SDK를 주입하는 테스트와 state
계약 검사는 SDK 없이 실행할 수 있습니다. 실제 bus 연결 전에는
`uv pip install -e '.[hardware]'`를 설치해야 합니다.

XC330 control-table 세부사항은 [Robotis XC330-T288 e-manual](https://emanual.robotis.com/docs/en/dxl/x/xc330-t288/)을
기준으로 확인합니다.
