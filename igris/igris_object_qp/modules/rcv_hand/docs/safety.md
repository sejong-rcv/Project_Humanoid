# 🛡️ Safety boundary와 recovery

이 모듈은 serial bus와 command sequence를 보호하지만, 실제 robot 작업공간이나
payload 안전을 판정하지 않습니다.

## 상태 변경 전 확인

실제 장치에서 다음을 operator가 확인해야 합니다.

1. E-stop 상태
2. 기존 hand service의 serial port ownership
3. 작업공간과 손가락 주변 장애물
4. 대상 motor ID와 현재 hardware error

## Activate sequence

`HandController.activate()`는 Torque OFF에서 parameter를 설정하고 readback을
확인합니다. Dynamixel Drive Mode에 따라 목표 위치를 Torque ON 전후 중 허용되는
시점에 적용합니다.

```text
Torque OFF
  -> operating mode / current parameter write
  -> readback 확인
  -> Drive Mode에 따른 named degree pose / Torque ON 순서
```

Parameter write는 Torque OFF 없이 수행하지 않으며, readback 불일치는 실패로
처리합니다.

## Hand mode sequence

```text
Normal Hold
  -> GUI에서 joint별 Target degree 입력
  -> 개별 또는 전체 Goal Position 적용
  -> 원하는 위치에서 현재 present position 저장
```

웹 GUI는 자동 관절 추종이나 low-gain placement profile을 사용하지 않습니다.
`hold()`가 정상 P/current profile과 Torque ON을 준비하고, Target 적용은 사용자가
입력한 명시적 Goal Position만 전송합니다. 실제 hand에서 기구적 joint limit,
저항감, 발열, 접촉 상태를 확인하기 전에는 안전 한계나 payload 보증으로
해석하지 않습니다. 필요하면 `Torque OFF`를 안전 정지로 사용합니다.

기본 pose 저장은 각 모터의 `present_position`을 읽어 JSON으로 원자적 교체합니다.
저장 파일이 손상되었거나 읽히지 않으면 임의 pose로 진행하지 않고 오류를 반환합니다.

## Recovery sequence

`recover()`는 state에서 오류가 확인된 motor만 선택해 reboot합니다.

```text
오류 state 기록
  -> 선택 motor reboot
  -> post-reboot state 확인
  -> 남은 오류 반환
```

복구 과정은 Torque ON을 자동으로 수행하지 않습니다. 복구 실패나 남은 오류가
있으면 운용을 재개하지 말고 반환된 motor별 evidence를 확인해야 합니다.

## 해석하지 말아야 할 것

- current-based MCP torque estimate ≠ palm force
- fake-bus/RPC test pass ≠ real hardware readiness
- daemon start success ≠ motor communication success
- `recover()` success ≠ payload/contact success
