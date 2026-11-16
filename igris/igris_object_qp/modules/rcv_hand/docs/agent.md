# 🤖 Robot-PC agent와 RPC

`rcv_hand.agent`는 robot-PC에서 serial bus를 단일 소유하는 daemon입니다.
외부 process는 daemon에 연결하고 `/dev/igris_c_hand`를 직접 열지 않습니다.

## 실행 모드

### Daemon

```bash
python -m rcv_hand.agent \
  --daemon \
  --socket /tmp/igris-hand.sock
```

옵션:

- `--activate`: 연결 후 configured pose를 activate
- `--watchdog-interval SEC`: 오류 episode를 polling하고 stop/recover 시도
- `--socket PATH`: Unix socket 경로

### SSH stdio bridge

```bash
python -m rcv_hand.agent \
  --stdio \
  --socket /tmp/igris-hand.sock
```

`SshHandTransport`가 이 명령을 persistent SSH process로 시작합니다.

## RPC 형식

한 줄에 request 하나와 response 하나를 주고받습니다.

```json
{"id": 1, "method": "state", "params": {}}
{"id": 1, "ok": true, "result": {}}
```

지원 method는 `state`, `torque`, `operating_mode`, `current_limit`,
`position_p_gain`, `goal_current`, `goal_position`, `reboot`, `on`, `off`,
`free`, `compliant`, `hold`, `default_pose`, `save_default`, `configure`,
`pose`, `activate`, `recover`입니다. 알 수 없는 parameter와 method는 오류
response가 됩니다.

`save_default`의 `pose`를 생략하면 daemon이 읽은 현재 `present_position`을
저장합니다. SSH client가 직접 파일을 쓰지 않고 daemon에 저장을 위임하는
이유는 robot-PC의 기본 pose와 외부 client의 기본 pose를 일치시키기 위해서입니다.

`compliant`는 기존 MCC profile만 제공합니다. 초기 자세를 수동으로 조정할 때는
웹 GUI에서 `hold` 후 joint별 Target degree를 `pose` 명령으로 전송합니다. 저장은
`save_default` RPC에 위임하며, GUI의 Target 적용은 저장 동작과 분리되어 있습니다.

## systemd

watchdog의 `state.watchdog.last_fault`는 복구 **이전**의 오류 모터 ID,
UTC 시각, monotonic 시각, 모든 joint의 오류 코드/flags·전류·위치·온도·전압을
보존합니다. 정상 polling이 이어져도 지워지지 않으며 다음 오류 처리 시 갱신됩니다.
현재 polling 결과는 기존 `state.watchdog.last`에서 별도로 확인합니다.

동일 snapshot을 stderr에 JSON 한 줄로 출력하므로 systemd 환경에서는
`journalctl -u igris-handd --no-pager`로 과거 사건도 확인할 수 있습니다.
메모리의 `last_fault`는 daemon 재시작 시 초기화되며, journal 보존 기간은
호스트 설정에 따릅니다. watchdog는 오류 ID만 Torque OFF한 뒤 ID별 reboot을 한 번
시도합니다. selected ID가 **오직** `input_voltage` fault를 보고했고 reboot 뒤 모든
hardware-error bit가 사라진 경우에만 watchdog가 저장된 default pose로 자동 복귀합니다.
이때도 Torque ON readback을 확인한 뒤 target을 전송합니다. overload, overheat,
mixed, unknown fault는 Torque OFF 상태로 유지되어 명시적 operator 복구가 필요합니다.
성공 후 30초 안에 새 오류가 발생하면 해당 ID를 다시 OFF하고 `cooldown_latched`로
유지하여 reboot 반복을 막습니다.

로봇에 적용하려면 agent 배포와 daemon 재시작이 필요합니다. systemd service에는
`--activate`를 넣지 않습니다. 임의의 daemon boot와 watchdog가 정상 복구한 일시적
전압 fault는 구분할 수 없기 때문입니다.

[`../deploy/igris-handd.service`](../deploy/igris-handd.service)는 예시입니다.
기존 `hand-boot-pose.service`가 같은 serial port를 소유한 상태에서 daemon을
중복 실행하지 않습니다.
