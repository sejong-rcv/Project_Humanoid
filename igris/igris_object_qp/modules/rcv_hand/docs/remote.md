# 🌐 SSH transport와 CLI

## Python transport

`SshHandTransport`는 하나의 SSH process를 유지하면서 newline-delimited JSON
RPC를 전달합니다.

```python
from rcv_hand import HandController

with HandController.over_ssh(
    host="igrisc@192.168.99.17",
    socket_path="/tmp/igris-hand.sock",
) as hand:
    print(hand.state)
```

기본 remote command는 robot-PC에서 다음 모듈을 실행합니다.

```text
python -m rcv_hand.agent --stdio --socket /tmp/igris-hand.sock
```

기본 배포 경로는 `/home/igrisc/rcv_hand/src`입니다. 다른 경로를 사용하면
`remote_command`를 직접 지정하거나 CLI의 `--remote-python` 옵션으로 remote
Python 실행 파일을 지정해야 합니다.

## CLI

```bash
python examples/hand_remote.py
python examples/hand_remote.py pose --joint right_mcp=60
python examples/hand_remote.py free
python examples/hand_remote.py compliant --profile mcc
python examples/hand_remote.py hold
python examples/hand_remote.py save_default
python examples/hand_remote.py off --ids 1 2
python examples/hand_remote.py recover
```

지원 command:

- `state`: 기본값. 읽기 전용 state 조회
- `free`: 지정 motor 또는 전체 Torque OFF
- `compliant`: `mcc` profile 적용
- `hold`: 정상 P/current로 현재 pose hold
- `save_default`: 현재 pose를 robot-PC 기본 pose 파일에 저장
- `activate`: configure와 target pose 적용
- `pose`: 이름 기반 pose 적용
- `on` / `off`: motor torque 변경
- `recover`: 오류 motor recovery

`--ids`는 `on`, `off`, `free`, `recover`에 사용하고, `--joint`는 `pose`, `hold`,
`activate`, `save_default`에 사용합니다. 초기 자세를 수동으로 조정할 때는
`docs/web.md`의 웹 GUI를 사용합니다. GUI는 `hold` 후 명시적인 `pose` 명령만
전송하며, 실제 기구적 joint limit은 operator가 확인해야 합니다.
