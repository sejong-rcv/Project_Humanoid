# RCV hand 재현 설정

## 로봇 PC 상주 웹서버 (2026-10-03)

`ssh Igris-c`의 `igrisc` 계정에서 웹서버를 실행합니다. 접속 주소는
`http://192.168.50.247:8765`, 서버 bind는 `0.0.0.0:8765`입니다.

- system 서비스 `igris-handd.service`: 기존 serial 장치 단독 소유자.
- user 서비스 `igris-hand-web.service`: `/tmp/igris-hand.sock`에 local RPC로 연결.
- `Linger=yes`와 user 서비스 enable로 로그인 없이 부팅 자동 실행.
- 구형 `hand-boot-pose.service`는 disabled/inactive 상태 유지.

웹은 `/home/igrisc/rcv_hand/src/rcv_hand`에서 실행하며 daemon의 기존
`agent.py`, `controller.py`, `device.py`, `remote.py`를 덮어쓰지 않습니다.
웹 시작·상태 연결은 Torque ON/자세 명령을 보내지 않습니다. 저장된 init pose는
`/home/igrisc/.config/rcv_hand/default_pose.json`을 그대로 사용합니다.

```bash
ssh Igris-c 'systemctl --user status igris-hand-web.service --no-pager'
ssh Igris-c 'journalctl --user -u igris-hand-web.service -n 30 --no-pager'
# 웹서버만 재시작 (handd는 유지)
ssh Igris-c 'systemctl --user restart igris-hand-web.service'
```

서비스 템플릿은 `modules/rcv_hand/deploy/igris-hand-web.service`입니다.
이전 조작 PC 서버를 실행할 필요 없이 로봇 주소를 브라우저에서 열면 됩니다.
현재 daemon은 한 클라이언트 연결을 순서대로 처리하므로, 조작 PC의 기존 SSH
웹서버를 동시에 연결하지 않습니다. 기존 연결이 소켓을 점유하면 새 웹 연결은
timeout될 수 있습니다. 이번 이전 후 로봇 웹에서 6개 모터 상태 조회, 오류 ID 없음,
기존 목표각·Torque 상태·저장 pose 파일 유지 및 handd PID 유지를 확인했습니다.
서비스 enabled/active와 `Linger=yes`를 확인했으며 로봇 재부팅 시험은 수행하지 않았습니다.

## 조작 PC

저장소 루트에서 `uv sync --locked --extra gui --extra dds` 후:

```bash
uv run python -m rcv_hand.web --config config/hand_web.json
```

config는 `host=igrisc@192.168.50.247`, `socket=/tmp/igris-hand.sock`,
`bind=127.0.0.1`, `port=8765`입니다. CLI의 `--host`, `--port` 등이 JSON보다 우선합니다.
SSH 인증/키는 저장소에 포함하지 않습니다. 시작만으로 연결하거나 모터를 움직이지 않습니다.

## 로봇 PC 전제

동일한 `modules/rcv_hand` commit을 설치한 로봇 PC에 Dynamixel SDK와 serial 장치
권한이 필요합니다. SDK는 로봇에 `rcv-hand[hardware]`로 설치합니다. 데몬은
`python -m rcv_hand.agent --daemon --socket /tmp/igris-hand.sock` 방식이며,
기존 `igris-handd.service` 또는 다른 serial owner와 중복 실행하지 않습니다.
2026-10-03 확인한 서비스는 `/home/igrisc/rcv_hand`에서 `--watchdog-interval 0.5`로
실행되며 `--activate`가 없습니다. `--activate`를 추가하면 기동 시 Torque ON/자세
이동을 유발하므로 웹서버 자동 실행에 사용하지 않습니다. 웹 설치는 기존 handd를
변경·재시작하지 않고 별도 user service만 등록합니다.

모터 ID는 왼 MCP/CMC/IP=4/5/6, 오른 MCP/CMC/IP=1/2/3입니다.
기본 장치·전류·gain·watchdog 코드는 고정한 rcv_hand submodule에 포함됩니다.
웹의 `init_pose`는 저장값을 읽고 명시적 Torque ON 확인 후 Goal Position을 보냅니다.

## 저장된 기본 자세

`config/hand_default_pose.json`은 2026-09-23 로봇에서 읽은
`/home/igrisc/.config/rcv_hand/default_pose.json`의 백업입니다. counts_per_rev=4096,
degree 및 raw 값을 함께 보존했습니다. 출고 기본값이나 다른 핸드의 보편적인 안전
자세가 아닙니다. 새 로봇의 motor ID·Homing Offset·기구 조립을 먼저 확인하세요.
이 파일은 EEPROM Homing Offset 백업이 아니며 EEPROM을 변경하지 않습니다.

동일 로봇에서 파일 복원을 원할 때만, 기존 파일을 백업하고 별도로 복사합니다.
아래 명령은 **이번 작업에서 실행하지 않았으며**, 다음 init/activate 목표가 바뀝니다.

```bash
ssh igrisc@192.168.50.247 'cp -n /home/igrisc/.config/rcv_hand/default_pose.json /home/igrisc/.config/rcv_hand/default_pose.before_restore.json'
scp config/hand_default_pose.json igrisc@192.168.50.247:/home/igrisc/.config/rcv_hand/default_pose.json
```

웹의 저장 버튼은 로봇 측 파일을 갱신합니다. 저장소 백업은 자동 갱신되지 않습니다.
웹 서버만 재시작하더라도 GUI 연결은 해제됩니다. 시험 중인 8125나 8765를 자동 종료하는
스크립트는 제공하지 않습니다.
