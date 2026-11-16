# 🌐 Hand control web dashboard

`rcv_hand`는 로컬 브라우저에서 사용하는 웹 대시보드를 제공합니다. Python
backend가 기존 SSH transport를 통해 Robot PC의 hand agent와 통신하며,
브라우저는 serial device에 직접 접근하지 않습니다.

## 실행

```bash
cd /home/tjkim/Documents/ChatGPT/IGRIS-C/rcv_hand
bash scripts/run_hand_web.sh --host igrisc@192.168.99.17
```

브라우저에서 [http://127.0.0.1:8765](http://127.0.0.1:8765)를 엽니다.

설치된 entry point도 사용할 수 있습니다.

```bash
rcv-hand-web --host igrisc@192.168.99.17
```

기본 bind 주소는 `127.0.0.1`이므로 같은 PC의 브라우저에서만 접근합니다.
필요할 때만 `--bind`를 명시적으로 변경합니다.

## 로봇 PC에서 직접 실행 / 부팅 자동 실행

`igris-handd.service`가 `/tmp/igris-hand.sock`을 제공하는 로봇 PC에서는 SSH 없이
기존 데몬의 Unix socket으로 연결합니다. 웹 프로세스는 serial 장치를 열거나
새 데몬을 시작하지 않습니다.

```bash
PYTHONPATH=/home/igrisc/rcv_hand/src /usr/bin/python3 -m rcv_hand.web \
  --transport local --bind 0.0.0.0 --port 8765
```

부팅용 사용자 서비스는 `deploy/igris-hand-web.service`입니다. `igrisc` 계정에서:

```bash
install -m 0644 deploy/igris-hand-web.service ~/.config/systemd/user/igris-hand-web.service
systemctl --user daemon-reload
systemctl --user enable --now igris-hand-web.service
```

로그인 전에도 실행하려면 `loginctl show-user igrisc -p Linger`가 `yes`여야 합니다.
아직 설정되지 않은 로봇에서는 관리자가 `sudo loginctl enable-linger igrisc`를
한 번 실행합니다. 웹 서비스는 데몬 소켓이 생성될 때까지 2초마다 시작을 재시도합니다.
`igris-handd.service`는 기존 system 서비스로 유지하며, 구형
`hand-boot-pose.service`를 함께 실행하지 않습니다.

다른 PC에서는 `http://<로봇 IP>:8765`로 접속합니다. `0.0.0.0`은 서버의 수신
주소입니다. local 모드의 저장된 자세는 웹 서비스 계정의
`~/.config/rcv_hand/default_pose.json`에서 읽습니다. 웹 시작과 브라우저 연결은
상태 조회만 하며, `저장된 자세 불러오기 (Torque ON)`는 사용자가 명시적으로 누릅니다.
현재 daemon은 한 클라이언트씩 처리하므로 기존 조작 PC 웹의 SSH 연결을 먼저
해제합니다. 여러 브라우저는 로봇 웹서버 하나에 접속하면 같은 연결을 공유합니다.

```bash
systemctl --user status igris-hand-web.service
journalctl --user -u igris-hand-web.service -n 30 --no-pager
```

## 기본 작업 순서

기존 저장 자세로 돌아가려면 연결 후 **저장된 자세 불러오기** 버튼을 누릅니다.
확인창 승인 후 Robot PC 사용자의 `~/.config/rcv_hand/default_pose.json`을
SSH로 읽어 6개 관절 값을 검증하고, `HandController.activate(pose_deg=저장값)`로
설정, 오류 검사, Torque ON → 실측 Torque ON 확인 → 저장된 목표각 전송을
순서대로 수행합니다. Drive Mode 정보가 없어도 순서를 바꾸지 않으며, Torque ON
확인이 실패하면 목표각을 전송하지 않습니다. 현재 자세를 유지하는
Normal Hold와 다릅니다. 저장본 누락·손상·SSH 실패 시 activate를 호출하지 않습니다.
코드 기본값이나 캐시 pose로 대체하지 않으며 파일도 덮어쓰지 않습니다.
서버 시작이나 연결만으로는 초기화하지 않으며, 연결 전에는 버튼이 비활성화됩니다.
이 버튼은 실제 손을 움직이므로 손 주변과 접촉 물체를 확인한 후 실행하세요.

1. SSH host와 agent socket을 확인하고 `연결`을 누릅니다.
2. `Normal Hold`를 눌러 정상 P/current 프로파일로 준비합니다.
3. 각 joint의 Target 각도를 입력하고 개별 `적용` 또는 `Target 적용`을 누릅니다.
4. 원하는 초기 자세에서 `현재 자세 저장` 또는 `저장 후 Hold`를 누릅니다.
5. 저장된 pose는 Robot PC의 `~/.config/rcv_hand/default_pose.json`에 기록됩니다.

Target 적용은 입력한 degree 값을 명시적인 `Goal Position`으로 전송합니다.
Torque가 OFF인 joint에는 전송하지 않고 먼저 `Normal Hold`를 요구합니다.
왼손과 thumb joint의 입력 범위는 `[0, 360)`이고, 오른손 `right_mcp`는
물리 joint 기준 signed angle `[-180, 180)`을 사용합니다. 현재 조립 기준으로
MCP 입력 부호는 모터 Goal Position에 그대로 전달하며, 음수 값도 `360°`로
wrap하지 않습니다. `DEFAULT_MCP_AXIS_SIGNS`는 URDF 토크 추정용 좌표계이므로
GUI 명령 변환에 사용하지 않습니다. 이 범위는 좌표계 표현 범위일 뿐 실제
기구적 joint limit을 보증하지 않으므로 operator가 확인해야 합니다. 저장 버튼은
현재 `present_position`을 읽어 기본 자세 파일에 기록합니다.

이 GUI는 자동 관절 추종이나 low-gain placement profile을 사용하지 않습니다.
입력값을 바꾸지 않고 현재 위치를 기본값으로 저장하려면 연결 후 `Normal Hold`를
누르고 바로 `현재 자세 저장`을 누르면 됩니다.

## 제공 기능

- 좌우 손별 joint position, degree, raw count, Torque 상태 표시
- 현재 P gain, Current Limit, Goal Current, 하드웨어 오류 표시
- joint별 Target degree 입력/slider와 개별 적용
- `Torque OFF`, `Normal Hold(500mA)`, 전체 Target 적용
- 현재 자세 저장 및 저장 후 Hold
- 700ms 상태 갱신과 action 중복 실행 방지

웹 서버 종료는 SSH transport만 닫습니다. 종료 전에 필요하면 웹 화면에서
`Torque OFF`를 먼저 실행합니다.
# JSON 실행 설정

`python -m rcv_hand.web --config hand_web.json`을 지원합니다. JSON에는 `host`,
`socket`, `transport`(`ssh` 또는 `local`), `remote_python`(SSH 전용), `bind`, `port` 기본값만 넣습니다. 명시적 CLI
옵션이 우선하며 config 로드는 연결·Torque ON·자세 명령을 실행하지 않습니다.

```json
{"host":"igrisc@192.168.50.247","socket":"/tmp/igris-hand.sock","bind":"127.0.0.1","port":8765}
```
