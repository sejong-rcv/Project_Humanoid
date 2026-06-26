# smcho teleop scripts

이 폴더는 Unity `RealTrajectorySend` ZMQ pose를 받아 YOR/Piper 양팔에 쓰기 위한 실험 스크립트 모음이다.

## 파일 역할

- `mujoco_zmq_pose_viewer.py`
  - ZMQ target EE pose와 MuJoCo/URDF 상의 현재 EE를 시각화한다.
  - IK나 joint command 적용은 하지 않는다.
- `zmq_pose_print.py`
  - ZMQ pose를 IK로 풀고 MuJoCo actuated XML의 `data.ctrl`에 적용한다.
  - 실제 로봇에는 command를 보내지 않는다.
- `zmq_robot_receiver.py`
  - 실제 로봇 적용 전용 receiver다.
  - 매 ZMQ frame마다 실제 로봇 joint feedback을 읽고, 그 q를 IK seed와 safety check에 사용한다.
  - `--dry-run`을 주면 실제 `enable()` / `apply()` 없이 joint 적용 직전까지만 pipeline을 확인한다.
- `robot_apply.py`
  - 실제 Piper 한 팔에 joint target을 적용하는 wrapper/helper다.
  - 단독 entrypoint가 아니라 `zmq_robot_receiver.py`에서 사용한다.
- `ik_solver.py`
  - Pinocchio 기반 실시간 IK solver다.
  - `current_q`가 들어오면 그것을 seed로 사용한다.

## 공통 전제

Repo root에서 실행한다.

```bash
cd /Users/sungmincho-kor/Git/Unity-PassthroughCameraApiSamples
```

ZMQ 입력은 기본적으로 아래 endpoint를 사용한다.

```text
tcp://127.0.0.1:5557
```

Unity payload에는 `left`, `right`, `ee_frame`, `buttons`가 있어야 한다. Teleop gate는 기본적으로 양쪽 squeeze를 요구한다.

```text
buttons.left.hand_trigger_pressed == true
buttons.right.hand_trigger_pressed == true
```

`hand_trigger_pressed`가 없거나 false여도 analog `hand_trigger >= 0.5`이면 squeeze로 본다.

## MuJoCo 시각화만 보기

```bash
mjpython rcv_yor/rcv_yor/piper_teleop/scripts/smcho/mujoco_zmq_pose_viewer.py
```

표시 내용:

- world 원점/축
- left/right target EE
- YOR current EE
- left/right base origin

## MuJoCo IK 적용 테스트

```bash
mjpython rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_pose_print.py
```

기본 safety gate:

- 양쪽 squeeze가 눌려야 한다.
- teleop 시작 전 current EE와 target EE 거리의 최대값이 `0.30m` 이하여야 한다.
- squeeze가 풀리면 현재 `qpos`를 hold target으로 잡고 teleop을 pause한다.

주요 옵션:

```bash
--no-require-squeeze
--squeeze-threshold 0.5
--start-max-ee-pos-delta 0.30
--print-every 30
```

## 실제 로봇 dry-run

실제 로봇에 command를 보내기 전에 이 모드로 먼저 확인한다.

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py \
  --dry-run
```

`--dry-run`에서 실행되는 것:

- ZMQ 수신
- 실제 로봇 left/right joint feedback 읽기
- 실제 feedback q를 seed로 IK solve
- current EE와 target EE 차이 cm 출력
- squeeze gate 확인
- EE 시작 gate 확인
- live joint delta gate 확인

`--dry-run`에서 실행하지 않는 것:

- torque enable
- MIT target apply
- hold target apply

실시간 EE 차이 출력 예:

```text
[42] EE delta (waiting) L=12.3cm R=8.7cm max=12.3cm
[43] EE delta (active) L=2.1cm R=3.4cm max=3.4cm
```

출력 빈도는 아래 옵션으로 조정한다.

출력 빈도와 safety threshold는 `zmq_robot_receiver.py` 상단 상수에서 조정한다.

## 실제 로봇 적용

실제 로봇 적용은 dry-run으로 ZMQ, feedback, IK, safety gate가 정상인 것을 확인한 뒤 실행한다.

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py
```

기본 동작:

- 처음에는 feedback만 읽고 torque는 OFF 상태다.
- 양쪽 squeeze가 눌린 상태에서만 진행한다.
- 시작 전 current EE와 target EE의 최대 위치 차이가 `0.30m` 이하여야 한다.
- 조건을 통과하면 torque enable 전 Enter 확인을 한 번 받는다.
- 활성화 후 매 frame 실제 feedback q와 새 IK target q 차이를 확인한다.
- live joint delta가 `0.35rad`를 넘으면 teleop을 pause하고 현재 feedback q를 hold target으로 잡는다.

주요 옵션:

```bash
--host 127.0.0.1
--port 5557
--timeout-ms 5
--dry-run
```

아래 값들은 `zmq_robot_receiver.py` 상단 상수로 조정한다.

```text
DEFAULT_PRINT_EVERY
DEFAULT_DELTA_PRINT_EVERY
DEFAULT_SQUEEZE_THRESHOLD
DEFAULT_START_MAX_EE_POS_DELTA
DEFAULT_MAX_LIVE_JOINT_DELTA
DEFAULT_STREAM_HZ
DEFAULT_STREAM_VEL
DEFAULT_QUAT_ORDER
REQUIRE_SQUEEZE
USE_GRAVITY
CONFIRM_BEFORE_ENABLE
HOME_ON_SHUTDOWN
```

종료 전에 home 대신 `config.py`의 `disable_pose`로 보내고 torque off하려면:

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py --disable-pose-on-shutdown
```

시작 시 `--home-on-start`는 왼팔을 먼저 home으로 보내고, 기다린 뒤 오른팔을 보낸다.

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py --home-on-start
```

## 실제 로봇 환경 의존성

실제 로봇 receiver는 `pyAgxArm`가 설치된 환경에서 실행해야 한다.

이 repo의 기존 문서 기준 설치 예:

```bash
pip install -e /home/jclee/workspace/src/pyAgxArm
```

CAN channel은 `rcv_yor/rcv_yor/piper_teleop/config.py`의 설정을 따른다.

```text
left:  can_left
right: can_right
```

CAN setup은 기존 스크립트를 사용한다.

```bash
bash rcv_yor/rcv_yor/piper_teleop/scripts/setup_can.sh
```

## 안전 체크 순서

실제 로봇에서 권장 순서:

1. Unity ZMQ 송신 확인
2. `mujoco_zmq_pose_viewer.py`로 target EE 좌표 확인
3. `zmq_pose_print.py`로 MuJoCo IK 적용 확인
4. `zmq_robot_receiver.py --dry-run`으로 실제 feedback q, IK, EE 차이 확인
5. 실제 로봇 적용 실행

실제 적용 중 e-stop을 준비한 상태에서 실행한다.
