# smcho teleop scripts

Unity/ZMQ로 들어오는 양팔 target EE pose를 IK로 풀고, Piper/YOR 양팔에 적용하거나 MuJoCo/mjviser로 확인하는 스크립트 모음이다.

## 실행 위치

Repo root에서 실행한다.

```bash
cd /home/jclee/workspace/src/Project_Humanoid
conda activate rcv_yor
```

기본 ZMQ endpoint:

```text
tcp://127.0.0.1:5557
```

## 빠른 체크 순서

### 1. ZMQ 수신 Hz만 확인

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py --zmq-test
```

### 2. IK만 확인

실시간 ZMQ:

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py \
  --ik-test \
  --ik-backend pyroki
```

저장된 trajectory replay:

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py \
  --ik-test \
  --ik-backend pyroki \
  --replay-trajectory rcv_yor/rcv_yor/piper_teleop/scripts/smcho/pyroki_iktest.npy
```

### 3. MuJoCo web viewer

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/mujoco_zmq_pose_viewer.py \
  --ik-backend pyroki \
  --web-port 7070
```

Replay:

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/mujoco_zmq_pose_viewer.py \
  --ik-backend pyroki \
  --replay-trajectory rcv_yor/rcv_yor/piper_teleop/scripts/smcho/pyroki_iktest.npy \
  --web-port 7070
```

브라우저에서 출력된 URL을 열면 target trajectory, target EE frame, IK-result robot EE를 볼 수 있다.

### 4. 실제 로봇 dry-run

로봇에는 command를 보내지 않고 ZMQ, feedback q, IK, safety gate만 확인한다.

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py \
  --ik-backend pyroki \
  --dry-run
```

### 5. 실제 로봇 적용

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py \
  --ik-backend pyroki \
  --home-on-start \
  --home-start-settle-s 1 \
  --disable-pose-on-shutdown \
  --ee-plot-path pyroki_run.png \
  --record-trajectory pyroki_run.npy
```

Replay로 다시 돌리기:

```bash
python rcv_yor/rcv_yor/piper_teleop/scripts/smcho/zmq_robot_receiver.py \
  --ik-backend pyroki \
  --home-on-start \
  --home-start-settle-s 1 \
  --disable-pose-on-shutdown \
  --ee-plot-path pyroki_replay.png \
  --replay-trajectory pyroki_run.npy
```

## 주요 파일

- `zmq_robot_receiver.py`: 실제 teleop entrypoint. `--zmq-test`, `--ik-test`, `--dry-run`, replay/record 지원.
- `pyroki_ik_solver.py`: PyRoki 기반 bimanual IK backend.
- `pinocchio_ik_solver.py`: Pinocchio 기반 IK backend.
- `robot_apply.py`: Piper arm command/apply wrapper.
- `utils.py`: logging, timing summary, replay loading, EE plot, singularity plot util.
- `mujoco_zmq_pose_viewer.py`: mjviser web viewer / native MuJoCo viewer.

## 안전 관련 기본값

자주 조절하는 값은 `zmq_robot_receiver.py` 상단에 있다.

```text
DEFAULT_START_MAX_EE_POS_DELTA = 0.15
DEFAULT_MAX_LIVE_JOINT_DELTA = 0.50
DEFAULT_STREAM_HZ = 40.0
DEFAULT_STREAM_VEL = 1.2
DEFAULT_SQUEEZE_THRESHOLD = 0.8
```

실제 로봇 실행 전 권장 순서:

```text
zmq-test -> ik-test -> mujoco viewer -> dry-run -> real apply
```
