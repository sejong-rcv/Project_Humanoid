# IG17 실기 SDK 클라이언트

이 PC에서 **로봇 내부 제어 PC의 DDS bridge에 접속**하는 구성이다. CAN/IMU/모터 제어기와 WALK_LOW 균형 정책은 로봇 내부에서 벤더 절차로 실행한다. 이 폴더는 로봇 내부 제어 PC를 대체하는 설치본이 아니다.

2026-09-14부터 관절 순서·replay 게인·WALK_LOW 명령 검증·native LowCmd 인코딩은
루트의 `igris-core/igris_core`를 사용한다. 도입 커밋과 적용 범위는
[`INTEGRATION.md`](../../igris-core/igris_core/INTEGRATION.md)에 기록했다.
`run.sh`는 호스트와 컨테이너에 이 소스를 연결하며, bridge 이미지는
`igris-real-client:core-0.3.0`이다. SDK는 기존 `2.1.0.post2`를 유지한다.
새 이미지 빌드는 `./run.sh build`로 수행한다. 코드 수정 후에는 **bridge도 재시작해야**
새 코어가 적용된다. 실행 중인 bridge를 이 도입 작업에서 재시작하지는 않았다.

2026-09-13 점검에서 기존 설정을 그대로 연결할 수 없는 세 가지를 확인하고 수정했다.

| 항목 | 확인과 조치 |
|---|---|
| SDK 실행 환경 | 호스트 Ubuntu 22.04, 벤더 지원 환경 Ubuntu 24.04/Python 3.12. 기존 vanilla 이미지에서 native SDK 2.1.0.post2 + pyzmq 27.1.0 클라이언트 이미지를 빌드했다. ROS overlay를 source하지 않는다. |
| Namespace | `ChannelFactory.Init(0, "igris_c_IG17")` + `LowCmdPublisher("rt/lowcmd", SensorData)` → **`igris_c_IG17/rt/lowcmd`**. SDK의 `resolve()`와 domain 0 실제 상태 수신으로 확인했다. |
| NIC | 벤더 XML은 이 PC에 없는 `eno1`을 지정한다. `ROBOT_NIC`로 실제 인터페이스를 지정한다. 자동 NIC 선택은 하지 않는다. |
| VR→SDK 계약 | 현재 VR이 허리 0–2축을 보내지만 기존 SDK bridge는 이를 거절했다. `--command-waist`를 추가했고 이 런처가 사용한다. 기본 arm-only 호출의 동작은 유지한다. |
| 실기 허리 게인 | 이전 공통 hold 값 대신 로컬 벤더 `configs/controller/params.yaml`의 `kp_real/kd_real` 첫 3축: Kp `[50,50,50]`, Kd `[2,2,2]`를 적용한다. 시뮬 게인은 변경하지 않았다. |
| 팔 게인 | 벤더 MasterArm `softKpKd` 그대로: shoulder/elbow 10/0.05, wrist 5/0.05. VR의 기존 `--gain-scale` 조정은 가능하다. |
| action chunk | 기존 `PoseActionChunk → ActionChunkIK`에 실제 상태 확인, 50 Hz 실행, 로그를 연결했다. 기본은 계획만 수행한다. |

벤더 SDK 근거: [공식 README](https://github.com/robrosinc/igris_c_sdk_public#connecting-to-the-robot), 로컬 `igris_c_sdk_public/cyclonedds/include/igris_c_sdk/channel_factory.hpp`, `igris_c_masterarm_public/igris_c_masterarm_node.cpp`.

## 실행

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
./run.sh build   # 이 PC에서는 이미 빌드됨

# IG17 내부망: 로봇 192.168.99.17, 이 PC 192.168.99.19
export ROBOT_NIC=enx00051bc21a5b   # 이 PC: 192.168.99.19
# export ROBOT_NIC=enp3s0         # 이 PC: 223.195.39.189
export ROBOT_NAMESPACE=igris_c_IG17
export ROBOT_DOMAIN_ID=0
./run.sh probe --seconds 15
```

`probe`는 LowState, RobotState, 기존 native LowCmd를 **구독만** 한다. 송신 명령/서비스는 0이다. SDK 로딩 경로, namespace, NIC, 수신 Hz, 간격 p95/max, 관절 상태, 현재 mode를 출력한다. state 미수신/끊김은 exit 2다. `existing_native_lowcmd_traffic=false`는 해당 native 토픽에서 명령을 보지 못했다는 뜻이다. **ROS 경로의 LowCmd와 idle writer는 이 값으로 배제할 수 없다.** 상태 수신은 LowCmd의 로봇 쪽 reader 매칭이나 실제 제어 수용을 증명하지 않는다.

로봇 내부의 전원·토크·HOME·WALK_LOW는 기존 벤더 운용 절차로 준비한다. 서비스가 필요하면 `./run.sh sdk`가 같은 NIC/domain/namespace로 벤더의 대화형 client를 실행한다. 이 작업 중 실물에 구동용 서비스나 구동 명령을 보내지는 않았다. HOME/토크/WALK_LOW를 자동 실행하는 스크립트는 연결하지 않았다.

벤더 native GUI는 `./run.sh gui`로 실행한다. 기존 이미지의 C++ GUI를 사용하며, LowCmd/CmdVel 발행은 사용자가 Start를 누르기 전까지 정지 상태다.

### BMS 초기화가 3초 뒤 `Request timeout`으로 끝날 때

IG17 운용에는 아래 **native DDS GUI**를 사용한다. ROS GUI의 응답 대기는 이미
60초지만, 배포된 ROS 브리지의 `Ros2Manager::kServiceTimeout`은 3초다.
BMS+모터 초기화는 BMS 응답 → 2초 안정화 대기 → 모터 초기화 순서이므로
ROS 브리지가 먼저 실패를 반환할 수 있다. DDS GUI는 이 ROS 대기 경로를 거치지
않고 실제 서비스 결과를 최대 60초 기다린다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
ROBOT_NIC=enx00051bc21a5b ROBOT_NAMESPACE=igris_c_IG17 ROBOT_DOMAIN_ID=0 ./run.sh gui
```

이 명령은 GUI만 연다. 초기화는 기존 로봇 운용 절차에 따라 사용자가 누른다.
VR 운용 중에는 이 GUI의 LowCmd/CmdVel Start를 누르지 않는다.
timeout은 진행 중인 초기화의 취소를 뜻하지 않으므로 상태와 최종 응답을 확인한다.
ROS 경로 자체의 수정은 로봇 내부 브리지 소스의 대기시간을 초기화 최대 소요시간
보다 길게 조정하고 재빌드해야 한다. 로컬 설치 헤더만 변경해서는 적용되지 않는다.

### ROS 2 GUI

2026-09-13 GUI의 Torque/HOME 실패와 `Disconnected`를 추적했다. `enp3s0`에서는 검색 패킷과 토픽 이름이 보였지만 ROS 상태와 서비스 응답이 오지 않았다. 로봇은 `192.168.99.17`과 `192.168.4.1`을 함께 광고하고 있었다. USB NIC/peer/unicast 설정만으로 즉시 구독하는 검사는 통과했지만, GUI의 늦게 생성된 구독 정보는 `192.168.4.1`로 송신되어 실제 GUI는 미수신이었다.

최종 `igris_c_pixi_env/cyclonedds.xml`: USB NIC `enx00051bc21a5b`, `AllowMulticast=false`, peer `192.168.99.17`, **`DontRoute=true`**. 연결된 대역 밖의 locator를 제외한 뒤 실제 GUI에서 `Connected`, `Environment: REAL`, LowState/IMU 수신을 확인했다. [CycloneDDS 공식 설명](https://cyclonedds.io/docs/cyclonedds/latest/config/network_interfaces.html)에 해당 주소 선택 동작이 설명되어 있다. `Failed to parse type hash` 경고 자체가 실패 원인은 아니다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_pixi_env
pixi shell
source ../igris_c_sdk_public/ros2/install/setup.bash
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/rcv/workspace/Project_Humanoid/igris/igris_c_pixi_env/cyclonedds.xml
python ../real_client/ros_probe.py  # 상태 + 서비스 가용성 + 읽기 전용 parameter 요청
ros2 run igris_c_sdk ros_gui_client --ros-args -p robot_namespace:=igris_c_IG17
```

XML 변경은 GUI를 재시작해야 적용된다. `ros_probe.py`는 Torque/HOME/모드 서비스를 호출하지 않는다. `passed`는 신선한 LowState/RobotState와 Torque/control_mode 서비스 매칭을 뜻한다. 별도 parameter 서비스의 `parameter_response`는 참고 정보이며, 실패해도 GUI 실행을 막지 않는다. 구동 서비스의 실제 응답·명령 수용은 GUI에서 따로 확인해야 한다. 이 XML은 IG17 내부망용이므로 다른 로봇/시뮬레이터에는 해당 대상의 NIC/peer 설정을 사용한다.

```bash
# 터미널 1: 다른 MasterArm/LowCmd 제어기를 종료한 뒤 실행
./run.sh bridge

# 터미널 2: 이 PC에서 HL-IK + VR (로봇의 신선한 WALK_LOW 상태 필요)
./run.sh vr --address <VR_PUBLISHER_PC_IP> --port 5557
# grip을 모두 놓고 두 grip을 다시 누르면 clutch 후 추종한다.
```

### 이 PC + USB Quest 3에서 다시 실행

2026-09-13 운용 충돌 모델은 병합 전 **3,122개 구**다. 파일 변경은 새 VR IK
프로세스에서 읽으므로 기존 VR IK 터미널에서 `Ctrl+C` 후 아래 3번을 다시 실행한다.
이미 실행 중인 퍼블리셔와 브리지는 유지해도 된다. 2번 브리지를 중복 실행하지 않는다.
아래 명령은 로봇이 기존 운용 절차로 WALK_LOW에 준비되어 있다는 전제다.

```bash
# 터미널 1: 기존에 구성된 USB Vuer 컨테이너 + Quest 브라우저
docker start igris-vr-usb
curl --cacert /home/rcv/.local/share/igris-vr/certs/cert.pem \
  --fail --silent --show-error --retry 20 --retry-connrefused --retry-delay 1 \
  --max-time 3 --output /dev/null https://127.0.0.1:8012/ && \
adb -s 2G97C5ZH9B04J1 reverse tcp:8012 tcp:8012 && \
adb -s 2G97C5ZH9B04J1 shell am start -a android.intent.action.VIEW \
  -d 'https://127.0.0.1:8012/?ws=wss://127.0.0.1:8012' \
  -p com.oculus.browser
docker logs --follow --tail 20 igris-vr-usb
```

```bash
# 터미널 2: 로봇 DDS ↔ localhost ZMQ (이미 켜져 있으면 생략)
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
ROBOT_NIC=enx00051bc21a5b ROBOT_NAMESPACE=igris_c_IG17 ROBOT_DOMAIN_ID=0 ./run.sh bridge
```

```bash
# 터미널 3: 기존 VR IK를 Ctrl+C로 종료한 뒤 재실행
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
./run.sh vr --address 127.0.0.1 --port 5557 --hold-waist --arm-tracking off
```

Quest의 VR Start/Enter VR 버튼은 직접 누른다. 두 grip을 모두 놓았다가 다시 함께
누르면 유효한 준비 자세에서 추종한다. `held_pose_invalid`이면 시작 자세의 제약
검사가 실패한 것이므로 VR 진입만으로 추종이 시작되지는 않는다.
`ROBOT_NIC`는 IG17(192.168.99.17)과 연결된 PC NIC(192.168.99.19)이고,
`--address`는 VR 퍼블리셔가 실행되는 PC 주소다. 이 USB 구성에서는 `127.0.0.1`을 쓴다.
`8094`는 저장된 충돌 모델 비교 화면이며 실제 VR 입력 웹은 HTTPS `8012`다.

bridge의 DDS는 host network의 선택 NIC만 사용하고, ZMQ는 localhost **5660(state)/5661(command)**만 사용한다. 현재 sim bridge의 5560/5561과 분리했다. 컨테이너는 vendor simulation entrypoint를 실행하지 않으며 장치 연결, privileged, host IPC가 없다. `igris-IG17-sdk-bridge`라는 고정 이름으로 중복 실행을 거절한다. VR와 chunk를 동시에 실행하지 않는다.

VR의 HL-IK와 chunk의 cuRobo는 `/home/rcv/workspace/curobo/.venv/bin/python`을 쓴다. 다른 설치는 `IK_PYTHON`으로 지정한다. `igris_curobo/.venv`에는 현재 패키지가 설치되지 않아 기본으로 사용하지 않는다. 실기 런처에서는 `--sim`을 거절한다. 저장된 q를 보내는 `replay-q`는 아래의 별도 CPU 컨테이너를 사용하며 `IK_PYTHON`의 영향을 받지 않는다.

## 명령 계약과 중단

```python
import igris_c_sdk as sdk
sdk.ChannelFactory.Instance().Init(0, 'igris_c_IG17')
publisher = sdk.LowCmdPublisher('rt/lowcmd', sdk.QosProfile.SensorData())
```

native SDK에는 namespace를 중복해서 토픽명에 넣지 않는다. ROS 2 노드는 `/igris_c_IG17/rt/lowcmd`와 `igris_c_sdk/msg/LowCmd`를 사용하며 DDS 와이어 이름/타입이 native와 다르다. 양쪽은 로봇 bridge가 지원하는 별도 입력 경로다.

- 31축 SDK 순서: 0–2 waist yaw/roll/pitch, 3–8 left leg, 9–14 right leg, 15–21 left arm, 22–28 right arm, 29–30 neck. 단위 rad, rad/s, m. pose quaternion은 wxyz.
- `kinematic_modes=[PJS]*5`. PJS 관절 각도를 `motors[i].q` 필드에 담는 SDK 계약이다. wrist/waist의 PJS→실제 병렬 모터 변환은 벤더 JointManager가 수행한다. MS 플래그로 바꾸거나 MasterArm 센서 부호를 다시 곱하지 않는다.
- 실제 상태는 `LowState.joint_state()`를 읽는다. `motor_state()`의 병렬 모터 각도를 IK 입력으로 쓰지 않는다.
- 실기 bridge는 허리+팔 q/kp/kd만 발행한다. **다리·목 q/kp/kd=0, 전체 dq/tau=0**. HandCmd, CmdVel은 발행하지 않는다. 베이스는 WALK_LOW의 자유 베이스다.
- 상태 및 RobotState가 각각 300 ms 이내이며 WALK_LOW일 때만 명령을 보낸다. 시작/재접속 시 명령과 측정 상체 차이가 0.1 rad 이내여야 한다. 비정상 수치, 잘못된 길이, 비-PJS, 비소유 관절 게인, 과도한 게인/관절 점프, 오래된 명령 timestamp를 거절한다.
- VR 입력 상실/grip 해제/STOP은 마지막 유효 위치 **hold**다. 입력 프로세스 종료 후에도 bridge는 신선한 WALK_LOW 상태가 유지되는 동안 그 hold를 발행한다. 전원 차단이 아니다. bridge 자체 종료/상태 상실/모드 이탈은 발행을 중단하고 로봇의 벤더 watchdog에 맡긴다. 현장에서는 비상정지와 벤더 모드 절차를 사용한다.

## 저장된 cmd_q 재생

### Cartesian 경로를 유지하는 오프라인 평활화

`smooth_replay.py`는 기존 q의 FK를 torso 기준 양손 EE 경로로 변환하고, 위치와
부호가 연속인 quaternion을 평활화한다. 기록된 팔 자세를 평활화한 seed가 목표에
충분히 가깝다면 유지하고, 필요한 점만 torso-root 팔 IK로 보정한다. 허리는 별도
기록 궤적이며 IK 최적화에 포함하지 않는다. 관절 knot 사이에는 quintic spline을
사용하고 시작·끝의 속도/가속도를 0으로 만드는 시간 매핑을 적용한다.

기본 목표는 원본 q의 FK 대비 5 mm/2° 이내, 속도 0.3 rad/s, 가속도 1 rad/s²,
jerk 5 rad/s³다. 필요하면 재생시간을 늘리고 50 Hz NPZ로 저장한다. 원본 VR 목표가
아닌 **기존 명령 q의 FK 경로**를 기준으로 오차를 계산한다. 연속 spline 도함수의
상한, 최종 50 Hz 명령, 관절/벤더 제한, torso·pelvis FK 오차, 0.01 rad 이하 간격의
자기충돌 구간 검사를 통과해야 `smoothed_replay.npz`가 생성된다.

`--state-log`에는 같은 q 기록을 끝까지 재생한 `execution.jsonl`을 준다. 인접한
`result.json`의 approach 시간을 이용해 프레임을 맞추고 명령 일치를 검사한다.
하체·목은 그때의 **실측 기록**으로 검사하므로 미래 WALK_LOW 자세나 물리적 균형을
보증하지 않는다. 실제 재생기는 기존처럼 현재 하체와 상태를 다시 검사한다.
이 도구는 로봇 소켓을 만들지 않고 게인, LowCmd 주기, dq 계약을 변경하지 않는다.

```bash
cd /home/rcv/workspace/Project_Humanoid
SOURCE_Q=outputs/lerobot_replay_q_export_20260914/inferred_hmd_vendor_kd5.npz
STATE_LOG=/home/rcv/igris_real_logs/20260914_035518_replay_q/execution.jsonl
SMOOTH_OUT=outputs/cartesian_smooth_replay_20260914
export PYTHONPATH="$PWD/igris/igris_curobo/src:$PWD/igris-core/igris_core"

# 기존 CUDA 환경에서 FK와 오프라인 IK
(
set -e
for STAGE in prepare solve; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/rcv/workspace/curobo/.venv/bin/python igris/real_client/smooth_replay.py \
    "$SOURCE_Q" --state-log "$STATE_LOG" --output "$SMOOTH_OUT" --stage "$STAGE"
done

# 두 단계가 성공한 뒤, 분리된 CPU 환경에서 최종 검사/출력
docker run --rm --network none --read-only --tmpfs /tmp \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH \
  -v "$PWD:$PWD:ro" -v "$PWD/outputs:$PWD/outputs" --workdir "$PWD" \
  igris-real-client:replay-0.3.0 igris/real_client/smooth_replay.py \
  "$SOURCE_Q" --state-log "$STATE_LOG" --output "$SMOOTH_OUT" --stage finalize
)
```

생성된 파일은 기존 `./run.sh replay-q <smoothed_replay.npz> --gains-config ... --approach`
명령으로 검사할 수 있다. `--execute`가 없는 검사는 실기 송신을 하지 않는다.

### 원본 또는 평활화된 q 파일 재생

`replay-q`는 EE IK를 다시 풀지 않고 export NPZ의 `q_command_rad`를 읽는다.
`./run.sh build-replay`로 `igris-real-client:replay-0.3.0` 이미지를 먼저 빌드한다.
이 이미지는 기존 SDK 이미지 위에 CPU FK/충돌 검사 의존성을 설치한다.
호스트 cuRobo 환경이나 실행 중인 DDS bridge 이미지/컨테이너는 변경하지 않는다.
기존 `replay-q ... --gains-config ... --approach --execute` 명령 형식은 동일하다.
입력 NPZ와 gains TOML은 `Project_Humanoid` 안에 둔다. 해당 프로젝트는 읽기 전용으로,
`Project_Humanoid/outputs`와 `REPLAY_LOG_ROOT`(기본 `~/igris_real_logs`)만 쓰기 가능하게 마운트한다.
따라서 사용자 지정 `--output`도 이 두 출력 폴더 안에 지정한다. `--execute`가 없으면
파일 검사만 하며 로봇 소켓을 만들지 않는다. 시작 출력과 `result.json`에 Python/libc/NumPy
버전을 기록한다.
초기 DISARMED 0값을 제외하고, 정지 이력이 없는 연속 FOLLOWING 구간(기록된 초기 접근
포함)을 timestamp 기준으로 50 Hz 선형 재표본화한다. 실패 IK 후보는 사용하지 않는다.

```bash
# 터미널 1: 기존 VR/MasterArm/GUI LowCmd 발행을 중지한 상태. 이미 bridge가 켜져 있으면 생략.
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
ROBOT_NIC=enx00051bc21a5b ROBOT_NAMESPACE=igris_c_IG17 ROBOT_DOMAIN_ID=0 ./run.sh bridge
```

```bash
# 터미널 2: --execute를 빼면 파일 검사만 하며 로봇 socket도 만들지 않는다.
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
ROBOT_NAMESPACE=igris_c_IG17 ./run.sh replay-q \
  /home/rcv/workspace/Project_Humanoid/outputs/lerobot_replay_q_export_20260914/inferred_hmd_vendor_kd5.npz \
  --approach --execute
```

송신 목적지는 bridge의 domain 0 `igris_c_IG17/rt/lowcmd`다. SDK PJS 순서로 허리
3축과 팔 14축만 명령하고, 다리/목 gain 및 전체 dq/tau는 0이다. 팔 게인은 기록의
조건과 독립적으로 로컬 TOML에 저장된 값을 적용한다. 좌우 값이 달라도 그대로 반영한다.
허리 yaw/roll/pitch 역시 같은 TOML에서 읽으며, 현재 설정은 50/2다.
목은 사용자 요청대로 명령하지 않는다. NPZ 이름의 `vendor_kd5`는 현재 송신 게인을 뜻하지 않는다.

게인은 같은 폴더의 `replay_gains.toml`에서 관절별 `[motion.gains.left_shoulder_pitch]`
형식으로 수정한다. 기본 파일은 작업 디렉터리와 무관하게 자동 선택된다.
다른 프로필은 `--gains-config /absolute/path/gains.toml`로 선택한다.
CLI는 시작 시 TOML을 읽고 검증하며, 실행 중에는 재로드하지 않는다. 설정을 수정한 뒤
재생기를 다시 실행해야 반영된다. 사용한 원문은 실행 로그 폴더의 `replay_gains.toml`에
저장하고, 실제 17축 Kp/Kd는 초기 출력과 정상 종료/거절 시 `result.json`에도 기록한다.

관절 누락/오타·중복 별칭, 목·다리 항목 추가, 음수·NaN·문자·불리언, Kd > 5는
로봇 socket을 열기 전에 거절한다. `igris_core.upper_body_gains`가 검사와 배열 변환을 맡는다.
기존 preset에서 추정한 native bridge Kp 상한(어깨 pitch 200 등)은 이 경로에서 사용하지 않는다.
Kp 400도 설정한 관절에 그대로 전달된다. 이는 제조사가 보증한 최대 게인이라는 뜻은 아니다.
팔 Kd ≤ 5는 사용자가 정한 제약으로 유지한다. 이 TOML은 VR/chunk의 게인을 바꾸지 않는다.
다리·목 제어 제외와 상태 신선도·PJS·명령 변화량·충돌·추종 오차 검사는 유지한다.
기존 bridge 프로세스는 이전 코드를 메모리에 보관하므로 재생기만 다시 실행하면
여전히 이전 상한으로 거절될 수 있다.

현재 상체가 정지 상태(dq≤0.05 rad/s)여야 한다. `--approach`가 없으면 기록 시작
자세와 `--start-tolerance-rad` 이내에서만 시작한다(기본 0.05 rad).
시작 자세는 검사 출력 `first_q_sdk17`에서 확인한다.
`--approach`를 주면 현재 실측 자세에서 기록 시작 자세까지 quintic 관절 보간으로
이동한 후 기록된 204.22초를 재생한다. 진입 속도는 최대 0.3 rad/s, 가속도는
1 rad/s²이며 전체 진입 구간을 송신 전에 관절 제한·자기충돌 검사한다. 실행 중에도
실측 하체를 반영하여 검사하고, 진입 완료 시 기록 시작 자세와 지정 허용오차 이내인지
확인한 뒤 본 replay로 넘어간다. 충돌하면 다른 경로를 임의로 생성하지 않고 거부한다.

이 0.05 rad는 재생기에서 정한 초기값이며 벤더 사양이 아니다. 2026-09-14 IG17의
오른쪽 어깨는 정지 상태에서도 0.0536 rad의 명령–실측 오차가 남아 접근 완료 판정에 걸렸다.
이 경우 `--start-tolerance-rad 0.06`을 명시하면 0.06 rad(3.44°) 이내의 접근을 허용한다.
q·게인·충돌 기준·실행 중 0.5 rad 추종오차 정지 기준은 변하지 않는다.
옵션은 0 초과 0.1 rad 이하만 허용한다. 상한 0.1 rad도 현재 Python bridge의 첫 명령
판정값과 맞춘 소프트웨어 제약이며 벤더 기구적 관절 제한이 아니다.
`result.json`은 시작 허용오차, 시작 시 위치오차·속도와 해당 관절, 접근 완료 최대오차와
해당 관절을 기록한다. 속도 부족/위치 부족 오류 메시지를 구분한다.

```bash
ROBOT_NAMESPACE=igris_c_IG17 ./run.sh replay-q \
  /home/rcv/workspace/Project_Humanoid/outputs/lerobot_replay_q_export_20260914/inferred_hmd_vendor_kd5.npz \
  --approach --start-tolerance-rad 0.06 --execute
```

bridge의 `rejected=N`은 기동 이후 누적 거절 횟수다. 같은 N이 반복돼도 새로운 거절이
발생했다는 뜻은 아니다. `publishing=True`는 마지막 유효 명령을 계속 보내는 hold 상태일
수도 있다. 원인은 bridge의 `command rejected: ...` 줄과 재생기의 `result.json`에서 확인한다.

`Floating point exception`은 Python 예외 처리로 복구되지 않는 SIGFPE 프로세스 종료다.
이 경우 `result.json`이 없을 수 있다. `run.sh replay-q`는 import 중에도 faulthandler를
켜며, 실행 시작 후의 치명적 오류는 해당 실행 폴더의 `native_fault.log`에 Python 스택을
기록한다. 정상 실행이면 이 파일은 비어 있다. `execution.jsonl`은 줄마다 flush한다.
이는 진단 보강이며 네이티브 오류 자체를 해결하거나 자동 재시작하는 기능은 아니다.

2026-09-14에는 실기 소켓 없이 저장된 관절 구간의 FK/충돌 검사에서도 SIGFPE가 재현됐다.
호스트 Python 3.11/glibc 2.35의 `cos()` 내부에서 유한한 입력에 대해 예외 마스크가
비정상인 MXCSR와 스택 임시값을 코어 덤프로 확인했다. 입력 q, Kp/Kd 또는 충돌 임계값에
대한 Python 거절과는 다른 오류다. `replay-q`를 Ubuntu 24.04/Python 3.12/glibc 2.39
환경으로 분리한 것은 이 호스트 네이티브 경로를 피하는 조치다. 컨테이너도 CPU와 커널은
공유하므로 이 조치만으로 CPU/RAM 문제를 배제하거나 오류 원인이 완전히 확정됐다고
볼 수 없다. 게인, 관절 제한, 5 mm 구체 여유, 구간 검사, 20 ms 검증 예산은 유지한다.
오프라인 비교 및 재현 근거: `outputs/replay_native_debug_20260914/REPORT.md`.

패키지의 저장된 HOME 기준 진입은 9.34초, 최대 속도 0.2995 rad/s, 가속도
0.0988 rad/s²로 오프라인 검사를 통과했다. 실제 HOME은 현재 상태에서 다시 계산한다.
**HOME 자세와 HOME 제어 모드는 다르다.** 자세는 HOME이어도 되지만 벤더 제어 모드는
WALK_LOW여야 한다. `--approach`가 모드/토크 서비스를 호출하지는 않는다.

URDF/벤더 polygon과 속도 제한을 사전 검사하고, 실행 시 신선한 namespace/WALK_LOW,
상체 추종 오차, 현 하체를 포함한 자기충돌 및 20 ms 검증 예산을 검사한다.
최대 50 ms 이상 executor 지연은 중단한다. 종료 또는 Ctrl+C 후 bridge가 마지막
유효 위치를 hold하며, bridge/상태/모드 자체가 사라지면 벤더 watchdog이 처리한다.
`command validation exceeded 20 ms`는 IK 실패나 충돌 판정이 아니라 해당 프레임의
상태 수신·검사·충돌 거리 계산이 시간 예산을 초과했다는 뜻이다. 충돌 구체 간 거리는
SciPy `cdist`로 계산하며 구체·무시 쌍·0.01 rad 구간 샘플링을 유지한다.
현재 기본 버퍼는 구체당 2.5 mm, 두 링크 합산 5 mm다. IK, replay, VR feedback은
`DEFAULT_SELF_COLLISION_BUFFER_M`를 공유한다. cuRobo 런타임 모델을 만들 때도 이 값으로
패키지 YAML의 기존 5 mm/구체 값을 덮어쓴다. 명시적으로 다른 값을 지정한 실험은 그 값을 따른다.
주의: 원본 YAML과 CAD 재피팅 도구의 5 mm/구체 값은 기존 형상 피팅 기준으로 보존했다.
몸통·상완 구체는 CAD 안쪽에 있으며 기존 피팅은 최대 4.5 mm의 표면 커버 오차를 허용한다.
따라서 새 합산 5 mm는 구체 사이의 판정 여유이며, CAD/실물 표면 사이의 최소 5 mm 보장이 아니다.
충돌 유무 검사에서는 상대 링크의 buffered AABB와 겹치지 않는 구체만 먼저 제외한다.
관통 가능성이 있는 모든 구체는 유지하며, 시각화용 최근접 간격 계산은 전체 구체를 사용한다.
FK는 yourdfpy의 동일한 관절 변환을 부모부터 한 번씩 합성하여 공통 경로의 중복 계산을 줄인다.
`execution.jsonl`의 `timing`과 `result.json`의 `validation_timing_ms`에 단계별
평균/p95/p99/최대를 남긴다. 충돌 또는 시간 초과로 거부한 명령은 송신하지 않고
`rejected_sample`에 이전 명령·후보·실측 q와 검사 시간을 저장한다.
초기 진입 시뮬레이션의 명령 시간까지 보존하는 것이며 원본 91.8초로 압축하지 않는다.
재표본화한 이 파일의 최대 속도는 0.50005 rad/s, 유한차분 가속도는 4.587 rad/s²다.
가속도를 2 rad/s²로 다시 최적화하는 기능은 아니다.

검증: loader/gain/state/진입, 로컬 FakeRobot 정상 실행과 강제 시간 초과·충돌 정지,
공유 FK/VR feedback/torso 및 접촉 경계 관련 20개 테스트 통과(기존 CUDA chunk 통합 검사 1개 제외).
기존·수정 충돌 검사 비교 240개 자세 및 240개 관절 구간에서 결과 동일, 최소 간격 차이 1e-12 m 미만.
native bridge 코드는 유지했고 이 수정 검증에서 실기 송신이나 구동 서비스를 실행하지 않았다.

2026-09-14 합산 10 mm 설정의 별도 프로세스 FakeRobot 재생에서는 6,731개 명령을 49.9995 Hz로 발행했고
검사 시간 평균/p95/p99/최대는 4.21/7.15/8.73/12.40 ms였다. 이후 134.62초에서
몸통–오른쪽 전완의 기존 안전거리 기준에 걸려 중단했다. 수정 전 검사도 동일 판정이다.
따라서 이 기록의 실기 전체 완주를 검증한 것은 아니다. 상세 근거는
`outputs/replay_guard_latency_20260914/REPORT.md` 및 해당 폴더의 결과에 저장했다.

이후 사용자 요청으로 합산 여유를 5 mm로 변경했다. 같은 시작 상태를 사용한
213.48초 분량의 오프라인 관절 구간 검사 10,674개가 모두 통과했고, 기존 최악 지점은
새 기준 대비 +4.191 mm였다. 관련 CPU/CUDA 회귀검사 38개 통과, 별도 chunk 통합 검사
1개 제외. 실기 재생은 수행하지 않았다. 결과와 CAD 근사 한계는
`outputs/replay_clearance_5mm_20260914/REPORT.md`에 정리했다.

## WALK_LOW Motion 100 Hz replay

`replay-motion`은 `igris_core.Motion.walk_low`를 사용한다. 접근은 `servo()`의
quintic 보간, 본 재생은 `JointTrajectory` 전체의 연속 quintic 보간이다.
waypoint마다 `servo()`를 다시 시작하지 않으므로 내부 지점에서 반복 정지하지 않는다.
기존 `replay-q`는 그대로 50 Hz다. 31축 패킷 중 허리+팔 17축만 명령하고,
다리/목의 q/dq/tau/kp/kd는 0으로 유지한다. WALK_LOW 정책과 free base는 유지된다.

기존 bridge 터미널을 Ctrl+C로 종료한 뒤 같은 NIC와 namespace로 다시 실행한다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
ROBOT_NIC=enx00051bc21a5b ROBOT_NAMESPACE=igris_c_IG17 ./run.sh bridge --command-hz 100
```

다른 터미널에서 먼저 dry-run한다. 아래 파일 경로는 전체 검증을 통과한 파일을 쓴다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
ROBOT_NAMESPACE=igris_c_IG17 ./run.sh replay-motion \
  /home/rcv/workspace/Project_Humanoid/outputs/motion_walk100_20260914/motion_100hz.npz \
  --gains-config /home/rcv/workspace/Project_Humanoid/igris/real_client/replay_gains.toml \
  --approach --start-tolerance-rad 0.1
```

실행할 때만 마지막에 `--execute`를 추가한다. `--execute` 없이 로봇 소켓은 만들지 않는다.
현재 namespace/WALK_LOW/신선한 상태, 시작 추종 오차, 매 프레임 현 하체를 포함한
자기충돌·관절 제한, 검증 20 ms와 deadline 지연 50 ms를 확인한다. bridge가 100 Hz
arrival 방식이라고 알리지 않으면 publisher를 열기 전에 거절한다. bridge의 디폴트는
50 Hz이며, 송신자의 설정만 100으로 바꿔서는 전체 경로가 100 Hz가 되지 않는다.
사용자가 수정한 `replay_gains.toml`은 그대로 읽고 기본값으로 덮어쓰지 않는다.

`~/igris_real_logs/<timestamp>_replay_motion/`에 실행 q/실측 q,
`motion_timing.json`의 실제 송신시각·검증시간·lateness,
`result.json`의 완료/중단 사유와 skipped_samples를 남긴다.
100 Hz 증가는 샘플 간 계단을 줄인다. 시간 단축은 파일의 시간축을 별도로 다시
설계한 결과다. 이 파일은 v<=0.5 rad/s, a<=3 rad/s², jerk<=100 rad/s³ 기준이다.
기존 느린 파일의 jerk<=5보다 빠른 설정이며 실물의 체감 부드러움은 별도로 확인해야 한다.

새 파일 생성은 로봇 I/O 없는 `fit_motion_limits.py` → `build_motion_replay.py` 순서다.
fit은 기존 Cartesian IK knot를 제조사 scalar/polygon 안에서 국소적으로 다시 맞추고,
build는 현재 URDF로 EE 오차와 5 mm 구체 여유의 전 경로를 독립 검사한다.
`Motion`의 제조사 elbow 하한은 −2.000 rad이며 RCV URDF의 −2.0944 rad보다 좁다.
이전 기록의 약 −2.074 rad는 그대로 통과시키지 않는다. 이번 보정의 사용자 허용
범위는 원본 EE 기준 15 mm·2°이고 허리 궤적은 그대로 유지한다.

## Action chunk

입력은 **torso-frame 절대 pose chunk**다. `TorsoArmIK`가 팔 14축만 풀며, waist yaw는 별도 명령이고 roll/pitch는 0이다. 이미 주어진 임의 관절 배열을 무검증 재생하지 않는다.

```python
import numpy as np
np.savez("pose_chunk.npz",
         left=left_xyz_wxyz,     # (K,7), t=dt, 2dt, ... Kdt
         right=right_xyz_wxyz,   # (K,7)
         waist_yaw=waist_yaw,    # (K,), SDK yaw rad
         dt_s=0.05, frame="torso")
```

```bash
./run.sh chunk /absolute/path/pose_chunk.npz            # 관측 + IK + 검증만
./run.sh chunk /absolute/path/pose_chunk.npz --execute  # 새로운 관측으로 다시 계획 후 재생
```

`frame`이 없거나 pelvis인 NPZ는 거절한다. 기존 데이터는 `T_T_E = inverse(T_P_T) @ T_P_E`로 명시적으로 변환해야 한다. 시작 waist roll/pitch 실측은 0에서 0.01 rad 이내여야 하며, 계획 시작 명령은 0으로 둔다.

실기 실행은 정지에 가까운 시작(dq≤0.05 rad/s), 올바른 namespace/WALK_LOW, 신선한 상태가 필요하다. 팔+허리 속도 0.5 rad/s, 가속도 2 rad/s², 기존 관절/병렬 safe polygon/자기충돌 검사, 원래 chunk 시간축을 유지한다. 50 Hz 시간축에 맞지 않는 전체 길이는 거절한다. 계획 중 상체가 0.01 rad 넘게 이동하면 재계획을 요구한다. 실행 중 현재 하지·목 기하로 다시 검사하며, 지연 50 ms 초과, 한 프레임 검증 20 ms 초과, 추종 오차나 slew에 의한 경로 변형이면 중단한다.

현재 진입점은 **한 chunk를 재생하고 hold**한다. 마지막 속도는 ≤0.02 rad/s여야 한다. 움직이는 마지막 knot를 가진 연속 정책 출력은 별도의 chunk 교체/감속 운용이 필요하며, 이 진입점이 receding-horizon 제어기를 구현한 것은 아니다. 카메라/Unity/world-frame pose, gripper action은 사전 변환이 필요하다. `~/igris_real_logs/<time>/`에 계획, 실행 명령/측정 q, 종료 사유를 기록한다.

## 현재 증거와 남은 확인

로컬 SDK import/토픽 해석, native DDS 왕복 및 모드 이탈 차단, 실기 VR의 FakeRobot grip 테스트, action chunk의 cuRobo/FakeRobot 테스트는 `VALIDATION.md`에 기록한다. 이것은 실제 균형·추종·접촉 성능의 증거가 아니다.

2026-09-13 초기 조회는 미수신이었으나 이후 실제 IG17 연결에서 native 및 ROS 상태 수신을 확인했다. 수정된 ROS 설정으로 10초 동안 LowState 12,063건, RobotState 89건, 읽기 전용 parameter 응답을 받았다. Torque/control_mode 서비스 매칭도 확인했다. 실물 구동 명령은 보내지 않았으므로 명령 수용·움직임·추종 성능 검증은 남아 있다.

로컬 벤더 복사본은 `end_effector.type=none`인데 cuRobo 자산은 RCV hand와 그 TCP 기하를 사용한다. IG17의 실제 손 장치·고정 자세·TCP, IMU 장착 보정, 최신 로봇 내부 params/URDF/safe-set/정책 버전은 아직 확인하지 못했다. 이를 확인하기 전에는 **vanilla와 완전 일치 / 실기 검증 완료**로 판단할 수 없다. 현재 튜닝을 위해 기존 벤더 설정, onboard controller, CAN/IMU, 정책, sim 컨테이너 또는 PyRoki를 수정하지 않았다.

VR 기본 경로도 torso arm IK와 직접 HMD yaw 매핑을 사용한다. 별도 `--separate-waist` 플래그는 필요 없다. 양손 controller를 몸과 함께 회전하면 torso 기준 팔 목표는 유지된다. HMD를 몸의 대용으로 쓰므로 머리만 돌리는 동작은 몸통 회전과 구분되지 않는다. 상세 계약: [torso 전환 보고서](../docs/vr_torso_arm_decoupling_2026-09-13.md).

2026-09-17부터 `run.sh vr`는 HL-IK `PipelineIK`와 full/seed_42 학습 prior를 기본으로 쓴다.
waist roll/pitch target은 0, HMD yaw는 별도 waist 명령이며 팔 IK는 고정 torso 기준이다.
controller pose 변환식·checkpoint·30 Hz 이력·현재 검증 범위는
[HL-IK VR 안내](../docs/hl_ik_vr_teleop.md)에 있다. 이전 solver는 `--ik-backend curobo`다.
