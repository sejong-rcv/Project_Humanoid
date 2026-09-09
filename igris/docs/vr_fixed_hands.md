# WALK_LOW, 고정 hand 양팔 VR 운용

현재 목표는 자유 베이스 로봇이 WALK_LOW에서 균형을 유지한다는 전제 아래, 양손으로 박스 양쪽을 누르는 작업이다. 베이스를 물리적으로 고정하거나 weld하지 않는다.
`igris-vr-teleop`은 이 조건의 14축 양팔 position teleoperation 진입점이다.
기본은 HMD/controller 기반 독립 양손 목표이며, 박스용 양손 관계 보정은 선택 옵션이다.
실물 박스 접촉이나 로봇 구동은 아직 검증하지 않았다.

## masterarm 대체 범위

| 기능 | 구현 상태 |
|---|---|
| 양팔 위치·방향 추종 | Quest pose → 상대 좌표 보정 → cuRobo IK → 기존 monitor/controller |
| 현재 자세에서 시작·다시 잡기 | 두 grip을 놓은 뒤 함께 누르면 보정. 재시작은 유지 중인 명령 자세 기준 |
| 고정 hand | HandCmd를 발행하지 않음. 손 모양·고정은 기존 장치/운용으로 먼저 준비 |
| masterarm 통신/PD | 공식 native SDK LowState/LowCmd, arm-only soft gains, dq/tau=0 |
| 하지·waist·neck | 명령 gain=0, IK의 비활성 관절 FK·충돌 모델은 측정 자세로 갱신 |
| WALK_LOW 운용 | 해당 모드와 최신 상태를 확인. 모드 변경·기립 서비스 호출 없음 |
| 기본 독립 모드 | 각 손 이동 0.75배, 각 손 reach를 별도 보정, 양손 상대 오차 gate 없음 |
| 선택적 양손 관계 모드 | `--preserve-relative`: 공통 이동 0.75배, 상대 이동 1배, 공동 reach 보정, 상대 IK 오차 gate |
| 추적/IK 이상 | hold 및 release/repress 요구. 모드·로봇 상태 상실은 disarm |
| 팔 관측 retargeting | consumer 구현 완료: `--arm-tracking elbow` 또는 `arm`. ROBOTIS SG2 Igris profile에서 arms 송신 구현 완료; 기기 검증 필요 |
| 박스 압력/힘 제어 | 미구현. position PD 방식이며 접촉력·미끄러짐을 제어하지 않음 |

작업자의 VR 기준 프레임은 clutch 보정 후 유지한다. 이는 로봇 베이스의 물리적 고정을 뜻하지 않는다. 실시간 HMD 이동을 손 위치에서 빼지 않으므로
작업자가 숙인다고 손 목표가 이동하지 않는다. waist/head를 VR로 움직이지 않는다.
HMD pose는 초기 좌표 보정에 필요하다. 양손을 회전시킨 것을 작업자 torso 회전으로
추정하지 않는다.

기본 gain은 masterarm soft 설정(shoulder/elbow kp=10, kd=0.05, wrist kp=5, kd=0.05),
관절 속도 제한은 0.5 rad/s다. `--gain-scale`, `--slew`, `--delta-scale`,
`--orientation-weight`, `--orientation-gate-deg`로 현장 조정할 수 있다.
orientation weight 0.3은 시작 설정이며 실제 접촉 작업의 최적값으로 검증한 값은 아니다.

두 모드 모두 IK 결과의 단일 손 위치 오차 5 cm, 방향 오차 20도를 넘거나
self-collision이 있으면 hold한다. `--preserve-relative`를 켰을 때만 양손 상대 벡터 오차
2 cm gate와 공동 reach 보정을 적용하며, 양손 reach sphere 교집합이 없으면 hold한다.
기본 모드에서는 한 손 입력이나 reach 보정이 반대 손 목표를 움직이지 않는다.
이 독립성은 목표 생성에 대한 것이며, IK의 self-collision 검사와 양손 공통 STOP은 유지한다.
이 기준은 목표/IK 품질 검사다. 실제 힘, 박스의 강체 구속, 주변 물체 충돌을 보장하지 않는다.
비활성 관절이 마지막 IK 모델 갱신에서 0.01 rad 이상 달라지면 FK·충돌 모델을 갱신한다.
균형 유지에 따른 하지 움직임 자체로 clutch를 해제하지 않는다. 추적 소실·IK 오차·충돌 검사는 유지한다.

## SDK 계약

`tools/sdk_zmq_bridge.py`는 masterarm과 같은 공식 **native** SDK를 사용한다.
기존 ROS 메시지 브리지는 이 진입점의 실행 경로에 넣지 않는다.

IK 손목 출력은 roll/pitch joint angle이므로 5개 kinematic mode는 **PJS**다.
masterarm의 MS(front/back motor angle) 플래그로 숫자만 바꾸면 같은 명령이 되지 않는다.
PJS→motor 변환과 safe set은 vendor controller의 `JointManager::jointCommand2Motor`가 맡는다.
근거는 `igris/ws/install/igris_c_lib/include/igris_c_lib/kinematics/JointManager.h`와
`link.h`다. 상태도 `motor_state()` 대신 `joint_state()`를 읽는다.
따라서 SDK 전송과 arm-only PD 운용을 맞춘 것이며 masterarm의 MS 패킷을 복제한 것은 아니다.
중력 보상·하지 지지 동작은 기존 vendor controller 설정에 의존하며 변경하지 않았다.

브리지의 non-arm q/kp/kd 및 전체 dq/tau는 0이다. 모드/상태가 살아 있는 동안
입력이 끊기면 마지막 팔 명령을 계속 보낸다. grip 해제·STOP·프로그램 종료도 **위치 hold**이며
모터 전원 차단이 아니다. 상태 또는 WALK_LOW 모드가 끊기면 브리지는 cached command를 버리고
발행을 중지한다. 재연결 첫 명령은 측정 팔 자세와 0.1 rad 이내여야 한다.

## 실행

1. 기존 로봇 절차로 자유 베이스의 균형 유지, hand 고정, WALK_LOW 진입을 완료한다.
   기존 masterarm/다른 LowCmd 송신기는 종료해 하나의 command writer만 사용한다.
2. 공식 native SDK와 pyzmq가 있는 vendor 환경에서 브리지를 실행한다.
   namespace와 DDS domain은 실제 로봇 설정에 맞춘다.

```bash
cd /path/to/Project_Humanoid/igris/igris_curobo
env -u PYTHONPATH python3 tools/sdk_zmq_bridge.py --namespace YOUR_ROBOT_NAMESPACE --domain-id 0
```

현재 로컬의 native wheel 환경은 Ubuntu 24 / Python 3.12다. 호스트 Ubuntu 22 / Python 3.11
cuRobo venv에 이 바이너리를 직접 import할 수 없어 브리지와 IK를 프로세스로 분리했다.
ROS의 `igris_c_sdk` 패키지와 native 모듈의 이름이 같으므로 **ROS PYTHONPATH를 제거**해야 한다.
활성 Python 자체는 native SDK가 설치된 interpreter여야 한다.
컨테이너를 사용한다면 로봇 DDS에 접근 가능한 vendor 네트워크 설정을 사용한다.

3. cuRobo venv에서 새 CLI를 설치/실행한다. Quest는 기존 Unity pose-only publisher를 사용한다.

```bash
cd /path/to/Project_Humanoid/igris/igris_curobo
/home/rcv/workspace/curobo/.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
/home/rcv/workspace/curobo/.venv/bin/igris-vr-teleop \
  --address QUEST_IP --port 5557 \
  --state tcp://127.0.0.1:5560 --cmd tcp://127.0.0.1:5561
```

양손 관계 모드는 실행 시 선택한다. 기본값은 OFF이며 `--no-preserve-relative`로도 명시할 수 있다.
박스용 보정이 필요하면 위 명령에 `--preserve-relative`를 추가한다. 실행 중 변경 UI는 없다.
ON도 시작 시 양손 상대 pose를 강체처럼 고정하는 IK 등식 제약은 아니다. 사용자의
모으기/벌리기는 허용하며, 상대 이동의 스케일·reach 보정·결과 검사를 함께 전환한다.

브리지 기본 bind는 localhost다. 다른 PC에서 실행한다면 `--bind-host BRIDGE_LAN_IP`와
CLI의 endpoint IP를 함께 바꾼다. 상태 freshness가 wall clock을 사용하므로 두 PC 시간도 동기화한다.
브라우저 monitor는 기본 port 8083이다.

4. 두 grip을 한 번 놓고, 양손을 편한 기준 자세에 둔 뒤 두 grip을 함께 누른다.
   양쪽 hand_trigger가 기준을 충족하는 동안 follow한다. 어느 한쪽을 놓으면 hold한다.
   B/Y 또는 GUI STOP도 hold하며, 재시작하려면 grip 해제 후 다시 누른다.
   시작부터 grip을 누르고 있거나 tracking/mode가 복구된 것만으로 재개하지 않는다.
   GUI 수동 Arm/Follow는 이 경로에서 비활성화한다.

현재 Unity의 `t_capture_monotonic_ns` 없는 메시지도 수용한다. seq/capture 역행, pose jump,
head 누락, 0.3초 reference timeout을 검사한다. button 정보가 없는 pose stream은 enable하지 않는다.

## cyclo_control에서 차용한 점과 남은 조건

검토 파일: `/home/rcv/workspace/cyclo_control/cyclo_motion_controller_ros_py/scripts/arm_retargeting.py`.
이 코드는 별도 입력의 shoulder/elbow/wrist를 로봇 팔 길이에 맞추고 elbow subgoal과
양손 상대 위치를 사용한다. **VR controller 두 개만으로 팔 관측을 생성하는 코드는 아니다.**

현재 Unity 송신은 controller/HMD pose 및 buttons뿐이다. 양손 상대 이동 보정은 이제 선택 모드이며, 기본 경로에는 적용하지 않는다.
VR 보정 프레임 유지 정책은 유지한다. optional arms parser, 로봇 팔 길이 retargeting,
cuRobo elbow position cost를 추가했다. Publisher는 [팔 관측 작업 요청서](vr_publisher_arm_tracking_request.md)의
좌표·시간·validity 계약으로 관측을 제공해야 한다. 관측 없이 가상 elbow를 만드는 코드는 추가하지 않았다.

## 검증 범위

CPU 계약/retarget/clutch 검사, GPU의 실제 lock 자세 FK/IK 검사, fake robot과 Quest stream을
통한 real entrypoint의 양팔 이동·grip 해제 hold·하지 불변 검사, 기존 monitor/sim 회귀 검사를 수행했다.
별도로 Ubuntu 24 / Python 3.12 native SDK 2.1.0.post2 환경에서 5개 브리지 검사가 통과했다.
여기에는 SDK↔ZMQ↔SDK subprocess 통신 및 WALK_LOW 이탈 시 발행 중단이 포함된다.
DDS domain 201/202, loopback, 네트워크 없는 컨테이너로 검사했으며 실물 로봇은 움직이지 않았다.

최종 대상 회귀 실행 결과: **92 passed, 3 skipped, 26 subtests passed**. 호스트에서 skip한
native SDK 3개 검사는 위 컨테이너의 5개 검사에 포함되어 모두 통과했다. CLI `--help` 및
`git diff --check`도 통과했다.


### cyclo_control 재검토: 사람 움직임 활용과 양손 제약의 구분

`arm_retargeting.py`는 어깨→팔꿈치, 팔꿈치→손목 방향을 로봇의 상완·전완 길이에 맞춘다.
손목 간 거리 보정은 거리별 가중치와 최대 보정량을 둔 전처리이며, 이후 전완 길이 투영도
수행하므로 최종 양손 거리를 항상 정확히 만족시키는 hard constraint가 아니다.
`vr_controller_node.cpp`는 양쪽 손목 pose와 양쪽 팔꿈치 위치를 별도 가중치 목표로 넣는다.
core의 `controllers/ai_worker/vr_controller.cpp`는 각 링크 Jacobian의 추종 비용을 합산하며
`neq=0`이다. 이 경로에는 양손 상대 pose를 고정하는 IK 등식 제약이 없다.

따라서 사람 움직임을 EE보다 풍부하게 활용하는 요소는 실제로 있다: 팔 길이 보정과
팔꿈치 위치 보조 목표다. 별도 `teleop_retargeting.py`에는 손 landmark→손가락 관절 경로도
있지만 고정 hand 작업에서는 사용하지 않는다. 이후 제공된 `robotis_applications`에서
Vuer Body + MotionControllers → BODY_MOVE → 어깨/팔꿈치 발행 경로를 확인했다. 이 계약을
Igris에 맞게 분리해 optional 팔 관측 입력과 elbow IK 목표를 구현했다. 자세한 차이와
publisher 수락 기준은 위 작업 요청서를 따른다.

모드 분리 후 검증: **52 passed, 3 subtests passed**. 기본 OFF와 명시적 ON 각각의
GPU/fake robot 종단 실행, 한 손 입력·reach 보정 시 반대 손 목표 불변, 기존 retarget 및
controller 검사를 포함한다. CLI의 ON/OFF 도움말과 `git diff --check`도 통과했다.


## 팔 관측 모드 실행

### MuJoCo에서 먼저 확인

원본 floating-base 모델(`igris_c_v2_rcv_hand.xml`, `fixed: "false"`)로 실행한 `sim_local`을
WALK_LOW로 준비하고 DDS↔ZMQ 브리지를 실행한 후, 동일한 Grip/IK 경로를 사용한다.
기존 `igris-vr-teleop-sim` 등 다른 명령 송신 프로세스는 먼저 종료한다.

```bash
/home/rcv/workspace/curobo/.venv/bin/igris-vr-teleop \
  --sim --mujoco --address 127.0.0.1 --port 5557 \
  --state tcp://172.17.0.2:5560 --cmd tcp://172.17.0.2:5561 \
  --arm-tracking off --no-preserve-relative
```

위 IP는 현재 `igris-sim` 컨테이너 주소다. `--sim`은 시뮬레이션 전용으로 기존 stiff arm
gain만 사용하며, 허리·하지·목 gain은 0으로 둔다. 균형 제어는 WALK_LOW에 맡긴다
(`--gain-scale`은 실물 soft gain에만 적용).
실물 연결에는 사용하지 않는다. `--mujoco` 창은 물리 시뮬레이터에서 수신한 관절 상태를
표시하며, 가는 축은 손목, 굵은 축은 VR 목표다. 양쪽 Grip을 놓았다가 함께 누르면 추종하며
한쪽이라도 놓으면 hold한다. gripper는 움직이지 않는다.

2026-09-08 정정: 베이스 고정으로 잘못 해석해 만들었던 `/tmp/igris-vr-fixed.yaml`과
`/tmp/igris-vr-fixed.xml`은 사용하지 않는다. 원본 `/robros/configs/robot.yaml`로 실행한다.
서버는 PC의 ROBOTIS Vuer(`127.0.0.1:5557`)를 사용한다. 이 teleop 자체는 균형 제어기를
구현하지 않으므로 WALK_LOW의 균형 성능은 별도로 확인해야 한다.

### 어깨·팔꿈치 입력 선택

기존 실행 명령에 `--arm-tracking elbow --elbow-weight 0.5`를 더하면 controller 손 목표와
body elbow 보조 목표를 함께 사용한다. `--arm-tracking arm`은 상완·전완 방향으로 손 위치도
retarget하며 방향은 controller를 따른다. 기본 `off`에는 body 관측이 필요 없다.
모드와 가중치는 실행 시 선택한다. 양손 관계 보존 옵션과 독립적이다.

body 모드는 추적 소실/origin 변경/jump에서 hold하고 release/repress를 요구한다.
Unity publisher 자체는 변경하지 않았다. ROBOTIS Vuer를 사용할 때는 SG2의 `output_profile:=igris`로
새 arms 계약을 송신한다. 기존 Unity payload만 송신하는 상태라면 `off`를 사용한다.
