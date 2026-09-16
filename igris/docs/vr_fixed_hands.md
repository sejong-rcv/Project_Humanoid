# WALK_LOW, 고정 hand 양팔 VR 운용

현재 목표는 자유 베이스 로봇이 WALK_LOW에서 균형을 유지한다는 전제 아래, 양손으로 박스 양쪽을 누르는 작업이다. 베이스를 물리적으로 고정하거나 weld하지 않는다.
`igris-vr-teleop`은 **HL-IK로 torso 기준 양팔 14축만 풀고**, HMD yaw를 별도 허리 명령으로 보낸다.
허리 roll/pitch target은 0이며 하체는 WALK_LOW가 담당한다. `--hold-waist`는 clutch 시점의
yaw를 유지한다. 어느 경우에도 물리 베이스를 고정하지 않는다.
2026-09-17부터 CLI 기본 solver는 `hlik`이며, 아래 과거 cuRobo 실험의 수치를 HL-IK 결과로
해석하지 않는다. 현재 좌표 변환·설치·실행 절차는 [HL-IK VR 안내](hl_ik_vr_teleop.md)를 따른다.
기본은 HMD/controller 기반 독립 양손 목표이며, 박스용 양손 관계 보정은 선택 옵션이다.
실물 박스 접촉이나 로봇 구동은 아직 검증하지 않았다.

시뮬레이션 고정 손 형상은 좌우 공통 MCP 10°, DIP 0°, 엄지 CMC −60° / MCP −60°이다. `assets.FIXED_HAND_JOINT_VALUES`를 시각화, IK URDF, MuJoCo 파생 모델에 공통 적용하며 vendor의 고정 mesh와 손 충돌 sphere도 같은 자세로 생성한다. 실제 장치의 손 고정은 별도 준비가 필요하며 HandCmd는 계속 발행하지 않는다.

현재 MCP 10°의 접촉 기반 기울임 구현과 검증 한계는 [MCP 10° palm 기울임 결과](vr_mcp10_palm_seating_2026-09-10.md)에 기록했다. 넓은 면 접촉/운반 성공은 아직 확인되지 않았다.

이전 MCP 0°와 15 cm 박스의 겹침을 최대로 맞춘 재시험은 본 리프트와 좌측 운반 진입까지 개선됐지만, 운반 중 접촉을 잃었다. [MCP 0° 재검증 결과 및 MP4](vr_mcp0_results_2026-09-10.md)에 접촉 면적 근사의 한계와 실제 힘·움직임을 기록했다.

박스 평가의 압착은 힘 제어가 아니라 목표 pose를 안쪽으로 넣는 위치 PD 방식이다. 접근 시 표면당 2 cm 간격을 두고, 압착 시 15 cm 상자에 손당 3.5 cm의 가상 침투를 명령해 접촉면 목표 간격을 8 cm로 만든다. 실제 상자가 손을 막아 `q_target − q_measured` 오차가 생기고 기존 PD가 압착 토크를 낸다. 기존 IK 충돌·관절 오차·속도·clutch gate는 유지한다. 이 scripted 입력을 일반 VR 입력에 자동 적용하지는 않는다.

## masterarm 대체 범위

| 기능 | 구현 상태 |
|---|---|
| 양팔 위치·방향 추종 | Quest pose → 상대 좌표 보정 → cuRobo IK → 기존 monitor/controller |
| 현재 자세에서 시작·다시 잡기 | 두 grip을 놓은 뒤 함께 누르면 보정. 재시작은 유지 중인 명령 자세 기준 |
| 고정 hand | HandCmd를 발행하지 않음. 손 모양·고정은 기존 장치/운용으로 먼저 준비 |
| masterarm 통신/PD | 공식 native SDK LowState/LowCmd, 팔 soft gains + 허리 PD, dq/tau=0 |
| 허리 | 기본 HMD yaw → torso 방향 목표 → 양손과 공동 IK → SDK 0–2축. `--hold-waist`는 고정 자세 유지 |
| 하지·neck | gain=0. 측정 자세로 IK 비활성 관절 기하 갱신; 하지 균형은 WALK_LOW |
| WALK_LOW 운용 | 해당 모드와 최신 상태를 확인. 모드 변경·기립 서비스 호출 없음 |
| 기본 독립 모드 | 각 손 이동 1배(고정), 각 손 reach를 별도 보정, 양손 상대 오차 gate 없음 |
| 선택적 양손 관계 모드 | `--preserve-relative`: 공통 이동 1배(고정), 상대 이동 1배, 공동 reach 보정, 상대 IK 오차 gate |
| 추적/IK 이상 | IK 중간 목표 거부 시 마지막 유효 목표 유지·자동 재시도. 추적 소실·명시적 STOP은 release/repress 요구. 모드·로봇 상태 상실은 disarm |
| 팔 관측 retargeting | consumer 구현 완료: `--arm-tracking elbow` 또는 `arm`. ROBOTIS SG2 Igris profile에서 arms 송신 구현 완료; 기기 검증 필요 |
| 박스 압력/힘 제어 | 미구현. position PD 방식이며 접촉력·미끄러짐을 제어하지 않음 |

작업자의 VR 기준 프레임은 clutch 보정 후 유지한다. 이는 로봇 베이스의 물리적 고정을 뜻하지 않는다. 실시간 HMD 이동을 손 위치에서 빼지 않으므로
작업자가 숙인다고 손 목표가 이동하지 않는다. HMD의 clutch 이후 yaw 변화는 torso 목표에 반영한다. HMD 위치·roll·pitch는 허리 목표에서 제외하고 neck은 고정한다. 이 운용에서는 고개만 좌우로 돌려도 허리가 추종한다는 가정을 명시적으로 사용한다. 양손 회전으로 torso yaw를 추정하지 않는다.

HMD의 양의 yaw 변화는 SDK 허리 yaw에서 음의 변화다. 보정 시 허리 각도를 기준으로 ±88° 절대 한계 안에서 목표 yaw를 만들고, 초기 허리 roll/pitch와 조합한 FK torso 방향을 세 번째 IK 목표로 사용한다. 손 목표를 추가로 회전하거나 HMD 회전을 빼지 않는다. IK가 양손과 torso 방향을 함께 만족하는 허리·팔 관절을 구한다. HMD 경로의 torso 회전 축 가중치는 각각 5로 두어 접근 중 몸통 오차를 줄인다(등식 제약은 아니다). 별도의 허리 명령으로 IK 결과를 덮어쓰지 않는다. 실제 관절 명령에는 기존 속도 제한·clutch·상태 gate가 적용된다.

`elbow`/`arm`의 shoulder anchor와 clutch offset도 목표 torso 회전에 따라 갱신한다. 관측된 팔 방향은 이미 회전한 값이므로 이 방향을 다시 회전시키지 않는다. HMD 또는 손 pose가 프레임 사이 10 cm/30° 이상 뛰면 hold하며, torso IK 방향 잔차 5° 초과 후보도 채택하지 않는다.

기본 gain은 masterarm soft 설정(shoulder/elbow kp=10, kd=0.05, wrist kp=5, kd=0.05),
관절 속도 제한은 0.5 rad/s, VR 송신 목표의 가속도 제한은 2 rad/s²다. 목표 반전 시 감속한 뒤 반대 방향으로 움직인다. release/오류 hold는 즉시 정지하며 이때만 부드러운 감속보다 기존 deadman 동작을 우선한다. `--gain-scale`, `--slew`,
`--orientation-weight`, `--orientation-gate-deg`로 현장 조정할 수 있다.
`--delta-scale`은 1.0만 허용한다. 이는 controller 이동 배율이며, reach 보정·관절 속도 제한·arm 모드의 신체 방향 retargeting은 여전히 적용된다.
손 방향 axes weight 기본값은 controller-only `off`에서 1.0, 신체 추적 모드에서 0.3이다.
`off`는 손바닥/손끝 접촉면 방향을 유지하도록 평가와 같은 1.0을 사용한다.

`off`에서도 로봇 자체의 elbow-out 선호를 사용한다. 현재 torso 기준으로 팔꿈치가
자기 어깨보다 바깥쪽 6 cm에 못 미칠 때만 그 방향으로 약한 위치 목표(weight .2)를
만든다. 손목 6D 목표·HMD yaw 목표는 그대로이며, 사람 팔 관측이나 양손 관계 제약을
뜻하지 않는다. `elbow`/`arm`은 기존 사람 관측 목표를 사용한다.
박스 평가 HOME은 shoulder pitch −.5, roll 좌우 ±.4, elbow −1.7 rad이며,
하지는 WALK_STANDBY 자세에서 시작해 자유 베이스 WALK_LOW로 유지한다.
충돌 자세에서 clutch로 강제로 빠져나오지 않으므로 안전한 HOME에서 시작해야 한다.

두 모드 모두 명령 루프에는 단일 손 위치 오차 5 cm, 방향 오차 20도의 최종 gate가 남아 있다.
아래 Cartesian 경로는 더 엄격한 중간 목표 IK 검사를 먼저 수행하고, 거부된 후보는 명령으로 보내지 않는다. `--preserve-relative`를 켰을 때만 양손 상대 벡터 오차
2 cm gate와 공동 reach 보정을 적용하며, 양손 reach sphere 교집합이 없으면 hold한다.
기본 모드에서는 한 손 입력이나 reach 보정이 반대 손의 최종 목표를 움직이지 않는다. Cartesian 보간의 진행 비율은 양손과 torso가 공유하므로 한 축이 느리면 다른 축의 진행도 느려질 수 있다.
이 독립성은 목표 생성에 대한 것이며, IK의 self-collision 검사와 양손 공통 STOP은 유지한다.
이 기준은 목표/IK 품질 검사다. 실제 힘, 박스의 강체 구속, 주변 물체 충돌을 보장하지 않는다.
비활성 관절이 마지막 IK 모델 갱신에서 0.01 rad 이상 달라지면 FK·충돌 모델을 갱신한다.
균형 유지에 따른 하지 움직임 자체로 clutch를 해제하지 않는다. 추적 소실·IK 오차·충돌 검사는 유지한다.

## Cartesian 보간과 제약 판정 (2026-09-10)

Controller-only `off`는 팔의 기본 자세 계수 .08→.016, local 가속도 정규화 .01→.001,
local 관절 경계 penalty 10000→100000을 적용한다. rest_weight=5, 허리 자세 계수,
속도 정규화 .01, 손/torso pose 가중치와 hard gate는 유지한다. 관절 경계 penalty 증가는
범위 밖 후보를 더 강하게 억제하는 변경이며 허용 관절 범위를 넓히지 않는다.
자기충돌 최적화 cost는 hard 경계보다 쌍당 1 mm 앞에서 작동한다. 최적화 rollout의
padding만 복사해 확장하며, 실제 feasibility/경로 검사는 기존 쌍당 10 mm 여유를 사용한다.
`elbow`/`arm` 모드와 일반 `UpperBodyIK()`의 cost 기본값은 기존 설정을 사용한다.
실행 요약의 `ik_cost`에 실제 선택한 가중치를 저장한다.

2026-09-10 CAD 보완: torso–양쪽 upper arm 검사 누락을 복구하고 세 링크를 표면을
덮는 구로 재생성했다. MuJoCo에도 upper-arm collision mesh를 추가했다.
구 근사 형상과 별도로 링크당 5 mm hard padding을 유지한다. 촘촘해진 형상의 계산량을
줄이기 위해 OFF의 local 최적화는 40회 반복하며, 같은 pose/관절/충돌 gate로 채택한다.
형상 재생성은 `tools/refit_upper_body_collision.py`를 사용한다.

압착 중이라는 이유로 목표를 거부하는 조건이나 박스를 열도록 하는 cost는 없다.
평가의 박스/받침대는 IK 장애물로 등록되지 않으며, 안쪽 가상 목표도 관절·자기충돌
검사를 통과하면 채택한다. 같은 압착 목표를 이동·회전하는 것도 가능하지만,
목표가 자기충돌 또는 물리 관절 한계를 요구하면 그대로 실행할 수는 없다.
목표 pose 통과와 실제 박스 파지·운반 성공은 별도로 평가해야 한다.

VR에서는 최신 요청 pose를 바로 IK에 넣지 않고, 마지막 **채택된 Cartesian 목표**에서 새 요청으로 위치 선형 보간과 quaternion 최단 경로 SLERP를 수행한다. 양손과 torso 방향에 같은 진행 비율을 사용하며 위치 속도 0.15 m/s, 각속도 0.6 rad/s로 제한한다. 입력 dt는 최대 50 ms까지만 인정해 지연 뒤 큰 점프를 막는다. 이동 배율 1.0은 유지되며 속도 제한 때문에 손이 입력보다 늦게 따라올 수 있다. 양손의 상대 위치를 고정하는 제약이 추가된 것은 아니다.

각 waypoint는 기존 엄격한 IK pose 기준(손 위치 8 mm, 손 방향 0.08 rad, torso 방향 0.087 rad), 관절 각도 범위, 자기/환경 충돌, branch 기준을 통과해야 한다. 이전 채택 q에서 후보 q까지의 관절 차이도 IK의 기존 1/90 s 스텝 범위(팔 4 rad/s, 허리 1.5 rad/s) 안이어야 하며, 최대 0.01 rad 간격의 중간 관절 자세를 정적 충돌 검사한다. VR 경로에서는 이전 유효 해를 기준으로 local IK를 사용한다. 먼 global 해를 찾는 반복 재시도와 그 해를 향하는 관절 공간 보간 복구는 사용하지 않는다.

실패하면 같은 출발점에서 보간량을 1/2, 1/4로 줄여 검사한다. 모두 거부되면 명령 cache와 warm start를 바꾸지 않고 마지막 유효 waypoint를 유지하며, 다음 신선한 입력에서 재시도한다. 유지 자세도 갱신된 하지 기하에서 다시 검사하며, 그것이 불가능하면 `held_pose_invalid`로 trip한다. Grip 해제, B/Y, 추적 소실, 오래된 입력, WALK_LOW 이탈의 기존 gate는 유지한다. 재시작은 유지 중인 실제 명령 q로 warm start를 초기화한다.

`collision_free`는 충돌 검사만, `feasible`은 관절 제약을 포함한 hard constraint 전체를 뜻한다. `success`는 pose 잔차까지 통과한 상태다. 관절 각도 한계는 `joint_limits`, 한 스텝 이동 한계는 `joint_step_limit`로 보고한다. 실패한 최적화 결과를 clip해서 숨기거나 다음 warm start에 남기지 않는다. 링크당 5 mm, 쌍당 10 mm의 기존 자기충돌 여유는 줄이지 않았다. 경계 실패는 작은 Cartesian 목표로 다시 풀어 유효한 쪽에서 접근한다.

이는 **온라인 MoveL 방식의 목표 생성**이지 산업용 MoveL의 전체 경로·정확한 실제 TCP 직선 운동 보장이 아니다. 계속 바뀌는 요청을 따라가며 IK 잔차와 PD 지연이 남고, 중간 충돌 검사는 샘플 방식이다. 박스·받침대를 포함한 환경 모델이 없는 IK 설정에서는 그 물체들의 충돌을 예방하지 않는다. 평가 callback의 success는 마지막 요청까지 도달했을 때만 true이며, 중간 waypoint 성공을 박스 운반 단계 완료로 보고하지 않는다.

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

현재 허리 추종 VR은 브리지를 `--command-waist`로 실행해야 한다. 이 프로필은 허리+팔을 소유하며
다리/목 q/kp/kd 및 전체 dq/tau는 0이다. 옵션 없는 브리지는 기존 arm-only 프로필이다.
실기 허리 게인은 벤더 `kp_real/kd_real`의 Kp 50/Kd 2, 팔은 MasterArm soft 설정이다.
모드/상태가 살아 있는 동안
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
env -u PYTHONPATH python3 tools/sdk_zmq_bridge.py --namespace YOUR_ROBOT_NAMESPACE --domain-id 0 --command-waist
```

이 PC의 설치·실행 명령과 현재 실기 확인 범위는 [IG17 클라이언트](../real_client/README.md)에 정리했다.
현재 로컬의 native wheel 환경은 Ubuntu 24 / Python 3.12다. 호스트 Ubuntu 22 / Python 3.11
cuRobo venv와 브리지를 프로세스로 분리했다.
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
좌표·시간·validity 계약으로 관측을 제공해야 한다. OFF의 elbow-out은 사람 팔 추정이
아닌 로봇 자세 선호이므로 이 관측 계약을 대체하지 않는다.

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
gain과 허리 PD를 사용하며, 하지·목 gain은 0으로 둔다. 하지 균형 제어는 WALK_LOW에 맡긴다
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

2026-09-09 HMD 공동 IK 검증: CPU contract/retarget 회귀 33개와 subtest 3개, CUDA 명령 경로 회귀 9개 통과. CUDA 검사는 FakeRobot/ZMQ로 기존 clutch·추적 상실·하체 분리 6개 및 off/elbow/arm 각각의 ±45° HMD/양손 회전, 90° 전환, release/re-clutch를 확인했다. 회전 목표에서 waist 오차 <0.025 rad, 손목 위치 오차 <0.025 m를 검사한다. 이 결과는 실제 vendor MuJoCo 균형·접촉 또는 하드웨어 검증이 아니다.


2026-09-10 IK 연속성 변경: WALK_LOW 측정 하체 자세 갱신은 active-joint warm start를 보존한다. 최초 arm/re-arm은 기존처럼 초기화한다. FOLLOWING에서는 local, lock 이후 첫 해, global 복구 모두 직전 채택 해 대비 0.1 rad를 넘는 관절 변경을 거부한다. global 복구를 거부하면 연속적인 local 해와 warm start로 복원하며, local/global 모두 불연속이면 큰 해를 명령 캐시에 넣지 않고 `ik_branch_jump`로 hold한다. 충돌·pose residual·tracking error gate는 유지한다. `ControlConfig.accel_rad_s2`가 관절 목표 가속도를 제한하며 VR에서 2를 사용한다. PD 게인 및 dq=0 계약은 변경하지 않았다.


2026-09-10 충돌 경계 복구: FOLLOWING 중 global 해가 유효하지만 0.1 rad branch 제한을 넘으면 직전 채택 해에서 최대 0.09 rad 떨어진 중간 자세를 시도한다. 시작점부터 중간 자세까지 최대 0.02 rad 간격으로 cuRobo의 정적 관절/충돌 제약을 다시 검사하고 실제 채택할 끝점에는 원래 손·torso 목표 residual 기준도 적용한다. 모두 통과한 경우만 중간 자세를 채택하고 local warm start로 사용한다. 하나라도 실패하면 기존 hold 경로를 유지한다. 이는 샘플링한 정적 검사이며 연속 swept-volume 검사나 동적인 박스/받침대 충돌 회피는 아니다. 기존 5 mm/link self-collision buffer, 0.1 rad guard, 속도/가속도 제한, PD 게인은 유지한다.


2026-09-10 접촉 기반 평가: 시뮬레이션 평가 publisher는 IK가 채택한 preload/공통 운반 pose만 누적한다. 후보가 거부되면 명령 cache를 보존하고 다음 증분을 줄이며, IK 보류 중에도 기존 hold가 유효하면 추종 준비 상태를 유지한다. 피드백 자체가 0.5초 끊기면 평가를 중단한다. 현재는 양손 palm 돌출부가 먼저 닿으면 각 접촉점을 중심으로 기울인다. 계산상 평면 정렬은 약 2.65°이며, 손별로 최대 약 5.3°까지 접촉을 찾고 넓은 판이 닿은 손은 회전을 멈춘다. 이 구간에서 preload는 더 늘리지 않는다. 돌출부와 넓은 판 접촉이 0.3초 유지되어야 2 cm 시험 들기로 넘어가며, 손끝은 보조 지표다. 실제 상자가 12 mm 이상 올라가고 받침대 접촉이 없어져야 본 운반을 허용한다. 이는 평가용 MuJoCo 접촉 피드백이며 실제 Quest publisher/하드웨어 접촉센서 구현은 아니다. 사용자 승인으로 손목 Kp 30/60, Kd 3 비교 옵션을 추가했으며 기본은 30/3이다. 결과와 영상은 `vr_box_tracking_evaluation_2026-09-09.md`의 손목 PD 비교 절에 기록한다.

2026-09-10 벤더 제한 정합: IK와 command controller가 같은 URDF/config 축별 범위를 사용하며, 벤더의 손목·허리 roll/pitch 결합 안전 다각형(HARD 0.95)을 IK 비용·feasibility와 명령 보간에 반영한다. 경계에서는 결합 제한을 우선해 안전한 직선 관절 보간으로 전환한다. 10 g 박스와 μ=1.2 고마찰 가정, 질량에 비례한 접촉 판정 및 실제 벤더 재시험 결과는 [질량·마찰·관절 제한 평가](vr_box_mass_friction_limits_2026-09-10.md)를 참고한다.

## VR 안에서 로봇과 EE 목표 보기

회전 중 손목 제한/도달 범위/자기충돌 여유 진단 및 Vuer URDF 피드백은
[2026-09-11 실행·검증 문서](vr_rotation_feedback_2026-09-11.md)를 참조한다.
`igris-vr-teleop`은 기본적으로 읽기 전용 feedback을 localhost 5558로 내보내며,
기존 ROBOTIS Vuer의 Igris profile이 이를 표시한다.
