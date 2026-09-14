# Igris C VR publisher 작업 요청서: controller + body 팔 관측

## 목표와 담당 범위

HMD와 양쪽 controller의 기존 조작감을 유지하면서, 사람의 어깨·팔꿈치 관측을 추가해
Igris 팔꿈치 자세를 유도한다. 선택 모드에서는 팔 길이를 보정한 방향 기반 손 목표도 사용한다.
base는 항상 자유롭게 두며 WALK_LOW가 균형을 유지한다고 가정한다. hand 모양만 외부에서 고정한다.
양손 관계 보존은 별도 옵션이며 기본 OFF다.

- Publisher 담당: 실제 관측 획득, 좌표·시간 정합, validity, JSON 전송, 캡처 로그.
- Igris 담당: clutch 좌표 보정, 로봇 팔 길이 계산, retargeting, IK와 SDK 출력.
- Publisher에서 Igris IK/관절각 변환, AI Worker 로봇 offset, 양손 거리 보정을 수행하지 않는다.
- Igris consumer와 ROBOTIS SG2의 Igris 출력 profile 구현을 완료했다. Unity는 변경하지 않았고 실제 Quest 기기 검증은 남아 있다.

## 우선 구현 전략: robotis_applications 직접 재사용

새 Unity publisher를 만드는 것을 우선 경로로 삼지 않는다. 기존 `robotis_vuer` SG2 노드에
`output_profile=igris` 옵션으로 Vuer 화면, Body/MotionControllers 입력, HTTPS/WSS 구성,
ROS 실행 환경을 재사용한다. 아래 인터페이스는 이제 구현되어 있으며 `robotis_vuer/README.md`의 실행 방법을 따른다.

```text
Quest browser → 기존 ROBOTIS Vuer → SG2 노드의 Igris 출력 모드
                                      ↓ ZMQ JSON
                              igris-vr-teleop → native SDK bridge
```

### 최소 변경 지점

1. `vr_publisher_sg2.py`에 출력 profile과 ZMQ endpoint 설정을 추가한다.
   기존 AI Worker 동작을 기본 profile로 유지하고 Igris는 명시적으로 선택한다.
2. `on_body_tracking_move` / `on_controller_move`에서 관측을 공통으로 갱신하되,
   Igris 경로는 **AI Worker ROS command 발행 전에 분기**한다.
   현재 controller callback은 pose 발행 전에 gripper/squeeze/reactivate를 발행하므로
   마지막 pose publisher만 바꾸는 것으로는 충분하지 않다.
3. Igris profile은 raw world joint/controller 행렬을 아래 공통 좌표·시간 계약으로 변환해
   ZMQ에 내보낸다. 직렬화/좌표 변환은 작은 테스트 가능한 helper로 분리할 수 있다.
   별도 VR 앱이나 VR 서버를 새로 만들 필요는 없다.
4. Igris profile에서는 hand/gripper, lift, head joint, cmd_vel, AI Worker reactivate 출력과
   관련 주기 callback을 사용하지 않는다. 로봇 상태에 의존하는 camera/base 변환도 건너뛴다.
   ROS 의존성 제거 작업은 하지 않고 기존 환경을 유지한다.
5. `can_publish_goal_pose()`를 Igris 관측 stream의 발행 조건으로 사용하지 않는다.
   이 함수는 두 squeeze가 눌린 때만 true다. Igris consumer는 released 프레임을 봐야
   최초 enable과 재진입이 가능하므로 **grip 해제 상태에서도 pose/buttons를 계속 발행**한다.
   body 소실 시에도 controller/HMD를 독립적으로 얻을 수 있다면 stream을 유지하고 arms.valid=false를 보낸다.
   SG2의 head는 BODY_MOVE에서 오므로 body 소실 중 HMD를 얻는 경로도 확인해야 한다.
6. launch 파일에 profile/endpoint 인자를 전달하고 사용 중인 환경에 pyzmq를 추가한다.
   `model`은 입력 방식 선택(sg2)으로 유지하고 robot output profile을 별도로 둔다.
7. 기존 timestamp 재부여만으로 실제 관측 동기화를 주장하지 않는다. 사용 중인 Vuer fork의
   원본 이벤트 시각 제공 여부를 확인하고, 없으면 그 제약과 관측 age 판정 방법을 명시한다.

### 그대로 재사용할 것과 교체할 것

| 그대로 재사용 | Igris profile에서 교체/분리 |
|---|---|
| ROBOTIS Vuer fork, 브라우저 scene, Body/MotionControllers | AI Worker용 head inverse·neck/camera offset |
| BODY_MOVE/CONTROLLER_MOVE 해석과 raw matrix 수집 | 출력: ROS AI Worker pose/commands → 기존 Igris ZMQ 계약 |
| controller squeeze/button 입력 | 로봇 enable 판단: publisher의 AI Worker gate → Igris clutch |
| 기존 ROS node/container/인증서 구성 | 원본 timestamp·validity·origin reset 전달 |

수락 기준에는 `output_profile=igris`에서 AI Worker command 토픽으로 메시지를 발행하지 않는지,
grip을 놓았을 때도 released JSON이 나오는지를 추가한다. 기존 ROS pose 토픽을 그대로 구독하는
후단 adapter는 head-relative 변환, 공통 발행 stamp, grip gating을 이미 거친 데이터를 받으므로
이번 VR 기준 프레임 유지·재진입 계약에 적합한 최소 변경 경로가 아니다.

Unity 경로는 기존 Unity의 별도 기능이 꼭 필요하거나 Vuer 기기 호환성 검증이 실패할 때의
대안으로 남긴다. 현재 Igris consumer의 arms 계약과 off/elbow/arm 모드는 어느 쪽과도 동일하다.

## 조사 근거

로컬 checkout:

- `~/workspace/robotis_applications`, HEAD `8d7fe8bbb06edae4d6ac15cbfed1f0cb839725cd`
- `~/workspace/cyclo_control`, HEAD `8d982a0b75def618e6d8522db65de82d3bd24d54`

`robotis_applications/robotis_vuer/robotis_vuer/vr_publisher_sg2.py`가 controller를 쓰는
현재 목적에 가장 가까운 참고 코드다. README의 대상은 Quest 3와 브라우저 WebXR/Vuer다.
Dockerfile은 ROBOTIS Vuer fork의 `v0.1.6-robotis`를 설치한다.
일반 Vuer나 현재 Unity SDK에서 같은 기능이 자동으로 제공된다는 뜻은 아니다.

| 참고 위치 | 확인한 내용 | Igris 적용 전략 |
|---|---|---|
| sg2.py `main_hand_tracking` (1160) | Scene에 `Body(stream=True)`와 `MotionControllers`를 함께 등록 | body와 controller 동시 획득 가능 경로를 먼저 기기에서 검증 |
| `on_body_tracking_move` (1192) | `BODY_MOVE.body`에서 head/shoulder/elbow 행렬 추출 | 실제 body observation 공급원으로 사용 가능 |
| 상수 (40–44) | head 6, L scapula 8, L lower-arm 10, R scapula 13, R lower-arm 15 | Vuer XRBodyJoint 기준. Unity enum 숫자로 그대로 사용 금지 |
| `get_body_joint_matrix_from_flat` (624) | joint마다 16개 값, `reshape(4,4,order='F')` | 열 우선 행렬 해석, finite/비퇴화 검사 재사용 |
| `apply_controller_back_offset` (613) | controller local axis 방향으로 0.12 m 이동해 wrist 근사 | Igris/실제 controller에 맞게 보정. 0.12 m 하드코딩 금지 |
| `_publish_synced_pose_frame_if_ready` (656) | body/controller가 각각 갱신되면 같은 ROS 발행 stamp 부여 | 실제 취득 시각을 추가 확인. 같은 발행 stamp만으로 동기화 판정 금지 |
| wrist/elbow/shoulder publish (720–883) | 매 프레임 head inverse 적용 후 축 변환과 AI Worker offset | Igris VR 기준 프레임 유지 경로에는 이 변환 결과를 그대로 보내지 않음 |
| cyclo `arm_retargeting.py` | 상완·전완 단위 방향 × 로봇 길이, elbow/wrist 목표 생성 | Igris FK에서 계산한 길이로 consumer에서 실행 |
| cyclo `vr_controller_node.cpp` (706–748) | elbow 위치와 wrist pose를 가중 목표로 QP에 전달 | 현재 cuRobo에 optional elbow position cost로 연결 |

기존 cyclo만 볼 때 찾지 못했던 관측 공급 경로를 이번 레포에서 확인했다.
단, WebXR body provider가 내부적으로 추정한 skeleton일 수 있으므로 직접 측정 센서값으로
표현하지 않는다. 실제 기기에서의 가림·오차·controller 동시 사용 가능 여부는 별도 검증 대상이다.

## Publisher 구현 요구사항

### 1. 관측 획득

우선 위 SG2 노드의 Igris profile에서 기존 ROBOTIS Vuer fork의 raw `BODY_MOVE`와
controller 이벤트를 재사용한다. Unity를 선택할 경우에만 해당 플랫폼의 body skeleton
공급원을 기존 Unity publisher에 연결한다. Igris 관측 출력에 ROS 토픽을 사용할 필요는 없다.

한 프레임에서 좌우 각각 다음 세 점을 얻는다.

- shoulder: 상완의 근위 기준점. 공급 skeleton이 scapula만 제공한다면 그 근사임을 기록하고
  실제 어깨 관절과의 차이를 보정/검증한다. Vuer index 8/13을 관절 중심이라고 단정하지 않는다.
- elbow: 상완/전완 연결 기준점. donor는 lower-arm 관절 origin을 사용한다.
- wrist: 전완 끝 손목 기준점. body wrist가 없다면 보정된 controller-to-wrist 변환 사용 가능.

기존 최상위 left/right pose는 Igris의 `l/r_wrist_connector` 조작 목표에 대응하는 controller
pose를 유지한다. `arms.*.wrist`는 사람 전완 방향 계산용이며 이 목표와 원점이 같을 필요는 없다.
변환은 `T_world_wrist = T_world_controller * T_controller_wrist`처럼 명시한다.
기존 TCP offset을 다시 적용하지 않는다. wrist 회전은 최상위 controller quaternion으로 제어한다.

### 2. 좌표계

- 위치 단위는 metre, quaternion 순서는 기존과 같은 xyzw.
- 모든 body 점, controller pose, HMD pose를 **하나의 고정 tracking origin과 같은 축**으로 표현한다.
- 축은 기존 wire contract의 `robot_base` 규약(X 전방, Y 좌측, Z 상방)에 맞춘다.
  clutch가 실제 로봇 pose와 위치/yaw를 맞추므로 사람의 절대 위치를 로봇 pelvis 원점에 억지로 맞추지 않는다.
  즉 `robot_base`라는 기존 wire 이름은 여기서 정렬된 tracking 좌표 규약이며 실측 TF 자체가 아니다.
- 매 프레임 HMD inverse를 곱하거나 head translation을 빼지 않는다.
  AI Worker neck/eye/wrist offset 및 로봇 camera/lift 자세 변환을 제거한다.
- Unity 좌표의 handedness 변환은 position뿐 아니라 rotation에도 일관되게 적용한다.
  Vuer의 `VR_HEAD_TO_ROS` 행렬은 donor head frame용이므로 Unity world 축 변환으로 복사하지 않는다.
- body origin과 controller origin이 다르면 publisher에서 고정 extrinsic을 통해 같은 origin으로 변환한다.
- recenter, session 재시작, origin 변경마다 새로운 `origin_id`를 발급한다.
- 좌우는 사람의 해부학적 좌우다. 현재 Unity 코드의 물리 controller 좌우↔로봇 side 대응을
  다시 확인하고, body와 controller를 반드시 같은 규칙으로 라벨링한다. 메타데이터만 좌우 바꾸지 않는다.

### 3. 시간과 유효성

- 최상위 `t_capture`는 controller/HMD 취득 시각, `arms.t_capture`는 body 관측 시각이다.
  같은 publisher clock의 seconds로 표현한다. 기존 최상위 Unix-time 규약 유지.
- 전송 시각을 취득 시각으로 덮어써 오래된 body 관측을 fresh하게 만들지 않는다.
- 두 시각 차이는 30 ms 이내. interpolation한다면 공통 시각으로 보간한 값이어야 한다.
- head/controller/6개 body 점을 함께 얻지 못하거나 tracking validity가 없으면
  `arms: {"version":1,"valid":false}`를 보낸다. controller stream은 계속 보낸다.
- 같은 body 데이터를 재사용하는 동안 `arms.t_capture`는 갱신하지 않는다.
- 공급원 confidence/추적 상태가 있으면 publisher의 valid 판정에 사용하고 원본도 로그에 남긴다.
  존재하지 않는 confidence를 1로 만들어 넣지 않는다. 현재 consumer는 confidence 수치 자체를 사용하지 않는다.
- NaN/Inf, 영행렬, 잘못된 회전행렬, 비정상 관절 간 거리를 거부한다.
  consumer도 상완·전완 길이 0.03~1 m와 finite xyz를 검사한다.
- 목표 전송 60 Hz, 최소 검증 30 Hz. 실측 body rate와 body/controller capture skew를 기록한다.
  이는 요청 성능이며 실제 기기에서 확보됐다고 가정하지 않는다.

### 4. wire contract v1

기존 단일-frame ZMQ JSON에 optional `arms`만 추가한다. 전송 endpoint는 기존 5557을 유지한다.
`arms` 누락은 기존 publisher와의 호환용이다. body 모드는 관측 없이는 follow하지 않는다.

```json
{
  "seq": 100,
  "t_capture": 1788850000.125,
  "ee_frame": "robot_base",
  "head": {"pos": [0.0, 0.0, 1.65], "quat": [0.0, 0.0, 0.0, 1.0]},
  "left": {"pos": [0.35, 0.25, 1.15], "quat": [0.0, 0.0, 0.0, 1.0]},
  "right": {"pos": [0.35, -0.25, 1.15], "quat": [0.0, 0.0, 0.0, 1.0]},
  "buttons": {
    "left": {"hand_trigger": 0.0, "y": false},
    "right": {"hand_trigger": 0.0, "b": false}
  },
  "arms": {
    "version": 1,
    "frame": "robot_base",
    "origin_id": "quest-session-42-origin-0",
    "t_capture": 1788850000.120,
    "valid": true,
    "left": {
      "shoulder": [0.0, 0.20, 1.40],
      "elbow": [0.15, 0.30, 1.15],
      "wrist": [0.35, 0.25, 1.15]
    },
    "right": {
      "shoulder": [0.0, -0.20, 1.40],
      "elbow": [0.15, -0.30, 1.15],
      "wrist": [0.35, -0.25, 1.15]
    }
  }
}
```

`valid=true`일 때 version/frame/origin_id/t_capture와 6개 점이 모두 필수다.
`valid=false`일 때는 version/valid만 보내도 된다. boolean은 JSON boolean이어야 한다.
`t_capture_monotonic_ns`는 기존처럼 optional이며 host와 숫자를 직접 비교하지 않는다.
오래된/잘못된 body payload는 consumer가 프레임을 거부한다. 의도적 소실은 valid=false로 전달한다.

## Igris consumer 구현과 모드

```bash
igris-vr-teleop --address QUEST_IP --state tcp://BRIDGE_IP:5560 --cmd tcp://BRIDGE_IP:5561 \
  --arm-tracking elbow --elbow-weight 0.5
```

- `--arm-tracking off` (기본): 기존 controller/HMD 상대 EE 조작. body 불필요.
- `--arm-tracking elbow`: 손 목표는 controller에서 유지. 사람 상완 방향을 로봇 길이로 변환한
  elbow 목표를 낮은 가중치로 추가한다. body wrist는 관측의 완전성/전완 검증에 사용한다.
- `--arm-tracking arm`: 상완·전완 방향으로 만든 손 위치 목표와 elbow 목표를 사용한다.
  손 방향은 controller에서 유지한다. 완전한 사람 pose 복제가 아니라 관절 제한 내 weighted IK다.
- `--preserve-relative`는 별개이며 기본 OFF. arm 모드에도 공통/상대 이동 스케일과 공동 reach,
  상대 IK 오차 gate를 동일하게 적용한다. 초기 양손 간격을 rigid constraint로 고정하지 않는다.

Igris shoulder=`l/r_upper_arm`, elbow=`l/r_elbow_bracket`, wrist=`l/r_wrist_connector`의 FK origin을
사용한다. 상완 길이는 URDF의 (0.01,0,-0.197)로 약 0.19725 m다. 전완은 비공축 wrist 구조이므로
clutch 시 실제 FK 거리로 계산한다. 단순 2-link 길이는 retargeting용 근사이며 실제 기구학은 cuRobo가 푼다.

시작 시 로봇의 hold pose에 맞추는 offset을 더해 body 모드 진입 jump를 없앤다. 따라서 donor의
absolute chain과 달리 최종 목표가 어깨 주위의 완벽한 2-link 구면 위에 있음을 보장하지 않는다.
관측으로 계산한 목표에는 80 ms 시정수의 필터와 프레임간 10 cm jump gate를 적용한다.

body 모드에서 추적 소실/origin 변경/jump가 발생하면 hold하고 release/repress를 요구한다.
현재 구현은 자동 EE-only fallback을 하지 않는다. 일반 EE 조작은 off로 명시해 사용한다.
두 grip deadman, WALK_LOW 검증, arm-only native SDK/PJS, 고정 hand는 그대로 유지한다.

## 수락 기준과 납품물

1. 손/controller를 고정하고 고개만 돌리거나 숙여도 여섯 점의 world 위치가 같이 회전/이동하지 않는다.
2. 왼팔만 움직였을 때 왼쪽 body/controller 라벨이 함께 바뀌고 오른쪽 목표는 보정 때문에 이동하지 않는다.
3. controller와 body wrist의 offset을 시각화해, 회전할 때 변환이 올바르게 따라가는지 확인한다.
4. 손 위치를 유지하며 팔꿈치를 바깥/안쪽으로 움직이는 20초 캡처를 제공한다.
5. body tracking 소실·복구·recenter 시나리오를 각각 기록한다. 이전 팔 관측에 새 stamp를 붙이지 않는다.
6. 원본 이벤트 시각, joint mapping, 유효성, 변환 후 JSON, 실측 rate/skew를 포함한 로그를 제공한다.
7. 해당 JSON을 consumer parser와 replay로 검사한 뒤 GPU IK를 검증한다. 최종 단계에서만 실기 확인한다.

납품: publisher 코드 변경, 정확한 기기/OS/SDK 또는 Vuer fork 버전, joint mapping 표,
좌표 변환식과 controller-to-wrist calibration 값, 위 시나리오 JSONL, 실행 방법.
기기에서 body/controller 동시 관측을 얻지 못하면 제약과 가능한 대체 공급원을 명시한다.

## 기대 이점과 한계

- EE-only에서 모호한 팔꿈치 방향을 사람 관측으로 유도해 작업자의 팔 자세 의도를 반영한다.
- 사람과 Igris의 팔 길이 차이를 좌표의 단순 스케일보다 명시적으로 처리한다.
- elbow 모드는 기존 손 조작감을 유지하며 기능을 비교할 수 있다.
- 같은 관측 계약을 Unity와 Vuer adapter에서 사용할 수 있다. ROS/AI Worker 로봇 제어부 이식은 불필요하다.
- 관측 품질이 나쁘면 elbow cost가 오히려 손 오차나 jitter를 늘릴 수 있다. 실제 자연스러움·정확도 향상은
  위 기기 캡처와 실기 비교 전에는 확정하지 않는다. weighted cost는 엄격한 작업 우선순위가 아니다.

## 이번 consumer 검증 결과

- 신규 body 계약/길이 변환/IK와 OFF·elbow·arm fake robot 종단 실행, 기존 monitor/parser: 35 passed,
  19 subtests. Body 소실 후 grip을 유지한 채 복구해도 재개하지 않음을 검증했다.
- 공유 IK/config/threading/fixed-posture/retarget/controller: 기능 검사 79 passed, 3 subtests.
- 같은 손 목표에서 elbow 보조 목표를 주었을 때 테스트의 elbow 목표 오차가 5% 이상 줄고
  손 위치 오차가 2 cm 이내임을 확인했다. 이것은 한 합성 자세 테스트이며 실기 성능 보장은 아니다.
- 위 JSON 예제는 실제 `parse_pose_message`로 수용됨을 검증했다. CLI help와 diff whitespace 검사 통과.
- 기존 `test_local_solve_is_fast`의 11 ms p95 기준은 11.0006/11.1398 ms로 실패했다.
  동일 환경에서 HEAD IK와 현재 EE-only IK를 교대로 측정한 p95는 아래와 같다.

| 회차 | HEAD IK | 현재 EE-only |
|---|---:|---:|
| 1 | 10.895 ms | 10.410 ms |
| 2 | 11.298 ms | 10.734 ms |
| 3 | 11.844 ms | 10.605 ms |

이 표본에서는 현재 EE-only의 속도 저하 증거가 없고 HEAD도 기존 기준을 넘는다.
성능 기준을 완화하거나 테스트를 제거하지 않았다. 전체 검사가 모두 green이라고 보고하지 않는다.
Body 모드의 실측 기기 rate/latency, 추적 정확도, 실물 로봇 접촉 작업은 아직 검증하지 않았다.


## SG2 직접 재사용 구현 완료 및 현재 실행 상태

구현 레포: `/home/rcv/workspace/robotis_applications`.
`vr_publisher_sg2.py`의 Igris profile, `igris_output.py`, launch 인자, pyzmq 의존성,
`docker/patch_vuer_igris.py`, 단위/ROS/WSS 종단 테스트를 추가했다.
고정 gripper 조건에 따라 Igris profile은 gripper 값/trigger를 출력하지 않는다.
Controller squeeze는 teleop deadman 용도이며 손가락 명령이 아니다.

실제 pinned Vuer client의 Body/Head는 캐시를 새 send timestamp로 재발행할 수 있었다.
이 때문에 Python callback 변경만으로는 충분하지 않아 pinned bundle에 작은 패치를 포함했다.
useFrame에서 sample t_capture를 기록하고, 없는 pose를 영행렬/null로 지우며,
reference-space reset을 origin_id 변경으로 전달한다. 패치 없는 client는 consumer 출력 이전에 거부한다.
Head component를 별도로 사용해 body 소실과 HMD 소실을 구분한다.

현재 개발 PC 실행:

- 컨테이너: `igris-vr-publisher`, 이미지: `robotis-vuer-igris:local`.
- Quest URL: `https://223.195.39.189:8012` (로컬 GET 200 확인).
- ZMQ: `tcp://223.195.39.189:5557`, 첫 유효 관측 때 lazy bind.
- 실행 중인 것은 관측 서버뿐이다. native SDK bridge/robot controller는 시작하지 않았다.
- 이 시험 인스턴스는 `/tmp/igris-vr-certs`의 30일 자체 서명 인증서를 사용한다.
  Quest의 인증서 신뢰/네트워크 접근성/XR 진입은 기기에서 확인해야 한다.
  재부팅 후 임시 파일이 없어지면 기존 gen_cert.sh 절차로 인증서를 재생성한다.
- 로컬 이미지는 기존 보유 ROS 이미지와 내려받은 wheels로 offline build했다.
  일반 재현 경로는 수정된 robotis_applications의 Dockerfile/README를 따른다.

중지: `docker stop igris-vr-publisher`.
재시작: `docker start igris-vr-publisher` (인증서 mount 경로가 유지돼야 함).
로그: `docker logs --tail 20 igris-vr-publisher`.

Quest에서 기존 cached JS를 사용하면 patched-client 오류가 나므로 새 private tab/캐시 정리 후 접속한다.
실제 body 추적 정확도와 controller-to-wrist offset calibration은 기기 검증 항목으로 남아 있다.
