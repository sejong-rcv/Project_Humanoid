# igris-pyroki

IGRIS-C RCV 모델용 독립 PyRoki IK 패키지다. URDF, mesh와 SDK 순서의 31축 기본
자세를 포함하며, 일반 IK 계산은 `igris_mit_sim`이나 `igris_c_sdk`를 import하지 않는다.

현재 핵심 범위는 다음과 같다.

- 고정 waist 양팔 pose IK와 torso·양손 3-pose 상지 IK
- RCV 양손 마찰 클램프 및 object-centric grasp-lock 시뮬레이션
- VIVE neutral-delta read-only preview
- LowState/IMU 기반 양손 지면 정렬, palm-facing, 접근 및 mirrored-Y 회전 preview
- 별도 승인과 안전 gate를 요구하는 현실 로봇 LowCmd 실험 도구

모든 solver 출력은 SDK 순서의 31축 radian 배열이다. IK 결과는 후보값이며 자동으로
로봇에 전송되지 않는다.

## 설치 및 버전 호환성

일반 개발 환경:

```bash
python -m pip install -e '.[robot,vr]'
```

- PyRoki는 `pyproject.toml`에 명시된 검증 commit으로 고정되어 있다.
- Viser 호환 범위는 `viser>=1.1.0,<2`다. 과거 `viser==0.2.23` 환경은 현재 mesh
  opacity와 scene API에 맞지 않는다.
- VR extra는 `pyzmq>=26,<28`을 설치한다.
- `igris_c_sdk` native extension은 현재 SDK Pixi의 **Python 3.12 ABI**다. 일반
  Python 3.13 환경에서 그대로 import하지 말고, SDK 기능은 Python 3.12 환경에서
  실행하거나 해당 ABI로 다시 빌드해야 한다.
- command handover에는 `MitCommandStreamer.prepare()`와 `start()`를 제공하는
  `igris_c_sdk_public/python_compat` wheel이 필요하다.

단순 `import igris_pyroki`는 PyRoki, Viser 또는 native SDK를 즉시 import하지 않는다.

## 기본 IK API

`Pose`는 pelvis/base frame 기준 position(m)과 `wxyz` quaternion이다.
`RobotConfiguration`은 waist 3, 왼다리 6, 오른다리 6, 왼팔 7, 오른팔 7, neck 2
순서의 31축을 보존한다.

```python
from igris_pyroki import BimanualIK

ik = BimanualIK()
q0 = ik.default_configuration()
ik.warmup(q0)  # 실시간 loop 전에 JAX compile

hands = ik.forward(q0)
result = ik.solve(
    q0,
    left=hands.left.translated([0.02, 0.0, 0.0]),
    right=hands.right,
)

if result.success:
    q_candidate_31 = result.q_sdk
else:
    print(result.reasons, result.diagnostics)
```

`solve_delta(..., reference="default" | "current")`는 기준 pose 대비 양손 delta를
한 번 합성한다. delta는 내부적으로 누적되지 않는다. `UpperBodyIK`는 waist와 양팔을
풀고 하지와 neck을 입력값 그대로 보존한다. bounded-latency tracker loop에는
`RealtimeUpperBodyIK`를 사용한다.

입력 shape, joint name, NaN/Inf 오류는 `ValueError`다. 도달 불가, residual 초과,
self-collision은 정상 solve 결과로 처리하여 `success=False`와 `reasons`를 반환한다.

## 양손 palm pipeline

재사용 가능한 계산 순서는 다음과 같다.

1. `solve_ground_aligned_wrists`: IMU 지면 법선에 양손 Y축 정렬
2. `solve_ground_aligned_facing_palms`: 양 palm `+X`가 서로의 중심을 향하도록 정렬
3. `solve_minimum_motion_palm_approach`: palm center 중점을 유지하며 최소 간격까지 접근
4. `solve_parallel_palm_twist`: palm center를 고정하고 mirrored-Y축으로 평행 회전

좌표계 계약:

- 입력 `imu_wxyz`: mount와 torso-to-pelvis 보정이 끝난 pelvis의 world quaternion
- palm center: HAND ROOT 로컬 `+Z` 방향으로 `0.125 m`
- 지면 법선: 왼손 HAND ROOT `-Y`, 오른손 HAND ROOT `+Y`
- palm normal: 각 HAND ROOT `+X`
- 회전축: 왼손 로컬 `-Y`와 오른손 로컬 `+Y`가 나타내는 동일한 물리적 지면 법선

기본 elbow seed는 좌우 `-60°`이며 Viser에서 각 손을 `-120~0°` 범위로 독립
조절할 수 있다. 1·2단계는 wrist 6축만 사용하고, 3·4단계는 waist·하지·neck을
고정한 양팔 14축 최소변화 pose IK다.

```python
import math

from igris_pyroki import (
    BimanualIK,
    WristAxisAlignmentIK,
    WristOrientationIK,
    solve_ground_aligned_facing_palms,
    solve_minimum_motion_palm_approach,
    solve_parallel_palm_twist,
)

ground_ik = WristAxisAlignmentIK()
facing_ik = WristOrientationIK()
arm_ik = BimanualIK()
q0 = ground_ik.default_configuration()
ground_ik.warmup(q0)
facing_ik.warmup(q0)
arm_ik.warmup(q0)

facing = solve_ground_aligned_facing_palms(
    ground_ik,
    facing_ik,
    q_sdk=current_q_31,
    imu_wxyz=pelvis_quaternion_wxyz,
)
approach = solve_minimum_motion_palm_approach(
    arm_ik,
    facing,
    approach_ratio=0.5,
    minimum_gap_m=0.10,
)
rotation = solve_parallel_palm_twist(
    arm_ik,
    approach,
    twist_angle_rad=math.radians(20.0),
)

if rotation.success:
    q_candidate_31 = rotation.q_sdk
else:
    print(rotation.reasons)
```

`success=False`여도 관절 한계 안의 best-effort configuration이 포함될 수 있다.
호출자는 `reasons`, palm-center 위치 오차와 orientation 오차를 검사한 뒤 별도의
safety gate에서 후보값 사용 여부를 결정해야 한다.

### LowState/IMU Viser

```bash
./run_real_palm_align_viser.sh
```

Palm 실험은 `http://localhost:8091`, 별도 collision editor는 아래 명령으로
`http://localhost:8092`에 실행한다.

```bash
./run_collision_editor_viser.sh
```

표시 항목:

- solid: 최신 LowState measured robot
- amber/cyan/purple/red-orange ghost: ground, facing, approach, rotation 후보
- blue frame: 현재 HAND ROOT
- green/cyan frame: 최종 target/solved palm center
- `Palm approach (%)`: 현재 간격에서 최소 간격까지의 비율
- `Approach planner`: 별도 worker가 요청값과 5% 간격 후보를 선행 계산한다.
  전체 slider 범위는 `0~100%`이며 현재 요청보다 앞으로 최대 `20%p`까지만
  선계산한다. 2초 soft deadline을 넘으면 완성된 연속 안전 구간만 유지한다.
  `requested/planned/previewed`를 분리해서 표시하며, 아직 계산되지 않았거나 충돌로
  막힌 요청은 그 이하의 검증 완료 자세에서 멈춘다.
- `Rebuild approach from measured`: 최신 measured/facing 자세와 active collision
  model을 새 anchor로 캡처하고 이전 세대의 미완료 계산 결과를 폐기한다.
- `Palm rotation (deg)`: 왼손 `-Y`/오른손 `+Y` 기준 `-90°`부터 `+90°`
- `Use adjustable elbow seed`: 좌·우 seed slider 값을 사용한다. 해제하면 현재
  LowState elbow를 seed로 사용한다. 상태창의 seed/final/delta와 IK diagnostics로
  가능한 구간을 확인하며 approach/rotation full-arm IK에서는 elbow_pitch를 푼다.
- `Show collision spheres`: torso·upper arm·forearm·hand와 타이트하게 배치한
  pelvis·좌우 hip의 충돌 근사 구를 표시한다. thigh 이하 다리는 포함하지 않는다.
- `Collision Editor`: 8092의 별도 화면에서 link local frame의 3축 gizmo로 충돌
  근사를 편집한다.
  - gizmo는 robot mesh 앞에 표시되며 `Center X/Y/Z (m)`로 같은 link-local 위치를
    수치 입력할 수 있다. 내부 형상을 확인할 때는 `Show robot meshes`를 해제한다.
  - `Sphere`, `Capsule`, `Box fill`과 크기를 바꾸면 cyan wireframe 미리보기가 즉시
    바뀌며, 이때 active collision model은 수정되지 않는다.
  - `Place preview`: 현재 미리보기를 하나의 primitive group으로 배치한다.
    Capsule은 gizmo의 local `+Z` 방향을 따른 구 체인이고, Box fill은 gizmo 자세와
    X/Y/Z 크기 안을 보수적인 구 격자로 채운다.
  - `Primitive group`은 `id | link | shape | sphere count`로 표시하며 `Delete group`은
    Capsule/Box-fill 전체를 한 번에 지운다. `Delete sphere`는 개별 미세 조정용이다.
  - `Duplicate/Delete/Mirror L/R`: 선택 구를 복제·삭제하거나 좌우 대응 link로 복사한다.
  - 배치된 형상은 빨간 wireframe으로 표시된다. `Apply & rebuild IK`를 눌러야
    approach/rotation IK와 collision gate가 새 모델을 사용하며, 다음 solve에서 한 번
    재컴파일될 수 있다. `Save JSON`은 `--collision-output` 경로에 저장한다.

저장한 모델은 다음 실행에서 `--collision-model ./igris_collision_spheres.json`으로
다시 불러올 수 있다. JSON v2는 primitive group을 보존하고 기존 v1 파일도 불러올 수
있다. Capsule과 Box-fill은 편집 편의를 위한 도구이며 PyRoki에 적용되는 최종 표현은
모두 multi-sphere다.

이 Viser는 LowCmd publisher나 command streamer를 생성하지 않는다. 큰 접근 또는
회전각에서는 `best effort`와 `reasons=position_residual,orientation_residual`이 표시될
수 있으며, 이는 실행 가능한 현실 로봇 명령을 의미하지 않는다. approach와 rotation은
관절 경로를 최대 `0.5°` 간격으로 검사하며 sphere clearance가 `5 mm`보다 작아지면
`COLLISION_BLOCKED`로 표시하고 마지막 안전 후보에서 멈춘다. direct 경로가 막히면
양손 6D pose를 유지한 elbow-out waypoint 후보를 1–8 cm 범위에서 탐색하고, 검증된
후보 중 관절 이동량이 가장 작은 경로를 선택한다. background planner와 Viser는
LowCmd를 발행하지 않으며 현재 기능은 command trajectory executor가 아니다. 최신 LowState가
`0.10 s`보다 오래되거나 IMU가 없으면 모든 IK 후보 ghost/frame을 숨기고
`reasons=lowstate_stale` 또는 `reasons=imu_unavailable`로 무효화한다.

## Object-centric grasp-lock 시뮬레이션

```bash
igris-live-grasp-viser \
  --port 8090 \
  --box-dimensions-m 0.30 0.20 0.15
```

RCV contact frame은 비엄지 palm/MCP link `1-6`과 DIP link `1-4` 원점의 중점을
사용한다. local `+Z`는 `1-6 → 1-4`, local `+X`는 안쪽 palm normal이다.

운용 흐름은 `HAND_TELEOP → 0.8초 pregrasp/contact 정렬 → OBJECT_TELEOP`이다.
preflight가 실패하면 lock하지 않고 손 제어권을 돌려준다. Unlock은 현재 로봇 자세에서
controller reference를 다시 잡고 HAND_TELEOP으로 복귀한다. collision, joint limit과
invalid solution은 hard gate이고 position/orientation residual은 현재 feasibility 확인을
위한 advisory다.

이 명령은 DDS와 LowCmd를 사용하지 않는다. 실제 접촉, 마찰, 토크와 gripper closure는
아직 검증 범위가 아니다.

## VIVE neutral-delta read-only preview

기존 GMR pickle을 가상 tracker stream으로 재생한다.

```bash
# terminal 1
igris-vr-virtual-bridge /path/to/igris_teleop.pkl \
  --tracker-hz 90 \
  --endpoint tcp://127.0.0.1:5555

# terminal 2
igris-vr-neutral-viser \
  --endpoint tcp://127.0.0.1:5555 \
  --robot-source nominal \
  --target-rate-hz 100
```

SDK GUI Home을 robot neutral로, chest·양손목 tracker의 2초 평균을 VR neutral로
캡처한 뒤 chest 기준 wrist delta만 fixed-waist IK에 전달한다. 생성된 target은 Viser
ghost와 로그에만 반영되며 LowCmd publisher/streamer는 생성하지 않는다.

가상 tracker replay와 timeout/fault-lock은 검증했다. 물리 VIVE/OpenVR bridge,
tracker mount/serial 보정과 실로봇 LowState 기반 VR preview는 아직 검증하지 않았다.

## 현실 로봇 CycloneDDS

SDK Pixi의 Python 3.12 환경에서 설치한다.

```bash
cd /path/to/igris_c_sdk_public/python
pixi run python -m pip install -e /path/to/igris_pyroki

export CYCLONEDDS_URI="file://$(realpath ../cyclonedds.xml)"
export LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

먼저 publisher를 만들지 않는 preflight와 monitor-only Viser를 사용한다.

```bash
pixi run igris-real-preflight \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --duration-s 5

pixi run igris-real-viser \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --imu-mount-rpy-deg 0 90 0
```

`PREFLIGHT PASS`는 LowCmd/LowState freshness, rate, PJS, command/state position 오차와
`dq/tau≈0` 조건을 확인한 read-only 결과다. 일부 제조사 GUI처럼 실제 DDS sequence가
고정된 호환 writer에서만 `--allow-static-sequence`를 명시할 수 있다.

명령 모드는 별도 실기 승인 후 `igris-real-viser --enable-lowcmd`로만 연다. 필수 조건:

1. 물리 E-stop 담당자와 승인된 기계적 지지 장치를 둔다.
2. 기존 writer가 동작하는 동안 `Capture`하고 native publisher warm-up을 끝낸다.
3. 기존 writer를 완전히 중지한 뒤 quiet period와 `READY`를 확인한다.
4. `Activate` 후 무동작 hold를 먼저 확인한다.
5. `Plan → Preview play → Execute → Return to capture → Release control` 순서를 지킨다.
6. 동시에 두 LowCmd writer를 실행하지 않는다.

command-enabled streamer는 현재 검증한 100 Hz만 허용한다. waist·하지·neck의 full
LowCmd는 capture 값을 유지하고 양팔 14축 position target만 갱신한다. 따라서 독립 하지
controller와 동시에 사용하면 안 된다. `Close`와 `Freeze`는 물리 E-stop이 아니다.

현재 제한적인 단일 팔 왕복, 3축 translation과 100/250 Hz 통신 시험은 수행했다.
공격적인 양팔 rotation/combined profile, 물리 VIVE command 경로와 독립 하지
controller ownership은 현실 로봇에서 검증되지 않았다. 이 branch를 merge하거나 VR
command를 연결하기 전에 아래 TODO를 완료해야 한다.

## TODO

- [ ] 물리 VIVE/OpenVR bridge와 tracker serial/role 고정
- [ ] `vive_mounts.json`의 tracker-to-body/wrist 및 VR-to-robot 축 보정
- [ ] SDK Home + 2초 VIVE neutral calibration의 방향·크기 검증
- [ ] LowState 기반 VR read-only preview와 timeout/session/fault-lock 실기 검증
- [ ] 기존 양팔 trajectory의 rotation/combined profile과 tracking trace 검토
- [ ] VIVE 및 추가 센서를 포함한 end-to-end 통신·주기 한계 재측정
- [ ] 하지·상지 단일 writer 또는 명시적 arbiter와 축별 command ownership 설계
- [ ] 위 단계 완료 후 VR target → LowCmd 경로를 별도 설계·승인
- [ ] 후순위: gripper actuation, 하지 RL controller, balance와 자유 pelvis 통합

## 안전 경계

- 계산 API와 read-only Viser는 명령을 발행하지 않는다.
- `success=False`의 best-effort 관절각을 자동 실행하지 않는다.
- command mode는 torque enable, 운용 mode 변경, BMS 또는 hand/gripper 명령을 하지 않는다.
- 외부 writer 재등장, stale state, stream echo timeout, deadline miss 또는 tracking fault는
  새 target을 차단하고 `FAULT_LOCKED`로 전환한다.
- 현실 로봇 검증이 끝나기 전까지 현재 feature branch를 merge하지 않는다.
