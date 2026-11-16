# API guide

## 공통 계약

계산 API는 관절값과 pose를 검증하고 후보와 진단을 반환합니다. 결과를 LowCmd로
변환하거나 publish하는 기능은 이 API의 책임이 아닙니다.

### RobotConfiguration

RobotConfiguration은 IGRIS-C SDK 순서의 immutable 31축 관절 configuration입니다.

~~~python
from igris_pyroki import RobotConfiguration

q = RobotConfiguration.from_sdk(values_31)
q_named = RobotConfiguration.from_dict(values_by_urdf_joint_name)
q_default = RobotConfiguration.default()

sdk_values = q.q_sdk
left_arm = q.left_arm_q
right_arm = q.right_arm_q
~~~

입력은 정확히 31개의 유한한 실수여야 합니다. from_dict()는
constants.URDF_JOINT_NAMES와 key 집합이 정확히 일치해야 합니다. 반환된
배열은 read-only입니다.

### Pose records

- Pose(position, wxyz): pelvis/base frame의 위치와 wxyz quaternion
- PoseDelta(position, wxyz): 기준 pose에 적용할 위치·회전 변화
- HandPoses(left, right): 양손 pose
- UpperBodyPoses(torso, left, right): torso와 양손 pose

길이는 m, 각도는 rad, quaternion은 [w, x, y, z]입니다. frame과 손 축의
세부 규칙은 [Coordinate systems](COORDINATE_SYSTEMS.md)를 먼저 확인합니다.

## Bimanual IK

BimanualIK는 waist, legs, neck을 seed configuration에서 고정하고 14개 arm
joint만 변경해 양손 6D pose를 풉니다.

~~~python
from igris_pyroki import BimanualIK

ik = BimanualIK()
q = ik.default_configuration()
ik.warmup(q)

hands = ik.forward(q)
result = ik.solve(q, hands.left, hands.right)

if result.success:
    q_candidate = result.q_sdk
else:
    print(result.reasons)
~~~

주요 메서드:

- forward(q_sdk): 현재 양손 FK
- solve(q_sdk, left, right): absolute 양손 pose IK
- solve_delta(q_sdk, left_delta, right_delta, reference=...): current 또는
  default pose 기준 delta IK
- solve_with_elbow_outward_targets(...): 양손 pose를 유지하면서 elbow outward
  좌표를 추가로 유도
- check_self_collision_path(start, end, ...): 두 configuration 사이의 sampled path 검사
- minimum_self_collision_distance(q_sdk): 현재 collision envelope의 최소 거리

solve()가 실패해도 configuration이 best-effort 후보로 포함될 수 있습니다.
success와 reasons를 확인하지 않은 후보는 실행하지 않습니다.

## Upper-body IK

UpperBodyIK.solve(q_sdk, targets)는 UpperBodyPoses의 torso와 양손을 함께
맞춥니다. legs와 neck은 입력 configuration을 그대로 유지합니다.

RealtimeUpperBodyIK는 waist 단계와 arm 단계를 제한된 iteration으로 수행하는
bounded 변형입니다. realtime tracker 입력에 사용할 때도 stale/fault 정책과
command ownership은 상위 runtime이 관리해야 합니다.

## Wrist/palm stages

다음 함수는 모두 configuration 후보와 진단을 계산할 뿐 명령을 전송하지
않습니다.

~~~python
from igris_pyroki import (
    BimanualIK,
    WristAxisAlignmentIK,
    WristOrientationIK,
    solve_ground_aligned_facing_palms,
)

ground_ik = WristAxisAlignmentIK()
facing_ik = WristOrientationIK()
full_ik = BimanualIK()

facing = solve_ground_aligned_facing_palms(
    ground_ik,
    facing_ik,
    full_ik.default_configuration(),
    imu_wxyz,
)
~~~

접근·회전 단계는 solve_minimum_motion_palm_approach,
solve_collision_aware_palm_approach, solve_parallel_palm_twist를
사용합니다. 전체 순서와 각 stage의 변경 축은
[Features](FEATURES.md)에 정리되어 있습니다.

## Object-centric QP

igris_pyroki.bimanual_object는 DDS·Viser·SDK가 없는 pure calculation facade입니다.

- BimanualVirtualObject: capture/hold 상태와 양손 object attachment
- solve_bimanual_object_qp: [qdot, V_O] 결정변수의 lexicographic QP
- solve_variable_width_qp: width rate를 추가한 bounded solve
- VelocityBounds, LinearVelocityConstraints: caller가 제공하는 hard bound

QP 결과에서 success=False이면 qdot와 object_twist가 모두 None입니다.
자세한 hierarchy와 width 계약은 [Object-centric QP](OBJECT_CENTRIC_QP.md)를
참고합니다.

## Box skills

BoxSkillSession은 operator가 호출하는 계획 생성기입니다.
capture_grasp() 이후 plan_lift_retract(), plan_retract(),
plan_turn(), plan_place(), plan_release(), plan_return()을 호출할
수 있습니다.

계획 생성만으로 session이 다음 단계로 진행하지 않습니다. 외부 executor가
실측 endpoint를 전달하는 complete(plan, observed)를 호출해야 합니다.
이 객체는 finger action, force control, timer, DDS publisher를 만들지 않습니다.

## Optional import와 runtime

import igris_pyroki는 optional GUI/SDK 모듈을 즉시 모두 로드하지 않는
가벼운 진입점입니다. SDK transport와 Viser는 해당 기능을 실제로 선택할 때
로드됩니다.

CLI별 실행 조건은 [Runtime workflows](WORKFLOWS.md), 계산 결과를 실제
runtime으로 넘길 때의 제한은 [Safety and validation](SAFETY_AND_VALIDATION.md)를
확인합니다.
