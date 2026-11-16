# Features

## 1. Bimanual IK

BimanualIK는 고정된 pelvis/waist 기준에서 left·right hand의 위치와
orientation을 동시에 맞춥니다.

~~~text
31-axis SDK q
      │
      ├─ fixed: waist, legs, neck
      └─ solve: left arm 7 + right arm 7
                         │
                         ▼
             candidate q + residual/collision diagnostics
~~~

기본 solver는 arm joint만 변경합니다. target을 맞추지 못하거나 현재 collision
envelope와 겹치면 success=False와 reasons를 반환합니다. 실패 결과의
configuration은 분석용 best-effort일 수 있으므로 실행 대상으로 취급하지
않습니다.

## 2. Upper-body IK

UpperBodyIK는 torso와 양손을 하나의 UpperBodyPoses target으로 최적화합니다.
waist와 두 arm을 변경하며 legs와 neck은 seed 값을 보존합니다.
RealtimeUpperBodyIK는 waist와 arm을 제한된 단계로 나누어 최신 입력을
처리하기 위한 bounded 변형입니다.

이 solver는 controller나 trajectory executor가 아닙니다. 입력 freshness,
rate, stop, command ownership은 runtime이 관리합니다.

## 3. IMU 기반 wrist/palm pipeline

재사용 가능한 계산 stage는 다음 순서입니다.

~~~text
measured q + pelvis IMU
        │
        ▼
ground-aligned wrists
        │
        ▼
inward-facing palms
        │
        ├─ minimum-motion approach
        │       또는 collision-aware elbow detour
        │
        ▼
parallel mirrored-Y palm twist
~~~

### Ground alignment

solve_ground_aligned_wrists()는 pelvis-frame의 hand-root target을 만들고
WristAxisAlignmentIK로 wrist 6축만 풉니다. elbow seed를 제공하면 left/right
elbow pitch를 먼저 설정하고, None이면 측정값을 보존합니다.

### Palm facing

solve_ground_aligned_facing_palms()는 ground 결과를 seed로 사용합니다. 양손
palm center 위치를 유지하면서 각 palm local +X가 서로를 향하도록
WristOrientationIK를 적용합니다.

### Approach

solve_minimum_motion_palm_approach()는 palm center를 대칭으로 이동해
요청 gap에 접근합니다. solve_collision_aware_palm_approach()는 direct path를
먼저 검사하고, 필요하면 elbow-out waypoint를 둔 두 구간 detour를 검색합니다.
detour를 사용해도 두 stage의 hand 6D target은 유지됩니다.

### Parallel twist

solve_parallel_palm_twist()는 palm center를 고정한 채 mirrored local Y축을
사용해 두 손을 동기화 회전합니다. 모든 stage는 계산-only이며 LowCmd를
전송하지 않습니다.

## 4. RCV contact와 grasp readiness

rcv_friction_clamp_frames()는 RCV finger landmark로 contact frame을 만들고,
PalmContactModel은 wrist/palm/grasp/pregrasp geometry를 계산합니다.
contact frame의 기본 해석은 다음과 같습니다.

- finger axis: local +Z
- palm normal: local +X
- object와의 접촉면: configuration과 object geometry로 계산

GraspApproachController와 GraspEligibility는 residual, source validity,
IK success, collision-free, joint limit 등을 조합해 geometry/readiness를
표시합니다. 이것은 실제 contact sensor, friction, payload 성공의 증명이
아닙니다.

GraspAlignment는 solved wrist에서 pregrasp/contact wrist까지의
minimum-jerk target path를 생성합니다. trajectory 실행은 외부 계층의
책임입니다.

## 5. Object-centric QP와 virtual object

object 모듈은 한 object frame에 대한 양손 attachment를 유지하면서
joint velocity와 object twist를 계산합니다.

~~~text
common-frame J, M, c + qdot bounds
                    │
                    ▼
       bilateral relation priority
                    │
                    ▼
       object reference / continuity
                    │
                    ▼
       remaining joint null space
                    │
                    ▼
              qdot + V_O
~~~

object-centric QP solver의 priority는 큰 weight 하나로 흉내 내지 않고 순차적으로
lock합니다. 모든 joint box와 caller linear inequality는 각 priority에서
hard constraint로 유지됩니다.

BimanualVirtualObject의 상태는 FREE → CAPTURE → CAPTURED → HOLD로
구분합니다. stale input, invalid dt, QP failure, post-bound violation에서는
마지막 유효 target을 유지하는 정책을 사용합니다.

width는 0.08–0.30 m와 width speed/acceleration bound를 갖는 보조 변수입니다.
width solve는 손가락을 구동하거나 실제 object width를 측정하지 않습니다.

상세 함수와 실패 contract는 [Object-centric QP](OBJECT_CENTRIC_QP.md)를
참고합니다.

## 6. Box skills

BoxSkillSession은 virtual box grasp를 capture한 뒤 아래 계획을 생성합니다.

~~~text
HAND_CONTROL
    → GRASP_LOCKED
    → RETRACTED
    → TURNED / PLACED
    → RELEASED
    → RETURNED
~~~

지원 계획:

- plan_lift_retract(): torso +Z lift 후 inward retract와 tilt
- plan_retract(): 현재 object pose에서 retract/tilt
- plan_turn(): absolute SDK waist yaw로 torso와 object를 함께 회전
- plan_place(): target, 선택적 via pose로 placement 경로
- plan_release(): palm-center line 방향의 virtual separation
- plan_return(): release 이후 arms와 waist yaw 복귀

계획은 보통 arm 14축만 소유하며 turn/return이 요청될 때 waist yaw가 추가됩니다.
생성된 31축 configuration은 FK/검증 context이므로 그대로 전체 LowCmd로
송신하지 않습니다. 외부 executor가 endpoint를 확인한 뒤 complete()를
호출해야 session이 진행합니다.

## 7. Collision과 path planning

기본 collision model은 packaged sphere decomposition이며, solver는
replace_collision_spheres()와 primitive 설정을 제공합니다. 이를 사용해
현재 configuration과 sampled joint path를 검사할 수 있습니다.

이 모델은 full mesh contact/dynamics 모델이 아닙니다. payload, table, gripper
closure, friction, external obstacle을 검증하려면 runtime 또는 별도 simulator가
추가 검사를 제공해야 합니다.

MuJoCo helper와 experiments/의 benchmark·replay 경로는 simulator/probe 용도이며,
native SDK LowCmd transport나 hardware validation 경로가 아닙니다.
