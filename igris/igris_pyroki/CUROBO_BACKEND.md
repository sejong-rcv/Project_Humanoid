# igris_pyroki cuRobo backend

`igris_pyroki.backends.curobo`는 기존 `igris_ik`의 cuRobo 알고리즘을
`igris_pyroki`의 solver → realtime → robot 구조에 연결한다. 최적화 수식을
복사하지 않고 입력·출력 타입과 좌표계, 결과 판정, 실행기 계약을 변환한다.
기본 `igris_pyroki.BimanualIK`는 기존 PyRoki 구현이다.

## 실행

저장소 루트에서 기존 cuRobo CUDA 환경을 사용한다. 이 경로는 현재 머신 기준이며
다른 머신에서는 `igris_ik`의 의존성이 설치된 Python으로 바꾼다.

```bash
export PYTHONPATH="$PWD/igris/igris_pyroki/src:$PWD/igris/igris_curobo/src${PYTHONPATH:+:$PYTHONPATH}"
/home/rcv/workspace/curobo/.venv/bin/python igris/igris_pyroki/examples/curobo_backend.py
```

예제는 오프라인 31축 seed에서 양손 hold와 왼손 5 mm moveL을 계산하고 JSON을
출력한다. 로봇 세션이나 DDS writer를 만들지 않는다. CUDA가 필요하며 첫
`warmup`은 이후 solve보다 오래 걸린다. 모듈 import 자체에는 JAX·Torch·SDK를
즉시 로드하지 않는다. 생성자에서 cuRobo를 로드한다.

기존 프로그램에서는 solver import를 바꾸고 cuRobo 설정을 전달한다.

```python
from igris_pyroki import RobotConfiguration, Pose, HandPoses, UpperBodyPoses
from igris_pyroki.backends.curobo import (
    BimanualIK, RealtimeBimanualIK, HandIKConfig,
    UpperBodyIK, RealtimeUpperBodyIK, UpperBodySolverConfig,
    WristOrientationIK, WristAxisAlignmentIK, WaistAssistedBimanualIK,
    SeparatedWaistIK,
)
```

`SolverConfig`는 `HandIKConfig`의 별칭이다. 상체는 native `IKConfig`를 확장한
`UpperBodySolverConfig`를 사용한다. PyRoki 전용 설정 객체나 cost weight를
cuRobo 설정으로 자동 치환하지 않는다. 기존 cuRobo weight, iteration, collision
padding, velocity, calibration 설정은 해당 native config와 `solver.native`에 있다.

## 모듈 연결

| 기존 알고리즘 | cuRobo backend 진입점 / 공유 모듈 |
|---|---|
| 양팔·delta·손목 pose/axis IK | `curobo.solver`, `curobo.wrist_orientation` |
| torso·양손 IK, local streaming | `curobo.upper_body` |
| reach 기반 허리 보조 | `curobo.waist_assist` |
| 지정 waist yaw + arm IK | `curobo.realtime.SeparatedWaistIK` |
| profile / moveJ / moveL / smoothing·경로 검사 | `curobo.robot.BimanualTrajectoryPlanner` |
| deadline replay | `curobo.robot.TrajectoryExecutor` |
| policy pose chunk → C1 관절 궤적 | `curobo.robot.action_chunk` |
| GMR frame seed 및 상체 replay | `curobo.gmr` (공유 `GmrTrajectory`, 승인 결과만 다음 seed에 반영) |
| retarget·neutral/clutch·jump gate·gravity·Cartesian tracking | `curobo.realtime.retarget`, `.gravity`, `.cartesian` 및 공유 `igris_pyroki.realtime` |
| native 관측·명령·arm controller | `curobo.realtime.robot_control` |
| palm frame/contact | `curobo.palm_contact` |
| 지면 정렬 → palm-facing → approach → twist | 기존 `igris_pyroki`의 `solve_*` 함수에 backend solver 전달 |
| grasp/object lock, BoxSkillSession, VR object fusion | 기존 `igris_pyroki` 모듈에 backend solver 전달 |

마지막 두 행의 기하·상태 알고리즘은 공유 구현을 그대로 사용한다.
`solver_interfaces`는 wrist-only·full-arm 구분을 JAX import 없이 검사한다.

## 입출력 및 실행 계약

- 공통 결과는 기존 `RobotConfiguration`, `IKResult`, `UpperBodyIKResult`,
  `WaistAssistIKResult`, `ArmJointTrajectory`, `PlannedArmTrajectory` 타입이다.
  SDK 31축 순서, radian, position metre, quaternion `wxyz`를 보존한다.
- 공유 pose는 pelvis/base 기준 `l_hand_root`, `r_hand_root`다. native 상체 IK의
  기본 `end_effector_left/right`를 숫자만 복사해 재해석하지 않고, adapter가
  실제 cuRobo FK/IK tool frame을 hand root로 선택한다. native 기본값은 유지한다.
- 공유 상체는 torso·양손 3-pose와 fixed neck 계약이다. head를 포함한 native
  HMD retarget/gravity/Cartesian 모듈은 해당 모듈이 export하는 native `Pose`,
  `UpperBodyTargets`를 사용한다. 공유 `UpperBodyPoses`와 혼용하지 않는다.
  head/neck tracking은 기존 `igris_ik.UpperBodyIK(IKConfig(...))` 경로를 유지한다.
- 상체 기본 native cost는 torso 회전 중심이다. adapter는 실제 torso 위치·회전
  오차도 검사하며 위치 8 mm 또는 회전 0.08 rad 초과 시 실패한다. 제한은
  `UpperBodySolverConfig`에서 조절한다. 임의 torso xyz 추종을 보장하지 않는다.
- `success`, `collision_free`, `constraints_satisfied`, `reasons`,
  `diagnostics.used_global`을 보존한다. 최소 충돌 거리는 활성 sphere pair의
  실제 표면 간 signed 거리이고 padding은 별도 constraint 검사에 적용된다.
- 실시간 solver 3종은 유효한 관측값으로 prime하고 global recovery를 끈다.
  거절/예외 시 마지막 승인 warm state로 복원한다. 호출자는 성공 후보만 명령에
  반영해야 한다. `solve_time_s`는 변환·추가 검사를 포함한 전체 호출 시간이다.
  상체·허리 분리 solver는 수락 전에 native `check_motion`으로 처방된 허리까지
  주기당 속도 및 연결 경로를 검사한다.
- `curobo.robot.TrajectoryLimits`는 공유 limits에 `smoothing_window_s`를
  추가한다(기본 0.05, 0이면 끔). smoothing 후 충돌·residual 및 연결 구간
  검사는 native planner가 수행하며 실패는 공유 `PlanFailure`로 전달한다.
- 기존 `BimanualMotionController`에는 backend planner와
  `executor_factory=curobo.robot.TrajectoryExecutor`를 함께 주입한다.
  공유 `RobotSession`의 capture/preview/activate/feedback 흐름을 따른다.
  실행기는 원래 다음 샘플 deadline의 지연을 기준으로 `executor_lateness`를
  반환한다(기본 50 ms). 원래 지연과 skip 후 지연은 별도 통계다.
- native `ArmController`는 `robot_control`에서 함께 export하는 native
  `RobotState`, `RobotCommand`를 사용한다. 공유 `RobotSession`과는 별도 경로다.

PyRoki 전용 elbow 우회 탐색은 cuRobo HandIK에 없으므로 직접 경로가 막히면
`blocked` / `elbow_detour_unavailable`을 반환한다. PyRoki collision-editor의
payload/GUI 모델을 cuRobo collision model로 자동 변환하지 않는다. 샘플 기반
경로 검사는 연속 충돌 증명이나 실물 동역학 검증이 아니다.

## 검증

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/rcv/workspace/curobo/.venv/bin/python -m pytest \
  igris/igris_pyroki/tests/test_curobo_backend.py -q -k 'not real_cuda'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/rcv/workspace/curobo/.venv/bin/python -m pytest \
  igris/igris_pyroki/tests/test_curobo_backend.py -q -k real_cuda -s
```

CPU 검사는 공유 palm·명령·실행기·실제 recorder 연결과 실패 계약을 확인한다.
CUDA 검사는 양팔/상체 hold, 작은 moveL/profile/BoxSkill 계획, 손목의 고정 관절,
물체 hold, action chunk, global 차단과 실패 복원을 확인한다. 손목 정렬의 임의
목표 성공률, p95 주기 예산, 시뮬레이터의 물체 운반 및 하드웨어 추종은 이 검사의
판정 범위가 아니다. free-base 시뮬레이션 설정이나 gain은 이 adapter가 바꾸지 않는다.

2026-09-13 검증 결과: backend CPU 13개, 이를 포함한 공유 모듈 회귀 114개와
19 subtests, native cuRobo 회귀 58개와 9 subtests 통과. 실제 GPU backend
통합 3개와 기존 TCP moveJ/moveL·허리 분리 회귀 3개도 통과했다.
예제는 21 samples / 1초 moveL을 출력했고 최대 위치 residual은
0.00000523 m였다. 이 수치는 해당 작은 오프라인 경로의 결과다.
