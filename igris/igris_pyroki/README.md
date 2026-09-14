# igris-pyroki

cuRobo 구현은 선택형 [`igris_pyroki.backends.curobo`](CUROBO_BACKEND.md)에서
기존 solver·realtime·robot 구조와 공통 자료형으로 사용할 수 있다.
[오프라인 IK/moveL 예제](examples/curobo_backend.py)와 실행·검증 명령은 가이드를 참고한다.

### 저장 정렬 경로 실기 연결 (2026-09-10, 아직 실기 미검증)

실행기 계측: GUI의 `selected late`는 건너뛴 뒤 샘플 기준(기존 지표),
`original late`는 건너뛰기 전 다음 예정 샘플 기준, `submit`은 전체 콜백의
최대 벽시계 소요 시간이다. `metadata.json`의 `submit_stages` 이벤트는
target_index별 command/state/record 시간을, `executor_timing` 이벤트는
각 완료된 시도의 예정·선택 deadline, wake, submit 시작/종료 시각을 남긴다.
command 시간에는 session lock 대기/명령 conditioning/native 전달이 포함되며,
GIL 대기도 각 벽시계 시간에 포함된다. 이것만으로 GIL과 lock을 구분할 수는 없다.
계측 이벤트 자체의 비용은 stage 시간에서 제외되고 전체 submit 시간에는 포함된다.
기존 fault/실험 판정 기준과 100 Hz는 변경하지 않았다. 이 계측은 프로세스
재시작 후에만 적용된다. **ACTIVE hold 중에는 적용을 위해 임의 재시작하지 않는다.**

`bash run_saved_alignment_real_viser.sh`는 8097에서 **수신 전용**으로 시작한다.
현재 실험은 저장 캡처 `live_capture_1788981091.json`과 정렬 결과를 사용하며,
경로 **25% / 5초 quintic 이동 + 2초 유지**로 고정한다. 관련 파일은
`artifacts/collision_refit_2026-09-10/`에 있어야 한다.

- 기존 `Capture → Plan → Preview → Activate → Execute` 실행기를 사용한다.
  `--enable-lowcmd`는 별도 실기 승인 이후에만 지정한다. Capture는 기존 SDK
  writer가 송신하는 동안 수행하고, Activate 전에는 기존 writer를 중지하여
  기존 quiet-source gate를 통과해야 한다. 이 스크립트는 자동 인계하지 않는다.
- Plan은 저장 시작 대비 캡처 0.02 rad, 실측 대비 시작 0.03 rad,
  LowState 0.10초 이내, 중력 방향 변화 2° 이내를 요구한다. 순수 world-yaw는
  중력 비교에서 제외된다. 충돌은 현재 로드한 baseline spheres + torso 3-box/
  upper-arm capsule로 0.5° 간격, 5 mm 여유를 다시 검사한다.
- Execute 직전 command 시작 오차 0.005 rad와 실측/IMU freshness를 재검사한다.
  기존 session 추종/통신 fault gate와 trace 기록을 유지한다. Return도 별도
  클릭과 경로 재검사가 필요하다. **2초 유지가 끝나도 ACTIVE hold는 계속되며,
  자동 복귀·release·비상정지를 의미하지 않는다.** 허리·하지·목은 캡처 명령 유지.
- 오프라인 저장 데이터 검사: 701 samples / 7초, 최대 0.16958 rad/s,
  0.10443 rad/s², 최소 여유 8.10 mm. FK로 만든 pose의 residual=0은 IK 성능
  증거가 아니다. 실제 추종, 토크 및 동적 충돌 여유는 아직 검증하지 않았다.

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
  deadline은 경로 탐색 한 번이 반환된 뒤 확인하므로, 실행 중인 우회 탐색을
  2초에 강제 중단하는 hard deadline은 아니다.
  `requested/planned/previewed`를 분리해서 표시하며, 아직 계산되지 않았거나 충돌로
  막힌 요청은 그 이하의 검증 완료 자세에서 멈춘다.
- `Approach timings`: 현재 계획 세대의 누적 `IK+FK`, 경로 충돌 검사,
  우회 탐색 및 반환된 경로의 계산 시간을 표시한다.
  `worker wall`은 예외/timeout을 포함한 실제 worker 호출 시간,
  `failed attempts`는 예외로 결과를 반환하지 못한 시도의 시간이다.
  따라서 `returned-route compute`와 worker 시간은 같지 않을 수 있다.
  기존 안전 preview가 남아 있어도 `Approach planner`의 `error`를 표시한다.
  `detour inclusive`는 해당 우회 시도의 IK·충돌 시간을 **포함**하므로 더하지 않는다.
  JIT 최초 컴파일 시간과 warm 상태의 계산 시간은 구분해서 비교해야 한다.
  경로 검사는 동일한 0.5° 샘플을 32개씩 묶어 계산하며 충돌 여유는 유지한다.
  오프라인 전후 비교: `PYTHONPATH=src python experiments/benchmark_approach_planning.py
  --output artifacts/planning_speed_comparison.json` (DDS·실로봇 명령 없음).
  GPU 후보 병렬화 비교는 별도 실험이다:
  `bash run_gpu_planning_benchmark.sh <Python경로> cpu|gpu <결과.json>`.
  `experiments/gpu_detour_probe.py`는 동일한 CPU 생성 anchor에서 직접 접근과
  8개 우회 후보를 비교한다. 이는 아래 hybrid 통합 이전의 prototype 측정이다.
  2026-09-09 동일 입력 warm 3회 중앙값: 20% 직접 접근 CPU 순차 0.152초,
  GPU 순차 0.798초; 97% 우회 CPU 순차 1.921초, CPU 병렬 3.590초,
  GPU 순차 4.938초, GPU 병렬 0.651초. 첫 컴파일은 제외했다.
  모든 방식의 선택 경로/성공 판정이 일치하고 관절각 차이는 2e-4 rad 이내였다.
  한 저장 자세의 두 요청에 대한 실험으로, 임의 자세의 2초 완료나 실기 안전을 보장하지 않는다.
  별도 기본 자세 후보 테스트에서는 GPU 순차/병렬 관절각의 엄격한 2e-4 rad
  일치 기준을 한 번 넘었다(최대 2.17e-4 rad, 약 0.012°). 재진단에서는
  차이가 5.60e-5 rad 이하였고 성공/충돌 판정은 같았다. 이 재실행 간 차이는
  아직 원인을 확정하지 않았으며 테스트 기준을 완화하지 않았다.
  따라서 CPU solver가 기본이며, hybrid는 GPU 후보의 raw 관절 제한, 고정축,
  양손 pose 오차와 양쪽 경로의 충돌을 CPU에서 재검증한 뒤에만 preview에 사용한다.
  결과는 `artifacts/gpu_planning_2026-09-09/{cpu,gpu}.json`에 있다.
  GPU 시험은 SDK Python 3.12를 읽기 전용으로 공유하는 별도 venv에서
  JAX/jaxlib 0.11.1, NumPy 2.5.1, CUDA13 plugin 0.11.1로 수행했다.
  기존 SDK 설치는 변경하지 않았으며 `LD_LIBRARY_PATH`를 해제하고
  GPU 메모리 사전 할당을 끈다.
- Hybrid read-only GUI: `bash run_hybrid_palm_align_viser.sh`.
  기본 16개 우회 후보를 기존 1–8 cm 범위에서 생성한다. 직접 접근은 CPU에서
  먼저 검사하고 막힐 때만 GPU를 사용한다. GPU는 8개씩 묶어 처리한다.
  후보를 관절 이동량 순으로 CPU 검증하여 첫 유효 경로를 선택하므로,
  가장 작은 유효 경로를 선택하는 기준은 그대로다. 충돌 margin은 완화하지 않는다.
  `--detour-candidates 8|16|32`처럼 후보 수를 바꿀 수 있다(정수 2–64).
  후보 수 증가는 탐색 밀도 증가이지, 반드시 속도나 성공률 향상을 의미하지 않는다.
  GUI `Planning backend`에서 실제 backend와 후보 수를 확인한다.
  기존 collision JSON을 쓰려면 `--collision-model igris_collision_spheres.json`을 추가한다.
  `IGRIS_GPU_PYTHON`으로 SDK 호환 CUDA Python을 지정할 수 있다. 현재 기본 경로는
  임시 venv `/tmp/igris-jax-gpu-20260909.nGRgrI/bin/python`이며 삭제/재부팅 후
  없으면 별도 환경을 복원해야 한다. SDK Python/Viser 설치를 바꾸지는 않는다.
  hybrid 요청이 2초를 넘으면 늦은 결과는 채택하지 않고 기존 검증 구간을 유지한다.
  실행 중인 JAX kernel은 강제 중단하지 못하므로 hard real-time 보장은 아니다.
  오프라인 검증: `PYTHONPATH=src <CUDA Python> experiments/benchmark_hybrid_approach.py`;
  결과: `artifacts/gpu_planning_2026-09-09/hybrid_counts.json`.
  2026-09-09, 197 spheres/11,508 pairs의 저장 자세 97% 접근, warm 3회 중앙값:
  8개 0.761초, 16개 3.115초, 32개 7.007초(`hybrid_counts_ranked.json`).
  실행 순서를 고정한 `PYTHONHASHSEED=0` 별도 16개 재실행은 4.426초였다.
  선택한 1 cm 우회는 CPU 경로 검사에서 약 31.47 mm clearance로 통과했다.
  이 100회 반복 예산 측정에서는 **16/32후보의 2초 완료 목표가 미달**이었다.
  이 오프라인 측정은 시간 비교를 위해 deadline=10초를 사용했다.
  실제 GUI는 2초 제한을 유지하므로 같은 어려운 요청의 늦은 결과를 채택하지 않는다.
- 2026-09-10 GUI 경합 수정: 관절 배열이 완전히 동일한 robot/ghost에는
  `ViserUrdf.update_cfg`를 반복 호출하지 않는다. 실측 값의 작은 변화도 반영하며
  IK, collision 검사, 후보 수, deadline은 변경하지 않았다.
  `experiments/profile_gui_planning.py --compare-render --repeats 3 --output <폴더>`로
  DDS 없는 동일 프로세스 교차 replay를 실행할 수 있다(CUDA Python, `PYTHONHASHSEED=0`).
  25 spheres, 20% 요청+20%p lookahead의 8개 direct 구간에서 GUI 포함 중앙값은
  기존 0.983초 → 0.382초였다. 전후 경로/판정 동일, 관절각 차이 1e-7 rad 이내.
  결과: `artifacts/gui_planning_profile_2026-09-10/paired/results.json`.
  이는 GUI 중복 갱신 병목의 개선이며, 위 197-sphere GPU 우회 탐색 시간이나
  실제 LowState 입력에서 모든 요청의 2초 완료를 보장하는 결과는 아니다.
- 2026-09-10 우회 반복 예산: hybrid GPU 우회만 최대 16회로 제한한다.
  CPU 직접 접근 solver, 관절 제한, 5 mm collision margin과 CPU 경로 검사는 유지한다.
  저장한 실측 자세(25 spheres), 같은 16개 후보의 비교에서 100회/32회/16회 모두
  16개 경로가 통과했고 warm GPU 계산은 각각 약 4.26/1.73/0.55초였다.
  `experiments/probe_shoulder_constraints.py --source artifacts/shoulder_probe_2026-09-10/lowstate.json
  --output <비교.json> --weights 10 --iterations 16 32 100`으로 비교한다.
  `experiments/probe_detour_deadline.py`의 전체 hybrid 요청은 warm 3회
  0.590–0.592초, clearance 5.236 mm로 통과했다(`artifacts/shoulder_probe_2026-09-10/deadline16.json`).
  이는 단일 저장 자세의 검증이며, 197-sphere 모델·모든 자세·실기 안전을 보장하지 않는다.
  반복 종료 자체가 성공 판정은 아니다. 기존 CPU 검증 실패/시간 초과 시 수락하지 않는다.
- `Capture state & IMU / rebuild`: 최신 measured/facing 자세와 active collision
  model을 새 anchor로 캡처하고 이전 세대의 미완료 계산 결과를 폐기한다.
  첫 유효 LowState/IMU를 자동 캡처한 뒤 **계획용 관절·IMU·ghost 좌표계는 고정**된다.
  새 패킷은 solid 실측 로봇과 blue HAND ROOT만 갱신하며 계획을 취소하지 않는다.
  `Planning reference=FROZEN`은 이 기준 자세를 뜻한다. 팔꿈치 seed 변경은 같은
  캡처에서 재계획하며, 새 실측 자세로 시작하려면 Capture를 누른다.
  Capture는 IMU drift 보정이 아니다. solid의 IMU 표시는 계속 live이므로 이후
  다시 벌어질 수 있으며, 계획 ghost만 캡처 기준에 고정된다.
  수신 만료 시 후보를 숨기는 기존 동작은 유지하며, 수신 복구만으로 새 자세를
  캡처하지 않는다. 이는 offline preview이며 실로봇 실행 유효성 판단이 아니다.
- `Palm rotation (deg)`: 왼손 `-Y`/오른손 `+Y` 기준 `-90°`부터 `+90°`
- `Use adjustable elbow seed`: 좌·우 seed slider 값을 사용한다. 해제하면 캡처한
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

#### torso 3-Box 검토 (8094) 및 선택적 IK 연결

`bash run_collision_mesh_review.sh`는 torso 상·중·하 Box 3개와 좌우 upper-arm Capsule
각 1개, 총 5도형을 표시한다. 구 채우기·자동 보강·coverage 점은 표시하지 않는다.
최초 분할은 기존 `minimal_primitives.json`의 torso를 높이 방향으로 3등분하여
합친 외곽 범위를 보존한다. 단순 분할만으로 충돌이 해결된다는 뜻은 아니다.
상단(초록), 중단(자주), 하단(주황)은 `Edit primitive`의
`torso_upper / torso_middle / torso_lower`에서 위치·폭·깊이·높이를 독립 조절한다.
`Save 5 primitives`는 `artifacts/collision_refit_2026-09-10/minimal_primitives_v2.json`에
저장한다. 다음 실행은 v2 파일을 우선 읽는다. 기존 v1 파일은 덮어쓰지 않는다.
v2의 `links.torso`는 상·중·하 Box 목록이며 세 도형 모두 실제 torso 링크의 FK를 따른다.
외형 전체 coverage는 보장하지 않는다. 이 형식은 기존 sphere JSON과 별개다.
**8094 화면은 여전히 편집/검토 전용이다. 저장만으로 기존 GUI의 IK가 바뀌지는 않는다.**
기존 planner·나머지 부위 모델·수작업 JSON은 변경하지 않는다. 저장 자세를 사용하며
실시간 IMU, SDK/DDS 통신, 실로봇 명령도 없다.

저장한 `links`는 `ik.replace_collision_primitives(links)`로 명시적으로 적용한다.
torso/upper-arm의 구를 native Box/Capsule로 대체하며, 다른 링크의 구 및 기존
ignored pair 정책은 보존한다. IK 비용·결과 판정·보간 경로 검사가 같은 모델을 쓰고,
`HybridPalmApproach`의 GPU 후보 모델에도 동기화한다.
`ik.replace_collision_primitives(None)`으로 기존 구 모델로 복귀한다.
구로 다시 채우지 않는다. Capsule 길이는 반구를 포함한 전체 길이로 해석한다.

오프라인 동일 시작 상태 비교:

```bash
bash run_minimal_collision_benchmark.sh
```

새 3-Box 편집값 저장 후에는 다음처럼 v2 입력/출력을 명시한다(이전 결과 보존).

```bash
bash run_minimal_collision_benchmark.sh \
  --primitives artifacts/collision_refit_2026-09-10/minimal_primitives_v2.json \
  --output artifacts/collision_refit_2026-09-10/minimal_benchmark_v2.json
```

충돌 없는 저장 facing 자세에서 시작하려면 위 명령에 `--start-pose facing`을 추가하고
`--output artifacts/collision_refit_2026-09-10/minimal_benchmark_v2_facing.json`을 지정한다.
2026-09-10 수정 3-Box 모델 / approach 45% 시험은 2/2 우회 경로 성공,
warm 요청 0.648–0.657 s, 0.5° 이하 관절 보간 샘플의 재검사 최소 간격 10.97 mm였다.
도형과 5 mm 기준은 변경하지 않았다. 현재 자세에서 facing까지의 이동은
이 시험에 포함하지 않았으며, 실로봇·물체 접촉 검증도 아니다.

기본 비교 입력은 이전 검토의 `artifacts/collision_refit_2026-09-10/baseline.json`
(25 spheres)이며, 수작업 편집 파일을 자동 채택하지 않는다.
`--spheres PATH`로 다른 기준 모델을 명시할 수 있다.
출력 `artifacts/collision_refit_2026-09-10/minimal_benchmark.json`에는 도형 snapshot/hash,
동일 시작 q, warmup 시간, 2초 soft deadline의 warm 요청 2회 결과와 경로 검사를 기록한다.
스크립트는 저장 자세만 사용하며 SDK/DDS·실로봇 송신을 생성하지 않는다.
기본 GPU Python 경로가 없어지면 `IGRIS_GPU_PYTHON`으로 지정한다.
PyRoki native capsule-box 거리는 반복 근접점 근사이므로 정확한 mesh 충돌 판정이나
외형 전체 coverage를 보장하지 않는다. 실기 안전 검증을 대체하지 않는다.

2026-09-10 동일 시작 q / approach 45% 비교 결과:
기존 25구 모델은 우회 경로로 2/2 성공(0.564–0.566 s, 최소 간격 5.24 mm).
수정 native 모델은 21도형/101 pairs이며 2/2 blocked(0.871–0.883 s).
시작부터 왼쪽 upper-arm–torso가 2.38 mm 겹치고 오른쪽 간격도 1.64 mm로
5 mm 기준을 만족하지 않았다. JIT 등을 포함한 준비 시간은 각각 12.94/24.53 s로
위 warm 요청 시간과 별도다. 저장된 facing 자세의 native 최소 간격은 7.97 mm다.
이 결과는 새 모델이 기존 시작 자세를 거부한다는 증거이며,
새 모델에서 approach가 성공했다는 뜻은 아니다. 다음 검토는 충돌 없는 facing
시작 자세에서 수행한다. 기존 GUI 모델과 사용자가 편집한 JSON은 변경하지 않았다.

#### 박스 들기 → 세우며 회수 (8095, 오프라인)

```bash
bash run_box_lift_retract_viser.sh
# GUI 없이 같은 계획과 JSON 기록:
bash run_box_lift_retract_viser.sh --headless
```

저장된 `facing` 자세를 **파지 완료로 가정**하고 시작한다. 실제 파지나 영상에서
추출한 궤적이 아니다. 양 palm center의 중점을 박스 중심으로, 두 점 사이를
박스 Y축으로 잡는다. 폭은 이 간격(현재 35.8 cm), 깊이/높이는 가정값이며 편집 가능하다.

- `Lift` → torso +Z로 먼저 들기. 이후 `Pull inward` → torso −X 이동과
  `Stand box angle` → object +Y 회전을 동시에 수행한다.
- 값을 변경한 뒤 `Plan from saved grasp` → `Play checked path`.
  `Checked path (%)`로 구간을 살펴보고 `Back to start`로 시작 자세를 다시 본다.
- `Try rearward shoulder / elbow detours`를 켜면 직접 계획 실패 후 같은 시작
  자세에서 팔꿈치 뒤쪽 / 뒤쪽+바깥쪽 선호 후보를 순서대로 검사한다.
  CLI에서는 `--no-rearward`로 끈다. 손 목표, 관절 소유권, 경로 검사 기준은 유지한다.
  `RearwardBimanualIK.set_rearward_reference()`의 torso 기준 변위는 soft target이며,
  실제 변위와 동일하지 않다. JSON의 `attempts`에 실제 팔꿈치 투영 변위를 기록한다.
- `Try full-arm multi-start (16 seeds)`는 직접 계획이 막히면 같은 시작 상태에서
  재계획한다. 각 waypoint에서 기존 해/연결 경로가 실패할 때 최대 16개
  어깨 pitch/roll/yaw·elbow pitch 초기값으로 재시도한다. 대칭/비대칭 후보를
  사용하며 손목도 IK 변수지만 초기값은 직전 자세를 유지한다.
  초기 추정값과 직전 자세 유지 비용은 분리하며, 초기 추정값으로 로봇을 이동시키지 않는다.
  모든 연결 구간에 기존 파지 유지·충돌·관절 제한 검사를 적용한다.
  CLI `--no-arm-multistart`로 끌 수 있다. 단독 비교는 `--no-rearward`를 사용한다.
  이 방식은 막힌 waypoint의 local multi-start이지 전체 경로의 backtracking 탐색은 아니다.
- `BoxSkillSession.plan_lift_retract()`를 재사용할 수 있다. 양손의 object-relative
  변환을 유지하고, 팔 14축만 IK로 변경한다. waist/하지/neck는 고정한다.
- 편집한 3개 도형과 나머지 기존 구로 자기충돌을 검사한다. 추가로
  `TorsoPayloadGuard`가 가상 박스–torso Box 간격을 검사한다
  (OBB separating-axis gap; 분리 시 실제 거리의 보수적 하한).
- 검사 기준은 5 mm이며 경로 중간을 샘플링한다. 실패 시 `BLOCKED`와 이유를 표시하고
  완전한 성공으로 처리하지 않는다. 재생 가능한 부분은 검증된 prefix뿐이다.
- 박스–다른 로봇 링크/환경, 마찰력, 미끄러짐, 하중, 동역학은 **미검증**이다.
  전체 충돌 없는 물리 파지를 의미하지 않는다. SDK/DDS/LowCmd는 사용하지 않는다.

2026-09-10 기본값: **3 cm 들기 → 15° 세우며 3 cm 회수**가 16 waypoint 모두 통과했다.
최소 자기충돌 간격 7.54 mm, 가상 박스–torso 간격 195.34 mm.
3 cm 들기 → 30°/4 cm 회수는 직접 계획에서 자기충돌로 미완료였으나,
뒤쪽 2 cm + 바깥쪽 2 cm 선호(weight 2) 후보에서 23 waypoint를 통과했다.
최소 자기충돌 7.97 mm, 박스–torso 183.36 mm. 실제 팔꿈치 이동은 바깥쪽이
지배적이므로 **뒤쪽으로만 빼서 해결했다고 해석하지 않는다**. 뒤쪽 단독 후보는 미완료.
8 cm 들기 → −63°/11 cm 회수는 후보 추가 후에도 위치/방향 잔차로 미완료였다.
양팔 multi-start 단독 비교에서도 39번째 목표에서 기존 초기값과 추가 16개 모두
`position_residual`로 실패했다(시작 자세 포함 검증된 39개 자세). 마지막 허용 자세에서
오른 wrist pitch는 −40° 하한, 왼쪽은 약 −39.70°였다. 이는 관절 제한이 관련된
단서이지 전역적인 도달 불가능의 증명은 아니다. 실패 후보의 관절각과 잔차는
`multistart_user_minus63deg.json`의 `attempts[].candidate_attempts`에 저장한다.
실패한 17개 해(기존 1 + 추가 16)는 양 wrist pitch가 모두 −40°였고, 오른손 위치
오차는 9.81–9.90 mm로 기존 8 mm 기준을 초과했다. 기준/관절 범위는 변경하지 않았다.
후보 검사는 순차 실행이며 실시간/2초 완료를 보장하지 않는다. 성공한 후보 자체의
warm 계산은 약 1.8초였지만 최초 전체 탐색은 컴파일을 포함해 18.6초가 걸렸다.
기록은 `artifacts/box_lift_retract_2026-09-10/`에 있으며, 최초 JAX 컴파일을 포함한
시간은 warm 요청 시간과 구분해야 한다.

#### 오른손 기반 박스 teleop preview (8095, 읽기 전용)

```bash
bash run_right_hand_box_viser.sh
# 별도 터미널: 기존 SDK Python 3.12로 TOW3 LowCmd만 구독
bash run_tow3_right_hand_observer.sh --domain-id 0 --namespace igris_c_IG18
```

TOW3 주소는 `192.168.99.26`이다. 구독기 전용
토픽은 `igris_c_IG18/rt/lowcmd`이다(`low_cmd`가 아님).
`config/tow3_observer_cyclonedds.xml`이 USB Ethernet `enx00051bc1636f`와
`.26` discovery peer를 지정한다. 공용 SDK의 `.17` 설정은 변경하지 않으며
일반 `CYCLONEDDS_URI` 환경변수도 상속하지 않는다. 다른 네트워크에서는
`IGRIS_TOW3_CYCLONEDDS_URI=file:///absolute/path/to/observer.xml`로 명시한다.

- `Right-hand source = TOW3 observer`에서 fresh input을 확인한 뒤
  `Capture right hand & lock`을 누른다. Lock 당시 오른손과 박스 pose가 기준이다.
  입력 오른팔 SDK 관절 22–28의 FK만 사용하며, 왼팔·허리·하지 입력은 사용하지 않는다.
- 오른손 상대 이동의 0.5배를 박스 중심 이동으로, 상대 회전을 박스 중심 기준 회전으로
  적용한다. 양손은 캡처한 박스 상대 파지를 유지한다. 기본 축은 IGRIS FK 좌표계다.
  원시 TOW3 센서 pose를 직접 쓰는 기능이나 실제 박스 추정은 아니다.
- `Release input lock`은 입력 clutch 해제이며 파지 해제가 아니다. 현재 미리보기를
  유지한 채 손을 재배치하고 다시 Capture할 수 있다. `GUI handle (test)`는
  마우스로 시험하는 별도 입력이다. 실제 TOW3 수신으로 표시하지 않는다.
- 그림의 로봇은 **저장된 facing 자세에서 시작하는 IK 미리보기**이지 실로봇 LowState가
  아니다. 크기·grasp는 기존 가정값이다. 몸체/head proxy 충돌, 관절 한계와 grasp
  연결 경로 검사를 유지하지만 힘·미끄러짐·환경·완전한 mesh 충돌은 검증하지 않는다.
- GUI와 IK worker를 분리하고 입력 한 개만 최신 값으로 덮어쓴다. CPU 3-iteration IK로
  최대 30 Hz, 1회 최대 5 mm/2°를 시도한다. 긴 정밀 재탐색/GPU 후보 탐색은 이 경로에서
  호출하지 않는다. 계산·검증 100 ms 초과 결과는 폐기한다. JAX 실행 자체를 강제 중단하는
  hard realtime 보장은 아니다. 200 ms input timeout/입력 session 변경은 재캡처가 필요하다.
- observer는 **LowCmdSubscriber만** 생성한다. DDS publisher/streamer, 서비스 명령,
  TOW3 발행 활성화 및 기존 중계기 재시작은 하지 않는다. 오른팔 입력은 같은 호스트의
  `127.0.0.1:19095` UDP로만 전달한다. 수신 시각과 자체 sequence를 사용하며 header.seq를
  신뢰하지 않는다. SDK 환경은 `IGRIS_SDK_PYTHON`, GUI 환경은 `IGRIS_PYTHON`으로 지정한다.
  다른 머신에서 이 localhost 전용 timestamp 프로토콜을 그대로 사용하면 안 된다.

2026-09-10: 합성 90 Hz 입력, 10초 검사에서 300/300 steps 통과, 29.94 Hz.
CPU solve+check p50/p95/max = 23.75/25.56/27.50 ms,
input→checked = 28.92/34.01/37.60 ms, 초기 warmup 8.93초 별도.
허리·하지·목 고정 확인. GUI를 켠 합성 오른팔 관절 입력에서도 TRACKING 확인,
최근 p95 solve+check 37.6 ms / input→checked 45.6 ms.
실제 TOW3 센서에서 브라우저 paint까지의 end-to-end 지연은 **미검증**이다.
이 수치는 작은 이동 실험 결과이며 큰 회전/충돌 근처 성공률을 보장하지 않는다.

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu python experiments/benchmark_right_hand_box.py --duration 10
```

결과: `artifacts/right_hand_teleop/benchmark.json`.
기존 GPU 운반 경로 탐색은 아래 런처로 별도 실행한다(같은 8095 포트 동시 사용 불가).

#### 운반 자세 탐색 (8095, 오프라인)

`Find compact carry posture` → `Play checked path`로 확인한다. 수동 Lift/Pull/Angle
목표와 팔 detour 체크박스 대신, 박스 크기와 같은 저장 grasp를 사용한다.

`Compact solver`에서 `precise`(기존), `fast`(CPU 3회 IK → 정밀 재시도),
`gpu`(독립 후보 경로 8개씩 GPU 예측 → CPU 검사/정밀 재시도)를 선택한다.
GPU는 아래 스크립트로 실행해야 선택 가능하며, CUDA가 없으면 명시적으로 실패한다.

```bash
bash run_box_lift_retract_gpu_viser.sh --compact
# 같은 환경에서 각 방법을 두 번 비교 (첫 컴파일 비용은 별도 기록):
bash run_box_lift_retract_gpu_viser.sh --compact --headless --repeat 2 \
  --compact-solver gpu --output artifacts/box_lift_retract_2026-09-10/gpu_fast_carry.json
```

기존 CUDA 환경 `/tmp/igris-jax-gpu-20260909.nGRgrI/bin/python`을 재사용한다.
경로가 없어지면 `IGRIS_GPU_PYTHON`으로 지정한다. 이번 작업에서 패키지는 변경하지 않았다.
측정 환경은 Python 3.12.12, JAX/jaxlib 0.11.1, Viser 1.1.0, RTX 4090이다.
GPU 메모리 선점은 끄며, FK/충돌/파지 검증과 정밀 재시도는 CPU에서 수행한다.
미리 계산한 값은 시작 관절각과 양손 목표가 정확히 일치할 때만 사용한다.
빠른 해의 endpoint 또는 연결 경로가 실패하면 기존 정밀 IK로 다시 계산하며,
관절 범위·8mm 위치·0.08rad 방향·5mm 충돌 기준은 완화하지 않는다.

2026-09-10 같은 환경/시작/형상의 재실행 비교: precise **35.27초**, fast **23.32초**,
gpu **22.15초**. 각 방식 2회만 측정한 단일 사례로 통계적 성능 보장은 아니다.
GPU의 추가 이득은 fast 대비 약 5%로 작았으며, 남은 정밀 재시도 53회가 10.81초를 차지했다.
첫 준비 비용은 fast 13.09초, gpu 26.99초이며 GUI `Accelerated warmup`에 별도로 표시된다.
GPU 결과는 98 edge/49개 자세, 전방 돌출 31.93cm, 최소 자기충돌 6.15mm,
payload–body 48.11mm, 최대 손 위치 오차 5.42mm였다. 양팔 외 관절은 동일했다.
빠른/정밀 방식은 수치해가 달라 탐색 경로와 edge 수가 같지는 않다.

```bash
bash run_box_lift_retract_viser.sh --headless --compact \
  --output artifacts/box_lift_retract_2026-09-10/compact_carry.json
```

`search_compact_carry()`는 박스 표면의 torso 앞면 대비 전방 돌출량을 줄인다.
팔꿈치 간격 증가에는 작은 보조 비용을 둔다. 위치/높이 2cm, 기울기 10° 단위의
beam search이며, 회수 0–36cm / 높이 변화 −10–+16cm / object-Y 회전 ±80° 범위이다.
최대 240 edge, 20 round, beam 2, 45초 예산(진행 중인 IK는 중단하지 않음)을 사용한다.
양손 grasp와 허리·하지는 유지하고 `plan_object_path()`로 각 연결 구간을 검사한다.
반환된 경로는 오프라인 후보이며 사용자 세션을 자동으로 진행시키지 않는다.

`BodyPayloadGuard`는 기존 torso/상완/전완/pelvis/hip 형상과 head visual AABB를 검사한다.
상완 capsule은 보수적인 구 cover를 사용하며 원본 collision 설정은 수정하지 않는다.
파지 중인 손은 payload 검사에서 제외한다. 전체 mesh, 접촉 힘, 롤테이너는 미검증이다.

첫 비교: 전방 돌출 **49.09 → 33.93cm**, 회수 16cm / 높이 −10cm / 기울기 −10°.
45개 자세의 경로 검사 통과, 최소 자기충돌 간격 6.15mm, payload–body proxy 68.11mm.
팔꿈치 간격은 34.80 → 43.94cm로 증가했다. 91개 edge를 탐색했고 최초 실행 39.8초.
`BEST_CHECKED`는 탐색한 범위에서 개선된 경로라는 뜻이며 전역 최적 자세가 아니다.
특히 높이가 탐색 하한에 닿았으므로, 이 낮아진 자세가 원하는 운반 형태인지 육안 검토가 필요하다.

#### 이전 다중 구 자동 배치 실험 (미채택, 비교용 보존)

이전 비교 화면은 `PYTHONPATH=src python experiments/review_collision_meshes.py --port 8095`로 별도 실행한다.
저장된 관절 자세만 표시하는 **offline editor**이며 SDK/DDS 연결과 실로봇 명령이 없다.
IMU도 수신하지 않고 upright 좌표계로 고정한다. 기존 8091/8092/8093 및 수작업
`igris_collision_spheres.json`을 변경하지 않는다.

- `Candidate model`: baseline(25 spheres), compact(38), balanced(87), side_focused(122).
  torso·좌우 upper arm만 재생성하며 나머지 도형·제외 pair는 그대로다.
  side_focused는 torso 옆면 방향의 과대 표현을 줄인 비교 후보이지 채택된 기본값은 아니다.
- 청록 wireframe은 편집 모델, magenta 점은 덮이지 않은 메시 표면 샘플,
  `Show original spheres`는 회색 기존 모델이다. `Saved joint pose`로 동일 저장 자세들을 비교한다.
  Coverage는 **Apply 전 편집 내용**도 반영하며, `Applied model clearance`는 Apply된 모델만 검사한다.
- 기존 sphere/group 편집 기능을 그대로 사용한다. 모델 전환 시 각 후보의 메모리상 편집을 보존한다.
  `Save JSON`은 `artifacts/collision_refit_2026-09-10/edited_<candidate>.json`에만 저장한다.
  생성 원본과 사용자의 기존 JSON은 덮어쓰지 않는다. 저장하지 않은 편집은 종료 시 사라진다.
- 자동 배치 함수: `igris_pyroki.collision_mesh_fit.refit_upper_body`.
  URDF visual scale/origin을 적용한 링크 좌표계에서 볼록 외피를 격자 분할하고
  각 구역 전체를 감싸는 구를 배치한다. 생성 당시 외피 체적을 보수적으로 덮지만,
  오목한 부분과 구역 바깥도 감싸므로 **정확한 메시 충돌 모델이 아니다**.
  수작업 편집 후 coverage 표시는 유한 표면 샘플 검사이며 연속 체적 보장을 하지 않는다.

재생성: `PYTHONPATH=src python experiments/refit_collision_meshes.py`.
동일 저장 자세 GPU 비교는 CUDA Python에서 `--benchmark`를 추가한다
(`PYTHONHASHSEED=0`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `JAX_PLATFORMS=cuda,cpu`).
GUI는 benchmark가 남긴 `report.json`의 저장 자세를 사용한다.

검증 한계: 세 후보 모두 19,483개 메시 표면 샘플에서 누락은 없었지만, 기존 approach와
9도 twist를 차단했다. old_approach_final의 sphere clearance는 compact -44.76 mm,
balanced -42.54 mm, side_focused -21.40 mm다. 같은 자세의 upper-arm 표면 샘플은
torso 메시 내부로 들어가지 않아 **과대 충돌 판정 가능성이 남아 있다**.
이는 전체 triangle 교차를 배제하는 증명은 아니다. 이 때문에 현재 planner 기본값은 교체하지 않았다.
Warm 2회 전체 hybrid 요청은 각각 약 0.56/0.57/0.63초였으나 모두 blocked 결과이며,
성공 경로의 계산 속도나 실제 로봇 안전을 입증하지 않는다. 자료는 같은 artifact 폴더의
`report.json`, `mesh_contacts.json`을 참고한다.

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

## 사용자 호출형 박스 스킬 (2026-09-09)

외골격으로 접근 → palm facing → twist → approach → **사용자 파지 확인** 이후의
회수·허리 회전·배치·해제·복귀를 `box_skills.py`의 `BoxSkillSession`으로 제공한다.
각 메서드를 사용자가 따로 호출하며 자동 순서 실행이나 에이전트 판단은 포함하지 않는다.
기존 palm 함수와 background approach의 20%p lookahead/2초 설정은 유지한다.

카메라 캘리브레이션은 필요 없다. `capture_grasp`는 두 palm center
(HAND ROOT +Z 0.125 m)의 **중점**을 가상 물체 원점으로 캡처한다. 초기 방향은
torso 방향이며 `object_wxyz`로 명시할 수도 있다. 실제 박스 중심·접촉·미끄러짐을
측정한 값은 아니다. 좌우 hand-root의 물체 상대 pose를 함께 저장하므로 lock 직후
목표 pose가 튀지 않는다.

- `capture_grasp(q, operator_confirmed=True)`: 사용자 파지 확인, 상대 pose 캡처.
- `plan_retract(inward_m=..., tilt_rad=..., lift_m=...)`: 현재 가상 중심을 유지하며
  local Y축으로 기울이고, 현재 torso -X 방향으로 회수한다. 회전과 이동은 동시에
  보간한다. 값은 현재 수락된 자세 대비 증분이며 `tilt_axis_object`로 축을 바꿀 수 있다.
  기존 palm twist의 mirrored wrist 회전과 달리 **물체와 양손 전체가 강체로 회전**한다.
- `plan_turn(waist_yaw_rad=...)`: SDK waist yaw **절대각(rad)**. 실제 torso FK를
  이용해 물체가 몸과 함께 회전한다. waist roll/pitch는 고정한다.
- `plan_place(target, via=...)`: pelvis 기준 가상 물체 중심의 6D 목표와 선택적인
  slot 입구 waypoint. slot 인식·선택은 외부 입력이다. `PLACED`는 기하학적 목표 도달이며
  박스의 지지나 적재 성공을 판정하지 않는다.
- `plan_release(separation_per_hand_m=..., support_confirmed=True)`: 사용자가 지지를
  확인한 뒤 현재 palm-center 연결선을 따라 손을 바깥으로 벌린다. 손가락 구동은 없다.
- `plan_return()`: 해제 완료 후 저장한 준비 자세의 양팔과 waist yaw로 복귀.
  직선 관절 경로가 막히면 실패하며 우회 경로를 자동 생성하지 않는다.

`BoxSkillPlan`에는 waypoint, `success/reasons`, 관절 제어 범위가 들어간다.
`owned_joint_ids`는 기본 15–28이며 turn/return만 0번 waist yaw를 추가한다.
`owned_q`는 해당 관절만의 배열이다. `configurations`의 31축은 FK·검사를 위한
문맥이므로 **그대로 전신 LowCmd로 송신하면 안 된다.** 하지·neck의 제어권은 포함하지 않는다.

계획만으로 session 상태는 바뀌지 않는다. 완료 피드백을 받은 호출자가
`complete(plan, observed_configuration)`을 호출해야 한다. endpoint 관절 오차와
강체 파지 오차를 검사하며 실패·취소·이전 세대 plan은 완료 처리하지 않는다.
`cancel()`은 계획을 폐기하고 파지는 유지한다. `hand_back(observed,
operator_confirmed=True)`는 명시적 제어권 반환이며 실제 이동·손 벌리기를 수행하지 않는다.
외골격과의 부드러운 실제 handover는 기존 실행 계층에서 처리해야 한다.

```python
import math
from igris_pyroki import BimanualIK, BoxSkillSession, RobotConfiguration

ik = BimanualIK()
neutral = RobotConfiguration.from_sdk(neutral_q_31)
grasp_q = RobotConfiguration.from_sdk(prepared_q_31)
ik.warmup(grasp_q)
skills = BoxSkillSession(ik, return_configuration=neutral)
skills.capture_grasp(grasp_q, operator_confirmed=True)
plan = skills.plan_retract(inward_m=0.03, tilt_rad=math.radians(10))

if plan.success:
    # Offline preview에서만 endpoint를 도달한 것으로 수락한다.
    # 실기 연결 시에는 실행 완료 후 최신 measured configuration을 전달해야 한다.
    skills.complete(plan, plan.configuration)
else:
    print(plan.reasons)  # best-effort/partial prefix를 실행하지 않는다.
```

### 박스 스킬 전용 Viser

기존 palm 화면의 **Export box skill snapshot**을 누르면 성공한 최종 후보,
캡처 기준의 복귀 자세·IMU와 현재 collision sphere 모델을
`palm_skill_snapshot.json`에 저장한다. 최신 LowState와 성공한 최종 preview가 필요하다.
기본 저장 위치는 collision JSON과 같은 디렉토리다.

```bash
./run_box_skills_viser.sh --q-json ./palm_skill_snapshot.json
```

기본 모드는 `http://localhost:8093`의 별도 화면이며 DDS·LowCmd·MuJoCo를 생성하지 않는다.
일반 PyRoki Python 환경으로 실행하며 `IGRIS_PYTHON`으로 interpreter를 지정할 수 있다.
JSON은 31축 배열 또는 `q_sdk`, 선택적 `return_q_sdk`/`imu_wxyz`/
`collision_spheres`를 가진 object다. `--q-json`을 생략하면 기본 자세를 표시한다.
이 기본 자세는 파지가 준비됐다는 의미가 아니다.

1. 파지 가정을 확인하고 `Capture virtual grasp`.
2. 원하는 스킬의 값을 정해 `Plan ...`.
3. `Path preview (%)`로 경로를 확인하고 `Accept endpoint in preview`.
4. 배치는 가상 중심의 slot target handle을 조작한다. 해제는 지지 확인이 필요하다.
5. 복귀 후 다시 capture하거나 `Reset entire offline preview`로 반복한다.

실패 prefix도 검토할 수 있지만 완료 수락은 막는다. 취소 후에는 마지막 수락 자세와
파지 상태가 유지된다. 표시한 박스 크기는 **시각화용 proxy**다.

#### 실로봇 시연 중 read-only 표시

```bash
./run_box_skills_viser.sh --robot-source sdk
```

- 기존 SDK Python **3.12** Pixi 환경, `cyclonedds.xml`, namespace
  `igris_c_IG17`을 재사용한다. `IGRIS_SDK_ROOT`/`IGRIS_PYTHON`/
  `CYCLONEDDS_URI`로 지정 가능하다. Python 3.13에 3.12 native SDK를 직접
  import할 수 없다. Viser 버전은 변경하지 않는다.
- solid는 실시간 LowState 관절과 **pelvis로 보정된 IMU**다. 기존과 동일한
  mount 기본값 `--imu-mount-rpy-deg 0 90 0`을 사용한다. root 위치 이동은
  측정하지 않으며, 양손 중심 좌표축은 hand root의 local +Z 12.5 cm다.
- `Capture measured posture / reset preview`는 최신 실측 자세·IMU를
  계획 시작점과 복귀 자세로 저장하고 이전 preview/lock을 지운다. 로봇은 움직이지
  않는다. amber는 수락한 preview, cyan은 계획 후보이며 캡처 좌표계에 고정된다.
  이후 실측 갱신이 preview나 계획을 덮어쓰지 않는다.
- IK 계산 중에도 실측 갱신을 수행한다. LowState가 0.25초 이상 오래되면
  `STALE`과 마지막 유효 자세를 표시하고 새 캡처를 막는다.
  `--lowstate-timeout-s`는 표시/캡처 판단값이지 제어 watchdog이 아니다.
  IMU가 없을 때도 새 캡처를 막고 `imu_unavailable`을 표시한다.
- DDS subscriber만 사용한다. **LowCmd publisher/streamer와 MuJoCo는 생성하지
  않는다.** `Plan`/`Accept endpoint`는 offline 계획/수락이며 실제 실행 완료가 아니다.
  가상 박스는 계획 기준이며 실측 박스나 미끄러짐 관측이 아니다.
- 2026-09-09 영상 검토에서 **복귀 중 가상 박스와 손바닥 중심의 겹침**을 확인했다.
  payload/environment 충돌 처리는 아직 미검증이므로 실로봇 실행 경로로 사용하지 않는다.

검증 범위: 상태/기하/Viser 회귀 테스트 및 저장된 80% 접근 자세에서 작은
회수·기울임·yaw 회전·배치·해제·복귀의 실제 PyRoki 계산 확인.
계획은 기존 sphere 기반 self-collision과 중간 강체 파지 오차를 검사한다.
**물체–몸통/선반 충돌, 접촉력, 하중·균형, 미끄러짐, 시간/속도 프로파일과 실제 추종은
검증하지 않는다. MuJoCo와 실로봇 테스트는 사용자 요청으로 보류 중이다.**
실행 계층 연결 및 해당 검증 후에 실로봇 스킬로 사용할 수 있다.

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
