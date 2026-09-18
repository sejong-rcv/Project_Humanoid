# IGRIS torso QP IK

PyRoki/cuRobo/Mink 없이 양팔의 **14개 관절 속도를 직접 QP로 푸는 오프라인 실험**이다.
MuJoCo는 FK·Jacobian·capsule 거리 계산에만, ProxQP는 convex QP 최적화에만 사용한다.
기존 `igris_pyroki`, `igris_curobo`, HL-IK solver는 변경하지 않는다.

- [논문·공식 구현 조사](../docs/torso_qp_ik_research_2026-09-15.md)
- [실험 결과](../docs/torso_qp_ik_results_2026-09-15.md)
- [기존 cuRobo 성능·MuJoCo 물리 재생 비교](../docs/torso_qp_vs_curobo_2026-09-15.md)

## 입력과 출력

- `targets`: torso 기준 양손 `end_effector_left/right`, `(2,7)`의 `xyz+qw,qx,qy,qz`, m.
- `q`: 기존 SDK 31축 순서, rad. **팔 `15:29`만 변경**한다. waist와 다리는 caller 소유다.
- 모델은 torso가 원점인 기존 vendor torso-root MJCF를 재사용한다.
  neck=0, 손은 MCP 10°, DIP 0°, CMC/thumb MCP −60°로 고정되어 있다.
- `step(..., dt=.01)`은 한 tick의 속도 제한을 적용한다.
- `solve(...)`는 여러 tick을 반복하는 **정적 수치 IK**다. 전체 변화량을 10ms 명령으로 보내면 안 된다.
- `accepted`는 선택한 관절·capsule 조건을 통과한 tick이라는 뜻이다.
  `converged`는 추가로 양손 pose 허용치를 통과했다는 뜻이다.
  실패하면 입력 q를 그대로 반환하며, 초기 충돌을 자동으로 탈출시키지 않는다.
- `target_twist`를 주면 torso 기준 `(2,6)`의 선속도 m/s·각속도 rad/s를 더한다.
  벤치마크는 현재·직전 목표 pose의 차분만 사용하며 미래 목표를 보지 않는다.

```python
from igris.qp_ik.solver import TorsoQPIK

solver = TorsoQPIK(mode="weighted")
result = solver.step(two_torso_poses, q_sdk31, dt=0.01)
if result.accepted:
    q_sdk31 = result.q  # 오프라인 다음 상태. 하드웨어 명령 API는 없다.

static_result = solver.solve(two_torso_poses, q_sdk31)
```

## QP 구성

```text
min_v  1/2 ||W(Jv - (K e + target_twist))||²
     + damping/2 ||v||² + 작은 posture/이전 속도 비용

s.t.  관절 위치 한계에서 계산한 속도 bounds
      |v_j| <= 1.5 rad/s
      vendor 손목 연동 다각형: A(q + dt v) <= b
      J_distance v >= -4 (distance - 0.005 m)
```

변수는 `v = qdot`이고 적분은 `q_next = q + dt*v`다. 위치·회전 오차는
각각 torso 좌표의 위치차와 SO(3) rotation vector다. 회전 Jacobian은 torso 표현의
각속도 Jacobian이며 큰 회전오차 전체를 한 번에 선형화하는 exact log derivative는 아니다.
오차 gain은 8/s, 회전 비용의 길이 환산 계수는 0.2 m/rad이며,
명령 task 속도는 손당 0.5 m/s와 2 rad/s로 제한한다.

`weighted`는 한 QP, `hierarchical`은 pose task → posture/속도 정리의 두 QP다.
후자는 첫 QP의 `Jv`를 SVD null space 안에서 보존한다. 위치와 회전은 첫 단계에
같이 들어가므로 위치가 회전보다 엄격하게 우선하는 3단계 HQP는 아니다.
두 단계의 feasibility tolerance를 다르게 두고, 행렬이 바뀌면 preconditioner를
갱신한다. ProxQP의 이전 해는 warm start로 재사용한다.
warm-start solve가 실패하면 동일 행렬을 새 solver에서 한 번만 재시도하고
`qp_restarts`에 기록한다. 재시도 실패나 제약 오차 초과는 입력 q 유지로 처리한다.

QP status와 원래 부등식 residual을 확인한 뒤 후보의 비선형 충돌거리를 재계산한다.
연결 구간은 최대 0.005 rad 간격으로 검사하고, 필요하면 step을 절반으로 줄인다.
이는 연속 swept-volume 증명이 아니다. 가속도·토크·동역학·balance 제약은 없다.
거리는 80mm 이내에서 QP에 활성화하고, 결과 검사는 17개 pair 전체에 적용한다.

## 최소 collision 모델의 범위

`collision.py`는 torso 1개, 각 팔의 upper arm/forearm/hand 3개씩, 총 **7 capsule**을 쓴다.
torso–팔 6, 좌우 팔 9, 같은 팔의 upper–hand 2로 **17 pair**다.
인접 링크는 조인트 부위에서 의도적으로 겹치므로 검사에서 제외한다.
forearm capsule은 wrist yaw에 따라 움직이는 `forearm` body에 붙는다.

이 형상은 연구용 근사다. torso 상단과 폭은 상세 충돌구 범위를 참고해 수정했지만,
손가락·forearm 단면 등을 완전히 감싸는 fit은 아니다. 결과의
`min_distance_m >= 0.005`를 전체 로봇 무충돌로 해석하면 안 된다.
`benchmark.py`는 기존 **3,666개 구/340 pair**를 별도 검사하여 누락을 보고한다.
그 상세 검사는 QP 제약·실행 gate에 포함되지 않고, 출력 프레임만 검사한다.

## 실행

저장소 root에서 실행한다. 검증 환경:
Python 3.10, NumPy 2.2.6, SciPy 1.15.3, MuJoCo 3.11.0, ProxSuite 0.7.3,
PyYAML; 렌더에는 Pillow·imageio·imageio-ffmpeg가 필요하다. 새 패키지를 설치하지 않았다.
명령의 `fresh_run`은 아직 존재하지 않는 이름으로 바꾼다. 기존 결과는 덮어쓰지 않는다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/rcv/miniconda3/envs/gmr/bin/python -m pytest -q igris/qp_ik/test_solver.py
/home/rcv/miniconda3/envs/gmr/bin/python -m igris.qp_ik.benchmark --output outputs/torso_qp_ik_20260915/fresh_run --recorded
MUJOCO_GL=egl /home/rcv/miniconda3/envs/gmr/bin/python -m igris.qp_ik.render outputs/torso_qp_ik_20260915/fresh_run
```

기본 모델은 `outputs/hl_ik_20260915/model/igris_c_rcv_hand_torso.xml`이다.
모델이 없는 checkout에서는 기존 `python -m igris.hl_ik.build_models --output <새 모델 폴더>`로
vendor xacro와 최신 RCV hand에서 생성하고 `TorsoQPIK(model_path=...)`로 전달한다.
`igris.hl_ik.common`의 관절·좌표 convention과 `geometry.coupled_halfspaces`의
vendor JSON 변환만 재사용한다. HL-IK, neural prior, PyRoki/cuRobo IK는 import하지 않는다.

벤치마크는 48개 FK 정적 목표, 두 mode의 1,200-frame 합성 tracking,
torso 접근·양팔 교차 각각 400-frame collision on/off,
선택적으로 기존 held-out fixture 10개 × 120 frame을 전부 기록한다.
실패·정체를 건너뛰지 않는다. recorded fixture는 이전 실험에서 선택한 일부 구간이며
AMASS 전체를 대표하는 전수 평가가 아니다. frame별 q, 목표, 거리, 오차, 시간,
상세 충돌 판정과 입력·소스 hash를 저장한다.

위 QP 단독 benchmark/render에는 `mj_step`이 없으며 모든 결과는 `execution_ready=false`다.

## 기존 cuRobo와 같은 입력으로 비교

`compare_curobo.py`는 위 실험에서 저장한 합성 12초와 기록 10구간 × 4초를 재사용한다.
현재 VR controller-only `TorsoArmIK` 설정에 elbow-out 0.05를 포함하며,
주기와 최대 팔 속도만 QP와 맞춘다. 각 backend는 설치된 자기 환경에서 실행한다.
시작 자세가 거부되면 관절각을 바꾸지 않고 해당 구간 전체를 실패·유지로 기록한다.
`solve_ms`는 실제 호출만 집계하며 미호출 구간은 null이다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/rcv/miniconda3/envs/gmr/bin/python -m igris.qp_ik.compare_curobo prepare --output outputs/torso_qp_vs_curobo_20260915/fresh_run
/home/rcv/miniconda3/envs/gmr/bin/python -m igris.qp_ik.compare_curobo solve --output outputs/torso_qp_vs_curobo_20260915/fresh_run --backend qp
PYTHONPATH=igris/igris_curobo/src /home/rcv/workspace/curobo/.venv/bin/python -m igris.qp_ik.compare_curobo solve --output outputs/torso_qp_vs_curobo_20260915/fresh_run --backend curobo
PYTHONPATH=igris/igris_curobo/src /home/rcv/workspace/curobo/.venv/bin/python -m igris.qp_ik.compare_physics simulate --output outputs/torso_qp_vs_curobo_20260915/fresh_run
MUJOCO_GL=egl PYTHONPATH=igris/igris_curobo/src /home/rcv/workspace/curobo/.venv/bin/python -m igris.qp_ik.compare_physics render --output outputs/torso_qp_vs_curobo_20260915/fresh_run
```

비교용 `compare_physics.py`는 기존 fixed-pelvis 모델과 PD+bias 보상을 사용하여
토크 입력으로 `mj_step`을 진행하고, 측정된 관절 상태를 시스템 ffmpeg로 MP4에 담는다.
같은 PD 식을 force-limited affine actuator + `implicitfast`로 표현하여 작은 손목 관성에서
외부 explicit damping 토크의 수치 불안정을 피한다. 이득과 토크 한계는 두 방식이 동일하다.
IK 지연은 물리 재생에 주입하지 않고 별도 기록한다. 로봇 self-contact 동역학은
비활성이고 상세 충돌구로 출력 프레임을 후검사한다. WBC·실기기 검증은 아니다.
QP core는 계속 PyRoki/cuRobo에 의존하지 않으며 비교 스크립트만 cuRobo를 불러온다.
