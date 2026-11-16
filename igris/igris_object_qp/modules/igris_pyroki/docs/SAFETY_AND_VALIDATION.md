# Safety and validation

## 계층별 책임

~~~text
계산 API
  → candidate q / qdot / object twist
  → runtime preflight·freshness·limits·trajectory checks
  → 명시적 command authority와 LowCmd writer
  → physical stop/recovery와 별도 안전 절차
~~~

각 계층의 결과를 다음 계층의 readiness로 자동 해석하지 않습니다.

## 계산 결과 사용

- IKResult.success와 collision_free, reasons, diagnostics를 확인합니다.
- 실패 결과의 best-effort configuration을 실행하지 않습니다.
- BimanualObjectQPResult.success=False이면 qdot와 object_twist가 없습니다.
- BoxSkillPlan.success=False 또는 partial prefix는 executor에 넘기지 않습니다.
- 31축 configuration은 FK와 fixed-axis context일 수 있으므로 전체를 LowCmd로
  복사하지 않습니다. 실제 runtime이 소유한 joint만 명시적으로 추출합니다.

## Collision과 grasp 해석

기본 collision envelope는 sphere/primitive 근사입니다. 다음을 의미하지
않습니다.

- full mesh 또는 외부 환경 충돌의 완전한 검증
- payload 하중, friction cone, 접촉 안정성, slip 검증
- 손가락 closure 또는 force/torque 제어
- 실제 물체가 잡혔다는 센서 증거

GraspEligibility, palm residual, collision-free 결과는 geometry/readiness
정보입니다.

## Read-only와 command mode

다음 도구는 입력을 관측하거나 preview만 하며 LowCmd publisher를 만들지 않는
경로입니다.

- igris-real-preflight
- igris-real-palm-align-viser
- igris-collision-editor-viser
- igris-vr-neutral-viser
- igris-box-skills-viser --robot-source sdk
- igris-real-viser without --enable-lowcmd

igris-real-viser --enable-lowcmd는 native SDK transport와 command session을
만들 수 있는 별도 경로입니다. --enable-lowcmd만으로 물리 안전이 완료되는
것은 아니며, GUI Activate와 runtime preflight/gate가 추가로 필요합니다.

## 권장 검증 순서

1. pure NumPy 또는 offline IK/QP example 실행
2. CPU 고정 automated test 실행
3. nominal/synthetic Viser preview 실행
4. SDK 환경에서 LowState/LowCmd read-only preflight 실행
5. 측정 pose와 IMU를 사용하는 read-only preview 실행
6. 별도 승인 후에만 command-enabled motion을 단일 writer로 검토
7. 실행 중에는 telemetry, tracking error, deadline, stop/recovery artifact를 저장

1–3의 통과는 4–7의 통과를 의미하지 않습니다.

## 기록할 최소 evidence

실험 결과를 해석할 때는 다음을 함께 보존합니다.

- 입력 configuration, target pose, solver config, collision model
- success, reasons, residual, minimum collision distance
- LowState/LowCmd freshness, rate, gap, sequence와 capture 오차
- command mode 여부, writer ownership, stop/recovery 결과
- preview인지 measured hardware인지 구분하는 source metadata

현재 repository의 실험 상태와 아직 검증되지 않은 항목은 루트의
[CURRENT_PROGRESS.md](../CURRENT_PROGRESS.md)를 기준으로 확인합니다. 그 기록에
없는 hardware readiness를 README나 계산 결과에서 추론하지 않습니다.
