# igris-pyroki

IGRIS-C RCV 모델을 위한 독립적인 PyRoki 기반 IK/QP 패키지입니다.

- **입력**: pelvis-frame 목표 pose, IGRIS-C SDK 순서의 31축 관절값, 선택적 IMU/teleop 입력
- **출력**: IK 후보 관절값, object twist, 관절 속도, 진단 정보
- **계산 계층**: 기본 IK/QP API는 DDS, TOW3, Viser, `igris_c_sdk`에 의존하지 않음
- **실행 계층**: 로봇 상태 모니터·Viser·LowCmd 경로는 별도 adapter와 안전 gate로 분리함

> ⚠️ `success=True`는 계산 결과가 목표·관절 제한·현재 충돌 모델을 통과했다는 뜻입니다.
> 물리 접촉, payload 지지, torque, tracking, 실기 안전을 보장하지 않습니다.

## 빠른 시작

### 1. 설치

Python 3.10 이상이 필요합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# 계산 API와 테스트
python -m pip install -e '.[dev]'

# Viser/VR 도구까지 사용
python -m pip install -e '.[robot,vr]'
```

`pyroki`는 `pyproject.toml`에 고정된 Git commit으로 설치됩니다. 네트워크가
차단된 환경에서는 해당 dependency를 먼저 준비해야 합니다.

### 2. 예제 실행

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu python examples/solve_absolute.py
PYTHONPATH=src JAX_PLATFORMS=cpu python examples/solve_delta.py
PYTHONPATH=src JAX_PLATFORMS=cpu python examples/object_centric_qp_minimal.py
```

`object_centric_qp_minimal.py`는 synthetic Jacobian을 사용합니다. 실행 성공은
QP API와 hierarchy 확인이지, 실제 IGRIS-C kinematics·collision·timing·tracking
검증이 아닙니다.

### 3. 테스트

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 JAX_PLATFORMS=cpu \
  PYTHONPATH=src python -m pytest -q
```

## 주요 기능

기능별 입력·출력·좌표계·제한은 [Docs index](docs/README.md)에서 확인합니다.

- 🦾 **Bimanual IK**: waist를 고정하고 양손 pose를 14개 arm joint로 풉니다.
- 🧍 **Upper-body IK**: torso와 양손을 함께 풀고 legs·neck을 보존합니다.
- 🖐️ **Palm pipeline**: IMU 기준 ground alignment → palm facing → 접근 → mirrored-Y 회전을 연결합니다.
- 🧲 **RCV grasp geometry**: 손 landmark로 contact frame과 grasp-readiness를 계산합니다.
- 📦 **Object-centric QP**: 고정된 양손 접촉을 공유 object twist와 joint velocity로 풉니다.
- 🧰 **Box skills**: capture·lift/retract·turn·place·release·return 계획을 생성합니다.
- 🖥️ **Preview/운영 도구**: Viser preview, virtual tracker bridge, LowState/LowCmd preflight를 제공합니다.
- 🛡️ **Collision/path checks**: sphere envelope와 primitive를 사용해 IK 및 경로를 검사합니다.

## 최소 IK 사용법

```python
from igris_pyroki import BimanualIK

ik = BimanualIK()
q_sdk = ik.default_configuration()
hands = ik.forward(q_sdk)

result = ik.solve(
    q_sdk,
    left=hands.left.translated([0.02, 0.0, 0.0]),
    right=hands.right,
)

if not result.success:
    raise RuntimeError(result.reasons)

q_candidate = result.q_sdk  # IGRIS-C SDK 31축 순서; 자동 전송하지 않음
print(q_candidate)
```

반복 호출 전 `ik.warmup(q_sdk)`를 실행하면 첫 JAX/PyRoki 호출 비용을 분리할 수
있습니다. `result.q_sdk`는 downstream executor가 별도 검증해야 하는 후보입니다.

## 제공되는 CLI

설치 후 console script를 사용할 수 있습니다.

- `igris-live-grasp-viser`: DDS-free 양손 접근·grasp-lock·virtual-object preview
- `igris-box-skills-viser`: offline box-skill preview 또는 SDK read-only telemetry
- `igris-vr-virtual-bridge`: trusted GMR pickle을 latest-only virtual tracker packet으로 변환
- `igris-vr-neutral-viser`: VR neutral calibration 및 fixed-waist read-only preview
- `igris-real-preflight`: LowCmd/LowState를 구독하는 read-only DDS preflight
- `igris-real-palm-align-viser`: LowState/IMU 기반 palm alignment read-only preview
- `igris-collision-editor-viser`: collision envelope read-only editor
- `igris-real-viser`: 기본 monitor-only Viser; 명령 모드는 별도 gate와 `--enable-lowcmd`가 필요함

자세한 실행 순서는 [Runtime workflows](docs/WORKFLOWS.md)를 참고합니다. native
SDK를 사용하는 명령은 SDK가 요구하는 Python 3.12 환경에서 실행해야 합니다.

## 패키지 구조

```text
src/igris_pyroki/
├── solver.py, upper_body.py       # IK solver
├── wrist_*.py, palm_*.py          # wrist/palm geometry and stages
├── bimanual_object*.py            # object-centric QP and virtual object
├── box_skills.py                  # operator-invoked box plans
├── realtime/                      # tracker, neutral, latest-only sessions
├── robot/                         # SDK-neutral contracts and optional transport
├── gui/                           # Viser viewers
└── data/                          # packaged URDF, mesh, and collision data

examples/                          # smallest runnable examples
scripts/                           # launcher scripts
experiments/                       # exploratory/benchmark scripts
tests/                             # automated tests
docs/                              # feature and workflow documentation
```

## 좌표계와 관절 순서

- 모든 정적 IK configuration은 **IGRIS-C SDK 31축 순서**를 사용합니다.
- Bimanual solver가 변경하는 축은 `LEFT_ARM_SDK_INDICES + RIGHT_ARM_SDK_INDICES`,
  즉 14개 arm joint입니다.
- PyRoki 내부 모델에는 body 31축과 hand 8축이 포함될 수 있지만, hand joint는
  mapping에서 고정되며 IK 결과의 SDK 출력은 31축입니다.
- pose quaternion은 `wxyz`, 길이·속도는 SI 단위, 각도·각속도는 rad 단위입니다.

상세 내용은 [Coordinate systems](docs/COORDINATE_SYSTEMS.md)를 참고합니다.

## 범위와 검증 경계

### 계산 API에서 보장하는 범위

- 입력 검증, 관절 limit clipping, 진단 정보 제공
- IK 실패 시 `reasons` 제공
- object QP 실패 시 `qdot`·`object_twist` 후보를 반환하지 않는 fail-closed 동작
- read-only monitor가 LowCmd를 publish하지 않는 구조

### 이 저장소만으로 보장하지 않는 범위

- 실제 손가락 구동, torque/force control, gripper closure
- payload 중량, 마찰, 접촉 안정성, 동역학, 외부 환경 충돌
- DDS writer ownership, interpolation, watchdog, stop/recovery의 전체 runtime 동작
- preview·synthetic example·automated test를 통한 실기 readiness

검증 단계와 안전 경계는 [Safety and validation](docs/SAFETY_AND_VALIDATION.md)에
정리했습니다. 현재 실험 상태와 미검증 항목은
[CURRENT_PROGRESS.md](CURRENT_PROGRESS.md)를 참고합니다.

## 문서

- [Docs index](docs/README.md)
- [Getting started](docs/GETTING_STARTED.md)
- [API guide](docs/API.md)
- [Features](docs/FEATURES.md)
- [Coordinate systems](docs/COORDINATE_SYSTEMS.md)
- [Runtime workflows](docs/WORKFLOWS.md)
- [Safety and validation](docs/SAFETY_AND_VALIDATION.md)
- [Object-centric QP](docs/OBJECT_CENTRIC_QP.md)

## 라이선스

라이선스 파일은 [LICENSES](LICENSES/) 디렉터리를 확인합니다.
