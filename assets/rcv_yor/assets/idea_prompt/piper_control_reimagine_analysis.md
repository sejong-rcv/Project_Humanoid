# piper_control (Reimagine-Robotics) 분석 및 활용 가이드

> 리포: https://github.com/Reimagine-Robotics/piper_control
> piper_sdk 래퍼 + MIT 모드 수정 + MuJoCo 중력보상
> 이 문서는 해당 리포에서 발견한 핵심 정보와 우리 프로젝트에 적용할 때의 주의사항을 정리합니다.

---

## 1. 핵심 발견: 펌웨어 토크 스케일링 (치명적)

### 문제

**펌웨어 ≤ 1.8 버전은 MIT 모드에서 J1~J3 토크 명령을 내부적으로 4배 증폭합니다.**

이 정보를 모르고 Pinocchio/MuJoCo로 계산한 중력 토크를 그대로 `t_ff`에 넣으면, J1~J3에 **의도한 것의 4배 토크**가 가해집니다.

### 출처

`gravity_compensation.py`의 `direct_scaling_factors()`:

```python
def direct_scaling_factors(firmware_version):
    parsed = packaging_version.parse(firmware_version) if firmware_version else None
    # firmware <= 1.8.post2 amplifies J1-3 commands by 4x internally.
    if parsed is not None and parsed > packaging_version.Version("1.8.post2"):
        return (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)   # 신규 펌웨어: 스케일링 없음
    return (0.25, 0.25, 0.25, 1.0, 1.0, 1.0)      # 구 펌웨어: J1-3 ÷ 4
```

### 적용 방법

```python
from piper_control.gravity_compensation import direct_scaling_factors

fw_version = robot.get_piper_firmware_version()  # 예: "1.7.4"
scaling = np.array(direct_scaling_factors(fw_version))

# Pinocchio 중력 토크에 스케일링 적용
tau_gravity_raw = pin.computeGeneralizedGravity(model, data, q)
tau_to_send = tau_gravity_raw * scaling  # ← 이걸 t_ff에 넣어야 안전
```

### 참고 링크

piper_sdk Q&A에서 공식 언급:
https://github.com/agilexrobotics/piper_sdk/blob/master/asserts/Q%26A.MD#32-sdk-to-obtain-motor-feedback-torque

---

## 2. MIT 모드 Jerkiness 수정 (piper_sdk 포크)

### 문제

공식 `piper_sdk`에서 MIT 모드 사용 시 떨림/끊김(jerkiness) 발생.

### 해결

Reimagine-Robotics의 piper_sdk 포크에서 수정됨:

```bash
# 공식 SDK 제거 후 포크 설치
pip uninstall piper_sdk
pip install git+https://github.com/Reimagine-Robotics/piper_sdk.git@master
```

README 원문: *"our fork of piper_sdk, which fixes some jerkiness issues when using MIT mode on the Piper"*

### 주의

- 이 포크는 `piper_sdk` (구 SDK) 기반
- `pyAgxArm` (신 SDK)과는 별개
- `piper_control` 패키지 자체가 `piper_sdk` 위에 빌드됨

---

## 3. piper_control API 주요 패턴

### 초기화 + MIT 모드 진입

```python
from piper_control import piper_interface, piper_init

robot = piper_interface.PiperInterface(can_port="can0")

# reset_arm이 ModeCtrl 문제를 내부적으로 처리함
# → 모드 설정, enable, 에러 클리어 등을 올바른 순서로 실행
piper_init.reset_arm(
    robot,
    arm_controller=piper_interface.ArmController.MIT,
    move_mode=piper_interface.MoveMode.MIT,
)
piper_init.reset_gripper(robot)
```

`reset_arm()`이 우리가 이전에 논의했던 "ModeCtrl 한 번만 보내기" 문제를 내부적으로 처리합니다. `MotionCtrl_2`, `EnableArm` 등의 sharp bits를 안전하게 추상화.

### MIT 제어 명령

```python
# 위치 + 토크 피드포워드 (풀 MIT)
robot.command_joint_position_mit(
    motor_idx=0,          # 0-indexed (joint 1 = 0)
    position=0.5,         # rad
    kp=10.0,
    kd=0.8,
    torque_ff=1.2,        # Nm (스케일링 별도 적용 필요)
    velocity=0.0,         # rad/s
)

# 순수 토크 명령 (kp=0, kd=0, position=0, velocity=0)
robot.command_joint_torque_mit(motor_idx=0, torque=1.2)
```

### 상태 읽기 (이미 SI 단위 변환됨)

```python
positions  = robot.get_joint_positions()    # list[float], rad
velocities = robot.get_joint_velocities()   # list[float], rad/s
efforts    = robot.get_joint_efforts()      # list[float], Nm
angle, eff = robot.get_gripper_state()      # (m, Nm)
pose       = robot.get_end_effector_pose()  # [x,y,z,r,p,y] (m, rad)
```

### 단위 변환 정리 (piper_sdk 내부 → SI)

| 값 | piper_sdk 내부 단위 | piper_control 출력 |
|---|---|---|
| 관절 각도 | 0.001 deg (milli-degrees) | rad (`÷1000 × π/180`) |
| 관절 속도 | 0.001 rad/s | rad/s (`÷1000`) |
| 관절 토크 | 0.001 Nm | Nm (`÷1000`) |
| 엔드이펙터 XYZ | 0.001 mm | m (`×1e-6`) |
| 엔드이펙터 RPY | 0.001 deg | rad (`÷1000 × π/180`) |
| 그리퍼 개방 | 0.001 mm | m (`÷1e6`) |

---

## 4. 중력보상 모델 (GravityCompensationModel)

### 구조

```python
class GravityCompensationModel:
    def __init__(self, model_path=None, joint_names=DEFAULT_JOINT_NAMES, firmware_version=None):
        # MuJoCo 모델 로드
        self._model = mj.MjModel.from_xml_path(model_path)
        self._data = mj.MjData(self._model)
        # 펌웨어 스케일링 적용
        self._setup_direct_model()

    def predict(self, qpos) -> np.ndarray:
        # 1. MuJoCo forward → qfrc_bias (중력+코리올리)
        mj_tau = self._calculate_sim_tau(qpos)
        # 2. 펌웨어 스케일링 적용
        return scaled_tau
```

### 번들 모델

`src/piper_control/models/piper_grav_comp.xml` — MuJoCo XML 포맷, 단일 Piper 팔, 정상 수평 설치.

### 우리 프로젝트에서의 한계

| 항목 | 번들 모델 | 우리 상황 |
|---|---|---|
| 팔 개수 | 단일 | 듀얼 |
| 설치 자세 | 수평 정상 | 45도 틸트 + 반전 |
| 모델 포맷 | MuJoCo XML | URDF (Pinocchio) |
| 그리퍼 | 기본 | YOR 커스텀 그리퍼 |

→ **번들 모델 사용 불가.** 커스텀 URDF + Pinocchio로 대체하되, `direct_scaling_factors()`는 반드시 가져와서 적용.

---

## 5. piper_init.reset_arm() 내부 동작 (추정)

README와 코드 구조에서 추론한 reset 시퀀스:

1. `EmergencyStop.RESUME` — 비상정지 해제
2. `standby()` — 대기 모드 진입
3. `set_arm_mode()` — 모드 설정 (MIT/PV, JOINT/POSITION 등)
4. `enable_arm()` — 모터 개별 활성화 (1~6 각각, 7이 아님)
5. 상태 확인 루프 — `is_arm_enabled()` 확인

### 모터 개별 활성화의 이유

```python
def enable_arm(self):
    # EnableArm(7)은 팔 + 그리퍼 동시 활성화 → 그리퍼가 예기치 않게 움직임
    # → 1~6 개별 활성화로 그리퍼 분리
    self.piper.EnableArm(1)
    self.piper.EnableArm(2)
    ...
    self.piper.EnableArm(6)
```

---

## 6. J0 캘리브레이션 오프셋

### 문제

Piper J0(joint 1)의 하드스탑과 소프트웨어 리밋 사이에 개체차가 있을 수 있음.

### 해결

```python
robot = piper_interface.PiperInterface(
    can_port="can0",
    j0_calibration_offset=0.05,  # rad 단위 보정값
)

# get_joint_positions()과 command_joint_positions()에 자동 적용
# raw=True로 호출하면 보정 없이 원시값 사용
positions = robot.get_joint_positions(raw=True)
```

---

## 7. Piper 팔 종류별 관절 리밋

```python
# PiperArmType.PIPER (기본)
limits = {
    "min": [-2.687, 0.0, -3.054, -1.85, -1.309, -2.967],
    "max": [ 2.687, 3.403, 0.0,   1.85,  1.309,  2.967],
}

# PIPER_H (더 넓은 J4, J5)
# PIPER_X (다른 J4, J5, J6)
# PIPER_L (H와 유사)
```

pyAgxArm/piper_sdk 공식 리밋과 약간 다름 — piper_control이 실측 기반으로 더 정확한 값을 사용.

---

## 8. 설치 자세 설정

```python
class ArmInstallationPos(enum.IntEnum):
    UPRIGHT = 0x01  # 수평 정립
    LEFT    = 0x02  # 좌측면 장착
    RIGHT   = 0x03  # 우측면 장착
```

```python
robot.set_installation_pos(piper_interface.ArmInstallationPos.UPRIGHT)
```

**주의**: 이 설정은 MOVE J/P/L 모드의 내장 중력보상에만 영향. MIT 모드에서는 효과 없음 (t_ff 직접 제공해야 함). 또한 45도 틸트 같은 커스텀 설치 옵션은 없음.

---

## 9. 우리 프로젝트 적용 아키텍처

```
┌─────────────────────────────────────────────────────┐
│                  제어 루프 (200Hz)                    │
│                                                     │
│  ┌─────────────────┐    ┌────────────────────────┐  │
│  │   Pinocchio      │    │   piper_control        │  │
│  │   (동역학/IK)     │    │   (하드웨어 I/O)        │  │
│  │                  │    │                        │  │
│  │  커스텀 URDF     │    │  PiperInterface ×2     │  │
│  │  (듀얼, 45° 틸트) │    │  (left: can0,          │  │
│  │                  │    │   right: can1)         │  │
│  │  gravity comp    │    │                        │  │
│  │  differential IK │    │  command_joint_        │  │
│  │  자코비안        │    │    position_mit()      │  │
│  └────────┬─────────┘    └───────────┬────────────┘  │
│           │                          │               │
│           │   τ_gravity × scaling    │               │
│           └──────────────────────────┘               │
│                                                     │
│  ┌─────────────────────────────────────────────────┐ │
│  │ direct_scaling_factors(firmware_version)         │ │
│  │ → (0.25, 0.25, 0.25, 1.0, 1.0, 1.0)  구 펌웨어  │ │
│  │ → (1.0,  1.0,  1.0,  1.0, 1.0, 1.0)  신 펌웨어  │ │
│  └─────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────┘
```

---

## 10. 설치 방법

```bash
# piper_control (MIT 수정 포크 포함)
pip install piper_control[gravity]

# 또는 MIT 포크만 별도 설치
pip uninstall piper_sdk
pip install git+https://github.com/Reimagine-Robotics/piper_sdk.git@master

# 동역학/IK
pip install pin  # Pinocchio
```

---

## 11. 체크리스트: MIT 모드 실전 투입 전 확인사항

- [ ] 펌웨어 버전 확인 (`robot.get_piper_firmware_version()`)
- [ ] 토크 스케일링 팩터 적용 여부 확인 (≤1.8 → J1-3 ÷4)
- [ ] Reimagine piper_sdk 포크 설치 (jerkiness 수정)
- [ ] URDF 관성 파라미터 검증 (특히 그리퍼 질량)
- [ ] 중력보상 토크 부호 확인 (Pinocchio vs piper_sdk 부호 규약)
- [ ] kp=0, kd=0 상태에서 t_ff만으로 중력보상 테스트
- [ ] 낮은 kp(5.0)에서 시작 → 점진적 증가
- [ ] 비상정지 물리 버튼 접근 가능 확인
- [ ] J0 캘리브레이션 오프셋 필요 여부 확인

---

## 12. 참고 링크

- piper_control: https://github.com/Reimagine-Robotics/piper_control
- piper_sdk 포크 (MIT 수정): https://github.com/Reimagine-Robotics/piper_sdk
- 공식 piper_sdk Q&A (토크 스케일링): https://github.com/agilexrobotics/piper_sdk/blob/master/asserts/Q%26A.MD
- piper_control tutorial: https://github.com/Reimagine-Robotics/piper_control/blob/main/tutorial.ipynb
- piper_control CHANGELOG: https://github.com/Reimagine-Robotics/piper_control/blob/main/CHANGELOG.md
