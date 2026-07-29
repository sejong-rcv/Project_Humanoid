# Piper Arm MIT 제어 + Pinocchio 중력보상 + 실시간 IK 가이드

> 이 문서는 AgileX Piper 로봇팔을 **비표준 설치 자세(반전, 45도 틸트 등)**에서 **실시간 텔레옵/IK 제어**하기 위한 기술 정리입니다.
> pyAgxArm SDK 기반이며, 구 piper_sdk 내용도 일부 포함합니다.

---

## 1. 문제 정의: ModeCtrl / JointCtrl 제어 이슈

### 증상 1: ModeCtrl을 매 사이클 전송 → trajectory 리셋

- `ModeCtrl` (CAN ID: 0x151)을 매 루프마다 보내면, 펌웨어가 **내부 trajectory planner를 매번 리셋**함
- 모드 자체는 설정되므로 "hold"는 되지만, JointCtrl로 보낸 목표가 매 사이클 새 trajectory 시작점으로 취급됨
- 결과: 추종 불가

### 증상 2: JointCtrl만 전송 → 관절이 0으로 드리프트

- `set_auto_set_motion_mode_enabled(True)` (기본값)이면, SDK가 `move_j()` 호출 시 ModeCtrl을 자동 전송 → 증상 1과 동일
- `False`로 끄고 JointCtrl만 보내면, 모드가 설정되지 않았거나 enable 전에 보내서 내부 초기값 0으로 고정

### 해결 원칙

**ModeCtrl은 한 번만, JointCtrl은 루프에서 반복.**

```python
robot.set_auto_set_motion_mode_enabled(False)  # 자동 모드 전송 끄기

while not robot.enable():
    time.sleep(0.01)

robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.J)  # 모드 1회만 설정
time.sleep(0.1)

current = robot.get_joint_angles()  # 현재 위치에서 시작 (0이 아님!)

while True:
    target = compute_target(...)
    robot.move_j(target)  # JointCtrl만 반복
    time.sleep(0.005)
```

---

## 2. Piper 제어 모드 비교

| | MOVE J/P/L | MIT | CPV |
|---|---|---|---|
| **제어 주체** | 메인 컨트롤러 (trajectory planner) | 사용자 (임피던스 제어) | 모터 드라이버 (프로파일 서보) |
| **입력** | 목표 포즈/관절각 → 경로 자동 생성 | p_des, v_des, kp, kd, t_ff | 조인트별 목표 위치 |
| **경로 생성** | 펌웨어가 보간 | 없음 (직접 제어) | 드라이버가 사다리꼴 프로파일 생성 |
| **중력보상** | 펌웨어 내장 (`set_installation_pos()` 반영) | 사용자가 `t_ff`로 제공 | 없음 (PID 피드백만) |
| **실시간 추종** | trajectory 리셋 문제 있음 | 가장 적합 | 포인트-투-포인트에 적합 |
| **펌웨어 요구** | 기본 | V1.5-2 이상 | V1.8-1 이상 |

### MIT 모드 제어 법칙

```
τ = kp × (p_des - p_actual) + kd × (v_des - v_actual) + t_ff
```

- `p_des`: 목표 위치 (rad, [-12.5, 12.5])
- `v_des`: 목표 속도 ([-45.0, 45.0])
- `kp`: 위치 게인 ([0.0, 500.0], 참고값: 10)
- `kd`: 감쇠 게인 ([-5.0, 5.0], 참고값: 0.8)
- `t_ff`: 피드포워드 토크 ([-8.0, 8.0]) ← **여기에 중력보상 넣음**

### CPV 모드

모터 드라이버 레벨의 위치 서보. 각 모터가 자체 PID 루프로 목표 위치 추종.

- 파라미터: `cpv_pos`, `cpv_vel`, `cpv_cv`(순항속도), `cpv_acc`, `cpv_dcc`, `cpv_kp`, `cpv_ki`
- **중력보상 없음** — 드라이버가 팔 전체 동역학을 모름
- **비표준 설치에서 부적합** — 중력이 큰 조인트(j2, j3)에서 정상상태 오차, 떨림 발생 가능

---

## 3. 비표준 설치에서의 중력보상

### 왜 필요한가

MOVE J/P/L은 `set_installation_pos()`로 설치 자세를 알려주면 펌웨어가 중력보상을 처리함.
MIT 모드는 이 보상이 없으므로 `t_ff`에 직접 중력 토크를 넣어야 함.

### RNEA (Recursive Newton-Euler Algorithm)

역동역학의 표준 알고리즘. 중력보상만 필요할 때:

```
τ_gravity = RNEA(q, q̇=0, q̈=0, gravity=[0, 0, -9.81])
```

속도/가속도를 0으로 두면 순수 중력 토크만 계산됨.

---

## 4. 동역학 라이브러리 비교

### Pinocchio (실시간 제어용 추천)

| 항목 | 내용 |
|---|---|
| **본질** | 수학 라이브러리 (동역학 계산 전용) |
| **속도** | 매우 빠름 (수백 Hz 가능) |
| **URDF** | 네이티브 지원 |
| **설치** | `pip install pin` |

```python
import pinocchio as pin

model = pin.buildModelFromUrdf("piper.urdf")
model.gravity.linear = np.array([0, 0, -9.81])
data = model.createData()

# 중력 토크 (한 줄)
tau_g = pin.computeGeneralizedGravity(model, data, q)

# RNEA 풀 역동역학
tau = pin.rnea(model, data, q, v, a)

# 개별 동역학 행렬 접근
M = pin.crba(model, data, q)                          # 질량 행렬
C = pin.computeCoriolisMatrix(model, data, q, v)       # 코리올리
J = pin.computeFrameJacobian(model, data, q, frame_id) # 자코비안
```

### MuJoCo (시뮬레이션용)

| 항목 | 내용 |
|---|---|
| **본질** | 물리 시뮬레이터 |
| **중력 토크** | `mj_forward()` 후 `data.qfrc_bias` 읽기 (오버킬) |
| **URDF** | MJCF 변환 필요 |
| **적합** | Sim-to-Real, 접촉 시뮬레이션, 정책 학습 |

**실무 조합**: MuJoCo로 시뮬레이션/학습, Pinocchio로 리얼 제어 루프.

### 기타

| 라이브러리 | 속도 | 용도 |
|---|---|---|
| Robotics Toolbox (Peter Corke) | 느림 | 프로토타이핑/교육 |
| PyBullet | 보통 | 시뮬레이션 겸용 |

---

## 5. Pinocchio 중력보상 동작 원리

### 매 사이클 계산 (적응적)

```python
tau_g = pin.computeGeneralizedGravity(model, data, q)
```

`q`가 바뀔 때마다 결과가 달라지는 함수. 팔을 쭉 뻗으면 τ₂, τ₃가 크고, 접으면 작아짐.

### 고정 vs 매번 바뀌는 것

| 한 번만 설정 (URDF/모델) | 매 사이클 입력 |
|---|---|
| 링크 질량, 관성 텐서 | `q` (현재 관절 각도) |
| 링크 길이, DH 파라미터 | |
| **중력 방향 벡터** | |

### 설치 자세별 중력 방향

```python
model.gravity.linear = np.array([0, 0, -9.81])   # 정상 (Z-up)
model.gravity.linear = np.array([0, 0, +9.81])   # 180도 반전 (천장)
model.gravity.linear = np.array([0, -9.81, 0])   # 벽면 (옆)
```

모바일 베이스처럼 기울기가 바뀌면 IMU로 실시간 업데이트 가능.

### URDF 킨체인에 틸트가 포함된 경우

45도 틸트 같은 설치 자세가 URDF의 고정 조인트 체인에 이미 인코딩되어 있으면, **중력 방향은 root 프레임 기준으로만 설정**하면 됨. Pinocchio가 FK를 풀 때 고정 조인트의 회전을 자동 반영.

```
root (gravity = [0,0,-9.81])
  → column → lift → plate
    → mount (rpy="-0.785398...") ← 45° 틸트 여기서 반영
      → arm base_link → joint1~6
```

---

## 6. 실시간 IK (Differential IK / CLIK)

Pinocchio의 자코비안을 이용한 Damped Least Squares IK:

```python
def solve_ik(model, data, q, tcp_frame_id, target_se3, damping=1e-4):
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)

    current = data.oMf[tcp_frame_id]
    error = pin.log6(current.actInv(target_se3)).vector  # 6D spatial error

    J = pin.computeFrameJacobian(model, data, q, tcp_frame_id, pin.LOCAL_WORLD_ALIGNED)

    # Damped Least Squares
    JJT = J @ J.T + damping * np.eye(6)
    dq = J.T @ np.linalg.solve(JJT, error)

    q_new = q + dq
    return q_new
```

듀얼 암에서는 전체 모델 자코비안에서 해당 팔의 6개 열만 추출:

```python
J_full = pin.computeFrameJacobian(model, data, q_full, tcp_frame_id, ...)
J_arm = J_full[:, arm_v_indices]  # (6, 6)
```

---

## 7. CAN 프로토콜 참고

### 주요 CAN ID

| ID | 방향 | 설명 |
|---|---|---|
| 0x150 | → arm | 긴급정지 |
| 0x151 | → arm | ModeCtrl (모드 제어) |
| 0x155~0x157 | → arm | JointCtrl (관절 제어, 0.001도 단위) |
| 0x15A~0x15F | → arm | MIT 단일 관절 제어 |
| 0x159 | → arm | 그리퍼 제어 |
| 0x2A1 | ← arm | 팔 상태 피드백 |
| 0x471 | → arm | 모터 활성화/비활성화 |

### ModeCtrl (0x151) 파라미터

```python
ModeCtrl(
    ctrl_mode=0x01,     # 0x00: 대기, 0x01: CAN 제어
    move_mode=0x04,     # 0x00: P, 0x01: J, 0x02: L, 0x03: C, 0x04: MIT, 0x05: CPV
    move_spd_rate_ctrl=50,  # 속도 비율 0~100
    is_mit_mode=0xAD,   # 0x00: 위치-속도, 0xAD: MIT, 0xFF: 무효
)
```

### MIT 제어 (0x15A~0x15F)

```python
JointMitCtrl(
    motor_num=1,        # 1~6
    pos_ref=0.0,        # rad, [-12.5, 12.5]
    vel_ref=0.0,        # [-45.0, 45.0]
    kp=10.0,            # [0.0, 500.0]
    kd=0.8,             # [-5.0, 5.0]
    t_ref=0.0,          # Nm, [-8.0, 8.0]
)
```

### 관절 리밋

| Joint | Limit (rad) | Limit (deg) |
|---|---|---|
| 1 | [-2.618, 2.168] | [-150, 124] |
| 2 | [0, 3.14] | [0, 180] |
| 3 | [-2.967, 0] | [-170, 0] |
| 4 | [-1.745, 1.745] | [-100, 100] |
| 5 | [-1.22, 1.22] | [-70, 70] |
| 6 | [-2.0944, 2.0944] | [-120, 120] |

---

## 8. pyAgxArm API 요약

### 기본 흐름

```python
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, PiperFW

cfg = create_agx_arm_config(
    robot=ArmModel.PIPER,
    firmeware_version=PiperFW.DEFAULT,
    interface="socketcan",   # Linux: socketcan, Windows: agx_cando, macOS: slcan
    channel="can0",
)
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
```

### MIT 제어 흐름

```python
robot.set_auto_set_motion_mode_enabled(False)

while not robot.enable():
    time.sleep(0.01)

robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.MIT)
time.sleep(0.5)

while True:
    for i in range(1, 7):
        robot.move_mit(
            joint_index=i,
            p_des=target[i-1],   # rad
            v_des=0.0,
            kp=10.0,
            kd=0.8,
            t_ff=gravity_torque[i-1],  # Nm
        )
    time.sleep(0.005)
```

### 주요 읽기 함수

```python
robot.get_joint_angles()      # 관절 각도
robot.get_flange_pose()       # 플랜지 포즈
robot.get_arm_status()        # 팔 상태 (ctrl_mode, arm_status, motion_status 등)
robot.get_motor_states(i)     # i번 모터 상태 (속도, 전류, 위치, 토크)
robot.get_driver_states(i)    # i번 드라이버 상태 (전압, 온도, FOC 상태)
```

---

## 9. MIT 게인 튜닝 가이드

| 파라미터 | 높으면 | 낮으면 | 시작값 |
|---|---|---|---|
| **kp** | 위치 추종 정밀 ↑, 강성 ↑ | 부드럽고 컴플라이언트 | j1,j2,j3: 15~20, j4,j5,j6: 5~10 |
| **kd** | 진동 억제, 감쇠 ↑ | 응답 빠름 but 진동 가능 | 0.5~1.2 |
| **t_ff** | 중력보상 정확 → 정상상태 오차 ↓ | 위치 오차 발생 | Pinocchio로 계산 |

### 튜닝 순서

1. `t_ff`만 넣고 `kp=0, kd=0` → 중력보상만으로 자세 유지되는지 확인
2. `kp` 낮은 값에서 시작 (5.0) → 서서히 올림
3. 진동 발생 시 `kd` 올림
4. 큰 관절(j1~j3)과 작은 관절(j4~j6)의 게인을 별도 튜닝

---

## 10. 듀얼 암 URDF 구조 (참고)

```
root
└── column_base (fixed)
    └── lift_column (fixed, rpy="1.5708 0 1.5708")
        └── lift_stage1 (fixed)
            └── lift_stage2 (fixed)
                └── arm_mounting_plate (fixed, rpy="0 1.5708 -1.5708")
                    ├── right_mount (fixed, rpy="-0.785398 0 -1.5708")  ← 45° 틸트
                    │   └── right_base_link (fixed)
                    │       └── right_joint1~6 (revolute) → right_tcp
                    └── left_mount (fixed, rpy="-0.785398 0 1.5708")   ← 45° 틸트
                        └── left_base_link (fixed)
                            └── left_joint1~6 (revolute) → left_tcp
```

Pinocchio는 이 전체 체인을 로드하므로, root 프레임에서 `gravity=[0,0,-9.81]`만 설정하면 틸트된 설치 자세에서의 중력보상이 자동으로 처리됨.

---

## 11. 필요 패키지

```bash
pip install pin                    # Pinocchio
pip install python-can             # CAN 통신 (>= 3.3.4)
pip install "git+https://github.com/agilexrobotics/pyAgxArm.git"  # pyAgxArm

# 선택
pip install pyspacemouse           # SpaceMouse 텔레옵
pip install mujoco                 # 시뮬레이션
```

---

## 12. 참고 링크

- pyAgxArm: https://github.com/agilexrobotics/pyAgxArm
- pyAgxArm Piper API 문서: `docs/piper/piper_api.md`
- piper_sdk (구 SDK): https://github.com/agilexrobotics/piper_sdk
- piper_sdk Interface V2 문서: `asserts/V2/INTERFACE_V2.MD`
- Piper ROS: https://github.com/agilexrobotics/piper_ros
- Pinocchio 공식: https://github.com/stack-of-tasks/pinocchio
