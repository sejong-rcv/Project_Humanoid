# pyAgxArm 필수 notation (rcv_yor 양팔 teleop용)

전체 API 한국어 요약: `pyAgxArm/docs/piper/piper_api_kr.md`.
여기는 **이 레포에서 실제로 쓰는 것만** 추린 cheatsheet.

## 핵심 관례
- 각도 rad / 위치 m / 포즈 `[x, y, z, roll, pitch, yaw]` (base 기준, ZYX RPY).
- 읽기 API는 `MessageAbstract | None` → `.msg`로 본문 접근.
- `joint_index`: `1~6` 단일, `255` 전체.

## 원시 pyAgxArm 흐름
```python
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, PiperFW
cfg   = create_agx_arm_config(robot=ArmModel.PIPER, firmeware_version=PiperFW.DEFAULT,
                              interface="socketcan", channel="can_left")
robot = AgxArmFactory.create_arm(cfg)
robot.connect()
while not robot.enable():        # 토크 ON
    time.sleep(0.01)
robot.set_speed_percent(30)
robot.move_j([...])              # 6개 rad
...
robot.disable(); robot.disconnect()
```

## teleop에서 자주 쓰는 API
| 용도 | API | 메모 |
| --- | --- | --- |
| 관절 읽기 | `get_joint_angles().msg` | `[j1..j6]` rad |
| 플랜지 포즈 | `get_flange_pose().msg` | `[x,y,z,r,p,y]` |
| FK | `fk(q)` | 오프라인, CAN 불필요 (IK 검증용 ground truth) |
| 관절 이동 | `move_j(q)` | 평활/궤적계획 O, 연속 전송 시 덮어쓰기 → 스트리밍 가능 |
| 빠른 관절 | `move_js(q)` | 무평활, **임팩트 위험 큼** |
| MIT | `move_mit(j, p_des, v_des, kp, kd, t_ff)` | 임피던스/토크 |
| 포즈 이동 | `move_p(pose)` | 펌웨어 내부 IK. `move_l`은 연속 전송 불가 |
| 전원 | `enable(255)` / `disable(255)` | disable 시 들린 팔 낙하 주의 |
| 리셋 | `reset()` | = 급정지 해제(`MotionCtrl(2)`). 잔여 모드 정리 |
| 리더팔 | `set_leader_mode()` / `get_leader_joint_angles()` | 영력 드래그 + 리더 관절각 |
| TCP | `set_tcp_offset([...])` / `get_tcp_pose()` | 플랜지→툴 오프셋 (SDK 내부) |
| 소프트 리밋 | `set_joint_limits_enabled(True)` | 명령값 클램프 (기본 False) |

## rcv_yor 어댑터 매핑 (`rcv_yor.piper_teleop`)
| 직접 호출 | 어댑터 |
| --- | --- |
| create_agx_arm_config + create_arm | `PiperArm(ArmConfig)` 생성자 |
| connect + set_joint_limits_enabled(True) + 피드백 대기 | `arm.connect()` |
| enable 루프 + set_speed_percent | `arm.enable()` |
| disable / reset / disconnect | `arm.disable()` / `arm.reset()` / `arm.disconnect()` |
| get_joint_angles().msg → np | `arm.get_joint_angles()` (np.ndarray\|None) |
| get_flange_pose().msg → np | `arm.get_flange_pose()` |
| move_j / move_p / move_mit / fk | 동명 메서드 (얇은 패스스루) |
| move_j(home) | `arm.reset_to_home()` |
| 그 외 모든 원시 API | `arm.robot.<api>()` 로 직접 |

양팔은 `BimanualPiper(LEFT, RIGHT)` → `connect/enable/disable/reset/disconnect`,
`get_joint_angles()`(dict), `move_j(left_q, right_q)`. `with` 블록은 connect-only 진입 / disable+disconnect 종료.

## 이 셋업 특이사항 (반드시 기억)
- **펌웨어 S-V1.8-2 (`PiperFW.DEFAULT`)** → `get_ik_joint_angles()`(V188+) 불가.
  ⇒ IK는 **pyroki 외부 IK** 사용. `fk()`는 측정 플랜지와 4자리 일치(검증용).
- `reset()` 직후 `arm_status=JOINT_COMMUNICATION_ERR(0x5)`는 **모터 off 상태의 일시 표시** —
  1~2초 내 NORMAL로 정리되고 `enable()` 시 완전 해소. 고장 아님.
- `move_l`은 매번 재계획이라 **연속 스트리밍 불가**. 궤적 스트리밍은 `move_j`/`move_mit`/CPV.
- `set_motion_mode`는 보통 자동전환되어 수동 호출 불필요(`move_*`가 알아서 전환).
- 채널: `can_left` / `can_right` (`scripts/setup_can.sh`로 can0/can1 리네임).
