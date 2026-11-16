# Example entry points

상세 사용법은 기능별 [Docs](../docs/README.md)를 기준으로 합니다.

- `shoulder.py`: Robot 상태 조회와 shoulder motion entry point
- `arm_tracking_observer.py`: 명령 없이 tracking 관측
- `shoulder_roll_kd.py`, `shoulder_roll_hold.py`: shoulder 실험 entry point
- `left_pose_gain_trial.py`, `right_arm_gain_trial.py`: arm trial entry point
- `right_wrist_polygon_gain_trial.py`, `neck_gain_trial.py`: safety/gain trial
- `right_virtual_box_grasp.py`: right-arm trajectory trial
- `record_observations.py`: 애플리케이션 recording 연결
- `hand_remote.py`: SSH 경유 Dynamixel Hand 제어

모든 경로는 package root에서 실행합니다. `--execute`가 없는 real 예제는
read-only 상태 조회를 기본으로 합니다.
