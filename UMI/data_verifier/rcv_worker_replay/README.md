# rcv_worker_replay

umi_verifier 가 Isaac Sim 에서 검증(PASS)한 q14 joint 궤적을 rcv_worker 실기에서
재생하는 CLI. 설계: `data_verifier/docs/superpowers/specs/2026-07-10-real-robot-replay-design.md`

## 전체 흐름

```
[개발 PC] umi_verifier (report.export_trajectory: true 로 실행)
   → verified_trajectories/<episode>.traj.json      # PASS 에피소드만 생성됨
[로봇 PC] ros2 launch ffw_bringup ffw_bg2_follower_ai.launch.py launch_cameras:=false init_position:=false
[개발 PC] ros2 run rcv_worker_replay replay_episode <episode>.traj.json --time-scale 2.0   # 첫 실행은 감속
   → <episode>.replay_report.json                   # 명령 vs 실제 추종 오차
```

## 1. 궤적 export (개발 PC)

`umi_verifier/config/default.yaml` 에서 `report.export_trajectory: true` 로 두고
verify_dataset 을 실행하면 PASS 에피소드가 `report.export_dir` 에 저장된다.

## 2. bringup (로봇 PC)

```bash
# init_position:=false 필수 — 기본값 true 면 launch 직후 로봇이 초기자세로 이동한다
ros2 launch ffw_bringup ffw_bg2_follower_ai.launch.py launch_cameras:=false init_position:=false                          # 실기 (Dynamixel)
ros2 launch ffw_bringup ffw_bg2_follower_ai.launch.py use_mock_hardware:=true launch_cameras:=false init_position:=false  # mock
# dev PC(Humble)에서의 mock 테스트는 stock launch 불가(--controller-ros-args 부재) — test/integration/README.md 의 mock_bringup.launch.py 사용
```

## 3. 재생 (개발 PC — 로봇 PC 와 같은 LAN + 같은 ROS_DOMAIN_ID)

```bash
export ROS_DOMAIN_ID=<로봇과 동일>
source ~/ros2_ws/install/setup.bash
# console script 는 PATH 에 안 잡힘(ament_python) — ros2 run 으로 실행
ros2 run rcv_worker_replay replay_episode ep_0003.traj.json --dry-run          # 전송 없이 preflight 확인
ros2 run rcv_worker_replay replay_episode ep_0003.traj.json --time-scale 2.0   # 절반 속도 재생
ros2 run rcv_worker_replay replay_episode ep_0003.traj.json                    # 정속 재생
```

옵션: `--yes`(확인 생략) `--force`(verdict!=PASS 우회) `--setup-duration` `--path-tolerance`
`--goal-tolerance` `--report-dir`. 종료코드: 0 성공 / 2 preflight 실패 / 3 실행 중 abort / 4 사용자 중단.

**실기 첫 실행 전 반드시 `REAL_ROBOT_CHECKLIST.md` 를 따를 것.**

## 안전 장치

- preflight: verdict/조인트명/위치·속도 한계/액션 서버 — 모터 명령 0건 상태에서 판정
- 실행 중: JTC path_tolerance(로봇 PC 쪽 자체 abort), 한쪽 팔 abort 시 반대쪽 cancel,
  /joint_states 0.5s 워치독, Ctrl+C = 전체 cancel(로봇은 현 위치 유지)
- 하드웨어: `disable_torque_at_init: true`, `dynamixel_hardware_interface/set_dxl_torque`
  서비스로 토크 차단 가능

## 테스트

```bash
cd rcv_worker_replay && python3 -m pytest test/ -v     # 유닛 (humble source 필요)
test/integration/README.md 참조 (mock 전용, dev PC 절차 포함)
```
