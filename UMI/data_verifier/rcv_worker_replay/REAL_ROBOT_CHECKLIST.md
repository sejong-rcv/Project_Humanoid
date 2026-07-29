# 실기 재생 체크리스트 — 사용자 입회 필수

각 단계에서 한 명은 항상 E-stop 옆에 대기한다. 어떤 단계든 이상 징후(이상음, 예상 밖
움직임, 경고 로그)가 보이면 즉시 E-stop → 원인 규명 전 다음 단계 진행 금지.

## 0. 사전 확인 (모터 무전원 가능)

- [ ] 로봇 주변 작업공간에 사람/장애물 없음, E-stop 동작 확인
- [ ] 로봇 PC 와 개발 PC 가 같은 LAN, `ROS_DOMAIN_ID` 동일
- [ ] traj 파일의 `locked_joints.lift_joint` 값(= 검증 당시 scene.lift_position — 현재 config 기준 -0.15)이 현재 작업 환경과 맞는지 확인

## 1. bringup + 통신 확인 (로봇은 움직이지 않음)

- [ ] 로봇 PC: `ros2 launch ffw_bringup ffw_bg2_follower_ai.launch.py launch_cameras:=false init_position:=false`
      (**`init_position:=false` 필수** — 누락 시 launch 직후 로봇이 초기자세로 이동.
      플래그가 있으면 `disable_torque_at_init: true` 라 자발적 움직임 없음)
- [ ] 로봇 PC: `ros2 control list_controllers` → 5개 active
- [ ] 개발 PC: `ros2 topic echo /joint_states --once` 수신 확인 (cross-distro DDS 확인 지점)
- [ ] 개발 PC: `ros2 action list | grep follow_joint_trajectory` → 4개 표시

## 2. dry-run (전송 없음)

- [ ] `ros2 run rcv_worker_replay replay_episode <ep>.traj.json --dry-run` → exit 0, 시작/종료 포즈가 상식적인지 확인

## 3. setup 이동만 확인 (절반 속도, 본 궤적 직전에 중단)

- [ ] `ros2 run rcv_worker_replay replay_episode <ep>.traj.json --time-scale 2.0 --setup-duration 10.0`
      → setup(lift/head/양팔 첫 포즈) 완료까지 관찰, "본 궤적을 실행할까요?" 에서 `n` 입력
- [ ] setup 중 움직임이 매끄럽고 예상 방향인지, 이상음 없는지 확인

## 4. 절반 속도 재생

- [ ] 짧은 에피소드로 `ros2 run rcv_worker_replay replay_episode <ep>.traj.json --time-scale 2.0` 전체 실행
- [ ] 리포트의 per-joint max/rms 오차 확인 (수 도(°) 이내 기대)
- [ ] path_tolerance abort 가 발생했다면 원인 규명 전 재시도 금지

## 5. 정속 재생

- [ ] 4 가 정상일 때만: `ros2 run rcv_worker_replay replay_episode <ep>.traj.json`
- [ ] 리포트 오차를 sim 검증 리포트와 비교 — sim-to-real 추종 갭 정량화

## 이상 시 대응

- Ctrl+C: goal 전체 cancel — 로봇은 현 위치 유지(탈진 아님)
- 토크 차단: `ros2 service call /dynamixel_hardware_interface/set_dxl_torque ...` 또는 E-stop
- dxl 매핑 의심(방향 반전/이상 조인트): 즉시 중단 후
  `tools/check_rcv_worker_kinematics.py` 결과와 ros2_control xacro 의 dxl ID 재검토

## 6. 에피소드 플레이어 (replay_player) — 연속 재생 절차

단일 에피소드(replay_episode) 절차 1~5 를 전부 통과한 뒤에만 사용한다.
플레이어에는 dry-run 이 없다 — 첫 실행은 반드시 `--time-scale 2.0` +
PASS 에피소드 1개만 담은 디렉토리로 시작한다.

- [ ] `ros2 run rcv_worker_replay replay_player <traj_dir> --time-scale 2.0`
- [ ] 첫 에피소드 시작 전 오퍼레이터 확인 프롬프트 — E-stop 손에 쥐고 `y`
- [ ] 이후 → 키 하나가 "다음 에피소드 실행 승인"이다. 에피소드 사이 로봇은
      home_q(실기 홈 자세)에서 정지해 있다
- [ ] 이상 시: idle 에서는 `q`, 실행 중에는 Ctrl+C (전체 cancel → 현 위치 hold)
- [ ] FAIL verdict 에피소드는 기본 스킵된다. `--force` 재생은 검증되지 않은
      궤적임을 인지하고 time-scale 2.0 이상으로만
- [ ] 에피소드별 리포트(<episode>.player_report.json)의 최대 추종오차 확인 —
      0.1 rad 이상이면 중단 후 원인 파악
- [ ] 리타겟 벌(umi_0717_retarget, 손간격 −30.2mm) 궤적은 팜 침투 명령을
      포함한다 — 실기 재생 시 그리퍼가 박스를 실제로 압착함을 인지할 것
