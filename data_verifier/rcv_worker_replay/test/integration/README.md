# mock 하드웨어 통합 테스트 (실기 없음)

`mock_components/GenericSystem`이 하드웨어 대역 — 명령을 그대로 상태로 에코한다.
검증 범위: 액션 서버 배선 / preflight / setup→execute 시퀀스 / joint_states 기록 /
리포트 생성. **동역학 검증이 아니다** (동역학은 Isaac 검증, 실기 추종은 실기 체크리스트에서).

**안전(네트워크 격리):** 아래 모든 터미널은 ROS 명령 실행 전 반드시
`export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1` 을 먼저 실행한다. 실기 로봇이 동일
LAN에 기본 domain 0 으로 떠 있을 수 있고, 이름이 완전히 동일한 컨트롤러/액션 서버를
갖고 있기 때문에 — 격리 없이는 replay 명령이 실기로 전달될 수 있다.

## 준비 (1회)

```bash
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
mkdir -p ~/ros2_ws/src && ln -sfn ~/workspace/Project_Humanoid/ai_worker ~/ros2_ws/src/ai_worker
cd ~/ros2_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select ffw_description ffw_bringup rcv_worker_replay --symlink-install
```

호스트별 참고: `~/ros2_ws/src` 에 무관한 ros-controls 소스 체크아웃이 이미 있는
호스트에서는 미빌드 test-only 패키지 때문에 위 빌드가 실패한다 — 그 경우
`--packages-ignore kinematics_interface_kdl hardware_interface_testing` 를 붙여 빌드한다.

## 터미널 A — mock bringup

```bash
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch ~/ros2_ws/src/ai_worker/rcv_worker_replay/test/integration/mock_bringup.launch.py
# 확인: ros2 control list_controllers → 5개 active
```

**왜 stock launch 가 아닌가:** Humble 의 apt 판 `controller_manager` spawner 에는
`--controller-ros-args` 플래그가 없어 stock `ffw_bg2_follower_ai.launch.py` 의
controller spawner 가 dev 호스트에서 즉사한다(`spawner: error: unrecognized
arguments: --controller-ros-args ...`). 그래서 이 테스트는 동일한 stock
xacro(mock)/controller yaml 을 쓰되 리맵 없는 평범한 spawner 로 5개 컨트롤러를
띄우는 테스트 전용 `mock_bringup.launch.py`(경로 실행, 설치 불필요)를 사용한다.
로봇 PC(Jazzy)는 stock `ffw_bg2_follower_ai.launch.py use_mock_hardware:=true
launch_cameras:=false init_position:=false` 를 그대로 사용한다. 차이는 topic
인터페이스가 기본 이름으로 노출된다는 것뿐 — replay 가 검증하는 액션 인터페이스는
동일하다.

## 터미널 B — 시나리오 3개

```bash
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
cd ~/ros2_ws/src/ai_worker/rcv_worker_replay/test/integration

# 1) 정상 재생: exit 0 + 리포트 판정 통과
python3 make_synthetic_traj.py --out /tmp/synthetic.traj.json
# console script 는 PATH 에 안 잡힘(ament_python) — ros2 run 으로 실행
ros2 run rcv_worker_replay replay_episode /tmp/synthetic.traj.json --yes; echo "exit=$?"        # 기대: exit=0
python3 check_mock_report.py /tmp/synthetic_mock.replay_report.json  # 기대: 통과

# 2) preflight 거부: FAIL verdict → exit 2, 모터 명령 0건
python3 make_synthetic_traj.py --out /tmp/fail.traj.json --verdict FAIL
ros2 run rcv_worker_replay replay_episode /tmp/fail.traj.json --yes; echo "exit=$?"             # 기대: exit=2

# 3) dry-run (bringup 불필요): exit 0
ros2 run rcv_worker_replay replay_episode /tmp/synthetic.traj.json --dry-run; echo "exit=$?"    # 기대: exit=0

# 4) (참고용, 비결정적) tolerance 극소값 abort — mock 은 명령을 그대로 에코하므로
#    추종 오차가 거의 0 이라 abort 가 재현되지 않을 수 있다. abort→반대쪽 cancel
#    로직의 결정적 검증은 test/test_monitor.py (유닛) 가 담당한다.
ros2 run rcv_worker_replay replay_episode /tmp/synthetic.traj.json --yes --path-tolerance 0.000001; echo "exit=$?"
# abort 발생 시: exit=3 + 리포트 result=aborted / 미발생 시: exit=0 (둘 다 정상 판정)
```

참고:
- mock은 모든 조인트가 0에서 시작 → setup 단계가 lift(-0.5)/양팔 첫 포즈로 이동시킨다.
- 리포트는 traj 파일 옆(`/tmp/synthetic_mock.replay_report.json`)에 생성된다.
- 개발 PC(Humble) ↔ 로봇 PC(Jazzy) cross-distro DDS는 이 테스트 범위 밖 —
  로봇 PC bringup 후 `ros2 action list` 가 개발 PC에서 보이는지로 실기 체크리스트
  1단계에서 확인한다 (`trajectory_msgs`/`control_msgs`는 두 배포판 간 정의 동일).
