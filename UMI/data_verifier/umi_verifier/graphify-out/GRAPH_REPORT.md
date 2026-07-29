# Graph Report - .  (2026-07-23)

## Corpus Check
- Corpus is ~49,982 words - fits in a single context window. You may not need a graph.

## Summary
- 566 nodes · 1195 edges · 39 communities (32 shown, 7 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 17 edges (avg confidence: 0.74)
- Token cost: 126,023 input · 0 output

## Community Hubs (Navigation)
- cuRobo & Replay Integration Tests
- Export & Report Tests
- Stream & Synthetic Trajectory Tests
- Config & cuRobo Robot Definitions
- IK ZMQ Client & End-to-End Gate
- Isaac Scene Authoring
- Config Loading & cuRobo IK Server
- VR ZMQ Stream Source
- Lift Scheduler & Traj v2 Export
- Geometry & Tier2 Verification
- Episode Players & Recorder
- Hand-Gap Retarget & q14 Export
- Physics Replay Controller
- Player Terminal Helpers
- Wire Protocol & Export Contracts
- v3 Packed Head Conversion
- Kinematic Replay & Contacts
- Lift Coupling Contract
- Verdict Aggregation & Fail Codes
- Physics Authoring Workarounds
- Three-Process Architecture
- Pipeline Shell Runner
- Idealized Sim Gate Rationale
- VR Streaming Verification
- Front Posture Lift Constraint
- Recording & Report Output
- v3 Packed EE Conversion
- Grasp Geometry & Retarget
- Repo Root Path Resolution
- cuRobo Setup Script
- Isaac Sim Subpackage Guard
- umi-verifier Package Root

## God Nodes (most connected - your core abstractions)
1. `load_config()` - 80 edges
2. `ZmqIKClient` - 31 edges
3. `make_episode()` - 31 edges
4. `Pose` - 31 edges
5. `build_scene()` - 28 edges
6. `ReplayController` - 24 edges
7. `TrajectoryFrame` - 21 edges
8. `_run()` - 19 edges
9. `IKFrameResult` - 19 edges
10. `ZmqStreamSource` - 18 edges

## Surprising Connections (you probably didn't know these)
- `palm 파지 기하 (d_flush / squeeze / PALM_PENETRATION)` --semantically_similar_to--> `retarget.hand_gap_delta_m — UMI↔rcv_worker embodiment 손간격 보정`  [INFERRED] [semantically similar]
  PIPELINE.md → config/default.yaml
- `ZMQ 스트림 mid-stream 에피소드 경계 무손실 처리` --semantically_similar_to--> `stream.format vr 모드 — Quest RealTrajectorySend SUB 직수신 (xyzw→wxyz)`  [INFERRED] [semantically similar]
  PIPELINE.md → config/default.yaml
- `test_default_config_loads()` --calls--> `load_config()`  [EXTRACTED]
  tests/test_config.py → umi_verifier/config.py
- `test_umi_lift_yaml_coupling()` --calls--> `load_config()`  [EXTRACTED]
  tests/test_convert_to_traj_lift.py → umi_verifier/config.py
- `_iks()` --calls--> `IKFrameResult`  [EXTRACTED]
  tests/test_convert_to_traj_lift.py → umi_verifier/types.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **3-Tier 검증 게이트 (Tier0→Tier1→Tier2→verdict→실패코드)** — pipeline_tier0, pipeline_tier1, pipeline_tier2, pipeline_verdict_aggregation, pipeline_failure_codes [EXTRACTED 1.00]
- **lift 값 커플링 계약 (sim config ↔ cuRobo lock ↔ lift 재생 파라미터)** — config_default_lift_position, curobo_cfg_rcv_worker_lock_joints, pipeline_lift_coupling, config_umi_lift_lift_section, config_default_lift_limit_margin [EXTRACTED 1.00]
- **자세 변형 config 쌍 (front −0.41 / lift50 −0.5 는 config+cuRobo yml 동시 교체)** — config_front_posture_lift_position, curobo_cfg_rcv_worker_front_lock_joints, config_synthetic_gate_lift50_config, curobo_cfg_rcv_worker_lift50_lock_joints, pipeline_front_lift_constraint [EXTRACTED 1.00]

## Communities (39 total, 7 thin omitted)

### Community 0 - "cuRobo & Replay Integration Tests"
Cohesion: 0.07
Nodes (35): Protocol, facing_pair(), cuRobo .venv로 실행: ~/workspace/curobo/.venv/bin/python -m pytest tests_integratio, server(), test_batch_matches_stream(), test_reachable_pose_solves(), test_unreachable_pose_fails_cleanly(), ~/isaacsim/python.sh -m pytest tests_integration/test_replay.py -v -s  KIT110 fa (+27 more)

### Community 1 - "Export & Report Tests"
Cohesion: 0.09
Nodes (38): _iks(), test_fail_not_written(), test_home_q_and_retarget_fields(), test_home_q_null_without_initial_joints(), test_none_iks_not_written(), test_pass_roundtrip(), _verdict(), test_summary() (+30 more)

### Community 2 - "Stream & Synthetic Trajectory Tests"
Cohesion: 0.10
Nodes (42): curobo_server(), verify_stream을 subprocess로 띄우고 합성 success 궤적을 ZMQ PUSH로 밀어넣어 verdict PUB 수신 + 리포, default.yaml 복사 + vr 모드 오버라이드(format/zmq_connect/zmq_bind + ik addr/timeout)., Pose(wxyz) → Quest JSON side dict(pos + quat xyzw)., VR 포맷(Quest RealTrajectorySend) 케이스: verify_stream 을 format=vr 로 띄우고,     가짜 Que, cuRobo IK 서버를 서브프로세스로 띄우고 ping이 될 때까지 대기(최대 120s)., 동결 synthetic 게이트 config 복사 + ik.zmq_addr/request_timeout_ms/stream.zmq_bind만 오버라, test_stream_success_episode() (+34 more)

### Community 3 - "Config & cuRobo Robot Definitions"
Cohesion: 0.05
Nodes (42): 실측 박스 2개 기하 — 데이터 유도 배치 (y가 파지축), box_rear_fixed — 받침 고정으로 IK 관통 무해화, config/default.yaml — 기본(top) 자세 검증 config, PD 게인 rad당→도당 변환 (USD angular drive 57.3배 포화 회피), ik 섹션 — zmq_addr / 타임아웃 / world_obstacles table-only, scene.initial_arm_joints — 실기 홈 자세 팔 14값 (IK retract 시드와 일치 필수), lerobot.columns — parquet 7-float pose 컬럼 매핑, lift_limit_margin — joint limit 클램프로 lift 기계적 핀 (+34 more)

### Community 4 - "IK ZMQ Client & End-to-End Gate"
Cohesion: 0.10
Nodes (25): RuntimeError, curobo_server(), 통합 게이트(핵심 마일스톤): 합성 궤적 3종의 판정이 정답과 일치해야 한다.    success → PASS,  too_wide → GRASP, cuRobo IK 서버를 서브프로세스로 띄우고 ping 이 될 때까지 대기(최대 120s)., default.yaml 복사 + ik.zmq_addr/request_timeout_ms 만 오버라이드한 임시 config., test_three_scenarios(), _tier2_metrics(), _write_config() (+17 more)

### Community 5 - "Isaac Scene Authoring"
Cohesion: 0.09
Nodes (36): Isaac python으로 실행: ~/isaacsim/python.sh -m pytest tests_integration/test_scene.p, test_scene_builds_headless(), _verdict_path(), _write_verdict(), _apply_contact_reporters(), apply_hold_targets(), _author_drive_gains(), _author_tcp_mass() (+28 more)

### Community 6 - "Config Loading & cuRobo IK Server"
Cohesion: 0.09
Nodes (21): Path, config 로딩 + 이식성 경로 해소.  로봇 asset 경로(robot_usd/robot_urdf)를 절대경로로 박지 않고, repo 루트, Project_Humanoid 루트. RCV_ROOT env 우선, 없으면 이 파일 기준 자동 추정.      config.py = <root>, 절대경로면 그대로, 상대경로면 repo 루트 기준으로 해소해 문자열 반환., repo_root(), resolve_path(), BimanualIK, main() (+13 more)

### Community 7 - "VR ZMQ Stream Source"
Cohesion: 0.10
Nodes (24): feeder(), feeder_mid_episode_restart(), PUB→SUB 루프백: 멀티파트 첫 파트만 파싱(이미지 폐기), t 상대화, 역행 프레임 스킵., VR 는 에피소드 경계 메시지가 없다 — 유휴(frame_timeout) 후 첫 프레임 = 새 에피소드., Quest JSON 한 프레임 bytes. quat 은 xyzw(w 마지막)., run_case(), test_episode_ends_on_timeout(), test_episode_with_end_message() (+16 more)

### Community 8 - "Lift Scheduler & Traj v2 Export"
Cohesion: 0.14
Nodes (24): _iks(), test_points_v2_lift_qd(), test_umi_lift_yaml_coupling(), test_v2_doc_contract(), _profile(), 스쿼트→기립 스텝 프로파일 + 결정적 노이즈(vr_with_head_v5 실측 지터 std 1.8~9.3mm 모사)., §5.5: rate 상한이 실제로 걸리는 영역 — 램프가 플래토를 침식하되 유한하고, 도달 후 완전 정지., test_clamp_deep_squat() (+16 more)

### Community 9 - "Geometry & Tier2 Verification"
Cohesion: 0.17
Nodes (23): test_90deg_roll_tilt(), test_identity_quat_no_tilt(), test_quat_angle_diff_zero(), test_rotation_matrix_orthonormal(), P(), grasp(1s) → lift → carry → place on rear → settle., snap(), success_sequence() (+15 more)

### Community 10 - "Episode Players & Recorder"
Cohesion: 0.13
Nodes (10): main(), lift 에피소드 플레이어 — traj v2 JSON 을 Isaac GUI 로 kinematic 재생 (add-on).  replay_playe, _run(), main(), 에피소드 플레이어 — traj JSON(export)을 Isaac GUI 로 화살표 넘기며 kinematic 재생.  흐름: idle(홈 유지), _run(), stdin cbreak(에코 없음·줄버퍼 없음, 출력 처리는 유지) + 논블로킹 폴링., RawTerminal (+2 more)

### Community 11 - "Hand-Gap Retarget & q14 Export"
Cohesion: 0.23
Nodes (13): _frame(), test_degenerate_frame_skipped(), test_direction_and_midpoint_preserved(), test_gap_shrinks_exactly(), test_quat_and_grip_untouched(), test_zero_delta_noop(), main(), _points() (+5 more)

### Community 12 - "Physics Replay Controller"
Cohesion: 0.22
Nodes (7): 드라이브 타깃(위치 + 선택적 속도 피드포워드) 적용.          속도 피드포워드(qd14)는 PHYSICS 재생 추종의 핵심: shoul, 궤적 시작 전 1회: frame-0 IK 로 팔을 teleport(set_joint_positions) 후 drive-hold., 팔 관절을 IK 해로 직접 세팅(kinematic). 속도도 유한차분으로 세팅해 접촉/상태를 매끄럽게., 전면 박스를 pos 에 kinematic 으로 고정(직립, 속도 0). 완전-kinematic 박스 모델., 이 시각 박스의 pose-제어 목표 + front_on_rear 오버라이드 반환.          approach=rest, 파지 중=손 중점,, 명령 손간거리로 파지 히스테리시스 갱신 + release 시 place/drop 판정., ReplayController

### Community 13 - "Player Terminal Helpers"
Cohesion: 0.22
Nodes (11): test_arrow_keys(), test_quintic_endpoints_and_shape(), test_quintic_min_two_points(), test_replay_and_quit_keys(), test_unknown_and_truncated_escape_ignored(), parse_keys(), ndarray, quintic_q() (+3 more)

### Community 14 - "Wire Protocol & Export Contracts"
Cohesion: 0.17
Nodes (12): report 섹션 (out_dir / video_dir / export_trajectory / export_unverified), lift.rate_max 0.5 ≡ rcv_worker_replay traj_file_v2.LIFT_MAX_VEL (커플링), tool_frames [left_tcp, right_tcp] — 양팔 goal 링크, 에러 격리 정책 (IKTimeoutError 중단 vs IKServerError 에피소드 흡수), IK ZMQ 와이어 프로토콜 (ping/reset/solve_stream/solve_batch), JOINT_ORDER — 14관절 (arm_l_joint1..7 + arm_r_joint1..7), q14 궤적 export 포맷 rcv_worker_traj/v1, 실기(rcv_worker) 재생 — FollowJointTrajectory goal 1회 전송 (+4 more)

### Community 15 - "v3 Packed Head Conversion"
Cohesion: 0.31
Nodes (9): 16f(구 EE-only) 데이터셋은 23f assert 로 즉시 실패해야 한다., test_convert_head(), test_wrong_action_width_asserts(), _v3(), convert(), main(), _pose7(), Path (+1 more)

### Community 16 - "Kinematic Replay & Contacts"
Cohesion: 0.18
Nodes (8): Isaac Sim 전용 — Isaac python(~/isaacsim/python.sh)에서만 import 가능.  궤적 프레임 + IK 결과를, warp/torch/numpy 어느 백엔드든 numpy 배열로., box_front contact view 의 force-matrix → 필터별 bool.          열 순서는 scene.py CONTAC, _to_np(), _collision_prims(), _disable_robot_collision(), 로봇의 모든 콜라이더(rcv_worker 는 그리퍼 구 2개뿐) 충돌을 끈다.      kinematic 재생에서 팔은 tier1 이 검증한 무, root_path 서브트리에서 UsdPhysics.CollisionAPI 가 붙은 프림들.

### Community 17 - "Lift Coupling Contract"
Cohesion: 0.40
Nodes (6): scene.lift_position −0.15 (실기 홈 자세 리프트), lerobot.columns.head_pose — convert_v3_packed_head 출력 7-float, lift 섹션 — head_z 저역필터·히스테리시스 기반 lift 분해 파라미터, lock_joints (lift_joint −0.15, head_joint1/2 0.0), sim-IK lift 커플링 계약 (scene.lift_position ≡ lock_joints.lift_joint), 잠금 관절 (lift_joint / head_joint1 / head_joint2)

### Community 18 - "Verdict Aggregation & Fail Codes"
Cohesion: 0.40
Nodes (5): 실패 코드 10종 (DATA_GLITCH ~ SIM_UNSTABLE), 스펙: 2026-07-09 UMI 데이터 검증 설계, umi_verifier 전체 검증 파이프라인, verdict 집계 (모든 tier passed, fail_codes 합집합), umi_verifier 도구 개요 (README)

### Community 19 - "Physics Authoring Workarounds"
Cohesion: 0.50
Nodes (4): prime_steps — frame-0 IK teleport+drive-hold basin 정렬, solver 반복수 64/16 — 14-dof 드라이브 결합 잔차 제거, USD authoring 워크어라운드는 world.reset() 이전에 수행, 물리 재생 제어 루프 (prime → drive target → 120Hz 서브스텝 → snapshot)

### Community 20 - "Three-Process Architecture"
Cohesion: 0.50
Nodes (4): 3-프로세스 아키텍처 (cuRobo IK 서버 / 검증 프로세스 / 데이터 소스), 이중 파이썬 환경 관례 (Isaac python / cuRobo venv, PYTHONPATH 제거), setup_curobo.sh — cuRobo 핀 커밋 8726021 venv 구성, 3종 테스트 계층 (unit / curobo_live / isaac 마커)

### Community 22 - "Idealized Sim Gate Rationale"
Cohesion: 0.67
Nodes (3): disable_robot_gravity — 로봇 링크 중력만 off (박스 중력 유지), 이상화 sim = 필요조건 게이트 (실기 성공 예측 아님), kinematic_replay 진단 전용 opt-in 모드

### Community 23 - "VR Streaming Verification"
Cohesion: 1.00
Nodes (3): stream.format vr 모드 — Quest RealTrajectorySend SUB 직수신 (xyzw→wxyz), verify_stream — 온라인(스트리밍) 검증, ZMQ 스트림 mid-stream 에피소드 경계 무손실 처리

### Community 24 - "Front Posture Lift Constraint"
Cohesion: 1.00
Nodes (3): front scene.lift_position −0.41 (rcv_worker_front.yml lock 과 짝), front lock_joints.lift_joint −0.41 (어깨 9cm 상승), front 자세 lift −0.41 제약 (도달 천정 근특이 회피)

### Community 25 - "Recording & Report Output"
Cohesion: 0.67
Nodes (3): 레코더가 판정을 바꾸지 않는 이유 (World.render vs world.step), 리포트 출력 (summary.json / episodes/*.json / timeseries), Kit110 fastShutdown 주의 — 판정은 파일 리포트로

## Knowledge Gaps
- **23 isolated node(s):** `umi-verifier`, `setup_curobo.sh script`, `verdict 집계 (모든 tier passed, fail_codes 합집합)`, `잠금 관절 (lift_joint / head_joint1 / head_joint2)`, `palm 파지 기하 (d_flush / squeeze / PALM_PENETRATION)` (+18 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `load_config()` connect `Stream & Synthetic Trajectory Tests` to `cuRobo & Replay Integration Tests`, `Export & Report Tests`, `IK ZMQ Client & End-to-End Gate`, `Isaac Scene Authoring`, `Config Loading & cuRobo IK Server`, `VR ZMQ Stream Source`, `Lift Scheduler & Traj v2 Export`, `Geometry & Tier2 Verification`, `Episode Players & Recorder`, `Hand-Gap Retarget & q14 Export`?**
  _High betweenness centrality (0.229) - this node is a cross-community bridge._
- **Why does `Pose` connect `cuRobo & Replay Integration Tests` to `Export & Report Tests`, `Stream & Synthetic Trajectory Tests`, `IK ZMQ Client & End-to-End Gate`, `Config Loading & cuRobo IK Server`, `VR ZMQ Stream Source`, `Geometry & Tier2 Verification`, `Hand-Gap Retarget & q14 Export`, `Kinematic Replay & Contacts`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Why does `build_scene()` connect `Isaac Scene Authoring` to `cuRobo & Replay Integration Tests`, `Export & Report Tests`, `Episode Players & Recorder`?**
  _High betweenness centrality (0.054) - this node is a cross-community bridge._
- **What connects `umi-verifier`, `setup_curobo.sh script`, `verdict 집계 (모든 tier passed, fail_codes 합집합)` to the rest of the system?**
  _23 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `cuRobo & Replay Integration Tests` be split into smaller, more focused modules?**
  _Cohesion score 0.06594071385359952 - nodes in this community are weakly interconnected._
- **Should `Export & Report Tests` be split into smaller, more focused modules?**
  _Cohesion score 0.09292929292929293 - nodes in this community are weakly interconnected._
- **Should `Stream & Synthetic Trajectory Tests` be split into smaller, more focused modules?**
  _Cohesion score 0.10204081632653061 - nodes in this community are weakly interconnected._