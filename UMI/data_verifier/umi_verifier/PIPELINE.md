# umi_verifier 파이프라인 전체 동작 설명

이 문서는 **입력 궤적 한 프레임이 어떤 함수들을 거쳐 최종 판정(PASS/FAIL)과 실기 로봇 액션이 되는지**를,
코드를 처음 보는 사람이 따라갈 수 있도록 전 구간을 설명한다. 실행 커맨드·설치·알려진 제약은
[`README.md`](README.md)에 있으므로 여기서는 중복하지 않고 링크한다. 스펙 근거는
[`../docs/superpowers/specs/2026-07-09-umi-data-verification-design.md`](../docs/superpowers/specs/2026-07-09-umi-data-verification-design.md)(검증 설계)와
[`../docs/superpowers/specs/2026-07-10-real-robot-replay-design.md`](../docs/superpowers/specs/2026-07-10-real-robot-replay-design.md)(실기 재생 설계)에 있다.

각 절 제목 옆·본문에 **근거 파일 경로**를 인라인으로 달았다. 모든 수치는 `config/default.yaml`(top 자세) /
`config/front_posture.yaml`(front 자세) 및 코드에서 그대로 가져온 값이다.

---

## 1. 한눈에 보는 파이프라인

```
 입력 소스 3종 (sources/)
 ┌────────────────────────────────────────────────────────┐
 │ ① LeRobot 데이터셋   parquet 파일   (lerobot_source.py)  │   배치 검증
 │ ② 합성 궤적 3종      코드 생성      (synthetic.py)       │   (verify_dataset)
 │ ③ 실시간 ZMQ 스트림  VR 등 송신자   (zmq_source.py)      │   온라인 검증
 └───────────────────────────┬────────────────────────────┘   (verify_stream)
                             │  TrajectoryFrame(t, left_pose, right_pose, grips)
                             │  Pose = pos(3) + quat wxyz(4), 로봇 base_link 좌표계
                             ▼
                ┌───────────────────────────┐
                │ Tier0  궤적 자체 sanity     │  tier0.py   (물리·IK 불필요)
                │  NaN·dt지터·속도·가속·      │  실패 → DATA_GLITCH
                │  작업공간·테이블관통·파지급변 │
                └─────────────┬─────────────┘
                             │ 프레임들의 (left_pose,right_pose)
                             ▼
        ══════════ ZMQ REQ/REP (ik.zmq_addr, 별도 프로세스·별도 python) ══════════
                ┌───────────────────────────┐
                │ cuRobo IK 서버              │  ik/curobo_server.py  (cuRobo venv)
                │  양팔 EE pose → q14 관절해  │  velocity-clamp 트래커 + 3-pass 진단
                │  + self/world collision     │  → IKFrameResult(success,q,perr,rerr,flags)
                └─────────────┬─────────────┘
                             ▼
                ┌───────────────────────────┐
                │ Tier1  IK 도달성           │  tier1.py
                │  도달·잔차·자기/월드충돌·   │  실패 → REACH_FAIL / SELF_COLLISION /
                │  관절속도                   │         WORLD_COLLISION / JOINT_LIMIT
                └─────────────┬─────────────┘
                             │ q14 궤적 (프레임별 IK 해)
                             ▼
                ┌───────────────────────────┐
                │ Isaac Sim 물리 재생        │  sim/scene.py + sim/replay.py  (Isaac python)
                │  q14 → 드라이브 타깃 → PD   │  프레임당 120Hz 물리 서브스텝
                │  → 접촉 매트릭스·TCP 추종   │  → StepSnapshot 시계열
                └─────────────┬─────────────┘
                             ▼
                ┌───────────────────────────┐
                │ Tier2  태스크 성공          │  tier2.py   (상태기계: 파지→운반→안착)
                │  파지·유지·안착·추종        │  실패 → GRASP_FAIL / DROP / PLACE_MISS /
                │                             │         TRACKING_DIVERGE / SIM_UNSTABLE
                └─────────────┬─────────────┘
                             ▼
                ┌───────────────────────────┐
                │ verdict 집계 + JSON 리포트  │  verifier/verdict.py + report.py
                │  summary.json / episodes/*  │  (+ --record 시 영상 → log/<타임스탬프>/)
                └─────────────┬─────────────┘
                             │ PASS 이고 report.export_trajectory=true 일 때만
                             ▼
                ┌───────────────────────────┐
                │ q14 궤적 export             │  export.py  → verified_trajectories/{id}.traj.json
                └─────────────┬─────────────┘
                             ▼
                ┌───────────────────────────┐
                │ 실기(rcv_worker) 재생       │  = "최종 로봇 액션"  (§10)
                │  FollowJointTrajectory goal │  ※ 설계/계획 단계 — 이 저장소엔 export 까지만 구현
                └───────────────────────────┘
```

**설계 철학**(스펙 §7, §13): 세 Tier가 실패 원인을 계층적으로 분리한다 — Tier0/1 실패는
데이터·캘리브레이션 문제, Tier2만 실패는 접촉·동역학 문제. Tier2 PASS 는 "이상화된 sim에서
기구학적으로 실현 가능하고 물리적으로 정합"을 의미하는 **필요조건 게이트**이며, 실기 성공 예측이
아니다(스펙 §13, 2026-07-10 개정).

---

## 2. 프로세스·환경 구성 — 3-프로세스 아키텍처

세 프로세스가 ZMQ로 통신한다. 근거: [`README.md`](README.md) "아키텍처",
[`umi_verifier/ik/curobo_server.py`](umi_verifier/ik/curobo_server.py), [`config/default.yaml`](config/default.yaml).

| 프로세스 | 파이썬 환경 | ZMQ 소켓 | 역할 |
|---|---|---|---|
| ① cuRobo IK 서버 | cuRobo 전용 venv (Python 3.11, `~/workspace/curobo/.venv`) | REP, `ik.zmq_addr` (기본 `tcp://127.0.0.1:5560`) | 양팔 EE pose → 14-DOF 관절해 + 충돌 판정 |
| ② 검증 프로세스 | Isaac Sim 번들 python (`~/isaacsim/python.sh`) | REQ(→서버) / 스트림 PULL·PUB | 소스에서 궤적을 읽어 Tier0→IK→Tier1→물리→Tier2 실행 |
| ③ 데이터 소스 | 소스마다 다름(스트림 송신자는 별도) | PULL(스트림 수신) `stream.zmq_bind` (기본 `tcp://0.0.0.0:5561`) | 프레임 공급 |

**왜 분리하는가**: cuRobo(GPU IK, torch)와 Isaac Sim은 파이썬/네이티브 의존성이 충돌해 한 프로세스에
공존시키기 어렵다. IK 서버를 REQ/REP로 떼어내면 검증 프로세스는 Isaac python 하나만 유지하면 되고,
IK 서버는 CUDA graph 워밍업(서버 기동 시 1회, `_warmup`)을 재사용해 요청마다 빠르게 응답한다.

**환경 관례**(근거: [`README.md`](README.md)):
- Isaac python으로 IK 서버를 서브프로세스로 띄울 때는 `PYTHONPATH`/`PYTHONHOME`을 제거해야
  3.11 venv가 3.12 site 모듈을 잘못 로드해 죽는 문제를 피한다.
- Isaac python으로 pytest 실행 시 항상 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
- Kit110의 `fastShutdown` 때문에 판정은 종료코드가 아니라 **파일로 남긴 리포트**로 확인한다.

---

## 3. 데이터 계약 — 프레임이 무엇으로 표현되는가

근거: [`umi_verifier/types.py`](umi_verifier/types.py).

### Pose (types.py:11–22)
- `pos`: `(3,)` 위치 [x, y, z] (m), **로봇 `base_link` 좌표계**.
- `quat`: `(4,)` 쿼터니언 **wxyz** 순서 (`[qw, qx, qy, qz]`).
- `to_array7()` → `[x, y, z, qw, qx, qy, qz]` — 이 7-float 포맷이 IK 와이어 프로토콜과 cuRobo
  `Pose(position, quaternion=[w,x,y,z])` 규약에 그대로 대응한다(curobo_server.py 상단 주석).

### TrajectoryFrame (types.py:24–30)
`t`(초), `left_pose`, `right_pose`(각 Pose), `left_grip`/`right_grip`(옵션, 현재 검증 파이프라인은
그리퍼 값을 판정에 쓰지 않는다 — 파지는 양손 간 거리로 판정).

### JOINT_ORDER — 14관절 (types.py:5)
```
arm_l_joint1..7  (왼팔 7)  +  arm_r_joint1..7  (오른팔 7)  = 14
```
**주의**: `lift_joint`·`head_joint1`·`head_joint2`는 JOINT_ORDER에 **없다**. 이들은 "잠금 관절"로
IK 서버(`lock_joints`)와 sim(`locked_dof`)에서 고정값으로 유지되며, q14 벡터 밖에서 별도로 다뤄진다.

### 파이프라인 내부 데이터 타입
- `IKFrameResult`(types.py:38–45): `success`, `q`(14, JOINT_ORDER 순), `pos_err`, `rot_err`,
  `self_collision`, `world_collision`. — IK 서버 응답을 클라이언트가 담는 형.
- `StepSnapshot`(types.py:47–61): 물리 서브스텝 1회의 스냅샷. `cmd_*`(명령 TCP), `meas_*`(실측 TCP),
  `joint_pos`(14), `box_front_pose`·`box_front_linvel`·`box_rear_pose`, 접촉 4-플래그
  (`left_pad_contact`, `right_pad_contact`, `front_on_table`, `front_on_rear`). — Tier2 입력.
- `TierResult`·`EpisodeVerdict`: 판정 결과 컨테이너.

### 에피소드 구조
소스는 `episodes()`(에피소드 메타 이터레이터) + `frames(episode_id)`(프레임 이터레이터) 두 메서드를
제공한다(Protocol: [`umi_verifier/sources/base.py`](umi_verifier/sources/base.py)). 검증은 에피소드 단위로
독립 실행되고 실패도 에피소드 단위로 격리된다.

---

## 4. 입력 소스 3종

세 소스 모두 `base.TrajectorySource` Protocol(episodes / frames)을 따른다.

### 4.1 LeRobot 데이터셋 — [`sources/lerobot_source.py`](umi_verifier/sources/lerobot_source.py)
- `<root>/meta/info.json`에서 `fps`를 읽고, `<root>/data/chunk-*/episode_*.parquet`를 정렬해 에피소드 목록으로 삼는다.
- 컬럼 매핑은 `cfg["lerobot"]["columns"]`(config `lerobot:` 섹션):
  `left_pose→left_ee_pose`, `right_pose→right_ee_pose`, `left_grip→left_gripper`,
  `right_grip→right_gripper`, `timestamp→timestamp`.
- pose 컬럼은 7-float `[x,y,z,qw,qx,qy,qz]` → `Pose.from_array7`. 그리퍼 컬럼이 없으면 `None`.
- `episode_id`는 파일 stem(예: `episode_000003`).

### 4.2 실시간 ZMQ 스트림 (VR 등) — [`sources/zmq_source.py`](umi_verifier/sources/zmq_source.py)
- `zmq.PULL` 소켓을 `stream.zmq_bind`(기본 `tcp://0.0.0.0:5561`)에 bind. 송신자가 JSON 메시지를 push.
- 메시지 시퀀스: `{"type":"episode_start","episode_id":...}` → `{"type":"frame","t":...,"left":[7],"right":[7],"left_grip":...,"right_grip":...}` × N → `{"type":"episode_end"}`.
- **mid-stream 처리**(zmq_source.py:31–45): `frames()` 이터레이션 중
  - `episode_end` 또는 수신 타임아웃(`frame_timeout_s`, 기본 2.0s) → 현재 에피소드 종료.
  - 다음 `episode_start`가 먼저 도착하면 그 id를 `_pending_episode`에 보관하고 현재 에피소드를 끝낸다
    → 다음 `next_episode()`가 즉시 그 id를 반환(에피소드 경계 무손실 처리).
  - `frame`이 아닌 타입은 무시(continue).

### 4.3 합성 궤적 3종 — [`sources/synthetic.py`](umi_verifier/sources/synthetic.py)
데이터셋 없이 통합 게이트를 돌리기 위한 "정답이 정해진" 입력. 시나리오 3종 × 자세 2종.

**시나리오**(정답 판정): `success`(→PASS), `too_wide`(→GRASP_FAIL, 손 간격이 박스보다 넓어 못 잡음),
`drop`(→DROP, 운반 중 손을 벌려 낙하). `make_episode(scenario, cfg, fps, posture)`가 생성.

**궤적 웨이포인트**(`_segments`, synthetic.py:63–115): home → grasp(제자리 압착) → lift → over(rear 위로 y 스윕)
→ place → release(제자리 개방) → retreat(빈 손 후퇴)의 7구간을 선형 보간한다. 각 프레임은 "손 중점 mid"와
"양손 간 거리 d"로부터 `left=mid+[0,d/2,0]`, `right=mid-[0,d/2,0]`로 좌/우 pose를 만든다.
- `too_wide`: 파지 구간 손 간격을 `box_width + 0.07`로 벌려 압착 불가.
- `drop`: `t∈[5.5, 6.5)`(리프트 직후 빈 테이블 상공)에서 손 간격을 0.14→0.30으로 벌려 낙하 유도.

**파지 기하 (palm 파지)**: 그리퍼 blade의 넓은 면(palm)을 박스 ±y 면에 밀착시킨다. TCP↔palm 오프셋
`PALM_OFF_L=0.00168`, `PALM_OFF_R=-0.00208`로부터 밀착 간격
`d_flush = box_width - (PALM_OFF_L - PALM_OFF_R) ≈ 0.146m`, 압착 간격
`squeeze = d_flush - 2×PALM_PENETRATION(0.004) ≈ 0.138m`(순응 접촉 파지력 ≈12N/팜).

**자세 2종**(synthetic.py:27–48):
- `top`(기본, QUAT_TOP = R_y 180°): blade 접근축을 world −z로 세워 위→아래로 강하 파지.
- `front`(QUAT_FRONT = R_y 90°): 접근축을 world +x로 눕혀 앞→뒤 수평 진입.
- **front의 lift −0.41 제약**: 기본 top 자세(lift −0.5)에서는 front 손목이 이송 정점(z=0.87)에서
  도달 천정(≈0.88) 근특이에 걸려 velocity-clamp 트래커가 분기 홉을 일으켜 Tier1 관절속도(2.5)를 위반한다.
  lift를 −0.41로 올리면 어깨가 9cm 높아져 이송 정점이 도달창 중앙으로 들어와 해소된다. 이 값은 **sim**
  (`config/front_posture.yaml`의 `scene.lift_position`)과 **IK**(`curobo_cfg/rcv_worker_front.yml`의
  `lock_joints.lift_joint`)에서 반드시 함께 −0.41로 커플링해야 한다(synthetic.py:41–48 상수 `FRONT_LIFT_POSITION`).

---

## 5. IK 단계 — cuRobo 서버 (별도 프로세스)

근거: [`umi_verifier/ik/protocol.py`](umi_verifier/ik/protocol.py), [`umi_verifier/ik/client.py`](umi_verifier/ik/client.py),
[`umi_verifier/ik/curobo_server.py`](umi_verifier/ik/curobo_server.py),
[`umi_verifier/ik/mock_server.py`](umi_verifier/ik/mock_server.py), [`curobo_cfg/rcv_worker.yml`](curobo_cfg/rcv_worker.yml).

### 5.1 와이어 프로토콜 (protocol.py)
JSON을 UTF-8 bytes로 인코딩. 요청/응답 타입:
- `{"type":"ping"}` → `{"type":"pong","robot":"rcv_worker"}`
- `{"type":"reset"}` → `{"ok":true}` (스트림 warm-start 초기화)
- `{"type":"solve_stream","left":[7],"right":[7]}` → 결과 dict 1개
- `{"type":"solve_batch","left":[[7]...],"right":[[7]...]}` → `{"results":[결과 dict ...]}`

결과 dict(`result_to_dict`): `success`(bool), `q`(14 float, JOINT_ORDER 순), `pos_err`, `rot_err`,
`self_collision`, `world_collision`. 서버 예외는 `{"error": "..."}`로 반환된다.

### 5.2 클라이언트 (client.py — `ZmqIKClient`)
- `zmq.REQ` 소켓, `RCVTIMEO`/`SNDTIMEO = request_timeout_ms`(기본 10000ms), `retries`(기본 2).
- **재연결**: 타임아웃(`zmq.error.Again`) 시 REQ 소켓을 재생성(`_connect`)하고 재시도한다 —
  REQ는 실패 후 상태가 깨지므로 재생성이 필수.
- **배치 타임아웃 스케일**(client.py:12–15, 78–89): `solve_batch`는 큰 배치를 하나의 요청으로 보내므로
  단건 타임아웃으론 부족하다. 이 요청 동안만 `RCVTIMEO`를
  `max(request_timeout_ms, batch_ms_per_frame(250) × n_frames)`로 올리고 끝나면 원복한다.
- 응답에 `error` 키가 있으면 `IKServerError`, 재시도 모두 실패하면 `IKTimeoutError`를 던진다
  (오케스트레이션이 이 둘을 다르게 처리 — §7 참조).
- `mock_server.py`는 항상 성공(`q=0×14`, perr/rerr=0.001)을 돌려주는 REP 서버로, 유닛 테스트가
  실제 GPU 없이 클라이언트/오케스트레이션 배선을 검증하는 데 쓴다.

### 5.3 서버 내부 (curobo_server.py — `BimanualIK`)
기동 시 cuRobo `InverseKinematics` 솔버 **4개**를 만든다(각 ~0.4GB). 역할 분담이 이 서버의 핵심이다:

| 솔버 | 충돌 검사 | 특성 | 용도 |
|---|---|---|---|
| `_ik_track` | scene(table) + self | **속도 클램프** + warm-start | 프레임 간 **연속성** |
| `_ik_full` | scene + self | 무클램프, 전역 다중시드 | 3-pass 진단 1단계 |
| `_ik_self` | self only | 무클램프, 전역 | 3-pass 진단 2단계 |
| `_ik_bare` | 없음 | 무클램프, 전역 | 3-pass 진단 3단계 |

**연속성 트래커 vs 3-pass 진단**(curobo_server.py:52–88, 215–239): 프레임은 **한 번에 하나씩** 푼다.
7-DOF 팔은 여유자유도가 있어 프레임마다 독립으로 풀면 elbow/shoulder 분기가 튀어(100+ rad/s) Tier1
관절속도를 위반한다. `_ik_track`은 직전 프레임의 수락된 해로 warm-start하고 각 관절을
`prev ± v_limit·dt`로 클램프해 **같은 IK 분기에 고정**한다(`optimization_dt = 1/fps`). 프레임당 판정:
1. `_ik_track`(클램프+warm) 성공 → 연속 해 채택, warm 갱신.
2. 실패 시 `_ik_full`(전역 scene+self) 성공 → 도달·클린하나 한 스텝으로 못 간 정당한 점프 → **재획득**(warm 갱신).
3. 실패 시 `_ik_self`(self only) 성공 → `world_collision=True`(success는 True 유지), warm 불변.
4. 실패 시 `_ik_bare` 성공 → `self_collision=True`(success=False), warm 불변.
5. 모두 실패 → 순수 REACH_FAIL(success=False).

이 3-pass가 success와 self/world collision 플래그를 분리해 부여하므로(스펙 §"IK success 시맨틱"),
Tier1이 world → self → reach 순으로 원인을 특정할 수 있다.

**success 시맨틱**(curobo_server.py 상단 도크스트링): `success`는 "**기구학적 도달 + self-collision 없음**"이다.
world(테이블) 충돌은 별도 비치명 플래그 — 파지를 위해 테이블에 근접하는 합법적 상황을 도달 실패와 구분하기 위함.

**lock joints / tool frames**(rcv_worker.yml): `lock_joints`에서 `lift_joint: -0.5`, `head_joint1/2: 0.0`을
고정하고, `tool_frames: [left_tcp, right_tcp]`를 양팔 goal 링크로 쓴다. 서버는 cuRobo의 active 관절 순서를
JOINT_ORDER로 remap한다(`_build_joint_remap`). `velocity_scale: 0.5`(URDF 4.8rad/s × 0.5 = 2.4rad/s)가
`_ik_track`의 스텝 클램프 상한이 되어, 트래커가 수락하는 프레임 간 관절속도가 Tier1 `max_joint_vel`(2.5)
아래로 강제된다(rcv_worker.yml velocity_scale 주석).

`solve_batch`는 warm을 frame 0의 기본자세에서 시작해 배치 내부에서 이어가고, `solve_stream`은 호출을
가로질러 warm을 유지하며 `reset()`이 기본값으로 되돌린다.

**front 변형**: `rcv_worker_front.yml`은 `rcv_worker.yml`과 **`lock_joints.lift_joint`만 다르다**
(−0.5 → **−0.41**, 파일 헤더·2123행). 서버는 `--robot-yml`로 이 변형을 로드한다(curobo_server.py:264–273).

---

## 6. 3-Tier 판정

각 Tier는 순수 파이썬(Isaac/cuRobo 결과만 소비)이며 임계값은 전부 config다.

### 6.1 Tier0 — 궤적 자체 sanity ([`verifier/tier0.py`](umi_verifier/verifier/tier0.py))
물리·IK 없이 프레임 배열만으로 검사. 하나라도 걸리면 `DATA_GLITCH`(단일 코드). 프레임 인덱스는
`frame_flags`에 기록된다.

| 검사 | flag 키 | 임계값(config `tier0:`) |
|---|---|---|
| NaN pose | `nan_pose` | — (비유한 값) |
| 비단조 타임스탬프 (dt ≤ 0) | `non_monotonic_t` | — |
| dt 지터 | `dt_jitter` | `\|dt−median\|/median > dt_jitter_ratio`(0.5) |
| 손끝 속도 초과 | `ee_speed` | `max_ee_speed`(1.5 m/s) |
| 손끝 가속 초과 | `ee_accel` | `max_ee_accel`(20 m/s²) |
| 작업공간 이탈 | `out_of_workspace` | `\|pos\| > workspace_radius`(1.5m, base 원점 기준) |
| 테이블 관통 | `below_table` | 테이블 xy 안 & `z < top − below_table_margin`(0.02) |
| 파지구간 내 거리 급변 | `grasp_dist_jump` | 손 간격 `< grasp_enter_dist`(0.19) & `\|Δ손간격\| > grasp_dist_jump`(0.03) |

metrics: `num_frames`, `max_ee_speed`, `min_hand_dist`.

### 6.2 Tier1 — IK 도달성 ([`verifier/tier1.py`](umi_verifier/verifier/tier1.py))
IK 결과 리스트(`results`)와 타임스탬프(`ts`)를 받는다. **프레임별 판정 우선순위**(tier1.py:9–17):
`world_collision` → `WORLD_COLLISION`, 아니면 `self_collision` → `SELF_COLLISION`, 아니면
`not success` → `REACH_FAIL`, 아니면 잔차 초과(`pos_err > max_pos_err` 또는 `rot_err > max_rot_err`) → `REACH_FAIL`.
그다음 **연속 프레임**(둘 다 success)에 대해 `max|Δq|/dt > max_joint_vel` → `JOINT_LIMIT`(tier1.py:18–25).

| 임계값(config `tier1:`) | 값 |
|---|---|
| `max_pos_err` | 0.005 m |
| `max_rot_err` | 0.05 rad |
| `max_joint_vel` | 2.5 rad/s |

metrics: `ik_success_rate`, `max_pos_err`, `max_rot_err`, `max_joint_vel`.
(참고: joint **limit 마진** 검사는 cuRobo가 솔버 내부에서 한계를 강제하므로 생략되고 **속도 검사만** 남았다 — 스펙 2026-07-10 개정.)

### 6.3 Tier2 — 태스크 성공 (상태기계) ([`verifier/tier2.py`](umi_verifier/verifier/tier2.py))
`StepSnapshot` 시계열을 받아 파지→운반→안착을 순차 판정한다. 기준 높이
`lift_z = table_top + box_h/2 + lift_clearance`.

1. **SIM_UNSTABLE**(tier2.py:17–20): 스냅샷에 비유한 값이 하나라도 있으면 즉시 실패.
2. **GRASP**(tier2.py:22–33): 양 패드가 동시 접촉하고 그 시점부터 0.5s 안에 박스가 `lift_z` 위로
   올라가는 첫 프레임을 `grasp_i`로 잡는다. 없으면 → `GRASP_FAIL`.
3. **HOLD/DROP**(tier2.py:35–56): `grasp_i` 이후 박스 최고점(`peak_z`)과 손 대비 슬립을 추적.
   접촉이 사라지고 `peak_z > lift_z`인데 박스가 `peak_z − drop_z_margin` 아래로 떨어지면 → `DROP`.
   `front_on_rear`(받침 위 안착)가 감지되면 루프 종료.
4. **PLACE**(tier2.py:58–69): 마지막 스냅샷에서 xy 오프셋 ≤ `place_xy_tol`, 기울기 ≤ `place_tilt_tol_rad`,
   높이오차 ≤ `place_z_tol`, 속도 ≤ `place_max_speed`, `front_on_rear`가 모두 참이어야 안착.
   아니면 `PLACE_MISS` — 단 **`DROP`/`GRASP_FAIL`이 아닐 때만** 판정한다.
5. **TRACKING_DIVERGE**(tier2.py:71–86): 매 스냅샷 명령-실측 TCP 오차(좌/우 중 큰 쪽)가
   `track_pos_tol`를 `track_sustain_s` 이상 연속 초과하면 발산.

| 임계값(config `tier2:`) | 값 |
|---|---|
| `lift_clearance` | 0.02 m |
| `track_pos_tol` / `track_sustain_s` | 0.05 m / 0.5 s |
| `place_xy_tol` / `place_tilt_tol_rad` / `place_z_tol` / `place_max_speed` | 0.03 / 0.1745(10°) / 0.01 / 0.02 |
| `drop_z_margin` | 0.05 m |
| `settle_time_s` | 1.0 s |

### 6.4 verdict 집계 ([`verifier/verdict.py`](umi_verifier/verifier/verdict.py))
`passed = 모든 tier가 passed`. `fail_codes`는 tier 순서대로 코드를 **중복 없이 합집합**한다.

### 실패 코드 10종 (types.py:7–9, README "실패 코드 10종" 참조)
`DATA_GLITCH`(T0) · `REACH_FAIL`·`SELF_COLLISION`·`WORLD_COLLISION`·`JOINT_LIMIT`(T1) ·
`GRASP_FAIL`·`DROP`·`PLACE_MISS`·`TRACKING_DIVERGE`·`SIM_UNSTABLE`(T2). 각 의미는 README 표 참조.

---

## 7. 물리 재생 상세

근거: [`umi_verifier/sim/scene.py`](umi_verifier/sim/scene.py), [`umi_verifier/sim/replay.py`](umi_verifier/sim/replay.py).

### 7.1 씬 구성 (scene.py — `build_scene`)
Isaac `World`에 로봇 USD + 테이블(`FixedCuboid`) + `box_front`(`DynamicCuboid`) + `box_rear`
(`box_rear_fixed=true`면 `FixedCuboid` 받침) + 물리 material을 올린다. `box_front`에 4-필터 contact view
(`CONTACT_FILTER_ORDER = (left, right, table, rear)`)를 붙인다.

**에셋 워크어라운드**(전부 `world.reset()` 전에 USD authoring — reset 후엔 전역 물리 resync가
gripper 셰이프를 재생성해 tensor view를 무효화하기 때문): 로봇 링크 중력 끄기(`_disable_robot_gravity`),
콜라이더를 그리퍼 패드로 한정(`_limit_robot_collision_to_pads` — 숨은 링크 콜라이더 20개 + tcp 구 비활성),
drive 게인 authoring(`_author_drive_gains` — angular은 rad당→도당 ÷57.3 변환), tcp 질량 부여
(`_author_tcp_mass` 50g), maxForce 상향(`_raise_joint_effort` 1e5), solver 반복수 상향
(64/16), lift limit 클램프(`_clamp_lift_limit`). **근거·이유는 [`README.md`](README.md) "알려진 제약"과
config 주석에 상세히 있다** — 이 문서는 중복하지 않는다.

### 7.2 재생 제어 루프 (replay.py — `ReplayController.step_frame`, 물리 재생 = 기본)
프레임 하나(`frame`, `ik`)가 들어오면(replay.py:232–255):
1. `ik.success`면 `self._last_q = ik.q`(14). 아직 유효 IK가 없으면 대기.
2. 첫 유효 IK에서 1회 **prime**(`_prime_arm`): frame-0 IK 해로 팔을 teleport 후 `prime_steps`(400)만큼
   drive-hold해 올바른 basin에 정렬(prime 없이 밀면 wrong basin에 고착).
3. 드라이브 타깃 적용(`_apply_targets`): arm dof에 q14, 잠금 관절에 고정값, **속도 피드포워드**
   `qd = (q − q_prev)/frame_dt`(shoulder lag 제거).
4. `n = round((t − last_t)/dt)`번 `world.step()`(120Hz 물리 서브스텝) 실행, 매 스텝마다 `_snapshot`.
   - **접촉 판정**(`_contacts`): `box_front_contact.get_contact_force_matrix()`의 필터별 힘 크기가
     `0.1N`(`_CONTACT_THRESHOLD_N`)을 넘으면 접촉. 열 순서 = `CONTACT_FILTER_ORDER`.
   - **실측 TCP**(`meas_*`): `left_tcp`/`right_tcp` 프림의 world pose(FK)를 읽어 명령과 비교(→추종오차).
   - `box_front`/`box_rear` pose·선속도, 14 관절위치를 기록.

에피소드 종료 후 `settle`(replay.py:269–292): `settle_time_s`(1.0s)만큼 마지막 타깃을 유지하며 더 스텝해
박스가 안정화될 시간을 준다(안착/낙하 최종 판정용 스냅샷 확보).

### 7.3 왜 "이상화" sim인가
물리 재생은 **필요조건 게이트**이지 실기 예측이 아니다(스펙 §13, 2026-07-10 개정 §"Tier 2 판정의 해석 지침").
로봇 링크 무중력·패드 외 콜라이더 비활성·컴플라이언트 패드·effort 상향은 자산 결함과 sim-to-real 갭을
격리해 "궤적이 기구학적으로 실현 가능하고 물리적으로 정합한가"만 본다. 실컨트롤러 추종성·실파지력은
Phase 2 소관. **문서화된 이중 사각지대**: 팔↔`box_rear` 충돌은 어느 Tier도 검사하지 않는다
(Tier1 월드모델은 table-only, Tier2는 콜라이더를 패드로 한정 — README "알려진 제약" §arm↔box_rear).

### 7.4 진단 전용 kinematic_replay (기본 false)
`scene.kinematic_replay=true`면 팔 관절을 IK 해로 직접 세팅하고 박스를 손 중점에 kinematic으로 얹어
운반한다(replay.py:256–267). 물리 회귀를 격리하는 디버깅용 opt-in이며, 이 모드의 Tier2 결과는
물리적 파지를 증명하지 않는다(README "알려진 제약").

---

## 8. 출력

근거: [`umi_verifier/report.py`](umi_verifier/report.py), [`umi_verifier/sim/recorder.py`](umi_verifier/sim/recorder.py),
[`umi_verifier/cli/verify_dataset.py`](umi_verifier/cli/verify_dataset.py) `_timeseries`.

### 8.1 리포트 JSON (report.py — `ReportWriter`)
- `<out>/episodes/{episode_id}.json`: `{"verdict": <EpisodeVerdict.to_dict()>, "timeseries": {...}}`.
  verdict에는 `episode_id`, `passed`, `fail_codes`, tier별 `TierResult`(metrics·frame_flags 포함)가 들어간다.
- `<out>/summary.json`: `total`, `passed`, `pass_rate`, `fail_code_histogram`, `episodes`(id·passed·fail_codes 목록).
  `write_summary`가 `episodes/*.json`을 스캔해 집계.

### 8.2 timeseries (verify_dataset `_timeseries`, verify_dataset.py:168–181)
사후 플롯/튜닝용 시계열: `track_err`·`track_err_r`(좌/우 추종오차), `box_front_z`, `hand_dist`,
`ik_pos_err`, 그리고 진단용 `snap_t`·`left_pad`·`right_pad`·`front_on_rear`(접촉이 언제 붙는지).
(verify_stream은 `box_front_z`만 기록 — §9.)

### 8.3 영상 (recorder.py, `--record`)
고정 부감 카메라(position `(1.8,1.2,1.6)` → look_at `(0.75,0,0.8)`, 960×720)로 RGB를 캡처해
ffmpeg로 `episodes/{id}.mp4` 생성. **핵심 배선**:
- `capture()`는 물리 서브스텝(120Hz)이 아니라 **소스 궤적 프레임당 1회**(통상 30Hz) 호출된다
  (verify_dataset.py:126–129). 데시메이션은 `source_hz/hz` 기준.
- 렌더는 `world.step()`(물리 진행)이 아니라 `World.render()`를 쓴다 — `SimulationContext.render()`가
  `playSimulations`를 잠깐 꺼서 물리 스텝 없이 1프레임만 렌더한다. **따라서 `--record`는 판정을 바꾸지 않는다.**
- 헤드리스 Isaac Sim은 기본 조명이 없어 레코더가 DomeLight+DistantLight를 직접 추가한다.
- **저장 위치**(verify_dataset.py:78–88): `report.video_dir`(기본 `log`, 상대경로는 패키지 루트 기준) 아래
  실행별 타임스탬프 폴더 `log/<YYYYmmdd-HHMMSS>/episodes/{id}.mp4`. `--out`·CWD와 무관하게 한곳에 쌓인다.

---

## 9. verify_stream — 온라인 모드

근거: [`umi_verifier/cli/verify_stream.py`](umi_verifier/cli/verify_stream.py).

프레임이 ZMQ로 실시간 도착할 때(§4.2) 즉시 처리한다. 배치(verify_dataset)와의 차이:

| 항목 | verify_dataset (배치) | verify_stream (온라인) |
|---|---|---|
| IK 호출 | `solve_batch`(에피소드 통째) | 프레임마다 `solve_stream`(warm 지속) |
| 처리 시점 | 전 프레임 수신 후 | 수신 즉시 IK + `step_frame` |
| 실시간 피드백 | 없음 | IK 실패 시 `PUB {type:warning, code:IK_FAIL, t}` 즉시 발행 |
| 판정 발행 | 파일만 | 파일 + `PUB {type:verdict, ...}` (`zmq_bind` 포트+1 = 5562) |
| 에피소드 격리 | `reset_scene`+`rc.reset`+`cli.reset` 매 에피소드 | 동일 (verify_stream.py:71–73) |
| export/record | 지원 | **미지원** (§10 참조) |

에피소드 종료(`episode_end`/타임아웃) 시 `settle` → Tier0(frames) + Tier1(iks) + Tier2(snaps) → verdict를
리포트 저장 + PUB 발행한다. `--once`는 1 에피소드 후 종료(스모크용). 판정 tier metrics에 `mode="stream"`이 붙는다.
(온라인 접촉-소실 이벤트 pub은 v1 비범위 — IK_FAIL 경고만 발행, 스펙 2026-07-10 개정.)

---

## 10. 검증 통과 → 실기 로봇 액션

### 10.1 q14 궤적 export ([`umi_verifier/export.py`](umi_verifier/export.py))
**조건**(export.py:17–19, verify_dataset.py:57–58·156–160): `report.export_trajectory: true`(config, 기본 false)
이고 verdict가 **PASS**이며 IK 결과(`iks`)가 있을 때만. `verify_dataset`의 verdict 산출 직후에 호출된다.
**verify_stream에는 export 배선이 없다**(배치 경로 전용).

**포맷**(코드 기준, schema `rcv_worker_traj/v1`):
```json
{
  "schema": "rcv_worker_traj/v1",
  "episode": "<episode_id>",
  "verdict": "PASS",
  "created": "<로컬 ISO8601>",
  "joint_names": [ "arm_l_joint1", ..., "arm_r_joint7" ],   // JOINT_ORDER 14개
  "locked_joints": { "lift_joint": <cfg.scene.lift_position>, "head_joint1": 0.0, "head_joint2": 0.0 },
  "rate_hz": <fps>,
  "points": [ { "t": <s>, "q": [14], "qd": [14] }, ... ]
}
```
- `qd`는 replay의 속도 피드포워드와 **동일 정의**: `qd_i = (q_i − q_{i-1})/(t_i − t_{i-1})`, `qd_0 = 0`(정지 출발).
- 저장 경로: `report.export_dir`(기본 `verified_trajectories/`) 아래 **`{episode_id}.traj.json`**.
- ROS 비의존(json/numpy만) — umi_verifier의 "ROS import 금지" 원칙 유지.

### 10.2 실기(rcv_worker) 재생 = 최종 로봇 액션
근거: [`../docs/superpowers/specs/2026-07-10-real-robot-replay-design.md`](../docs/superpowers/specs/2026-07-10-real-robot-replay-design.md)(상태: **승인 대기**),
[`../docs/superpowers/plans/2026-07-10-real-robot-replay-implementation.md`](../docs/superpowers/plans/2026-07-10-real-robot-replay-implementation.md).

**어떤 인터페이스로 관절 명령이 실 로봇에 나가는가**(설계 §3–§5):
- **오프라인 모델**: sim 검증 → PASS traj 파일 export → 실기 재생. 온라인 스트리밍은 범위 외.
- **전송 방식**: `FollowJointTrajectory` 액션 **goal 1회 전송**(전체 궤적을 goal 하나에 담아 로봇 PC가 자체 실행).
- **배포 토폴로지**: 개발 PC(ROS2 Humble)가 명령, 로봇 탑재 PC(ai_worker Jazzy Docker)가 구동. 같은 LAN +
  같은 `ROS_DOMAIN_ID`, DDS 통신. traj JSON 파일이 검증(Isaac/cuRobo)과 실행(ROS2)을 잇는 유일한 연결.
- **실행 노드**(신규 `rcv_worker_replay`, rclpy): JSON 로드 → preflight(스키마·PASS·조인트명 일치·위치/속도
  한계 재검사·액션서버 응답) → setup pose(lift −0.5·head 0,0·양팔 첫 웨이포인트) → q14를 좌 7/우 7로 분할해
  `arm_l`/`arm_r` JointTrajectoryController goal 동시 전송(`time_from_start = t × time_scale`,
  `velocities = qd ÷ time_scale`) → `/joint_states` 모니터·리포트. sim과 실기는 **동일한 q14 웨이포인트**를
  받고 IK는 verifier에서 1회만 풀린다(로봇 쪽 재계산 없음). 그리퍼는 URDF에서 fixed라 범위 외.

**현재 구현 상태(정직하게)**:
- ✅ **이 저장소(Project_Humanoid / umi-verifier)에는 export까지만 구현**되어 있다 — `export.py` +
  `verify_dataset` 배선 + config 2키(`report.export_trajectory`, `report.export_dir`) + 유닛 테스트
  (`tests/test_export.py`). 구현 계획의 Task 1에 해당.
- ⏳ **실기 재생 실행부(ROS2 bringup·`rcv_worker_replay` 패키지)는 이 저장소에 없다.** 설계상 별도
  **ai_worker 저장소** 안에 신규 파일로 추가하도록 계획되어 있고(계획 Task 2–9), 설계 문서 자체가
  "승인 대기" 상태다. 즉 "최종 로봇 액션" 구간은 **설계/계획 단계**이며, 실기 제어는 셀프리뷰 단계에서
  금지(mock 하드웨어로만 검증, 실기 절차는 체크리스트 문서로만 제공)로 명시돼 있다.

---

## 11. config 레퍼런스 요약

두 쌍의 설정이 있고, 자세(top/front)에 따라 쌍을 함께 바꿔야 한다. **값 자체의 튜닝 근거는 파일 내 주석**
(특히 `physics.*`)을 참조하라 — 아래는 그룹 요약이다.

| 파일 쌍 | top(기본) | front(측면 진입) | 유일한 차이 |
|---|---|---|---|
| config | [`config/default.yaml`](config/default.yaml) | [`config/front_posture.yaml`](config/front_posture.yaml) | `scene.lift_position` −0.5 → **−0.41** |
| cuRobo robot yml | [`curobo_cfg/rcv_worker.yml`](curobo_cfg/rcv_worker.yml) | [`curobo_cfg/rcv_worker_front.yml`](curobo_cfg/rcv_worker_front.yml) | `lock_joints.lift_joint` −0.5 → **−0.41** |

**config 키 그룹**(default.yaml):
- `scene.*` — 로봇/테이블/박스 기하, `lift_position`(**IK lock 값과 일치 필수**), 마찰, `box_rear_fixed`,
  `kinematic_replay`(기본 false). 상세 키 표는 [`README.md`](README.md) "config 주요 키".
- `physics.*` — 물리 스텝(dt 1/120), PD 게인·손목 pin·prime·tcp 질량·effort·solver 반복·컴플라이언트 패드·
  로봇 중력 off 등 물리 재생 워크어라운드. 방대한 실측 근거가 주석에 있다.
- `ik.*` — `zmq_addr`(5560), 타임아웃·재시도·배치 스케일, `world_obstacles: [table]`(box_rear는 물리가 검증).
- `stream.*` — `zmq_bind`(5561, PUB=+1), `frame_timeout_s`, `fps`(트래커 optimization_dt 산출용).
- `lerobot.columns.*` — parquet 컬럼 매핑.
- `tier0.* / tier1.* / tier2.*` — 각 Tier 임계값(§6 표).
- `report.*` — `out_dir`, `video_dir`(log), `skip_later_tiers_on_fail`, `export_trajectory`·`export_dir`.

**커플링 주의**: `scene.lift_position`(sim)과 cuRobo `lock_joints.lift_joint`(IK)는 **반드시 같은 값**이어야
sim-IK가 정합한다(scene.py:25–28 `_locked_joints`, default.yaml 주석). front 자세는 config·cuRobo yml 양쪽을
함께 −0.41로 바꾸고 서버를 `--robot-yml curobo_cfg/rcv_worker_front.yml`로 띄운다.

---

## 부록: 오케스트레이션 요약 (프레임 → 판정)

`verify_dataset._run`(verify_dataset.py:37–165)의 에피소드 루프:
1. `Tier0.check(frames)` → DATA_GLITCH 여부.
2. `cli.reset()` → `cli.solve_batch(frames)` → `Tier1.check(iks, ts)`.
3. `reset_scene` + `rc.reset` → 프레임 루프 `rc.step_frame(fr, ik)`로 snaps 수집 → `rc.settle` → `Tier2.check(snaps)`.
4. `aggregate` → `writer.write_episode(verdict, timeseries)`.
5. PASS이고 export 켜져 있으면 `export_episode`.

**에러 격리**(스펙 §10): `IKTimeoutError`(서버 응답불능)는 배치를 중단하고 기존 리포트를 보존
(`SystemExit(2)`). `IKServerError` 및 그 밖의 예외는 에피소드 단위로 흡수되어 `SIM_UNSTABLE`로 기록되고
다음 에피소드를 계속한다. `--resume`은 이미 리포트가 있는 에피소드를 건너뛴다.
