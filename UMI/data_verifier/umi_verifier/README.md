# umi_verifier

UMI(Universal Manipulation Interface) 스타일 양팔 조작 궤적(합성 / LeRobot 데이터셋 / 실시간 zmq
스트림)을 cuRobo IK + Isaac Sim 물리 재생으로 3-Tier 검증해 PASS/FAIL 과 실패 코드를 JSON 리포트로
남기는 도구다. 로봇: `rcv_worker`(양팔 14-DOF + lift + head, gripper는 구 콜라이더 2점).

> 입력 프레임부터 IK·3-Tier·물리 재생·리포트·실기 재생까지 파이프라인 전체 동작 설명은
> [`PIPELINE.md`](PIPELINE.md) 참조.

## 설치

두 개의 독립된 파이썬 환경이 필요하다 (Isaac Sim 번들 파이썬 / cuRobo 전용 venv).

```bash
~/isaacsim/python.sh -m pip install -e ".[dev]"                       # umi_verifier + pytest
uv pip install --python ~/workspace/curobo/.venv/bin/python -e .      # cuRobo venv엔 pip 자체가 없음(uv 필수)
```

## 다른 머신에 배포 / 실행

경로는 전부 **repo 루트 기준으로 자동 해소**되므로(하드코딩 절대경로 없음) clone 위치와 무관하게 동작한다.
로봇 asset(`assets/rcv_worker/`, ~40MB URDF+mesh+USD)은 repo에 포함돼 함께 배포된다.

**전제조건**: NVIDIA GPU + 드라이버, Isaac Sim 6.0(Kit 110, `python.sh` 제공), Python 3.10+.
Isaac Sim은 대용량 비공개 바이너리라 repo에 못 넣는다 — [developer.nvidia.com/isaac-sim](https://developer.nvidia.com/isaac-sim)에서 별도 설치.

**셋업 (한 번)**:

```bash
# 1) repo clone (assets 포함). 서브모듈로 cuRobo를 넣었다면:
git clone --recurse-submodules <이 repo>            # 또는 clone 후 git submodule update --init

# 2) cuRobo 환경(핀 커밋 + venv + torch + umi_verifier editable). 수 분 소요.
cd data_verifier/umi_verifier
./setup_curobo.sh                                   # NVlabs/curobo @ 8726021, cu12x

# 3) 머신별 파이썬 경로를 .env 에 기입
cp .env.example .env        # ISAAC_PY / CUROBO_PY 를 실제 경로로 수정
```

**경로 해소**: config의 `robot_usd`/`robot_urdf`(상대경로)와 curobo_cfg의 `{{REPO_ROOT}}` 플레이스홀더는
런타임에 repo 루트로 해소된다. 루트는 패키지 위치에서 자동 추정하며, asset을 다른 곳에 뒀다면 `RCV_ROOT` env로 override.

**cuRobo 서브모듈로 넣기** (선택 — 소스 커밋 고정용):

```bash
git submodule add https://github.com/NVlabs/curobo third_party/curobo
git -C third_party/curobo checkout 8726021
CUROBO_DIR=$PWD/third_party/curobo ./setup_curobo.sh   # 그 소스로 venv 구성
```

**실행**: 다운로드→변환→IK→재생/녹화 전 과정은 `./run_pipeline.sh` 하나로 (파라미터는 [run_pipeline.sh](run_pipeline.sh) 상단 또는 env). 개별 단계는 아래 "사용법" 참조.

## 아키텍처

3개 프로세스가 zmq로 통신한다: ① **cuRobo IK 서버**(`umi_verifier.ik.curobo_server`, cuRobo venv,
REQ/REP)는 양팔 EE pose를 14-DOF 관절해로 풀고 자기/월드(테이블) 충돌을 판정한다. ② **검증 프로세스**
(`verify_dataset` 배치 또는 `verify_stream` 온라인, Isaac python)는 소스에서 궤적을 읽어 IK를 요청하고
Isaac 물리로 재생하며 3-Tier를 순차 실행한다. ③ **데이터 소스**(합성 궤적 / LeRobot parquet 데이터셋 /
zmq 스트림 송신자)가 프레임을 공급한다. 검증은 **3-Tier**로 구성된다: **Tier0**(궤적 자체의 sanity —
NaN/지터/속도/작업공간/파지구간 급변, 물리·IK 불필요), **Tier1**(cuRobo IK 도달성·충돌·관절속도, 커맨드
궤적만으로 판정), **Tier2**(Isaac 물리로 IK 해를 실제 재생 — 그리퍼 패드가 박스를 압착·마찰로 들어올려
옮기고 내려놓는 전 과정을 접촉 매트릭스/추종오차로 판정). 세 Tier가 원인을 분리해 표시하므로 실패
에피소드의 실패 원인(데이터/IK/물리) 계층을 바로 알 수 있다.

## 사용법

### 1) cuRobo IK 서버 기동

```bash
~/workspace/curobo/.venv/bin/python -m umi_verifier.ik.curobo_server --addr tcp://127.0.0.1:5590
```

Isaac python 아래서 서브프로세스로 띄울 때는 `PYTHONPATH`/`PYTHONHOME`을 상속하면 3.11 venv가
3.12 site 모듈을 잘못 로드해 죽는다 — 환경에서 두 변수를 제거하고 실행한다
(패턴: `tests_integration/test_end_to_end.py`의 `curobo_server` fixture).

### 2) verify_dataset — 배치 검증(+영상 녹화)

아래는 본 저장소에서 실제로 실행해 확인한 커맨드다(합성 궤적 `success`, `--record`로
`episodes/success.mp4` 생성, IK 서버 주소만 오버라이드한 임시 config 사용):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/isaacsim/python.sh -m umi_verifier.cli.verify_dataset \
    --synthetic success,too_wide,drop --headless --record \
    --out <out_dir> --config <config.yaml>   # config.yaml: default.yaml 복사 + ik.zmq_addr만 오버라이드
```

- `--synthetic success,too_wide,drop`: 데이터셋 없이 통합 게이트용 합성 궤적 3종 사용(각각 정답
  PASS / GRASP_FAIL / DROP). 실제 데이터셋은 `--dataset <lerobot_root>`.
- `--record`: 고정 부감 카메라(부감 위치 `(1.8,1.2,1.6)` → 응시점 `(0.75,0,0.8)`)로 RGB를 캡처해
  `{episode_id}.mp4`를 만든다(`umi_verifier/sim/recorder.py`). 물리에는 영향을 주지 않는다
  (아래 "레코더 동작 방식" 참조) — 검증 판정은 `--record` 유무와 무관하게 동일해야 한다.
- `--tiers 0,1,2`(기본) / `--resume`(이미 리포트 있는 에피소드 건너뛰기)도 지원.
- 결과: `<out_dir>/summary.json` + `<out_dir>/episodes/{id}.json`.
- 영상은 `--out`이 아니라 **log 폴더**에 모인다: `report.video_dir`(기본 `log`, 상대경로는 패키지
  루트 기준) 아래 실행별 타임스탬프 폴더 `log/<YYYYmmdd-HHMMSS>/episodes/{id}.mp4`. 실행 CWD·
  `--out`과 무관하게 한곳에 쌓이고, 연속 실행이 서로 덮어쓰지 않는다. 키를 지우면 종전대로
  `<out_dir>/episodes/`에 저장된다.

### 3) verify_stream — 온라인(스트리밍) 검증

프레임이 zmq로 실시간 도착할 때 즉시 IK+재생하고, 에피소드 종료 시 판정을 PUB 소켓
(`stream.zmq_bind` 포트+1)으로도 발행한다:

```bash
~/isaacsim/python.sh -m umi_verifier.cli.verify_stream --headless --config <config.yaml> --out <out_dir> [--once]
```

`--once`는 에피소드 1개 처리 후 종료(테스트/스모크용). 송신측 프로토콜과 loopback 예시는
`tests_integration/test_stream_loopback.py` 참조.

### 레코더 동작 방식(참고)

`EpisodeRecorder.capture()`는 물리 서브스텝(120Hz)이 아니라 **소스 궤적 프레임당 1회** 호출된다
(`cli/verify_dataset.py`의 실제 배선 확인 결과 — 합성/LeRobot 모두 통상 30Hz). 렌더는 물리를
진행시키는 `world.step()` 대신 `World.instance().render()`를 쓰는데, 이는 Isaac의
`SimulationContext.render()` 구현이 `app.update()` 동안 `/app/player/playSimulations`를 잠깐 꺼서
물리 스텝 없이 1프레임만 렌더하기 때문이다 — 그래서 `--record`가 판정(Tier2 물리 지표)을 바꾸지 않는다.
헤드리스 Isaac Sim은 기본 조명이 없어 레코더가 자체적으로 DomeLight+DistantLight를 추가한다.

## config 주요 키

`config/default.yaml` 기준. 값 자체의 튜닝 근거는 파일 내 주석 참조(특히 `physics.*`는 방대한 실측
근거가 있다 — PD saturation, 도/라디안 단위 변환, 순응 접촉 등).

| 섹션 | 키 | 의미 |
|---|---|---|
| scene | `lift_position` | lift 관절 잠금값. **cuRobo 서버의 lock 값과 반드시 일치**(sim-IK 정합) |
| scene | `table.center` / `dims` | 테이블 중심 좌표 / [x,y,z] 스케일(USD 큐브) |
| scene | `box.dims` / `mass` | 박스 [x,y,z] 치수 / 질량(kg) |
| scene | `box.front_center` / `rear_center` | 파지 대상 박스(front) / 안착 목표 받침(rear) 초기 위치 |
| scene | `box_rear_fixed` | rear를 고정(FixedCuboid)할지. true면 오른팔의 table-only IK 월드모델이 만드는 관통이 무해해짐 |
| scene | `kinematic_replay` | **기본 false**(물리 재생). true는 팔을 IK 해로 직접 세팅 + 박스를 손 중점에 kinematic 운반하는 진단 전용 opt-in |
| scene | `grasp_engage_dist` / `grasp_release_dist` | (kinematic 모드 전용) 파지 물기/놓기 히스테리시스 거리 |
| scene | `friction.pad_box` / `box_table` | 패드-박스 / 박스-테이블 마찰계수 |
| physics | `dt` | 물리 스텝(기본 1/120s) |
| physics | `drive_stiffness` / `drive_damping` | 팔 관절 PD 게인(rad당; USD angular drive는 도당이라 내부 변환됨) |
| physics | `max_joint_effort` | 관절 drive maxForce 상향값. URDF 기본 1000N·m 캡이 saturation을 유발해 인위적으로 올림 |
| physics | `solver_position_iterations` / `_velocity_iterations` | articulation solver 반복수(다관절 결합 잔차 제거) |
| physics | `disable_robot_gravity` | 로봇 링크 중력만 끔(박스는 유지) — 팔 추종만 검증 대상 |
| physics | `pad_compliant_stiffness` / `_damping` | 그리퍼 패드 순응 접촉(스프링-댐퍼) 강성/감쇠 |
| physics | `robot_collision_pads_only` | 로봇 콜라이더를 그리퍼 패드 서브트리로 한정(팔 링크 유령 접촉 제거) |
| tier0 | `max_ee_speed` / `max_ee_accel` | 손끝 속도(m/s) / 가속도(m/s²) 상한 |
| tier0 | `workspace_radius` | 베이스 원점 기준 거친 작업공간 게이트(정밀 도달성은 Tier1 담당) |
| tier0 | `grasp_enter_dist` / `grasp_dist_jump` | 파지구간 진입 판정 거리 / 그 구간 내 프레임당 거리 급변 한계 |
| tier0 | `dt_jitter_ratio` | `|dt-median|/median` 허용비 |
| tier1 | `max_pos_err` / `max_rot_err` | IK 해의 위치(m)/자세(rad) 잔차 허용치 |
| tier1 | `max_joint_vel` | 연속 프레임 간 관절속도 상한(rad/s) |
| tier2 | `lift_clearance` | GRASP 판정에 필요한 최소 리프트 높이(테이블 상판+박스 반높이 위) |
| tier2 | `track_pos_tol` / `track_sustain_s` | 명령-실측 TCP 오차 허용치 / 이를 초과 지속시 발산으로 보는 시간 |
| tier2 | `place_xy_tol` / `place_tilt_tol_rad` / `place_z_tol` / `place_max_speed` | 안착 판정 기준(수평 오프셋/기울기/높이오차/속도) |
| tier2 | `drop_z_margin` | 접촉 상실 후 이 폭 이상 하강하면 DROP으로 판정 |
| tier2 | `settle_time_s` | 궤적 종료 후 안정화 대기 시간 |

## 실패 코드 10종

| 코드 | Tier | 의미 |
|---|---|---|
| `DATA_GLITCH` | 0 | 궤적 자체 이상: NaN pose, 비단조 타임스탬프/dt 지터, 손끝 속도·가속 초과, 작업공간 이탈, 테이블 관통, 파지구간 내 거리 급변 |
| `REACH_FAIL` | 1 | cuRobo IK 도달 실패, 또는 도달했지만 위치/자세 잔차가 허용치 초과 |
| `SELF_COLLISION` | 1 | IK 해가 로봇 자기충돌 상태 |
| `WORLD_COLLISION` | 1 | IK 해가 월드 모델(테이블)과 충돌 |
| `JOINT_LIMIT` | 1 | 연속 프레임 간 관절속도가 상한 초과 |
| `GRASP_FAIL` | 2 | 양쪽 패드가 박스에 동시 접촉한 채 목표 높이까지 들어올리는 데 실패(파지 불성립) |
| `DROP` | 2 | 파지 후 접촉을 잃고 목표높이 미달 상태에서 박스가 낙하 |
| `PLACE_MISS` | 2 | 최종 안착 위치/기울기/높이/속도 중 하나가 허용치 밖(GRASP_FAIL/DROP이 아닐 때만 판정) |
| `TRACKING_DIVERGE` | 2 | 명령-실측 TCP 위치오차가 `track_sustain_s` 이상 허용치 초과 지속 |
| `SIM_UNSTABLE` | 2 (또는 -1) | 물리 스냅샷에 NaN 발생, 스냅샷 전무, 또는 에피소드 처리 중 예외(에피소드 단위 격리) |

## 테스트

세 종류가 있고 실행 환경(파이썬)이 각기 다르다. Isaac python으로 pytest를 돌릴 때는 항상
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`을 앞에 붙인다(Isaac Sim이 번들하는 ROS 관련 확장이 pytest
플러그인을 자동 로드하면서 충돌하기 때문).

```bash
# 1) 유닛 테스트 (물리/네트워크 불필요, 46개, 수 초)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/isaacsim/python.sh -m pytest tests/ -q

# 2) curobo_live 마커 — cuRobo venv에서, 실 GPU IK 서버로 검증
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/workspace/curobo/.venv/bin/python -m pytest tests_integration/test_curobo_server.py -v

# 3) isaac 마커 — Isaac python, 물리 재생 포함 통합 게이트(cuRobo 서버는 fixture가 직접 기동)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/isaacsim/python.sh -m pytest tests_integration/test_end_to_end.py -v -s
```

**fastShutdown 주의**: Kit110은 `app.close()`에서 `--/app/fastShutdown=True`로 하드종료하기 때문에
서브프로세스 종료코드가 항상 0으로 덮이고, 아직 플러시되지 않은 stdout(특히 예외 트레이스백)이
그대로 유실될 수 있다. 그래서 (a) 통합 테스트의 판정은 종료코드가 아니라 CLI가 **파일로 남긴
리포트**(`summary.json`/`episodes/*.json`)로 해야 하고, (b) CLI를 직접 실행해 로그를 관찰할 때는
`PYTHONUNBUFFERED=1`을 주고 stdout을 파일로 흘려야 한다. 아울러 IK 서버를 별도 쉘/세션에서 띄울 때
그 세션이 먼저 종료되면 서버 프로세스도 같이 죽는 경우가 있어(job control), 서버는 CLI 실행과
**독립적으로 지속되는 세션**에서 띄워야 한다 — 안 그러면 `cli.ping_or_raise()`의 재시도가 전부
타임아웃될 때까지(설정에 따라 수 분) 조용히 멈춘 것처럼 보인다.

## 알려진 제약

- **`kinematic_replay`는 진단 전용 opt-in 플래그**(기본 `false`). 물리 압착(grasp)이 스펙의 핵심
  검증 대상이므로 기본 경로는 항상 물리 재생이다. `true`로 켜면 팔 관절을 IK 해로 직접 세팅하고
  박스를 손 중점에 kinematic으로 얹어 운반한다 — 물리 회귀(PD saturation, 접촉 비결정성 등)를
  격리해서 디버깅할 때만 켠다. 이 모드에서는 Tier2 결과가 물리적 파지를 증명하지 않는다.
- **arm ↔ box_rear 사각지대**: Tier1의 IK 월드모델은 `ik.world_obstacles: [table]`만 장애물로
  보므로 오른팔 궤적이 고정된 `box_rear`를 합법적으로 관통할 수 있고, Tier2 물리는
  `physics.robot_collision_pads_only`로 로봇 콜라이더를 그리퍼 패드에 한정해 팔 링크가 `box_rear`와
  충돌하지 않도록 걸러낸다. 즉 **두 Tier 모두 팔이 안착 박스를 스치거나 관통하는지 검증하지 않는다**
  (문서화된 blind spot).
- **`rcv_worker` 에셋 자체 결함(업스트림 수정 권고)**: 이 저장소는 아래를 전부 config/scene.py에서
  우회했지만, 같은 자산을 쓰는 다른 프로젝트에도 영향을 주므로 자산 쪽 수정이 근본 해법이다.
  - USD angular drive의 stiffness/damping 단위가 '도(deg)당 토크'인데 관절 설계는 rad당을 가정 —
    변환 없이 그대로 authoring하면 유효 게인이 약 57.3배가 되어 조기 saturation.
  - 관절 drive stiffness가 기본 0(damping-only)으로 authoring되어 있어 위치 추종 자체가 안 붙음.
  - `left_tcp`/`right_tcp` 강체에 질량이 지정돼 있지 않아 PhysX가 ~4g를 유도(54kg 베이스와 극단
    질량비 → 유령 내력).
  - `head_link*` ↔ `base_link` 상시 interpenetration.
  - `lift_joint`의 joint limit 하한이 이 검증기가 쓰는 잠금 셋포인트(-0.5)와 정확히 같아서 리밋
    제약이 상시 활성.

## 스펙 / 플랜

- 스펙: [`../docs/superpowers/specs/2026-07-09-umi-data-verification-design.md`](../docs/superpowers/specs/2026-07-09-umi-data-verification-design.md)
- 구현 플랜(Task 1–15): [`../docs/superpowers/plans/2026-07-09-umi-verifier-implementation.md`](../docs/superpowers/plans/2026-07-09-umi-verifier-implementation.md)
- 작업 진행 로그(튜닝 근거·이슈 추적): [`../../.superpowers/sdd/progress.md`](../../.superpowers/sdd/progress.md)
