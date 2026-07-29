# UMI Rollout 런북 (umi_test_v0 → 실기 재생 → LeRobot v3.0)

UMI 데이터셋(EE 궤적)을 cuRobo IK 로 관절 궤적(traj)으로 변환하고, 실기에서 에피소드 단위로
재생하면서 15Hz 로 카메라 5대 + 관절을 기록한 뒤, LeRobot v3.0 데이터셋으로 팩/push 하는 절차.

- 스펙: `data_verifier/docs/superpowers/specs/2026-07-28-umi-rollout-recorder-design.md`
- 플랜: `data_verifier/docs/superpowers/plans/2026-07-28-umi-rollout-recorder.md`
- 검증 범위: **§1 변환·dry-run 은 실데이터(umi_test_v0)로, §3 리허설·§5 팩은 mock 하드웨어로**
  실제 실행 검증됨. **§4 실기 재생만 미검증** — 아직 로봇에서 돌린 적이 없다(§0-4 참조).

---

## 0. 전제

### 0-1. 경로 변수 (이후 모든 블록에서 사용)

```bash
export PH=/home/rcv/workspace/Project_Humanoid
export UV=$PH/data_verifier/umi_verifier
export RWR=$PH/data_verifier/rcv_worker_replay
export VLR=$PH/vr_lerobot_recorder
```

### 0-2. 파이썬 환경 3종 (섞어 쓰지 말 것)

| 용도 | 인터프리터 |
|---|---|
| 데이터셋 변환 / traj 생성 | `~/isaacsim/python.sh` (`PYTHONPATH=$UV` 필요) |
| cuRobo IK 서버 | `~/workspace/curobo/.venv/bin/python` (`PYTHONPATH=$UV` 필요) |
| rollout_recorder (ROS2) | 시스템 `python3` (ROS Humble, py3.10) |
| 팩/push (lerobot 0.6.0) | `$VLR/.venv/bin/python` (py3.12, **`env -u PYTHONPATH`** 로 실행) |

### 0-3. rollout_recorder 실행 형태

검증된 형태는 패키지 디렉토리에서의 모듈 실행이다:

```bash
cd $RWR && python3 -m rcv_worker_replay.rollout_recorder ...
```

`ros2 run rcv_worker_replay rollout_recorder` 는 **현재 워크스페이스에서 동작하지 않는다** —
`ros2 pkg executables rcv_worker_replay` 가 `replay_episode` 하나만 반환한다(설치본이
`rollout_recorder` 엔트리포인트 추가 이전 시점). `ros2 run` 형태를 쓰려면 먼저 재빌드:

```bash
cd ~/ros2_ws && source /opt/ros/humble/setup.bash \
  && colcon build --packages-select rcv_worker_replay --symlink-install
```

### 0-4. ⚠ 실기 재생 차단 항목 — RMW 정합 (미해결)

로봇 PC 는 **ROS2 Jazzy + rmw_zenoh** 로 이행 예정이다. rollout_recorder 는 표준 rclpy API 만
쓰므로 Jazzy 자체는 문제없을 것으로 보이나, **RMW 는 통신 양쪽이 일치해야 한다**. 아래 둘 중
하나를 확정하기 전까지 §4 실기 rollout 은 실행 불가:

- **배치 ①** rollout_recorder 를 로봇 PC(Jazzy) 에서 직접 실행 — 패키지·venv 를 로봇 PC 로 옮겨야 함.
- **배치 ②** dev 호스트(Humble) 에 `rmw_zenoh_cpp` 설치 + `export RMW_IMPLEMENTATION=rmw_zenoh_cpp`
  + zenoh 라우터 구동. 양쪽 호스트 모두 동일 RMW 로 맞춰야 한다.

§1 변환(§1-3 dry-run 포함)과 §2 cameras.yaml 작성은 ROS 로봇 없이 돌아가므로 이 결정과 무관하게
지금 진행 가능하다.

---

## 1. 변환 (오프라인, 1회) — HF 데이터셋 → traj

### 1-1. 다운로드 + packed 변환

```bash
cd $UV
~/isaacsim/python.sh -c "
from huggingface_hub import snapshot_download
p = snapshot_download('kimyg119/umi_test_v0', repo_type='dataset',
    local_dir='log/datasets/umi_test_v0_src',
    allow_patterns=['data/*','meta/*'])
print('SNAPSHOT', p)"
~/isaacsim/python.sh -m umi_verifier.cli.convert_v3_packed_head \
    log/datasets/umi_test_v0_src log/datasets/umi_test_v0
```

- `allow_patterns=['data/*','meta/*']` — **videos 는 받지 않는다**(변환에 불필요, 4.3MB / 5파일이면 충분).
- umi_test_v0 스펙: `codebase_version v3.0`, **fps 15, 46 에피소드, 14906 프레임**, task 1종.
- 결과: 46/46 에피소드 → `log/datasets/umi_test_v0/data/chunk-000/episode_0000NN.parquet`, NaN 0.

### 1-2. cuRobo 서버 + traj 변환 — **`--config config/umi_15hz.yaml` 필수**

> **왜 필수인가:** `default.yaml` 은 `stream.fps: 30` 이라 cuRobo 트래커가
> `optimization_dt = 1/30` 으로 동작하는데, 이 데이터는 15fps 라 dt 가 절반으로 잡히면서
> IK 해가 브랜치를 갈아타는 불연속(1스텝 ~π rad 점프)이 대량 발생한다.
> **dry-run 통과 2/46 → 41/46 으로 뒤집힌다.** 서버와 `convert_to_traj` **양쪽 모두**에 줄 것.

터미널 A — cuRobo 서버 (fresh 인스턴스 권장, `listening on tcp://127.0.0.1:5560` 대기, < 5s):

```bash
pkill -f curobo_server; sleep 2
cd $UV && PYTHONPATH=$UV ~/workspace/curobo/.venv/bin/python -m umi_verifier.ik.curobo_server \
    --config config/umi_15hz.yaml
```

터미널 B — traj 변환 (46 에피소드 약 60s):

```bash
cd $UV && PYTHONPATH=$UV ~/isaacsim/python.sh -m umi_verifier.cli.convert_to_traj \
    --dataset log/datasets/umi_test_v0 --out log/rollout_0728/traj_15hz \
    --config config/umi_15hz.yaml
```

끝나면 서버 종료: `pkill -f curobo_server` (확인: `pgrep -af curobo_server` 빈 출력).

**결과 현황 (검증됨):** 46/46 에피소드, IK success **14906/14906 = 100%**,
출력 `$UV/log/rollout_0728/traj_15hz/episode_0000NN.traj.json` 46개.

### 1-3. dry-run preflight (ROS 불필요)

```bash
cd $RWR && python3 -m rcv_worker_replay.rollout_recorder \
    --traj-dir $UV/log/rollout_0728/traj_15hz \
    --out /tmp/rollout_dryrun --cameras test/integration/mock_cameras.yaml \
    --source-dataset kimyg119/umi_test_v0 --repo-id kimyg119/umi_rollout_v0 --dry-run
```

- rclpy 를 로드하지 않는 경로라 ROS/로봇 없이 돌고, `--out` 디렉토리도 만들지 않는다.
  `--cameras` 는 형식 검증만 하므로 이 단계에선 mock yaml 로 충분하다.
- 종료코드: 전부 ok → 0, 한 건이라도 FAIL → 2.

**현재 결과: 41 ok / 5 FAIL — `ep8, ep17, ep35, ep38, ep41` (전부 속도 한계 초과).**
로드 불가 / joint_names 불일치 / t 비단조 / 위치 한계 초과 = 0건.

### 1-4. 실기 대상 41개 확정 (FAIL 5건 제외)

실행 경로에서도 preflight 는 시작 시 전부 돌고, FAIL 에피소드는 재생하지 않고
`result=preflight_failed` 로 마킹한 뒤 사람 확인 프롬프트(`확인 후 Enter → 다음 에피소드`)를 띄운다.
run 전체가 죽지는 않지만 5번 끼어들므로 **미리 빼두는 편이 낫다.**

방법 A — traj 파일 제거 (권장, 간단):

```bash
cp -r $UV/log/rollout_0728/traj_15hz $UV/log/rollout_0728/traj_15hz_ok
cd $UV/log/rollout_0728/traj_15hz_ok
rm -f episode_000008.traj.json episode_000017.traj.json episode_000035.traj.json \
      episode_000038.traj.json episode_000041.traj.json
ls *.traj.json | wc -l          # 41 이어야 함
```

방법 B — `--episodes` 필터 (쉼표 구분, **공백 금지**. eid = 파일명에서 `.traj.json` 제거한 값):

```bash
EPS=$(ls $UV/log/rollout_0728/traj_15hz/*.traj.json | xargs -n1 basename \
      | sed 's/\.traj\.json$//' \
      | grep -Ev 'episode_0000(08|17|35|38|41)$' | paste -sd,)
echo "$EPS"                      # 41개 확인
```

> **`--time-scale` 로는 구제되지 않는다.** preflight 조건이 `원본속도 ≤ 2.5 × time_scale` 이므로
> 통과에 필요한 배율은 `max|qd| / 2.5` 다. **위 잔존 FAIL 5건 기준 중앙값 23.5배**
> (최소 14.7 = ep17 36.79 rad/s, 최대 33.1 = ep41 82.71 rad/s). 20초 에피소드를 8분 가까이
> 재생하는 셈이고, 15Hz 카메라 기록이 시간축으로 왜곡된 데이터셋이 만들어진다.
> (참고: §1-2 config 를 빠뜨린 `default.yaml` 변환의 FAIL 44건 기준은 중앙값 20.8 / 최대 37.4 —
> 어느 쪽이든 실사용 불가다.) 감속으로 우회하지 말 것.

### 1-5. ⚠ 품질 주의 — IK 위치오차에는 게이트가 없다

`traj_15hz` 에서도 **25/46 에피소드가 순간 `ik_pos_err > 5mm`(최악 40.9mm)** 이다
(p95 는 전 에피소드 0.0mm — 급구간에서의 순간 지연이며 정상상태 오차는 아님).
파지 성패에 직결될 수 있으므로 **첫 실기 에피소드는 `--time-scale 2.0` 으로 재생하며 육안 확인**할 것(§4-2).

---

## 2. cameras.yaml 작성

### 2-1. 형식

```yaml
# {카메라이름}: {ROS2 sensor_msgs/Image 토픽}
head:            /zed/zed/rgb/image_rect_color
left_wrist_a:    /cam_left_a/image_raw
left_wrist_b:    /cam_left_b/image_raw
right_wrist_a:   /cam_right_a/image_raw
right_wrist_b:   /cam_right_b/image_raw
```

- 구성: **5대 = 양팔 각 2대 OpenCV + head ZED**. 전부 ROS2 이미지 토픽으로 들어온다.
- **왼쪽 이름이 그대로 최종 데이터셋의 `observation.images.<이름>` 키가 된다.** 한 번 정하면
  이후 팩된 데이터셋 전체가 이 이름을 쓰므로 처음에 확정할 것.
- 검증 규칙(`load_cameras_yaml`): 비어 있으면 안 되고, 값은 `/` 로 시작해야 하며, 토픽 중복 불가.
  위반 시 `[시작 검증 실패] cameras.yaml: ...` + 종료코드 2.
- 지원 인코딩: **`rgb8` / `bgr8` / `rgba8` / `bgra8`.** 그 외(`mono8`, `yuv422`, 압축 토픽 등)는
  프레임마다 경고만 뜨고 버려져 결국 카메라 미수신으로 판정된다.

### 2-2. 실기 토픽 이름 확정 절차 (**아직 미확정 — 위 값은 placeholder**)

로봇 PC 에서 카메라 bringup 을 띄운 뒤:

```bash
# 1) 이미지 토픽 목록
ros2 topic list | grep -i image

# 2) 실제 발행 여부 + Hz (각 후보에 대해)
ros2 topic hz /<후보토픽>

# 3) 인코딩 확인 — rgb8/bgr8/rgba8/bgra8 여야 한다
ros2 topic echo /<후보토픽> --field encoding --once
```

3개 다 확인된 5개 토픽으로 `cameras.yaml` 을 만든다. 예:

```bash
cat > $RWR/cameras_real.yaml <<'EOF'
head:            /확정한/head/토픽
left_wrist_a:    /확정한/left_a/토픽
left_wrist_b:    /확정한/left_b/토픽
right_wrist_a:   /확정한/right_a/토픽
right_wrist_b:   /확정한/right_b/토픽
EOF
```

---

## 3. 리허설 (mock 하드웨어) — 실기 전 1회

실기 없이 rollout → raw → 자동 팩 전체 경로를 확인한다.
**모든 ROS 프로세스에 `ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1` 필수** — 실기 로봇이 같은 LAN 에
domain 0 으로 떠 있으면 동일 이름의 컨트롤러/액션 서버로 명령이 새어나갈 수 있다.

사전 1회 빌드 (mock bringup 용):

```bash
mkdir -p ~/ros2_ws/src && ln -sfn $PH/ai_worker ~/ros2_ws/src/ai_worker
cd ~/ros2_ws && source /opt/ros/humble/setup.bash \
  && colcon build --packages-select ffw_description ffw_bringup --symlink-install
```

리허설 시퀀스 (Task 4 통합 테스트에서 그대로 검증됨):

```bash
ROS_ENV='source /opt/ros/humble/setup.bash && source /home/rcv/ros2_ws/install/setup.bash'

# --- A: mock 로봇 ---
nohup env ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 bash -c \
  "$ROS_ENV && exec ros2 launch $RWR/test/integration/mock_bringup.launch.py" \
  > /tmp/mock_bringup.log 2>&1 &

# --- B: mock 카메라 5대 (15Hz rgb8 64x64) ---
nohup env ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 bash -c \
  "$ROS_ENV && exec python3 $RWR/test/integration/mock_cameras.py" \
  > /tmp/mock_cameras.log 2>&1 &

# 컨트롤러 5개 활성 대기 (약 10s)
until [ "$(grep -c 'Configured and activated' /tmp/mock_bringup.log)" = 5 ]; do sleep 1; done

# --- C: 합성 traj 2개 ---
mkdir -p /tmp/rollout_traj
python3 $RWR/test/integration/make_synthetic_traj.py --out /tmp/rollout_traj/a.json
python3 - <<'EOF'
import json
from pathlib import Path
src = json.loads(Path("/tmp/rollout_traj/a.json").read_text())
for i in range(2):
    doc = dict(src, episode=f"episode_{i:06d}")
    Path(f"/tmp/rollout_traj/episode_{i:06d}.traj.json").write_text(json.dumps(doc))
Path("/tmp/rollout_traj/a.json").unlink()
EOF

# --- D: rollout (약 90s) ---
env ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 bash -c "
$ROS_ENV
cd $RWR
python3 -m rcv_worker_replay.rollout_recorder \
    --traj-dir /tmp/rollout_traj --out /tmp/rollout_run \
    --cameras test/integration/mock_cameras.yaml \
    --source-dataset kimyg119/umi_test_v0 --repo-id kimyg119/rollout_mock \
    --auto --no-push --tasks-json test/integration/mock_tasks.json"

# --- E: raw 검증 (2 = 기대 success 수) ---
python3 $RWR/test/integration/check_rollout_raw.py /tmp/rollout_run 2

# --- F: 팩 결과 검증 ---
$VLR/.venv/bin/python - <<'EOF'
import json
from pathlib import Path
from lerobot.datasets import LeRobotDataset
mani = json.loads(Path("/tmp/rollout_run/pack_manifest.json").read_text())
assert len(mani["episodes"]) == 2, mani
ds = LeRobotDataset("kimyg119/rollout_mock", root=Path(mani["root"]))
print("frames:", ds.num_frames, "features:", sorted(ds.meta.features))
print("[통합 팩 검증 통과]")
EOF

# --- 정리 (실패 시에도 반드시) ---
pkill -f ros2_control_node; pkill -f robot_state_publisher
pkill -f mock_cameras.py;   pkill -f mock_bringup.launch.py
pgrep -af 'ros2_control_node|robot_state_publisher|mock_cameras|mock_bringup'   # 빈 출력이어야 함
```

기대: rollout **exit 0**, `success` ×2, 에피소드당 150 tick(10s@15Hz), 카메라 5 × 150 jpg,
팩 300 frames / features 12종(카메라 5 + action + observation.state + 인덱스류).

> **`--auto` 는 mock 전용이다 — 실기에서는 절대 쓰지 말 것.** 모든 사람 확인 프롬프트를
> Enter 로 자동 통과시키므로 씬 리셋 없이 다음 에피소드가 시작된다.

---

## 4. 실기 rollout

> §0-4 RMW 결정이 끝난 뒤에만 진행. 로봇 PC 에서 stock bringup
> (`ffw_bg2_follower_ai.launch.py`) + 카메라 bringup 이 떠 있어야 한다.

### 4-1. 1단계 — 전 에피소드 dry-run (§1-3 과 동일, 실기 cameras.yaml 로)

```bash
cd $RWR && python3 -m rcv_worker_replay.rollout_recorder \
    --traj-dir $UV/log/rollout_0728/traj_15hz_ok \
    --out $HOME/rollout_runs/umi_v0 --cameras $RWR/cameras_real.yaml \
    --source-dataset kimyg119/umi_test_v0 --repo-id kimyg119/umi_rollout_v0 --dry-run
```

기대: 41개 전부 `[ok]`, 종료코드 0.

### 4-2. 2단계 — 첫 1 에피소드 시험 (감속 + push 없음)

```bash
cd $RWR && python3 -m rcv_worker_replay.rollout_recorder \
    --traj-dir $UV/log/rollout_0728/traj_15hz_ok \
    --out $HOME/rollout_runs/umi_trial --cameras $RWR/cameras_real.yaml \
    --source-dataset kimyg119/umi_test_v0 --repo-id kimyg119/umi_rollout_v0 \
    --episodes episode_000000 --time-scale 2.0 --no-push
```

- **`--time-scale 2.0` 으로 절반 속도 재생하며 육안 확인** — §1-5 의 IK 위치오차(최악 40.9mm)가
  실제 파지에 어떻게 나타나는지 여기서 본다.
- `--no-push` 로 허브 오염 없이 로컬 팩만 만든다.
- 에피소드가 이상하면 종료 프롬프트에서 `r`(재시도) 또는 `d`(폐기).

### 4-3. 3단계 — 본 수집

```bash
cd $RWR && python3 -m rcv_worker_replay.rollout_recorder \
    --traj-dir $UV/log/rollout_0728/traj_15hz_ok \
    --out $HOME/rollout_runs/umi_v0 --cameras $RWR/cameras_real.yaml \
    --source-dataset kimyg119/umi_test_v0 --repo-id kimyg119/umi_rollout_v0
```

에피소드 루프: `setup(lift→head→arm_l→arm_r)` → 시작 프롬프트 → 양팔 JTC 재생 ∥ 15Hz 기록 →
결과 출력 → 종료 프롬프트 → 다음. 마지막에 자동 팩 + push(기본 on).

**씬 리셋 → Enter** 가 기본 리듬이다. 세션 중단이 필요하면 `q`(raw 보존됨) 후 §6-4 resume.

### 4-4. 플래그 표 (`rollout_recorder`)

| 플래그 | 기본 | 의미 |
|---|---|---|
| `--traj-dir` | (필수) | `*.traj.json` 디렉토리. eid = 파일명 − `.traj.json` |
| `--out` | (필수) | raw run 디렉토리 (`run_meta.json` + `<eid>/`) |
| `--cameras` | (필수) | cameras.yaml 경로 |
| `--source-dataset` | (필수) | task 소스. HF repo_id 또는 로컬 dataset root |
| `--repo-id` | (필수) | 출력 데이터셋 `user/name` |
| `--time-scale` | 1.0 | 재생 배속(>1 = 감속). preflight 상한도 `2.5 × time_scale` 로 같이 완화됨 |
| `--episodes` | 전부 | 쉼표구분 eid 필터 (공백 금지) |
| `--resume` | off | `--out` 에 `result=success` 로 남은 에피소드는 건너뜀 |
| `--dry-run` | off | preflight 만 수행하고 종료(ROS 미사용, `--out` 미생성) |
| `--auto` | off | 프롬프트 전부 자동 진행 — **mock 전용, 실기 금지** |
| `--no-pack` | off | 세션 끝 자동 팩 생략 (raw 만 남김) |
| `--no-push` | off | 팩은 하되 허브 push 생략 |
| `--pack-python` | 자동탐색 | lerobot venv 파이썬. 미발견 시 시작 검증 실패(코드 2) |
| `--tasks-json` | 없음 | `{"0": "task", ...}` 를 팩에 그대로 전달 (테스트/오버라이드) |
| `--path-tolerance` | 0.35 | JTC path tolerance (rad) |
| `--goal-tolerance` | 0.05 | JTC goal tolerance (rad) |
| `--setup-duration` | 5.0 | setup quintic 구간 길이 (s) |

### 4-5. 프롬프트 키

| 시점 | 프롬프트 | 키 |
|---|---|---|
| 에피소드 시작 | `씬 리셋 확인 — 시작? [Enter=진행/s=스킵/q=종료]` | `Enter` 진행 / `s` 스킵 / `q` 세션 종료 |
| 에피소드 종료 | `[Enter=다음/r=재시도/d=폐기/q=종료]` | `Enter` 다음 / `r` 재시도(raw 삭제 후 재실행) / `d` 폐기(`result=discarded` 마킹) / `q` 종료 |
| preflight FAIL | `확인 후 Enter → 다음 에피소드` | `Enter` |

`q` 로 종료해도 **지금까지의 raw 는 보존**되고, 자동 팩은 그대로 시도된다.

### 4-6. 종료코드

| 코드 | 의미 |
|---|---|
| 0 | 정상 (자동 팩까지 성공) |
| 2 | 시작 검증 실패 (cameras.yaml / repo-id 형식 / pack-python 미발견 / joint_states·액션서버·카메라 미수신 / 대상 에피소드 0개) **또는** dry-run 에 FAIL 존재 |
| 3 | 예기치 못한 실행 오류 (goal 전체 cancel 수행) |
| 4 | 사용자 중단 (`q` 또는 Ctrl-C) — 팩은 수행됨 |
| 5 | 자동 팩 실패 |

4 와 5 가 겹치면 **4 가 우선**한다(사용자 중단이 더 중요한 신호).

---

## 5. 팩 / 재팩 / push

### 5-1. 자동 팩 동작

세션이 끝나면 rollout_recorder 가 lerobot venv 파이썬으로 서브프로세스를 띄운다:

```
[auto-pack] $VLR/.venv/bin/python -m vr_lerobot_recorder.pack_rollout --run-dir <out> --push
```

- `result != success` 인 에피소드(`preflight_failed` / `setup_failed` / `aborted` /
  `watchdog_cancel` / `discarded` / `error`)는 **meta.json 의 result 마킹으로 팩에서 자동 제외**된다.
- **success 가 0개면 자동 팩 자체를 생략**하고 raw 만 남긴다(`[자동 팩 생략]`).
- `--no-pack` 이면 팩 단계를 통째로 건너뛴다.

### 5-2. 수동 팩 / 재팩

```bash
cd $VLR && env -u PYTHONPATH .venv/bin/python -m vr_lerobot_recorder.pack_rollout \
    --run-dir $HOME/rollout_runs/umi_v0 --push
```

| 플래그 | 기본 | 의미 |
|---|---|---|
| `--run-dir` | (필수) | raw run 디렉토리 |
| `--repo-id` | `run_meta.json` 값 | 출력 데이터셋 이름 |
| `--source` | `run_meta.json` 값 | task 소스 dataset root/repo_id |
| `--root` | `~/.cache/huggingface/lerobot/<repo_id>` | 로컬 데이터셋 저장 경로 |
| `--push` | off | 허브 push |
| `--tasks-json` | 없음 | `{"0": "task", ...}` 직접 지정 (테스트/오버라이드) |

종료코드: 0 = 에피소드 1개 이상 팩됨, 2 = 팩된 에피소드 0개, 1 = 팩 실패(예외).

### 5-3. 재팩 동작 — 기존 출력은 절대 지우지 않는다

같은 repo-id 의 로컬 출력이 이미 있으면 **자동으로 `<root>-repack-N`(N=2,3,…) 새 디렉토리를 쓴다.**
기존 출력은 삭제·수정되지 않는다. 로그에 다음이 찍힌다:

```
[pack] 기존 출력 존재 → 새 디렉토리 사용: /home/rcv/.cache/huggingface/lerobot/kimyg119/umi_rollout_v0-repack-2
```

**실제로 쓰인 root 는 `<run-dir>/pack_manifest.json` 의 `"root"` 필드에 기록된다** — 팩 결과를
읽을 때는 경로를 추측하지 말고 이 값을 쓸 것:

```bash
python3 -c "import json;print(json.load(open('$HOME/rollout_runs/umi_v0/pack_manifest.json'))['root'])"
```

`--push` 는 항상 **같은 `repo_id`** 로 간다. 따라서 재팩 후 push 하면 허브에는 최신 팩이 반영된다
(로컬 디렉토리만 갈라지고 허브 쪽은 갈라지지 않는다). 로컬 repack 디렉토리는 계속 누적되므로
필요 없어지면 직접 정리한다.

### 5-4. `pack_manifest.json`

```json
{"repo_id": "...", "root": "실제 저장 경로",
 "episodes": [{"episode_index": 0, "source_eid": "episode_000000", "task": "..."}],
 "rejected":  [{"source_eid": "...", "reason": "..."}]}
```

- `episodes` = 팩에 들어간 것, `rejected` = success 였지만 팩 단계에서 거부된 것
  (task 미해석 / tick 0개 / `q_meas` 에 None / jpg 누락 등).
- **`rejected` 가 비어 있지 않아도 종료코드는 0 이다**(에피소드가 1개라도 있으면). 팩 후에는
  반드시 이 파일의 `rejected` 를 눈으로 확인할 것.
- `--push` 로 push 하면 이 매핑(`episode_index` ↔ `source_eid` ↔ task)이 표 형태로 허브
  데이터셋 카드(README) 끝에 `## Source episode mapping` 절로 자동 추가된다. 카드 갱신이
  실패해도 경고만 찍히고 push/팩 결과는 그대로 유효하다.

### 5-5. push 전 워밍업 (오프라인 세션 대비)

`load_source_tasks` 는 소스 데이터셋 meta 4파일을 HF 캐시로 내려받는다(videos 제외, 수 MB).
네트워크가 불안한 실기 세션 전에 미리 한 번 돌려두면 팩 단계에서 대기가 없다:

```bash
cd $VLR && env -u PYTHONPATH .venv/bin/python -c "
from vr_lerobot_recorder.pack_rollout import load_source_tasks
t = load_source_tasks('kimyg119/umi_test_v0')
print(len(t), '에피소드 task 로드 완료')"
```

기대: `46 에피소드 task 로드 완료` (task 문자열은 전 에피소드 동일 1종이므로 `--tasks-json` 불필요).

---

## 6. 문제 해결

### 6-1. `[시작 검증 실패] 카메라 프레임 미수신: [...] (토픽/발행 확인)` → 종료코드 2

`wait_cameras()` 가 **5초 타임아웃** 안에 cameras.yaml 의 모든 카메라에서 최초 프레임을 못 받으면
run 이 시작조차 하지 않는다. 순서대로 확인:

```bash
ros2 topic list | grep -i image                      # 1) 토픽 이름 오타?
ros2 topic hz /<문제토픽>                             # 2) 실제로 발행 중인가?
ros2 topic echo /<문제토픽> --field encoding --once   # 3) rgb8/bgr8/rgba8/bgra8 인가?
echo $ROS_DOMAIN_ID                                  # 4) 카메라 노드와 같은 도메인인가?
```

3) 이 다른 인코딩이면 `[cam이름]: 지원하지 않는 encoding: ...` 경고가 매 프레임 뜨면서 프레임이
전부 버려져 결국 미수신으로 판정된다 → 카메라 드라이버 쪽 출력 포맷을 바꾸거나 변환 노드를 넣는다.

관련: `/joint_states 미수신 조인트: [...]` 는 카메라가 아니라 bringup/도메인 문제(`wait_ready`, 5s),
`액션 서버 미응답: <액션>` 은 컨트롤러 미활성 문제다.

### 6-2. preflight `속도 한계 초과` 가 대량 발생

```
[FAIL] episode_000000
    - arm_r_joint1 속도 한계 초과: point 46 원본 47.918 rad/s > 허용 2.500 (실행 상한 2.5 × time_scale)
```

**가장 흔한 원인은 변환 config 누락이다.** 먼저 확인:

```bash
grep -n "fps:" $UV/config/umi_15hz.yaml    # → "108:  fps: 15.0" (stream.fps). 30.0 이면 default.yaml
```

- 44/46 처럼 **대부분이 FAIL** 이면 → `--config config/umi_15hz.yaml` 없이(=`default.yaml`,
  `stream.fps 30`) 변환한 traj 다. **cuRobo 서버와 `convert_to_traj` 양쪽에 config 를 주고 §1-2 를 재실행**한다.
- **5개 정도만** FAIL 이면 → 이미 15hz 변환된 것이고, 남은 건 시작 시드 부근의 잔존 IK 브랜치 플립이다
  (ep8, 17, 35, 38, 41). §1-4 로 제외한다.
- 어느 경우든 **`--time-scale` 로 우회하지 말 것**(§1-4 박스). 2.5 rad/s 게이트는 67ms 안에 ~π rad 를
  명령하는 위험 궤적을 실기 JTC 에 넣지 않기 위한 안전망이고, 실제로 유효하게 동작했다.

### 6-3. `[자동 팩 실패 rc=N] raw 는 보존됨 — 수동 재실행:` → 종료코드 5

**raw 는 온전하다.** 안내된 커맨드를 그대로 다시 돌리면 된다(재팩은 기존 출력을 건드리지 않고
`-repack-N` 으로 간다 — §5-3):

```bash
cd $VLR && env -u PYTHONPATH .venv/bin/python -m vr_lerobot_recorder.pack_rollout \
    --run-dir $HOME/rollout_runs/umi_v0 --push
```

그래도 실패하면 원인별로:

- 네트워크/HF 인증 문제 → `--push` 를 빼고 로컬 팩만 먼저 성공시킨 뒤, 나중에 다시 `--push` 로 재팩.
- task 해석 실패(`소스 meta 에 episode_index=N 의 task 없음` 이 manifest.rejected 에 쌓임) →
  `--source <로컬 dataset root>` 로 소스를 바꾸거나 `--tasks-json` 으로 직접 지정.
- 출력 경로를 완전히 분리하고 싶으면 `--root /경로/를/직접/지정`.

`--pack-python` 경로 문제라면 애초에 run 시작 시점에 종료코드 2 로 걸린다(세션을 다 태우고 나서
발견되지 않도록 시작 검증에서 확인한다).

### 6-4. 세션 이어서 하기 (`--resume`)

중단된 run 을 같은 `--out` 으로 다시 열되 이미 `result=success` 인 에피소드는 건너뛴다:

```bash
cd $RWR && python3 -m rcv_worker_replay.rollout_recorder \
    --traj-dir $UV/log/rollout_0728/traj_15hz_ok \
    --out $HOME/rollout_runs/umi_v0 --cameras $RWR/cameras_real.yaml \
    --source-dataset kimyg119/umi_test_v0 --repo-id kimyg119/umi_rollout_v0 --resume
```

- 시작 시 `대상 N 에피소드 (resume 스킵 M개)` 로 확인. 남은 게 0개면 종료코드 2 로 끝난다.
- **skip 되는 것은 `success` 뿐이다.** `preflight_failed` / `aborted` / `discarded` 는 다시 시도된다
  — `discarded` 를 재시도하고 싶지 않다면 `--episodes` 로 대상을 좁힌다.
- `--resume` 없이 같은 `--out` 으로 재실행하면 해당 에피소드 디렉토리를 지우고 다시 기록한다.
- 세션 끝의 자동 팩은 그때까지 쌓인 **전체 success** 를 대상으로 돈다.

### 6-5. `[경고] <eid>/meta.json 읽기 실패 — success 로 세지 않음: ...`

에피소드 meta.json 이 잘렸거나 깨졌다는 뜻이다(대개 기록 중 강제 종료). 해당 에피소드 **하나만**
success 집계에서 빠지고, 나머지 팩은 정상 진행된다 — 손상된 meta 하나가 세션 전체의 팩을 막지 않게
한 의도적 동작이다.

- 그 에피소드는 팩에도 들어가지 않는다(`_episode_dirs` 가 meta 를 못 읽음).
- 해당 에피소드가 필요하면 `--resume` 세션에서 다시 기록한다(success 가 아니므로 자동으로 재시도 대상).
- 이 경고가 나온 뒤 `[자동 팩 생략] success 에피소드가 0개` 까지 이어졌다면, run 디렉토리의 meta.json
  들을 확인할 것: `for f in $HOME/rollout_runs/umi_v0/*/meta.json; do python3 -c "import json,sys;print(sys.argv[1], json.load(open(sys.argv[1]))['result'])" $f; done`
