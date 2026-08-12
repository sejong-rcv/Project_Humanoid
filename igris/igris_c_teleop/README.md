# IGRIS-C 상체 Teleop (IsaacTeleop + Quest 3)

Isaac Sim 안의 IGRIS-C 휴머노이드를 하체 고정 상태로 두고 Meta Quest 3 컨트롤러 + HMD로
상체를 조작한다. 양팔은 pink IK, 허리는 HMD 회전 매핑, 핸드는 컨트롤러 트리거로 개폐한다.

- **로봇**: 골반(`Link_Waist_Pitch`)을 월드에 용접, 몸통 `base_link`가 articulation 루트.
  목 2관절은 소스 URDF가 `fixed`라 제어에서 제외.
- **액션 39D** = pink 36 (좌 EE 7 + 우 EE 7 + 핸드 22) ⊕ 허리 3 (Yaw, Roll, Pitch)
- **디바이스 텐서 23D** = 좌 EE 7 + 우 EE 7 + grip 2 + head pose 7 (모두 sim world 프레임)
- **gym id**: `Igris-Teleop-UpperBody-Abs-v0`

> **CloudXR은 이 프로젝트 전용 신규 구성이다.** 런타임은 최초 teleop 실행 시
> `~/.cloudxr`에 자동 설치·기동된다. 팀의 기존 VR/CloudXR 세팅과는 무관하며 서로 간섭하지 않는다.

---

## 1. 설치

모든 sim 코드는 Isaac Sim 내장 Python으로 돈다. **conda 환경을 쓰지 않는다.**

```bash
# 패키지를 kit python에 editable 설치 (1회)
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop
/home/rcv/isaacsim/kit/python/bin/python3 -m pip install -e .

# 확인
cd /home/rcv/IsaacLab && ./isaaclab.sh -p -c "import igris_c_teleop; print(igris_c_teleop.PKG_ROOT)"
```

CloudXR 런타임이 쓰는 시스템 라이브러리(1회):

```bash
sudo apt-get update && sudo apt-get install -y libvulkan1 libbsd0
```

방화벽 — Quest 3는 웹 클라이언트(CloudXR.js)를 쓰므로 아래 3개 포트만 열면 된다:

```bash
sudo ufw allow 49100/tcp   # 시그널링 (WebRTC)
sudo ufw allow 47998/udp   # 미디어 스트림
sudo ufw allow 48322/tcp   # WSS 프록시 (HTTPS)
```

---

## 2. M1 자동 테스트 (헤드셋 불필요)

헤드셋 없이 돌아가는 회귀 3종. teleop 전에 이게 다 통과해야 한다.

```bash
# ① 유닛 테스트 31종 (URDF 생성기 3 / 매퍼 18 / 파이프라인 4 / 캘리브레이션 게이트 6)
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop
/home/rcv/IsaacLab/isaaclab.sh -p -m pytest tests/ -v

# ② env 스모크 — 액션 규약 39D, EE 홀드 드리프트, 허리 굽힘 IK 보상
cd /home/rcv/IsaacLab
./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/smoke_env.py

# ③ 스크립트 타겟 추종 — EE 원궤적 + 가상 HMD 허리 스윕 (M1 게이트)
cd /home/rcv/IsaacLab
./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/scripted_targets_test.py
```

기대: ①은 `31 passed`, ②는 `[OK] env smoke passed (M1)`, ③은
`[OK] scripted targets test passed (M1 complete)` (양팔 평균 추종오차 < 0.05 m).

teleop 스크립트 자체의 문법·초기화 검증(헤드셋 없이, 세션 미시작 루프만 확인):

```bash
cd /home/rcv/IsaacLab && timeout 120 ./isaaclab.sh -p \
    /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/teleop.py \
    --print_stream --no-auto_launch_cloudxr --headless
```

기대: `[teleop] XR 세션 대기 중...`이 5초마다 반복되고 timeout(exit 124)으로 종료.

---

## 3. Quest 3 연결 절차

1. **같은 WiFi 확인.** 헤드셋과 워크스테이션이 서로 IP로 닿아야 한다. 기관망(사내 WiFi)은
   기기 간 통신을 막는 경우가 많으니 전용 공유기(WiFi 6 권장)를 쓴다.
   워크스테이션 IP 확인: `hostname -I`
2. **teleop 스크립트 실행** (M2는 `--print_stream`을 붙인다):
   ```bash
   cd /home/rcv/IsaacLab
   ./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/teleop.py \
       --visualizer kit --xr --print_stream
   ```
   `--visualizer kit --xr`가 **필수**다 (Kit UI + XR 프로파일). CloudXR 런타임과 WSS 프록시는
   자동 기동한다 — 최초 실행은 `~/.cloudxr` 설치 때문에 몇 분 걸릴 수 있다.

   > ⚠ **최초 1회: 터미널에 EULA 프롬프트가 뜬다.** `~/.cloudxr`가 없는 첫 자동 기동에서
   > CloudXR 런타임이 `Accept NVIDIA CloudXR EULA? [y/N]`를 **stdin으로** 묻는다.
   > Kit 로그 홍수에 묻혀 잘 안 보이는데, 답하기 전까지 설치가 멈춰 있어 **행(hang)한 것처럼
   > 보인다**. 터미널에 `y` + Enter를 입력할 것 (`y` 이외는 설치가 중단된다).
   > 한 번 수락하면 `~/.cloudxr`가 남아 다음 실행부터는 묻지 않는다.
3. **Isaac Sim UI의 XR 패널**에서 Selected Output Plugin = `OpenXR`,
   OpenXR Runtime = `System OpenXR Runtime`으로 두고 **Start XR** 클릭.
   뷰포트 하단에 "Waiting for connection"이 뜨면 준비 완료.
   (콘솔에는 `[teleop] XR 세션 대기 중...`이 계속 찍힌다.)
4. **헤드셋 브라우저**에서 <https://nvidia.github.io/IsaacTeleop/client/release-1.3.x/> 접속.
5. **Server IP**에 워크스테이션 IP 입력.
6. **인증서 수락**: 페이지의 `Click https://<ip>:48322/ to accept cert` 링크 →
   "연결이 비공개로 설정되어 있지 않습니다" 경고에서 **고급** → **`<ip>`(안전하지 않음)으로 이동** →
   "Certificate Accepted" 확인 후 탭을 닫고 클라이언트로 복귀.
7. **CONNECT** 클릭.

연결되면 콘솔의 `XR 세션 대기 중` 로그가 멈추고 `[stream] ...` 출력이 시작된다.

---

## 4. M2 게이트 — 디바이스 스트림 확인 (`--print_stream`)

이 모드는 env를 **스텝하지 않는다**. 로봇은 가만히 있고 콘솔에 23D 텐서만 찍힌다.

```
[stream] L=[+0.312 +0.204 +1.130] R=[+0.298 -0.211 +1.128] grip=(+1,-1)
         head_pos=[+0.004 +0.001 +1.590] head_quat=[+0.021 -0.008 +0.383 +0.923]
         head_ypr=( +45.1,  -1.0,  +2.5)deg
```

**판정 기준 — 아래가 전부 만족되면 M2 통과:**

| 항목 | 확인 방법 | 통과 조건 |
|---|---|---|
| 좌/우 EE 위치 | 컨트롤러를 앞뒤·좌우·위아래로 움직인다 | `L=`, `R=`이 움직임 방향에 맞게 연속 변화, 좌/우가 서로 바뀌지 않음 |
| 그립 | 각 컨트롤러 트리거를 당긴다 | 당길 때 `-1`, 놓을 때 `+1`. 좌=첫 값, 우=둘째 값 |
| 헤드 위치 | 고개를 앞뒤로 기울인다 | `head_pos`가 변한다 (초기 센티널 `[0 0 0]`에서 벗어나 있어야 함) |
| **헤드 좌표 관례** | **고개를 좌우로(제자리에서 도리도리) 돌린다** | **`head_ypr`의 첫 값(yaw)이 주로 변한다** |

마지막 항목이 이번 게이트의 핵심 검증이다. 허리 매퍼(`TorsoWaistMapper`)는 sim world가
**Z-up이고 좌우 회전 = Z축 yaw**라고 가정하고 짜여 있다. HMD(OpenXR)는 Y-up 관례이므로,
`world_T_anchor` 변환이 이를 Z-up으로 정규화해 준다는 전제가 맞아야 허리가 제대로 돈다.
또한 허리 pitch/roll은 **HMD 위치**(피벗 중심 구면 기하)에서 계산하므로, 허리를 숙였을 때
`head_pos`가 미터 스케일로 원호를 그리는지(±수십 cm 변위)도 이 게이트에서 함께 확인된다.

- 고개를 좌우로 돌렸을 때 **yaw(첫 값)** 대신 pitch나 roll이 크게 변하면 → 관례 불일치.
  M3로 넘어가지 말고 보고할 것 (매퍼의 축 매핑을 고쳐야 한다).
- 고개를 끄덕일 때 pitch(둘째), 갸웃할 때 roll(셋째)이 주로 변하면 정상.

또한 트래킹 시작 전 `head_pos=[0 0 0] head_quat=[0 0 0 +1]`(센티널)이 잠깐 보이는 것은
정상이다 — teleop 스크립트는 이 값으로 허리 캘리브레이션을 하지 않는다.

출력이 빠르면 `--print_every 30`처럼 간격을 늘린다.

---

## 5. M3 게이트 — 통합 자유 조작

`--print_stream`을 빼고 실행한다.

```bash
cd /home/rcv/IsaacLab
./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/teleop.py \
    --visualizer kit --xr
```

연결 절차는 §3과 동일. 연결 후 **클라이언트 UI에서 teleop START**를 누르면 캘리브레이션 대기가
시작된다 (기본 상태는 비활성 — START 전에는 로봇이 반응하지 않는 게 정상이다).

**조작 절차: 착용 → 정면 직립 정지 1.5초 → 캘리브레이션 → 조작 시작**

1. 헤드셋을 쓰고 START를 누른다.
2. **정면을 보고 직립한 채 1.5초 이상 가만히 있는다.** 허리 피벗을 "HMD 수직 아래 0.60 m"로
   추정하므로 굽히거나 기운 채로 서 있으면 중립이 어긋난다.
3. HMD가 1.5초 동안 위치 2 cm·자세 2° 안에 머물면 그 포즈가 허리 중립으로 잡히고 터미널에
   `[teleop] 허리 캘리브레이션 완료 (정지 1.5s 감지)`가 뜬다.
4. 이 로그가 뜬 뒤부터 로봇이 움직인다. 그 전까지 반응이 없는 것은 정상이며, 로그가 계속
   안 뜨면 아직 움직이고 있는 것이다 — 손을 내리고 멈춰 선다.

정지 판정 임계값은 `scripts/teleop_common.py`의 `CALIB_STILL_TIME_S`(1.5 s) /
`CALIB_POS_TOL_M`(0.02 m) / `CALIB_ROT_TOL_RAD`(0.035 rad)이다.

- **START / STOP**: 클러치. STOP 중에는 매퍼가 갱신되지 않아 재개 시 허리·핸드가 튀지 않는다.
  단 EE는 절대 위치 모드(Se3Abs)라 STOP 중 컨트롤러를 크게 옮기면 재개 순간 팔이 그쪽으로
  빠르게 이동한다 — 재개 전 컨트롤러를 원래 자리로 되돌리는 습관을 들일 것.
- **RESET**: env 리셋 + 매퍼 재생성 + 정지 게이트 재무장. 위 2~4를 다시 거쳐 재캘리브레이션된다
  (RESET 직후 로봇이 안 움직이는 것은 정지 구간을 기다리는 것이다).

**판정 기준 — 4개 모두 만족하면 M3 통과:**

| 항목 | 확인 방법 | 통과 조건 |
|---|---|---|
| 팔 추종 | 양손을 천천히 움직인다 | 양팔이 컨트롤러를 따라온다. 좌우 반전·자세 이상 없음 |
| 허리 HMD 추종 | 허리를 좌우로 돌리고 앞으로 숙인다 (상체 통째로) | 허리가 같은 방향·비슷한 각도로 돈다/굽는다. **목만 끄덕일 때는 허리가 거의 안 굽어야 한다** (위치 기반 매핑) |
| 트리거 개폐 | 각 트리거를 당겼다 놓는다 | 해당 손 손가락 22관절이 닫혔다 열린다 (닫힘 = 닫히는 방향 리밋의 80%) |
| 안정성 | 10분 연속 조작 | 크래시·프리즈·발산 없음 |

**예상되는(정상인) 체감** — 튜닝 대상이지 결함이 아니다:

- 팔이 목표보다 **약 22 mm 뒤처지고**, 빠르게 움직이면 지연이 더 붙는다(속도 지연 계수 ~0.61 s).
  pink 추종을 의도적으로 저대역폭으로 잡아 둔 결과다. 게인 튜닝은 M3 체감 이후로 미뤄져 있다.
- 허리 pitch는 명령 0에서도 중력으로 **0.079 rad 정도 처진다**. 실용 가동범위는
  −0.745 ~ +0.22 rad(리밋 −0.745 ~ +0.30에서 처짐만큼 빠진 값)이다.
- 손목 자세가 어색하게 꺾이면 원인은 `retargeting/pipeline.py`의 회전 오프셋이다
  (현재 G1 값 차용, IGRIS 손목 프레임에 맞춘 튜닝이 M3 피드백 항목).

M3에서 관찰한 것(EE 회전 오프셋, 허리 게인, 앵커 위치, EE 점프 크기)을 보고하면 상수 튜닝
커밋으로 반영한다.

---

## 6. M4 게이트 — 에피소드 녹화 + LeRobot 변환

`record.py`는 `teleop.py`와 같은 루프에 Isaac Lab recorder를 단 것이다.

- **클라이언트 RESET = 에피소드 경계.** RESET을 누르면 그때까지 스텝한 프레임이 한 에피소드로
  확정(export)되고 env가 리셋된다.
- 자유 조작이라 성공/실패 개념이 없어 **모든 에피소드를 export**한다
  (`DatasetExportMode.EXPORT_ALL`, 전부 한 HDF5 파일에).
- ⚠ **마지막 에피소드도 RESET을 눌러야 파일에 들어간다.** RESET 없이 종료하면 진행 중이던
  에피소드는 버려진다(이미 export된 에피소드는 매번 flush되므로 Ctrl+C에도 안전하다).
- 기록되는 것: 액션 39D + 관측(관절 위치/속도 51D, 루트 포즈) + 씬 상태. **카메라 RGB는 없다** —
  XR 세션이 성능상 카메라를 제거하기 때문이다.

### 6.1 녹화 스모크 (헤드셋 불필요)

recorder 배선만 검증한다. 디바이스 없이 스크립트 원궤적으로 2 에피소드 × 400 스텝을 녹화한다.

```bash
cd /home/rcv/IsaacLab
./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/record.py \
    --synthetic --headless --dataset_file /tmp/claude-test/igris_test.hdf5

# 구조 확인: data/demo_0, data/demo_1 아래 obs/*, actions
./isaaclab.sh -p -c "import h5py; f=h5py.File('/tmp/claude-test/igris_test.hdf5'); f.visit(print)"
```

기대: `[record] 에피소드 export (synthetic) — 누적 2개`, HDF5에
`data/demo_N/{actions(400,39), obs/joint_pos(400,51), obs/joint_vel, obs/root_pos, obs/root_rot,
states/..., initial_state/...}`.

### 6.2 실기록 (Quest 3)

연결 절차는 §3과 동일하고, `teleop.py` 대신 `record.py`를 띄운다.

```bash
cd /home/rcv/IsaacLab
./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/record.py \
    --visualizer kit --xr --dataset_file /home/rcv/data/igris_c_teleop/igris_teleop.hdf5
```

`--dataset_file`의 기본값이 바로 이 경로(`/home/rcv/data/igris_c_teleop/igris_teleop.hdf5`)라
생략해도 된다. 상위 디렉토리는 자동 생성된다. 기본값을 절대경로로 둔 이유는, 상대경로면
실행 위치(보통 수정 금지 트리인 `~/IsaacLab`) 아래에 `datasets/`가 생기기 때문이다.

CONNECT → **START** → 자유 조작 → **RESET**(= 에피소드 1 확정) → 다시 조작 → RESET … 을
**3회** 반복하면 M4 녹화분이 모인다. 콘솔의 `[record] 에피소드 export (RESET) — 누적 N개`로 센다.

**페이싱**: XR 세션에서는 `record.py`도 `teleop.py`와 똑같이 헤드셋 프레임레이트(72~90 Hz)에
맞춰 자유 주행한다 — 루프 상한이 기본으로 걸려 있지 않다. 매퍼의 rate limit은 sim 시간(dt)
기준이라 루프 주기가 달라지면 허리·핸드 슬루와 체감 로봇 속도가 함께 달라지므로, 두 스크립트를
같은 페이싱으로 두어야 **M3에서 잡은 튜닝 감각이 M4 녹화에 그대로 이어진다**(원형
`record_demos.py`도 XR/IsaacTeleop 경로에서는 rate limiter를 끈다).

`--step_hz N`은 **명시했을 때만** 상한으로 걸린다(예: `--step_hz 50` = 이 env의 실시간 속도).
`--synthetic`은 디바이스가 없어 XR 페이싱이 없고, 어차피 상한 없이 최대 속도로 돈다.

### 6.3 변환 + 로드 검증

변환기는 sim에 의존하지 않는다 — **conda env `lerobot`에서** 돈다 (최초 1회 `pip install h5py`).

```bash
source /home/rcv/miniconda3/etc/profile.d/conda.sh && conda activate lerobot
python /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/convert_to_lerobot.py \
    --hdf5 /home/rcv/data/igris_c_teleop/igris_teleop.hdf5 \
    --root /home/rcv/data/igris_c_teleop/lerobot_v0

python - <<'EOF'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/igris_c_teleop_v0", root="/home/rcv/data/igris_c_teleop/lerobot_v0")
print("episodes:", ds.num_episodes, "frames:", ds.num_frames, "fps:", ds.fps)
EOF
```

기대: `[OK] LeRobot 데이터셋: ... (3 에피소드)` → 로드 시 `episodes: 3 ... fps: 15`.

데이터셋 = `observation.state`(관절 51D) + `action`(**19D** = 좌 EE 7 + 우 EE 7 + grip 2 + 허리 3),
태스크 라벨 `igris_free_manipulation`. 핸드는 on/off 설계라 HDF5의 핸드 22칸을 변환 시 손당
1칸 바이너리(1.0=닫힘 / 0.0=열림)로 접는다 — 판정은 관절별 데이터셋 최대 변위 대비 평균
닫힘율 ≥ 0.5 (HDF5 원본은 39D 그대로라 언제든 다른 방식으로 재변환 가능).
녹화 원본은 **50 Hz**(= `sim.dt 0.005 × decimation 4`)이고 15는
50의 약수가 아니므로, 정수 subsample 대신 1/fps 시점마다 가장 가까운 원본 프레임을 고른다
(타임스탬프 오차 ≤ 10 ms, 에피소드 실제 길이 보존). 다른 레이트가 필요하면 `--fps`로 바꾼다.

### 6.4 판정 기준 — 3개 모두 만족하면 M4 통과

| 항목 | 확인 방법 | 통과 조건 |
|---|---|---|
| 에피소드 분리 | RESET 3회로 3 에피소드 녹화 | HDF5에 `demo_0/1/2`, 각 `num_samples > 0` |
| 변환 | `convert_to_lerobot.py` 실행 | `[OK] LeRobot 데이터셋 ... (3 에피소드)` |
| 로드 | `LeRobotDataset(...)` | `num_episodes == 3`, `fps == 15`, 예외 없음 |

---

## 7. 트러블슈팅

**헤드셋에서 클라이언트 페이지는 뜨는데 CONNECT가 안 된다**
- 방화벽 3개 포트(49100/tcp, 47998/udp, 48322/tcp)를 열었는지 확인 (§1).
- 인증서를 수락했는지 확인 (§3-6). WSS 프록시는 자체 서명 인증서를 쓴다.
- 워크스테이션에서 `hostname -I`로 나온 IP가 헤드셋과 같은 서브넷인지 확인.
- 기관/사내 WiFi는 기기 간 통신(AP isolation)을 막는 경우가 많다 → 전용 공유기 사용.

**Isaac Sim은 떴는데 "Waiting for connection"이 안 나온다**
- `--visualizer kit --xr`를 빠뜨렸는지 확인. XR 패널이 없으면 Start XR을 누를 수 없다.
- XR 패널의 OpenXR Runtime이 `System OpenXR Runtime`인지 확인.

**`CloudXR runtime failed to start within 30s. Process exited with code 0` 에러**
- teleop 비정상 종료(Ctrl+C/크래시) 후 고아 런타임이 살아남아 새 인스턴스가 양보하고 빠지는 재발 패턴이다.
- 정리 스크립트 실행 후 재시작: `bash scripts/cleanup_cloudxr.sh`

**CloudXR 런타임을 수동으로 기동하고 싶다 (자동 기동이 실패하거나 로그를 분리해서 보고 싶을 때)**
```bash
# 터미널 1 — 런타임 수동 기동
/home/rcv/isaacsim/kit/python/bin/python3 -m isaacteleop.cloudxr

# 터미널 2 — 자동 기동을 끄고 teleop 실행 (둘 중 아무거나)
ISAACLAB_CXR_SKIP_AUTOLAUNCH=1 ./isaaclab.sh -p .../teleop.py --visualizer kit --xr
./isaaclab.sh -p .../teleop.py --visualizer kit --xr --no-auto_launch_cloudxr
```
환경변수 쪽이 CLI 플래그보다 우선한다.

**Apple Vision Pro로 붙고 싶다**: `--cloudxr_env avp` (프로파일이 `auto-native`로 바뀐다).
CloudXR 자동 기동 자체를 끄려면 `--cloudxr_env none`.

**로봇이 조작자 기준으로 너무 멀거나 가깝다 / 시점이 어긋난다**
- `igris_c_teleop/envs/teleop_env_cfg.py`의 `XrCfg(anchor_pos=(0.0, 0.0, -0.30))`를 조정한다.
  현재 값은 앵커를 골반 아래 0.30 m로 내려 조작자 시선 원점을 로봇 기준에 맞춘 것(G1과 동일).
  z를 더 내리면 로봇이 상대적으로 위로 올라간다.
- 세션 중에는 **오른쪽 컨트롤러 A 버튼**으로 앵커 회전 모드를 토글할 수 있다.

**허리가 반대로 돌거나 엉뚱한 축으로 움직인다**
- M2의 헤드 좌표 관례 확인(§4 마지막 항목)을 먼저 통과했는지 확인.
- 데드밴드·rate limit은 `retargeting/mappers.py`의 `TorsoWaistMapper(deadband_rad=0.035,
  rate_limit_rad_s=2.0)`에서 조정한다 (게인 없음 — 강체 상체 모델 1:1 매핑).

**허리가 실제 굽힘보다 과하게/덜 굽는다**
- `scripts/teleop_common.py`의 `HMD_LEVER_ARM_M`(기본 0.60 m)을 조작자의 허리 피벗~눈높이
  거리에 맞춘다. 실제보다 짧게 잡으면 과하게, 길게 잡으면 덜 굽는다.
- 조작자가 제자리를 벗어나면(발 이동·전신 스웨이) 위치 변위가 허리 굽힘으로 해석된다 —
  조작 중에는 제자리를 유지할 것. 캘리브레이션(START/RESET)은 직립 정지 자세에서.

**손가락이 뒤섞여 움직인다**
- 핸드 22관절 순서 계약(`ik/pink_cfg.py`의 `HAND_JOINT_NAMES`)이 깨진 것이다.
  `scripts/smoke_env.py`가 이 순서를 assert로 검증하므로 먼저 돌려볼 것.

**10분 안에 자동으로 리셋된다**
- 일어나지 않아야 한다. `teleop.py`가 `terminations.time_out = None`으로 에피소드 타임아웃을
  꺼 두므로 리셋은 클라이언트 RESET으로만 발생한다. 그래도 리셋된다면 보고할 것.

---

## 8. 파일 지도

```
igris_c_teleop/
├── assets/igris_c.py          로봇 ArticulationCfg, 골반 앵커, 손목 자기충돌 필터
├── ik/pink_cfg.py             pink IK 설정, 관절 이름 상수, 핸드 순서 보존 액션 서브클래스
├── envs/teleop_env_cfg.py     teleop env cfg (액션 39D, XrCfg 앵커, IsaacTeleopCfg)
├── retargeting/
│   ├── pipeline.py            Quest 컨트롤러+HMD → 23D 디바이스 텐서
│   ├── head_passthrough.py    헤드 포즈 패스스루 리타게터
│   └── mappers.py             HMD→허리, 트리거→핸드 매퍼 (numpy 전용)
scripts/
├── teleop.py                  ★ teleop 실행 (M2 --print_stream / M3 전체)
├── record.py                  ★ 에피소드 녹화 → HDF5 (M4, --synthetic 스모크 포함)
├── convert_to_lerobot.py      HDF5 → LeRobot v3 (conda env `lerobot`에서 실행)
├── teleop_common.py           teleop/record 공용 (텐서 레이아웃, env cfg, 리타게터)
├── smoke_env.py               env 스모크 (M1)
├── scripted_targets_test.py   타겟 추종 게이트 (M1)
├── smoke_spawn.py             스폰 검증
├── verify_usd_joints.py       USD 관절 검증
└── make_teleop_full_urdf.py   pink용 URDF 생성기
```
