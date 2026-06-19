# VR Data Collection 모듈 설계 (lerobot v0.5.1)

> 상태: 설계 확정 (2026-06-18). 구현 계획은 별도 plan 문서 참조.

## 1. 목표 & 범위

VR 담당자가 ZMQ로 보내는 **head cam 영상 + 양손 컨트롤러 6-DoF pose**를 받아,
로봇/IK 없이 `LeRobotDataset`으로 녹화한다. `lerobot-record`의 가시화(Rerun)·키보드
제어·비디오 인코딩·Hub 업로드 기능은 기존 lerobot 함수를 그대로 재사용한다.

- **In scope:** ZMQ 수신, dataset 스키마, 1-프레임 시프트, 녹화 스크립트, Rerun, 에피소드 제어.
- **Out of scope (v1):** 로봇/IK/URDF, gripper 실제 값(0으로 채움), head pose state, 정책 학습/추론.
- **확장 여지:** gripper 필드 추가, head pose state, 실제 로봇 텔레오퍼레이션(IK) — 모두 후속.

### 핵심 결정 사항 (Q&A로 확정)

| 항목 | 결정 |
|---|---|
| 수집 구조 | 로봇 없음 — 컨트롤러 pose 자체를 action/state로 기록 (pose-only) |
| gripper | v1에서는 VR이 6-DoF만 전송, lerobot이 `gripper=0.0`으로 채움 |
| 회전 표현 | Quaternion `[x, y, z, w]` (scalar-last, lerobot `Rotation.from_quat` 호환) |
| observation | head 이미지 + 현재 pose state |
| action | 현재 pose state의 **1-프레임 시프트** (`action[t] = pose[t+1]`) |
| 코드 구조 | 단일 통합 ZMQ 스트림 + 전용 record 스크립트(A안) |

## 2. 아키텍처 (A안)

단일 데이터 소스 → 단일 ZMQ SUB 소켓 → 한 메시지를 디먹스해 obs/action을 동시에 생성한다.
이미지·state·action이 **같은 VR 메시지**에서 나오므로 동기화가 공짜다.

```
[VR 담당자]                         [lerobot 측 (이 모듈)]
 PUB tcp://*:PORT                    VRReceiver (SUB, CONFLATE=1)
   └ 매 프레임 1 JSON 메시지  ──────▶  └ 최신 메시지 디코드 (백그라운드 스레드)
     {t_capture, seq,                       │  base64 JPEG→RGB, quat 정규화
      head_image, left, right}              ▼
                                     lerobot_record_vr.py (전용 record 루프)
                                       ├ build_dataset_frame (obs: image+state)
                                       ├ 1-프레임 시프트 버퍼 → action
                                       ├ dataset.add_frame / save_episode   (재사용)
                                       ├ log_rerun_data                      (재사용)
                                       └ init_keyboard_listener / events     (재사용)
```

### 왜 A안인가 (B/C 기각 사유 요약)

lerobot은 관찰(Robot)과 행동(Teleop)의 소유권을 분리하지만, 우리 데이터는 `obs.state`와
`action`이 **같은 VR pose 소스**에서 나온다. stock CLI(B)로 가면 두 디바이스가 하나의
스트림을 공유해야 해서:

1. 독립 SUB 소켓 2개 → CONFLATE 최신값이 서로 달라 한 프레임 안에서 image/state/action이
   **시간적으로 어긋남**(에러 없이 조용히 오염).
2. 소켓 공유 주입 지점이 없어 전역 싱글톤/상호참조 **해킹** 필요 → 결국 커스텀 엔트리포인트를
   짜게 되어 B의 유일한 장점(stock CLI)이 사라짐.
3. `VRRobot.send_action`이 죽은 no-op이 되고, action 스키마는 `robot.action_features`에서
   나오므로 robot이 빈 껍데기가 됨.
4. 한 물건에 config·연결·캘리브레이션 라이프사이클이 2벌.

C(분리 채널 + 기존 ZMQCamera)도 pose 절반은 여전히 Robot+Teleop으로 흘려야 해서 B의 문제를
물려받고, 독립 conflate 소스가 3개(이미지/robot-pose/teleop-pose)가 되어 동기화가 더 나쁘다.

**A안에서 기능 보존:** Rerun(`init_rerun`/`log_rerun_data`), 키보드 제어
(`init_keyboard_listener`), 비디오 인코딩(`VideoEncodingManager`/`save_episode`/`finalize`),
이미지 writer(`LeRobotDataset.create(image_writer_*)`), Hub 업로드(`push_to_hub`),
음성 안내(`log_say`)는 전부 독립 함수/메서드 호출로 재사용한다. 직접 작성하는 부분은
**에피소드 외곽 루프(~30줄) + per-tick VR 읽기→프레임 구성**뿐이다.

## 3. 컴포넌트 (신규 코드는 둘뿐)

1. **`VRReceiver`** (`src/lerobot/vr/vr_receiver.py`)
   - ZMQ SUB 소켓 소유, 백그라운드 스레드로 최신 메시지 유지, `get_latest()` 제공.
   - 메시지를 `(head_image_rgb: (H,W,3) uint8, pose_values: dict[str, float], t_capture, seq)`로 디코드.
   - 디코드 헬퍼: base64 JPEG → RGB HWC uint8, quaternion 방어적 정규화.
   - `VRReceiverConfig` (draccus): `address`, `port`, `timeout_ms`, `image_color`, `resolution?`.
2. **`lerobot_record_vr.py`** (`src/lerobot/scripts/`)
   - draccus 설정 파싱, dataset 생성, 에피소드/리셋 외곽 루프, per-tick 프레임 구성 + 시프트.
   - dataset·Rerun·키보드·비디오는 기존 lerobot 함수 호출.

## 4. 데이터셋 스키마 (프레임)

state/action 이름 16개 (순서 고정):
```
L: left_ee.x, left_ee.y, left_ee.z, left_ee.qx, left_ee.qy, left_ee.qz, left_ee.qw, left_ee.gripper
R: right_ee.x, right_ee.y, right_ee.z, right_ee.qx, right_ee.qy, right_ee.qz, right_ee.qw, right_ee.gripper
```

| feature | dtype / shape | 값 |
|---|---|---|
| `observation.images.head` | video, `(H, W, 3)` uint8 RGB | head cam |
| `observation.state` | float32, `(16,)` | 현재 양손 pose, `gripper=0.0` |
| `action` | float32, `(16,)` | **다음 tick** 양손 pose (1-프레임 시프트), `gripper=0.0` |
| `task` + 자동 5개 | — | lerobot 자동 (`timestamp/frame_index/episode_index/index/task_index`) |

- features dict는 `LeRobotDataset.create(repo_id, fps, features=..., use_videos=...)`에 직접 전달
  (프로세서 파이프라인 불필요).
- 프레임 조립은 `build_dataset_frame(features, values, prefix="observation"|"action")` 재사용.
  `values`는 평탄 딕셔너리: `{"head": img, "left_ee.x": float, ..., "right_ee.gripper": 0.0}`.
- feature `names`에는 `/`가 들어가면 안 됨(`.`은 허용). 위 이름들은 모두 안전.
- `add_frame`은 `"task"` 키 필수, `DEFAULT_FEATURES`(timestamp/frame_index/...) 키 금지.

## 5. 1-프레임 시프트 메커니즘

```python
pending = None
while not events["exit_early"] and not events["stop_recording"] and t < episode_time_s:
    msg = receiver.get_latest()                       # 타임아웃까지 대기, 최신 디코드 반환
    obs_values = {"head": msg.image_rgb, **msg.pose}  # pose: 16 names, gripper=0
    obs_frame  = build_dataset_frame(feat, obs_values, prefix="observation")
    if pending is not None:                           # 직전 프레임의 action = "현재" pose
        action_frame = build_dataset_frame(feat, msg.pose, prefix="action")
        dataset.add_frame({**pending.obs_frame, **action_frame, "task": task})
        if display_data:
            log_rerun_data(observation=pending.obs_values, action=msg.pose)
    pending = (obs_frame, obs_values)
    precise_sleep(1 / fps - dt)
# 에피소드 종료: pending(마지막 obs)은 다음 pose가 없으므로 폐기
dataset.save_episode()
```

- `action[t] = pose[t+1]` → action이 "다음에 갈 곳" 목표 신호가 되어 state 복사 shortcut 회피,
  LeRobot leader-follower 관례(`action ≈ 다음 상태)와 일치.
- 한계: state·action 모두 동일 VR 스트림 기원 → action은 "측정된 다음 pose"일 뿐(별도 의도 채널
  아님). absolute-action imitation 데이터셋의 일반적 형태이므로 수용.
- 에피소드 경계를 넘지 않음(버퍼는 에피소드별 리셋). 에피소드당 마지막 1프레임 폐기.
- 스테일(새 VR 프레임 없음): `msg.pose`가 직전과 동일 → 해당 쌍만 `action≈state`로 퇴화,
  경고 로그 + 드롭 카운트.
- Rerun에는 **기록되는 쌍**(obs[t], action=pose[t+1])을 로깅 → 뷰어와 데이터셋 일치
  (1-프레임 표시 지연은 무시 가능).

## 6. ZMQ 요청 스펙 (VR 담당자에게 전달)

### 전송 방식
- VR = **PUB**, `bind("tcp://*:<PORT>")` (기본 `5557`).
- lerobot = SUB, connect + subscribe(all) + `CONFLATE=1` + `RCVTIMEO`.
- **메시지 = 프레임당 JSON 문자열 1개** (`send_string(json.dumps(...))`).
  이미지·양손 pose를 **한 메시지**에 담아 `t_capture`로 동기.

### 메시지 스키마
```json
{
  "t_capture": 1718000000.123,
  "seq": 12345,
  "head_image": "<base64(JPEG bytes)>",
  "left":  {"pos": [x, y, z], "quat": [qx, qy, qz, qw], "valid": true},
  "right": {"pos": [x, y, z], "quat": [qx, qy, qz, qw], "valid": true}
}
```

### 합의 체크리스트
1. **바인딩/포트:** VR이 PUB로 `tcp://*:5557` bind, lerobot이 connect. (포트 확정)
2. **t_capture:** 이미지+양손 pose를 **같은 순간**에 캡처한 단일 타임스탬프, UNIX epoch 초(float). ← 동기의 핵심.
3. **seq:** 단조증가 int 프레임 카운터(드롭 감지용, 권장).
4. **좌표계:** 위치 단위 **미터**, **오른손 좌표계**, 원점·축 방향을 **문서로 명시**
   (예: VR world/stage 원점 또는 세션 시작 시 헤드셋 기준). lerobot은 raw 저장이므로
   *세션 내내 일관*되기만 하면 됨.
5. **quaternion:** **단위 쿼터니언, 순서 `[x, y, z, w]`, 정규화.**
6. **이미지:** JPEG → base64(ASCII). **색상 RGB**(BGR 아님), 3채널, 알파 없음.
   **매 프레임 고정 해상도** `WxH`(예 640×480), JPEG 품질 ~85.
7. **발행 주기:** 녹화 fps 이상, **권장 2배**(녹화 30 → 발행 ~60Hz). 일정 cadence, 배치 금지.
8. **컨트롤러:** 양손 모두 매 메시지 포함. 트래킹 소실 시 `valid:false`(값은 last-known).
9. **gripper:** v1 미전송(lerobot이 0 채움). 후속에 `left.gripper/right.gripper ∈ [0,1]` 추가 시 재합의.
10. **handedness:** 어느 물리 컨트롤러가 `left`/`right`인지 명시.

## 7. 모듈/파일 레이아웃 (신규)

```
src/lerobot/vr/
  __init__.py
  DESIGN.md             # (이 문서)
  vr_messages.py        # 순수 디코드/스키마: VR_STATE_NAMES, VRFrame, decode_image/normalize_quat/poses_to_values/decode_message, build_vr_features
  vr_receiver.py        # VRReceiver + VRReceiverConfig (ZMQ SUB)
src/lerobot/scripts/
  lerobot_record_vr.py  # FrameShifter + vr_record_loop + RecordVRConfig + record_vr() + main()
tests/vr/
  conftest.py           # MockVRPublisher + vr_publisher 픽스처 (합성 pose + 이미지 발행)
  test_vr_messages.py   # 디코드/정규화/스키마 단위 테스트
  test_vr_receiver.py   # 실제 ZMQ 소켓 수신 테스트
  test_record_vr.py     # 시프트 로직 단위 + e2e(녹화→스키마·시프트·gripper) 통합
pyproject.toml          # [project.scripts] lerobot-record-vr = "...:main"  (1줄 추가)

# 실제 구현 반영: 순수 디코드/스키마는 vr_messages.py로 분리, mock PUB 발행자는 conftest.py의 vr_publisher 픽스처로 배치.
```

## 8. 설정 (draccus, 기존 재사용)

```python
@dataclass
class RecordVRConfig:
    dataset: DatasetRecordConfig          # 기존 재사용 (repo_id, fps, num_episodes, episode_time_s,
                                          #              reset_time_s, video, push_to_hub ...)
    vr: VRReceiverConfig                  # 신규 (address, port, timeout_ms, image_color, resolution?)
    shift_action: bool = True             # 1-프레임 시프트
    display_data: bool = False
    display_ip: str | None = None
    display_port: int | None = None
    display_compressed_images: bool = False
    play_sounds: bool = True
    resume: bool = False
```

`DatasetRecordConfig`를 그대로 임베드해 데이터셋 옵션 플러밍을 전부 재사용한다.

## 9. 에러 처리

- **연결:** connect 후 warmup 타임아웃 내 첫 메시지 없으면 명확한 에러 raise(ZMQCamera 패턴).
- **스테일/드롭:** `t_capture`(또는 `seq`)로 신선도 체크. 임계 초과 시 경고 + 드롭 카운트,
  최신값 재사용(녹화 타이밍은 fps 기준 nominal).
- **이미지 디코드 실패:** 경고 + 마지막 정상 프레임 재사용.
- **quaternion:** 수신 시 방어적 정규화(저비용). `valid:false`는 기록하되 경고.
- **루프 지연:** lerobot처럼 1/fps 못 맞추면 경고 로그(`precise_sleep`).

## 10. 테스트 (goal-driven)

- **단위:** base64-JPEG ↔ RGB HWC uint8 round-trip; quaternion 정규화; 스테일 판정.
- **시프트 로직:** pose 시퀀스 입력 → 기록 프레임이 `action[t] == pose[t+1]`, 마지막 1프레임 폐기,
  에피소드 경계 비침투 검증.
- **통합:** `mock_vr_publisher`가 합성 메시지 발행 → `record_vr()` 실행 → 생성된 dataset이
  (a) features 정확(`observation.images.head` / `observation.state(16,)` / `action(16,)`),
  (b) frame_count 정확, (c) `gripper` 열 전부 0, (d) 이미지 shape `(H,W,3)` 검증.
  (비디오 경로는 ffmpeg 필요.)

## 11. 후속 (설계만 열어둠)

gripper 실제값 / head pose state / 실제 로봇 IK 텔레오퍼레이션 확장. 특히 IK 확장 시엔
`RobotKinematics`(placo) + `examples/phone_to_so100`의 EE→joints 체인
(`EEReferenceAndDelta → EEBoundsAndSafety → GripperVelocityToJoint → InverseKinematicsEEToJoints`)을
별도 경로로 붙이면 되고, 현재 ZMQ 스펙(절대 pose)은 그대로 입력으로 재사용 가능.
