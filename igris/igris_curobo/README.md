# igris-ik

Body 관측 추가: [VR publisher 작업 요청서와 Igris 적용 전략](../docs/vr_publisher_arm_tracking_request.md).

자유 base가 WALK_LOW에서 균형을 유지한다는 전제 아래 고정 hand로 박스를 누르는 실기 경로: [VR 진입점과 masterarm 대체 범위](../docs/vr_fixed_hands.md).

> 폴더 이름은 `igris_curobo`(cuRobo 백엔드), 파이썬 패키지·CLI 이름은 `igris_ik` 다. 원본 PyRoki 패키지 `igris/igris_pyroki` 는 그대로 두고 여기서 독립적으로 발전시킨다.


IGRIS-C RCV 모델의 독립적인 상지 IK 라이브러리다. 백엔드는 cuRobo(GPU)이며 URDF,
108개 STL, 31축 기본 자세, cuRobo robot YAML을 wheel에 포함한다. `igris_mit_sim`이나
IGRIS DDS SDK를 import하지 않는다.

현재 VR/ActionChunk 진입점은 **torso 기준 양팔 14축 IK + 별도 waist yaw 명령**을 쓴다.
roll/pitch 명령은 0이며, [입력 계약과 검증 결과](../docs/vr_torso_arm_decoupling_2026-09-13.md)를 참고한다.

라이브러리의 기존 `UpperBodyIK`는 한 번의 solve로 **3 keypoint — torso(HMD, 방향만) + 양손 end-effector 6D pose**를 동시에 만족하도록
waist 3축과 양팔 14축을 푼다(활성 17축). 세 번째 keypoint 는 허리 바로 위의 `torso` 링크이고
HMD 는 그 방향 센서다. 사람 몸통 길이가 로봇과 달라 **위치는 목표에 넣지 않는다**(가중치 0).
입력과 출력은 항상 SDK 순서의 전신 31축이고, 하지 12축과 neck 2축은 cuRobo 모델에서
lock되어 입력 값이 그대로 통과한다. `neck_mode="ik"`(+`third_keypoint="head"`)로 만들면
neck 2축도 함께 풀어 19축이 된다("세 번째 keypoint" 참조).

이 패키지는 `igris_pyroki`에서 개명되었다. PyRoki(JAX) 백엔드를 쓰던 마지막
버전은 git 태그 `igris-pyroki-final`에 있다.

## 설치

cuRobo와 torch는 공용 venv에 소스 빌드로 설치되어 있고 PyPI 버전과 호환되지 않는다.
그 venv 안에서 의존성 해석 없이 설치한다.

```bash
cd ~/workspace/curobo && source .venv/bin/activate
uv pip install -e /path/to/igris/igris_curobo --no-deps
```

`--no-deps`가 필요한 이유는 두 가지다. 이 패키지의 런타임 의존성(numpy, pyyaml,
yourdfpy, pyzmq)은 이미 그 venv에 있고, 해석을 켜면 pip가 CUDA 빌드 torch 위에 PyPI wheel을
덮어써 cuRobo를 망가뜨린다. cuRobo/torch는 이 패키지의 `dependencies`에 넣지 않는다.

선택 extras는 venv에 이미 있는 것만 쓰면 된다.

- `sim` — MuJoCo 재생·영상 (`mujoco>=3,<4`)
- `viz` — Viser 뷰어 (`viser`, `trimesh`)
- `dev` — `build`, `pytest`

GPU가 필수다. `UpperBodyIK()` 생성은 cuRobo solver 2개를 빌드하므로 수 초가 걸린다.
단순 `import igris_ik`는 torch/cuRobo/Viser/MuJoCo를 import하지 않는다.

## 사용

`Pose`는 pelvis/base frame 기준 위치(m)와 `wxyz` quaternion이다. `UpperBodyTargets`는
왼손·오른손 pose와 세 번째 keypoint(`torso` 또는 `head`)를 묶는다. `torso` 를 주지 않으면
`head` 의 **방향**을 목 lock 회전만큼 되돌려 torso 목표로 쓴다(목이 잠겨 있어 두 frame 은
고정 회전만큼만 다르다).

```python
from igris_ik import IKConfig, UpperBodyIK, UpperBodyTargets

ik = UpperBodyIK(IKConfig())
q_sdk = ik.default_configuration()
ik.warmup(q_sdk)                      # CUDA graph compile + rest target 고정

targets = ik.forward(q_sdk)           # 현재 자세의 손·머리·torso pose
result = ik.solve(
    q_sdk,
    UpperBodyTargets(
        left=targets.left.translated([0.0, 0.02, 0.0]),
        right=targets.right,
        torso=targets.torso,          # 방향만 목표. head=targets.head 로 줘도 된다
    ),
)

command = result.q_sdk                # shape=(31,), 항상 사용 가능한 최선의 해
print(result.success, result.reasons, result.diagnostics.solve_time_s)
```

`solve()`는 첫 호출과 `recovery_after_frames`회 연속 실패 뒤에는 다seed global solver를,
그 외에는 직전 해에서 warm start하는 local solver를 쓴다. local solve는
`control_dt_s`와 `velocity_limit_rad_s`로 프레임당 관절 변화량이 제한되므로 목표가
멀면 여러 프레임에 걸쳐 따라간다. `reset()`은 warm start를 버리고 다음 solve를 global로
되돌린다.

### warmup은 선택이 아니다

cuRobo는 rest(retract) cost의 목표 버퍼를 첫 `solve_pose` 때 0으로 할당하고, 그 버퍼가
생기기 전에는 패키지 기본 자세를 꽂아 넣을 수 없다. 그래서 각 solver의 **첫 solve
한 번은 0 rad를 향하는 rest cost로 실행**된다. `warmup(q_sdk)`이 global/local 양쪽에서
그 한 번씩을 대신 소비하므로, 실시간 loop나 재생 시작 전에 반드시 호출한다.
`RealtimeIKSession.start()`와 `GmrUpperBodyReplay(...)` 생성자는 내부에서 warmup을 호출하므로,
실시간 세션·벤치마크·GMR 재생·영상 경로에서는 따로 부르지 않아도 된다.

### 실패의 의미

`solve()`는 예외를 던지지도, 직전 해로 얼어붙지도 않는다. **언제나 찾은 최선의 관절
구성을 돌려준다.** `success`와 `reasons`는 진단이다.

| reason | 뜻 |
| --- | --- |
| `hand_position_residual` | 손 위치 오차 > `max_hand_position_error_m` (기본 8 mm) |
| `hand_orientation_residual` | 손 자세 오차 > `max_hand_orientation_error_rad` (기본 0.08 rad) |
| `head_orientation_residual` | 머리 방향 오차 > `max_head_orientation_error_rad` (기본 0.087 rad) |
| `self_collision` | cuRobo 자기충돌 검사 실패 (`collision_free=False`) |

`IKDiagnostics`는 `solve_time_s`, 좌우 위치·자세 오차, `head_orientation_error_rad`,
그리고 이번 프레임이 global solver였는지(`used_global`)를 담는다. torso 오차 항목과
충돌 거리 값은 없다. 충돌은 `collision_free`/`reasons`로만 보고한다.

호출 측은 실패를 명령 차단이 아니라 품질 신호로 다뤄야 한다. 실시간 세션도 매 샘플
명령을 내보내고 실패는 지표로만 센다.

### 경고: global 복구 프레임의 관절 점프 (알려진 한계)

`diagnostics.used_global=True` 인 프레임 — 첫 solve, `reset()` 직후, 그리고
`recovery_after_frames` 회 연속 실패 뒤의 복구 — 은 직전 해에서 warm start 하지 않고 속도
정규화도 받지 않는다(global solver 는 `optimization_dt=None`, `lbfgs_ik.yml` 의 정규화 항 0).
따라서 그 한 프레임의 `|Δq|` 에는 **상한이 없다**. 아래 측정 결과의 튜닝 전 실행에서 실제로
프레임당 최대 0.672 rad 가 나왔다(같은 실행 p95 는 0.062 rad).

실기를 구동하는 호출 측은 이 프레임을 그대로 명령으로 내보내면 안 된다. `used_global` 을
보고 ramp/slew limit 를 걸거나, `recovery_after_frames=0` 으로 스트림 중 복구를 끄고
`reset()` 을 부른 시점에만 global 이 돌게 해야 한다. 후속 작업은 global 복구에도 속도 제한을
넣는 것이다.

### waist 정책

**2026-09-13 VR/ActionChunk 경로:** `TorsoArmIK`가 torso에서 시작하는 팔 14축만 푼다.
HMD yaw는 LowCmd의 waist yaw로 별도 매핑하고 roll/pitch 명령은 0이다.
기존 `UpperBodyIK`/`SeparatedWaistIK`는 과거 pelvis 기준 도구용 API로 남아 있다.
새 teleop의 입력·안전·검증 내용은 [torso 전환 보고서](../docs/vr_torso_arm_decoupling_2026-09-13.md)를 참고한다.

아래는 기존 `UpperBodyIK`의 동작이다.

waist는 기본적으로 IK가 함께 푼다(`waist_mode="ik"`). 가동역은 **SDK(URDF) 한계에서 2°
마진**만 뺀 값으로 URDF를 패치한다(2026-09-03 변경).

| 관절 | 기본 한계 | URDF 한계 |
| --- | --- | --- |
| `waist_yaw` | ±88° | ±90° |
| `waist_pitch` | −48° … +14.5° | −50° … +16.5° |
| `waist_roll` | ±16° | ±18° |

옛 기본값(yaw ±45°, pitch −20…+10°, roll ±8°)은 목이 고정된 기본 모드에서 너무 좁았다.
몸통 yaw 1.0 rad 입력에서 허리가 0.77 rad에 포화해 손 오차 6.8 mm·팔 비틀림 0.475 rad가
남았고, ±88°에서는 허리 0.99 rad·팔 0.085 rad가 된다. sim WALK_LOW에서 허리 yaw ±1.0 rad
스윕은 균형·추종 모두 정상이었다(팔 든 채 z 0.866→0.863).

`null_space_weight`가 몸통 회전을 waist yaw로 보내는 배분을 결정한다(yaw 0.1로 가장
무르고, pitch/roll은 기본 `neck_mode="fixed"`에서 0.2, `"ik"`에서 1.0이다). waist를 아예
움직이지 않으려면 `IKConfig(waist_mode="fixed")`로 만든다. 이때 waist 3축은 cuRobo
모델에서 lock되어 입력 값이 비트 단위로 보존되고, 활성 관절은 팔 14축(neck까지 풀면
16축)이 된다.

### 세 번째 keypoint

`third_keypoint`가 HMD 방향을 어느 링크에 걸지 정하고, `neck_mode`가 목을 풀지 정한다.

| `third_keypoint` / `neck_mode` | 활성 관절 | 방향 목표 | 진단 `head_orientation_error_rad` |
| --- | --- | --- | --- |
| `"torso"` / `"fixed"` (기본) | 17 = waist 3 + 팔 14 | `torso` 방향 전체, roll 포함 (`torso_axes_weight` `(0,0,0,1,1,1)`, head 는 0) | 두 **torso** frame 사이 전체 각도 |
| `"head"` / `"fixed"` | 17 | `head` 방향 전체, roll 포함 `(0,0,0,1,1,1)` | 두 머리 frame 사이 전체 각도 |
| `"head"` / `"ik"` | 19 = + neck 2 | `head` yaw/pitch만 `(0,0,0,0,1,1)` | 두 frame 전방(+x) 축 사이 각도 |

`third_keypoint="torso"`는 `neck_mode="fixed"`에서만 쓸 수 있다(`ValueError`). 목이 풀리면
머리가 몸통과 따로 돌아 HMD 방향 하나가 둘을 대신할 수 없기 때문이다. 진단 필드 이름은
`head_orientation_error_rad` 그대로지만 기본 모드에서 재는 대상은 **torso** 다.

기본 `neck_mode="fixed"`는 `neck_yaw`/`neck_pitch`를 패키지 기본자세 값으로 lock한다.
하지와 똑같이 입력 `q_sdk`의 neck 2축이 비트 단위로 통과한다. 목이 고정되면 head 링크가
torso에 강체로 붙으므로 **HMD 회전 = torso 회전 = waist 3축**이고, `targets.torso` 없이
`targets.head`만 줘도 된다 — 목 lock 회전(기본자세 목 각도, 실측 1.42°)을 되돌려 torso 목표로
바꾸므로 `forward()` 의 head 를 그대로 넣으면 같은 자세의 torso 로 정확히 되돌아온다. 위치 3축은 목표에서 빠지고 roll을 포함한 방향 전체를 추종하며, 이
모드에서는 waist pitch/roll의 null-space 기본 가중치도 1.0 → 0.2로 낮춰 목표와의 다툼에서
생기는 잔차를 줄인다.

부호는 URDF 축을 따른다. `waist_yaw`는 −z, `waist_roll`은 −x, `waist_pitch`는 −y축
회전이므로, 머리 목표를 pelvis z로 +30° 돌리면 `waist_yaw`가 −30°(측정 −28.5°) 쪽으로,
앞으로 숙이면 `waist_pitch`가 음수 쪽으로 간다. 상한은 위 waist 한계 그대로여서 앞으로
48°(`waist_pitch` −48°)나 좌우 16°(`waist_roll`)를 넘기면 포화하고
`head_orientation_residual`이 뜬다. 30° 머리 yaw에서 남는 ~2° 방향 잔차는 `waist_yaw`
null-space(0.1)가 기본 자세 쪽으로 되당기는 몫이다.

**알려진 한계 — 큰 허리 회전에서의 손 편차.** 손 목표는 pelvis frame 기준이므로 허리가
돌면 팔이 반대로 감아야 하고, 팔이 기본 자세에서 멀어질수록 팔 null-space(rest) 항이
손을 끌어당기는 정상상태 편차가 커진다. 손을 pelvis frame에 고정한 채 머리만 돌려
측정하면 yaw 15°에서 최대 5.8 mm, 25°에서 11 mm, 30°에서 15 mm로 8 mm 문턱을 넘긴다.
문턱을 넘으면 매 프레임 실패 → `recovery_after_frames`회 뒤 global 복구 →
위 "global 복구 프레임의 관절 점프"(측정 0.5 rad)로 이어진다. 손이 몸통과 함께 도는
실제 텔레옵/재생 입력에서는 팔이 rest 근처에 머무르므로 이 편차가 나타나지 않는다
(아래 벤치마크 실패 0건). 여유가 필요하면 `neck_mode="ik"`로 되돌리거나 손 목표를
torso frame 기준으로 만들어 넘기면 된다.

`neck_mode="ik"`(+`third_keypoint="head"`)는 기존 동작이다. 머리는 **방향만, 그중에서도
yaw/pitch만** 추종한다.
`head_axes_weight`가 `(0, 0, 0, 0, 1, 1)`이라 위치 3축과 x축 roll은 목표에서 제외되고,
머리를 x축으로 굴린 목표는 해를 바꾸지 않는다. 진단의 `head_orientation_error_rad`도
두 머리 frame의 전방(+x) 축 사이 각도이므로 roll에 반응하지 않는다.

`torso_yaw`는 `third_keypoint="head"` 전용 선택 힌트다. 주면 torso frame의 yaw를 그 값으로
요구하고, 주지 않으면 seed 자세의 현재 torso pose를 그대로 목표로 쓴다. 기본
`torso_yaw_weight`는 0이므로 힌트를 켜려면 config에서 가중치를 올려야 한다.
`third_keypoint="torso"`에서는 torso 목표가 `targets.torso`(또는 `targets.head` 방향)이므로
이 힌트는 **무시된다**.

## 31축 configuration

`RobotConfiguration`은 waist 3, 왼다리 6, 오른다리 6, 왼팔 7, 오른팔 7, neck 2의
순서다. 이름 기반 입력도 지원한다. 이름 누락·추가, 잘못된 shape, NaN/Inf는
`ValueError`다.

```python
result.q_sdk        # (31,) 전신 명령
result.left_arm_q   # (7,)
result.right_arm_q  # (7,)
```

## 워크스페이스 사전 검사

`FixedWaistWorkspace.igris_default()`는 waist를 고정했을 때의 보수적 도달 영역이다.
어깨 중심 구각(0.14 m … 0.52 m)과 pelvis frame 축 경계의 교집합으로, 최대 반경은
측정한 어깨→`wrist_connector` 체인 길이 약 0.49 m에 여유를 더한 값이다. IK를 부르기 전에
명백히 도달 불가한 목표를 걸러낼 때 쓴다.

## GMR trajectory 재생

GMR pickle에서 `fps`, `root_pos`, `root_rot`, `dof_pos`를 검증해 읽는다. pickle은
로드 중 코드를 실행할 수 있으므로 신뢰할 수 있는 자체 생성 파일에만 사용해야 한다.

각 GMR frame을 동일 URDF로 FK하여 pelvis 기준 양손·머리 pose를 만들고, `UpperBodyIK`로
waist·양팔·neck을 다시 푼다. 하지는 해당 GMR frame을 그대로 통과시킨다.

```python
from igris_ik import GmrTrajectory, GmrUpperBodyReplay, UpperBodyIK

trajectory = GmrTrajectory.load_pickle("igris_teleop_0068.pkl")
ik = UpperBodyIK()
replay = GmrUpperBodyReplay(ik, trajectory)   # 생성자가 warmup 을 대신 호출한다
result = replay.solve_frame(0)
```

Viser에서는 기록된 world root pose에 GMR reference와 IK 재구성 robot을 겹쳐 표시한다.

```bash
igris-gmr-viser /path/to/igris_teleop_0068.pkl
```

MuJoCo에서는 balance controller가 없으므로 pelvis를 고정하고, 30 Hz frame 사이를
보간한 position-PD로 GMR 하지와 IK 상지를 추종한다.

```bash
igris-gmr-mujoco /path/to/igris_teleop_0068.pkl
```

## Standalone Viser ghost

DDS 없이 양손·머리 transform control과 IK ghost만 실행한다.

```bash
python examples/viser_bimanual.py
```

## VR 실시간성 benchmark

실제 Pico/DDS/LowCmd를 연결하기 전에 GMR PKL을 기본 90 Hz tracker stream처럼
wall-clock 재생할 수 있다. 양손·머리 pose는 위치 선형 보간과 quaternion SLERP를
사용한다. IK는 별도 worker에서 실행되며 mailbox에는 가장 최신 입력 하나만 남으므로,
solver가 입력보다 느려도 오래된 frame이 누적되지 않는다.

```bash
igris-vr-realtime-benchmark \
  /path/to/igris_teleop_0068.pkl \
  --tracker-hz 90 \
  --ik-deadline-ms 16.67 \
  --json-output benchmarks/igris_teleop_0068_90hz.json
```

노이즈와 통신 이상을 재현하는 옵션도 제공한다.

```bash
igris-vr-realtime-benchmark motion.pkl \
  --dropout-probability 0.02 \
  --jitter-ms 3 \
  --position-noise-mm 2 \
  --orientation-noise-deg 1 \
  --random-seed 7
```

주요 결과는 solve/sample-age p50·p95·p99·max, source/mailbox drop, deadline miss,
IK failure와 최대 잔차다. `dropped_samples`는 결함이 아니라 latency 누적을 막기 위해
의도적으로 폐기된 stale 입력 수다. `--viser`를 주면 같은 replay를 GMR reference와
latest-only IK ghost로 겹쳐 볼 수 있지만, 같은 프로세스의 CPU를 추가로 쓰므로 성능
측정은 반드시 `--viser` 없이 실행한다.

## HMD ZMQ 스트림 추종

Quest HMD 앱이 컨트롤러 두 개의 pose 를 ZMQ PUB 로 발행하면(`tcp://*:5557` bind, 30 Hz,
single-frame UTF-8 JSON), PC 가 구독해서 그대로 상체 IK 로 추종한다.

```json
{"seq": 1, "t_capture": 1788330000.123456, "t_capture_monotonic_ns": 123456789012345,
 "ee_frame": "robot_base",
 "left":  {"pos": [0.35,  0.22, 0.78], "quat": [0, 0, 0, 1]},
 "right": {"pos": [0.35, -0.22, 0.78], "quat": [0, 0, 0, 1]},
 "head":  {"pos": [0.0,   0.0,  0.82], "quat": [0, 0, 0, 1]}}
```

`pos` 는 robot_base(골반) 좌표계 미터, `quat` 는 **xyzw**(내부 `Pose` 는 wxyz 라 파서가
순서를 바꾼다). `seq` 는 1부터 증가하고, 감소하거나 중복된 메시지는 버리고
`dropped_out_of_order` 로 센다. 단 **수신 타임아웃이 한 번이라도 있었거나 seq 가 30 보다 크게
뒤로 떨어지면** 그 프레임은 낡은 게 아니라 **퍼블리셔 재시작**(앱을 다시 켜면 seq 가 1부터)으로
보고 기준선과 `motion_time_s` 원점을 리셋한 뒤 받아들이며 `stream_resets` 로 센다 — 이게 없으면
재시작 뒤 모든 프레임이 영원히 버려진다. 깨졌거나 스키마에 맞지 않는 프레임도 그 tick 만 건너뛰고
`dropped_malformed` 로 세며 세션은 계속된다(소켓 오류만 예외로 올라온다).
`left`/`right`/`head` 는 모두 골반(root base) 기준이다. `head`(HMD 포즈)와 `gripper`
(파싱만 하고 무시)는 선택 필드이고, `head` 는 예전 이름 `hmd` 로도 받는다(둘 다 있으면
`head` 우선). `ee_frame` 이 `robot_base` 가 아니면 `ValueError` 다.
IK 타깃 링크는 제공된 URDF의 `end_effector_left` / `end_effector_right`이다.
좌우 회전축도 URDF를 그대로 따른다. 라이브 VR은 grip 시점에 각 컨트롤러를 해당 EE의
FK에 보정하므로 동일한 초기 컨트롤러 자세를 강제하지 않는다. 절대 pose 입력과 저장된
목표는 이 EE 기준이어야 한다. 기존 wrist 기준 목표는 `T_ee = T_wrist · T_wrist_ee`로 변환한다.
`igris_ik.assets.hand_tool_transforms()`가 고정 손 자세를 포함한 좌우 변환을 반환한다.
팔 도달 반경은 EE에서 역산한 wrist 위치로 검사하며, scale은 1.0이다.

```bash
# 터미널 1: HMD 대신 GMR 녹화를 같은 스키마로 발행
igris-vr-zmq-fake-publisher /path/to/box_pickup.pkl --hz 30 --loop

# 터미널 2: 구독 + IK 추종 (실기에서는 endpoint 를 tcp://<HMD Wi-Fi IP>:5557 로)
igris-vr-zmq-track tcp://127.0.0.1:5557 --control-hz 30 --duration-s 20 --viser
```

- `--tcp-offset X Y Z QW QX QY QZ`: 컨트롤러 UMI TCP 에서 URDF end-effector로의 고정 변환.
  `T_ee = T_tcp · offset` 으로 합성한다(기본값 없음 = 항등).
- 소켓은 `zmq.CONFLATE=1` 이다. 뒤쪽 IK worker 가 이미 최신 하나만 처리하므로, 수신 큐를
  두면 순간적인 정체가 지연 누적으로 바뀌기만 한다. 정체는 지연 대신 seq 건너뜀으로 나온다.
- `head` 필드가 오면 **방향만** 쓰고 위치는 고정값을 유지한다. 기본 `--keypoint torso`
  에서는 그 방향이 `targets.torso`(위치는 기본자세 FK 의 torso 위치)로도 들어가고, 솔버가
  읽는 것은 이쪽이다. 필드가 아예 없으면 타깃을 기본자세 FK 값으로 **고정**하는데, 이는
  허리가 중립에 머물고 팔만 추종한다는 뜻이다.
- `--keypoint head|torso`(기본 `torso`)로 세 번째 keypoint 를 고른다. `--keypoint torso` 는
  `--neck-mode fixed` 와만 쓸 수 있다(인자 검증에서 거절).
- `latency_estimate_s` 는 `t_capture`(HMD wall clock)와 로컬 수신 시각의 차이다. 두 기기의
  시계가 동기돼 있을 때만 의미가 있는 진단값이다.
- `reference` 는 항상 패키지 기본자세다(스트림에 관절 상태가 없고, 다리·목은 통과만 하면
  된다). 웜스타트는 솔버 내부에서 유지한다.
- `--viser` 는 IK ghost 와 좌/우/머리 타깃 프레임, 잔차·solve 시간을 띄운다. GMR reference
  로봇은 비교할 녹화가 없으므로 표시하지 않는다.

## 로봇 모니터 (실기/sim 상태 동기화 + IK ghost + 양팔 명령)

viser 에서 **측정 자세(불투명)** 와 **IK ghost(반투명 파랑, alpha 0.55)** 를 겹쳐 보며, 손 타깃을 조금씩 옮겼을 때
로봇이 어떻게 따라오는지 관찰·기록하는 도구다. 명령은 명시적 토글 뒤 **양팔 14축만** 나가고,
나머지 17축은 `Arm` 순간의 측정 자세로 홀드한다(`--command-waist` 면 허리 3축도 함께 나간다). 설계는
`igris/docs/superpowers/specs/2026-09-02-igris-robot-monitor-design.md`.

```
 로봇 .183 / igris-sim 컨테이너          DDS 가 되는 환경              cuRobo venv (DDS 없음)
┌──────────────────────┐           ┌────────────────────┐        ┌─────────────────────────┐
│ igris_c 컨트롤러     │ lowstate  │ dds_zmq_bridge.py  │ PUB    │ igris-robot-monitor     │
│  lowstate 400 Hz     ├──DDS─────►│  decimate → JSON   ├─5560──►│  viser 8083             │
│  lowcmd 수신 50 Hz   │           │  --ns / --cmd-types│ 100 Hz │  측정 로봇 + IK ghost   │
│                      │◄─DDS──────┤  워치독 200 ms     │◄─5561──┤  양팔 14축 명령 + CSV   │
└──────────────────────┘ lowcmd    └────────────────────┘ SUB    └─────────────────────────┘
                         50 Hz       (기본 --cmd-types ros)       50 Hz
```

브리지는 **DDS 가 되는 환경**에서, 모니터는 **cuRobo venv**(DDS 없음)에서 돈다. 둘을 잇는 것은 ZMQ JSON
한 프레임이고, 계약은 스펙 §2 에 있다(31축 SDK 순서, `q/dq/tau/mode` + IMU `imu_quat/imu_gyro/imu_acc` 상태
· `q/dq/kp/kd/kinematic_modes` 명령).

| 상태 프레임 필드 | 내용 |
|---|---|
| `q/dq/tau` | 31축 SDK 순서 관절 위치·속도·추정 토크 |
| `mode`, `t_robot` | robotstate 이름 · 로봇 헤더 시계(없으면 `null`) |
| `imu_quat` `[4]` | `LowState.imu_state.quaternion` 그대로 — **wxyz**, IMU 사이트의 세계 자세 |
| `imu_gyro` `[3]`, `imu_acc` `[3]` | 자이로/가속도계 원값(정지 시 가속도 ≈ (−9.8, 0, 0), IMU x 축이 아래) |

IMU 사이트는 base_link(pelvis)에 `quat=(0.7071068, 0, 0.7071068, 0)`(y +90°)로 달려 있어
`R_base = R(q_imu)·R_y(−π/2)`, 투영 중력 `g_P = R_baseᵀ·(0,0,−1)` 이다(출처: 벤더
`igris_c_gmt_public/src/modules/state_handler.cpp:22-43`, sim 에서 base_odom 과 대조해 오차 0.01).
`imu_state.rpy` 는 sim 에서 쓰레기값이라 **전달하지 않는다**. 구버전 브리지에는 이 세 필드가 없고,
그때 `RobotState.imu_quat` 은 `None` 이다(모니터는 중력 정렬을 끈다).

### 브리지 — sim

```bash
cd igris/sim_local
./start_dds_bridge.sh            # docker exec igris-sim, ns=igris_c_001, --cmd-types ros (기본)
tail -f logs/dds_bridge.log      # lowstate ... Hz  pub ... Hz  lowcmd ... Hz  cmd age ... loop_errors 0
docker exec igris-sim pkill -f "dds_zmq_bridg[e]"   # 종료
```

**설계 주기는 상태 PUB 100 Hz(`--state-hz`), lowcmd 50 Hz(`--cmd-hz`)** 다. decimate 가 위상 누적
(`last += period`)이라 1 ms 루프에서도 주기가 밀리지 않는다 — 옛 `= now` 방식은 매 사이클 1 ms 씩
늦게 시작해 100 Hz 가 ~91 Hz(실측 94)로 떨어졌다. **실측값은 언제나 `sim_local/logs/dds_bridge.log`
의 5 초 요약 줄**을 본다(`lowstate / pub / lowcmd / cmd age / malformed / loop_errors`).

컨테이너 IP 는 보통 `172.17.0.2` 이고, 런처가 마지막 줄에 모니터 접속 명령을 그대로 찍어 준다.
`cyclonedds==11.0.1` / `pyzmq` 는 멱등 설치되므로 컨테이너를 다시 만들어도 된다.

**브리지의 명령 게이트** — 신뢰하는 LAN 에 **동시 발행자 1개(모니터)** 를 전제로 한, 사고 프레임에
대한 바닥이다(접근 제어가 아니다. 필요하면 `--bind-host` 로 바인드를 좁히거나 방화벽으로 막는다).
아래 중 하나라도 걸리면 그 프레임은 `malformed` 로 세고 **버려지며, 마지막으로 수용된 명령을 대체하지
않는다**(= 점프 게이트의 기준은 항상 로봇이 실제로 받은 명령):

- 비유한값(NaN/Inf), 음수 게인, 0/1 이 아닌 `kinematic_modes`
- **게인 상한**: 축별 `kp/kd` 가 벤더 홀드값(`sim_local/params_sonic_vendor.yaml`) ×1.5 초과.
  벤더값이 0 인 목 2축은 손목과 같은 45.0/4.5 까지 허용. 모니터 슬라이더 상한이 정확히 이 값이다.
- **점프 게이트**: 마지막 수용 명령 대비 어느 한 축이라도 `--max-step-rad`(기본 0.3 rad) 초과.
  기준은 **살아 있는 스트림의** 마지막 수용 명령이다 — 첫 명령, 그리고 **워치독 창(200 ms)을 넘는
  침묵 뒤의 첫 명령은 면제된다**. 모니터의 `Arm` 은 측정 자세를 슬루 없이 한 번에 홀드 목표로 잡으므로,
  `Disarm` → 조작자 `mode home` → `Arm` 의 재무장 프레임은 홈−무장 거리만큼 튄다. 이 면제가 없으면 그
  프레임이 거부되고, 거부된 프레임은 기준이 되지 않으므로 **이후 모든 프레임이 조용히 거부되는 동안
  워치독이 `mode home` 이전 자세를 50 Hz 로 계속 재발행한다.** 면제 덕에 브리지를 재기동하지 않고
  재무장할 수 있다.

거부된 프레임은 5 초 요약 줄에 `cmd rejected: <사유>` 로 한 번 찍힌다(누계는 `malformed`).

루프 본문은 `try/except` 로 감싸 한 번의 take/publish 실패가 세션을 끝내지 않는다 — 5 초 요약의
`loop_errors` 로 센다(Ctrl-C·SIGTERM 은 그대로 종료).

**`--cmd-types ros` 가 기본인 이유**: 2026-09-02 sim 실측에서 네이티브 cyclonedds 타입(hand-rolled
`simlocal`, IDL `generated`)은 둘 다 컨트롤러 리더의 `DDS_TYPE_CONSISTENCY_ENFORCEMENT`(policy id 24)에
걸려 `LowCmd: 0.000000 Hz` 였고, `igris_c_sdk/msg/LowCmd` 를 쓰는 ROS 경로만 `LowCmd: 50.000000 Hz` 로
수용됐다. 상태 수신은 세 경로 모두 400 Hz 로 정상이다(막히는 건 명령 쪽뿐).

### 브리지 — 실기

현재 VR/action chunk 실기 경로는 [IG17 native SDK 클라이언트](../real_client/README.md)를 사용한다.
Ubuntu 24/Python 3.12 SDK 이미지를 호스트 DDS 네트워크에 연결하며, namespace는 `igris_c_IG17`,
ZMQ는 localhost 5660/5661이다. 현재 VR의 허리 명령을 수용하도록 `--command-waist`를 사용한다.
실기 허리 게인은 벤더 `kp_real/kd_real`, 팔 게인은 MasterArm soft 설정이다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/real_client
ROBOT_NIC=<로봇에_연결된_NIC> ./run.sh probe
ROBOT_NIC=<로봇에_연결된_NIC> ./run.sh bridge
```

기존 `dds_zmq_bridge.py --cmd-types ros`는 ROS 전송 경로다. native SDK 경로와 타입/와이어 토픽이
다르므로 native 연결 검증을 `ros2 topic info`만으로 대신하지 않는다. probe는 구독만 하며,
상태 수신 여부와 실제 LowCmd reader 매칭/명령 수용은 별도로 확인해야 한다.

### 모니터

```bash
cd ~/workspace/curobo && source .venv/bin/activate
igris-robot-monitor --state tcp://172.17.0.2:5560 --cmd tcp://172.17.0.2:5561 \
  --port 8083 --neck-mode fixed --keypoint torso --slew 1.0 --log-dir ~/igris_monitor_logs \
  --command-waist            # 선택: 허리 3축도 명령한다
  # --no-gravity-align       # 선택: 기즈모를 pelvis 프레임 그대로 읽는다(IMU 도입 이전 동작)
```

- **프레임 규약 — 기즈모는 중력 정렬 프레임 `G`, IK 는 pelvis 프레임 `P`.** walker(WALK_LOW)는 부하에
  따라 pelvis 를 기울이는데(sim 실측 pitch −1..+6°, roll ±1.7°), 사람이 주는 타깃은 중력 기준이다.
  그래서 세 기즈모는 `G`(원점 = pelvis 원점, z = 중력 반대, yaw = pelvis 의 yaw)에서 읽고, **솔브
  직전에** 측정 IMU 로 만든 tilt 회전 `R_PG`(= (0,0,1) 을 `−g_P` 로 보내는 최소 회전)로 `P` 로 돌려
  IK 에 넣는다(`p_P = R_PG p_G`, `R_P = R_PG R_G`). FK 결과는 반대로 `G` 로 돌려 기즈모에 놓는다.
  구현은 `src/igris_ik/realtime/gravity.py`, IMU 규약과 출처는 위 상태 프레임 표.
  viser 에서 바닥 그리드와 기즈모가 `G`, 로봇·ghost 는 `/igris/pelvis` 프레임(`R_GP`) 아래라 실제로
  기운 만큼 기울어 보인다. `/igris` 높이는 MuJoCo 창과 같은 방식으로 매 프레임 측정 다리에서 다시
  구해(`_place_on_floor`) 발이 항상 바닥 그리드에 닿는다 — `WALK_LOW` 무릎 굽힘만큼 뜨지 않는다.
  패널 `Pelvis tilt` 가 `pitch/roll` 을 보여 준다.

- **로봇 기울기는 torso IMU 에서 허리 각을 빼서 pelvis 기준으로 표시.** sim IMU 사이트
  (`base_link_imu_site`)는 허리 관절 *위* `torso` 에 달려 있어, 읽은 자세를 그대로 쓰면 허리 각이
  골반 기울기로 섞인다(2026-09-07 실측: `WALK_LOW` 허리 −34° 에서 +30°, 실제 base 는 ≤8°). 그래서
  그리기 직전에 측정 허리 각(FK)을 빼고 남은 yaw-free 기울기만 `/igris/pelvis` 에 준다
  (`pelvis_wxyz_from_torso_imu`) — 발 접지(`_place_on_floor`)와 같은 프레임에서 함께 계산하므로
  로봇은 실제로 기운 채 바닥에 서 있다. `--no-gravity-align` 이어도 표시는 그대로 나온다(플래그는
  타깃 변환만 끈다). 패널 `Pelvis tilt` 와 상태 줄 `tilt=` 도 같은 보정값이다.
  `imu_quat` 이 없으면(구버전 브리지) 항등 변환 + `Last action` 에 `no IMU: gravity align off` 1회.
  `--no-gravity-align` 은 이 변환을 끄고 기즈모를 `P` 로 읽는다(기울기 표시는 그대로 나온다).

- `--command-waist`: IK 해의 허리 3축(`Waist_Yaw/Roll/Pitch`)을 팔과 같은 슬루 한계로 함께 명령한다.
  게인은 벤더 홀드값 그대로(660.63/34.67, 230.58/12.10, 121.51/6.08, 슬라이더 대상 아님)이고,
  추종 오차 게이트에도 허리 3축이 포함된다. 기본은 꺼짐(허리는 `Arm` 스냅샷 홀드).
  **허리를 IK에 열어 둔 채 명령하지 않으면 ghost 와 실기가 어긋난다(실측 0.22 rad).**

- 세 번째 기즈모는 기본(`--keypoint torso`)에서 **torso 기즈모**다. torso 링크 원점(허리 3축 위,
  팔 베이스)에 그려지고 **방향만** 타깃이다. 위치는 무시한 뒤 solve 결과의 torso 위치로 되돌려
  붙인다. `--keypoint head` 면 예전처럼 head 기즈모다.
- 버튼: `Sync IK to robot`(타깃 3개를 측정 자세 FK 로 리셋) / `Arm` / `Follow IK` / `STOP` / `Disarm`,
  체크박스 `Record`(CSV), 슬라이더 `slew_rad_s`(0.1~3.0)와 그룹별 kp/kd(어깨·팔꿈치·손목, 상한 벤더 ×1.5).
- 패널: 제어 모드/트립, 로봇 모드·상태 Hz·지연·송신 수, 팔 14축 (IK−측정) 오차 max/mean, 손 잔차 mm, 게인·슬루,
  마지막 액션(거절 사유), `--command-waist` 일 때 허리 (IK−측정) 오차. 헤드리스에서는 같은 이름의 공개 메서드(`arm()`, `follow()`, `stop()`, `disarm()`,
  `sync_ik_to_robot()`, `set_hand_targets(left, right, third)`, `set_recording()`, `snapshot()`)를
  그대로 부르면 된다(`set_hand_targets` 의 세 번째 인자는 예전 키워드 `head=` 로도 받는다).
- CSV: `<log-dir>/<YYYYmmdd_HHMMSS>.csv`, 163열(`t_wall, seq, mode, trip, ik_q_15..28, cmd_q_15..28,
  q_0..30, dq_0..30, tau_0..30, kp_15..28, kd_15..28, ik_q_0..2, cmd_q_0..2, imu_qw..imu_qz`),
  명령 주기(50 Hz)로 기록. 허리 6열과 IMU 4열은 **끝에** 붙어 있어 기존 열 순서는 그대로다.
  `--command-waist` 가 아니면 `ik_q_0..2` 는 `nan`, `cmd_q_0..2` 는 홀드값이고, IMU 가 없으면
  `imu_q*` 4열이 `nan` 이다(측정 프레임을 나중에 `G` 로 되돌릴 수 있게 남긴다).
- 패널의 `state Hz` 는 **로봇 lowstate 의 seq 증가율**(sim 400 Hz)이다. ZMQ PUB 자체의 속도(≈95 Hz)는
  브리지 로그의 `pub` 값을 본다.

### 안전 규칙

1. **이 도구는 컨트롤러 모드를 바꾸지 않는다.** `mode lowwalk/home/hold` 는 항상 조작자가 기존 ctl 로 준다.
2. **순서는 `Arm` → 그 다음에 조작자가 `mode lowwalk`.** `Arm` 이 먼저 흘러야 WALK_LOW 전환 순간에 명령 공백이
   없다(컨트롤러는 lowcmd 가 ~0.5 s 끊기면 JOINT_HOLD 로 트립한다).
3. **`Arm` 은 그 순간의 측정 자세를 31축 홀드 스냅샷으로 잡는다.** 팔 14축은 슬라이더 게인, 나머지 17축은
   벤더 홀드 게인. HIGH 모드에서 눌러도 로봇은 움직이지 않는다(컨트롤러가 lowcmd 를 세기만 한다).
4. **`STOP` 은 팔 목표를 "마지막 명령값" 에서 동결한다**(측정값이 아니다 — 되튐 방지). 송신은 계속되므로
   로봇은 그 자세를 잡고 있는다.
5. **`Disarm` 은 송신만 멈춘다.** 브리지 워치독이 마지막 명령을 계속 50 Hz 로 재발행하므로 로봇은 홀드를
   유지한다(실측: `cmd age 55.19s STALE ... lowcmd 49 Hz`). 완전 해제는 조작자가 `mode home`.
6. **게이트(FOLLOWING → 홀드로 강등, 사유는 패널 `trip`)**: 상태 수신 끊김 > 0.3 s(`state_timeout`),
   팔 14축(`--command-waist` 면 허리 3축 포함) \|q_cmd − q_meas\| 최대 > 0.5 rad(`tracking_error`), IK `collision_free=False`(`ik_collision`),
   IK 손 잔차 > 5 cm(기본; `igris-vr-teleop-sim` 은 10 cm — 리치 클램프된 목표는 팔을 편 특이점이라 4~6 cm 를 구조적으로 못 좁힌다, 0907 실측) 가 30 프레임 연속(`ik_residual`), 제어 루프 예외(`loop_error`).
7. **`Arm` 은 상태 수신이 0.3 s 이내일 때만 수락한다.** 낡은 프레임으로 무장하면 로봇이 이미 떠난 자세를
   홀드 목표로 잡게 되므로, 거절하고 패널 `Last action` 에 `state stale: age ... s` 를 띄운다(DISARMED 유지).
   측정 자세가 관절 한계를 0.05 rad 넘게 벗어나도 거절한다 — 클램프하면 지금 위치에서 튀는 명령이 된다.
8. **동시에 모니터 하나만 브리지에 연결한다.** 명령 소켓은 인증이 없고 ZMQ SUB 는 모든 발행자를 섞어
   받으므로, 모니터 둘이면 서로 다른 의도가 한 PD 루프에 번갈아 들어간다. 브리지 게이트는 *사고* 프레임에
   대한 바닥이지 접근 제어가 아니다. 붙기 전에 다른 모니터가 떠 있지 않은지 확인한다.
9. **모드는 `mode lowwalk`(`LOW_LEVEL_WALKMODE_ON`, robotstate `ROBOT_STATE_WALK_LOW`)다. `mode low` 가 아니다.**
   이 도구의 홀드는 정적 관절 홀드라 균형을 잡지 못한다. `mode low`(`LOW_LEVEL_JOINT_CONTROL`, 순수 PD)는
   바닥에 선 로봇을 2 s 안에 주저앉히고, `mode lowwalk` 는 컨트롤러 내부 기립 정책이 다리를 잡은 채 외부
   lowcmd 를 팔에 통과시킨다 — 아래 두 실측 참조. `mode walk`(`WALKMODE_ON`)는 또 다른 모드다.

### 실기 사전 점검 체크리스트

한 단계라도 어긋나면 **다음 단계로 넘어가지 말고 원인을 먼저 잡는다.** 1~3 은 로봇으로 나가는 명령이
전혀 없는 구간이다(브리지는 첫 명령을 받기 전까지 아무것도 발행하지 않는다).

1. **로봇 거치/균형 확인.** 겐트리·스탠드에 매달았거나 `mode lowwalk` 의 내부 기립 정책이 실기에서도
   다리를 잡는지 먼저 확인한다(sim 실측만 있음). 이 도구의 홀드는 정적 관절 홀드라 균형을 잡지 못한다
   (아래 sim 실측: `mode low` 에서 주저앉음).
2. **pixi ROS 2 env 에서 브리지 기동** → `ros2 topic info -v /igris_c_IG17/rt/lowcmd` 로 컨트롤러
   Subscription 이 잡히는지(리더 매칭) 확인. 구독자 0 이거나 QoS incompatible 이면 여기서 멈춘다.
3. **브리지 상태 수신 확인.** 로그 요약에 `lowstate ... Hz  pub ... Hz  malformed 0  loop_errors 0`,
   `cmd age never` — 상태는 들어오는데 명령은 아직 없는 상태여야 한다.
4. **모니터 `Sync` → `Arm`(홀드).** `Arm` 은 상태 나이 0.3 s 이내에서만 수락된다. 패널이 `ARMED`,
   `sent` 가 올라가고 컨트롤러 로그에 `LowCmd: 50 Hz` 가 보이는지 확인.
5. **조작자가 `mode lowwalk`.** 순서를 뒤집지 않는다 — `Arm` 이 먼저 흘러야 전환 순간에 명령 공백이 없다.
6. **`Follow IK`, 슬루 0.5 rad/s, 손 타깃은 ±3 cm 씩.** 한 번에 한 손만, 트립(`trip`) 없이 수렴하는지
   보고 다음 이동으로 넘어간다.
7. **끝낼 때 `STOP` → 조작자 `mode home`.** `STOP` 은 마지막 명령값에서 동결(송신 계속), 완전 해제는
   `mode home` 이다. 브리지 종료는 그 다음.

### 첫 실기 권장값

- `--slew 0.5`(rad/s), 손 타깃은 **±3 cm 씩**. 전신 IK 라 한 손만 옮겨도 반대 팔의 null-space 해가 따라
  바뀐다(sim 실측: 왼손 5 cm 에 오른팔 0.0576 rad).
- 게인은 벤더값에서 시작(어깨·팔꿈치 kp 121.51 / kd 6.078, 손목 30 / 3). 슬라이더 상한은 벤더 ×1.5 이고
  변경은 0.5 s 램프다.
- 큰 점프를 주면 warm-start local solve 가 실패해 글로벌 재시도(≈12 ms)로 넘어간다. 그래도 실패하면
  `ik_collision` 으로 홀드에 떨어지는 것이 설계 동작이다 — 도달 불가 영역으로 gizmo 를 끌지 말 것.

### sim 종단 실측 (2026-09-02, `igris-sim` / `igris_c_001`)

브리지(컨테이너) + 모니터(호스트 8083, 슬루 1.0, 벤더 게인) 헤드리스 실행.

| 단계 | 실측 | 판정 |
|---|---|---|
| 브리지 | `lowstate 401 Hz  pub 94 Hz  malformed 0` (pub 은 위상 누적 수정 전 값, 현재 설계 100 Hz) | OK |
| 상태 수신 | `age 13.6 ms`, robot_mode `ROBOT_STATE_HIGH_MOTION_STANDBY`, IK 손 잔차 0.33 mm | OK |
| `Arm`(HIGH 모드) | 6 s / 명령 300건, `sim.log [HIGH_LEVEL_MODE] LowCmd: 50.000000 Hz`, base z 0.8839 불변 | OK |
| `mode low` 후 10 s | z = 0.7094, 0.0484, 0.0484, 0.0483 ×7 (**zmin 0.0483**) | **FAIL** |
| `Follow IK` + 왼손 x +5 cm | IK success·collision_free, 손 잔차 3.76 mm, IK 단계 왼팔 0.1554 rad | OK |
| 명령 수렴(왼팔 명령 → IK 해 0.01 rad 이내) | **0.145 s** (슬루 예측 0.1441 rad ÷ 1.0 rad/s = 0.144 s) | OK |
| 정상상태 \|명령 − 측정\| (팔 14축) | **max 0.0128 rad (0.73°) / mean 0.0022 rad**, 이동 중 최대 지연 0.1056 rad | OK |
| 게이트 | `last_trip=None`, `loop_error=None` (트립 없음) | OK |
| `STOP` | 2.6 s 동안 명령 열 변화 **0.000000 rad**(130행), 모드 ARMED / trip `manual` | OK |
| `mode home` → `Disarm` | `[HIGH_LEVEL_MODE]` 복귀, DISARMED, CSV 2179행 = 50.0 Hz × 43.6 s | OK |

**`mode low` 에서 넘어진 것은 모니터·브리지·게인 문제가 아니다.** 컨트롤러는 우리 목표를 그대로 받았고
(`SlowStartModule ... maxQDelta 0.011 rad, errorJoints: []`, `LowCmd: 50 Hz`), 같은 결과가 이미
`igris/sim_local/logs/spike_hold.json` 에 기록돼 있다(`command_path_ok=true, hold_standing=false,
z_min=0.0459`, note: *open-loop joint hold does not balance the humanoid*). `sim_local/bringup.sh` 도
`mode low` 를 "정책에 인계" 로 정의한다 — LOW 모드에는 HIGH 모드의 `GravityCompensationModule` 이 없어서
벤더 게인(무릎 kp 118.4, 발목 93.4/77.6)으로는 중력 부하를 지탱하지 못하고 다리가 주저앉는다.
게인을 벤더값 밖으로 올리는 것은 검증이 아니라 튜닝이므로 하지 않았다.

따라서 위 추종 수치(수렴·정상상태 오차)는 **넘어진 뒤 바닥에서 다시 `Arm` → `Sync IK to robot` 으로
정지 상태를 만든 뒤** 잰 값이다. 좌팔 정상상태 오차(0.0128 rad)가 우팔(0.0026 rad)의 5배인 것은 접촉
하중일 가능성이 크다. 수렴 시간은 슬루 한계에만 걸리므로 자세와 무관하다. **서 있는 자세의 추종 수치는
균형 정책이 다리를 잡아 주는 구성에서 다시 재야 한다.** 절차 원본과 전체 수치는
`.superpowers/sdd/2026-09-02-igris-robot-monitor/task-5-report.md`.

### sim 실측 2 (2026-09-03) — 답은 `mode lowwalk`

SDK 의 `LOW_LEVEL_WALKMODE_ON`(#6, `ctl.sh mode lowwalk` 로 추가)은 컨트롤러 **내부 기립 정책**이 다리를
잡으면서 외부 `rt/lowcmd` 를 통과시킨다. 서 있는 로봇(HIGH_MOTION_STANDBY)에서 브리지만 띄운 채 실측:

| 단계 | 실측 | 판정 |
|---|---|---|
| `mode lowwalk`, 외부 명령 없음 9 s | robotstate `ROBOT_STATE_WALK_LOW`, 왼쪽 hip pitch −0.38 rad 안정, base z **0.869** | OK |
| 브리지로 31축 벤더 홀드 3 s | 팔 오차 0.001 rad, 왼쪽 hip pitch −0.38 → −0.33(다리 홀드와 내부 정책의 약한 간섭), z 0.861 | OK |
| l_shoulder_pitch −0.4 rad 램프(0.4 rad/s) | 램프 중 오차 **0.044 rad**, 1 s 뒤 정상상태 **0.001 rad** | OK |
| 원위치 램프 후 | 오차 0.001 rad, z 0.859, 모드 유지 | OK |

즉 팔은 우리 명령을 그대로 따르고 로봇은 서 있다. 남은 관찰 항목은 다리 17축 홀드 명령이 내부 정책과
섞이는 방식(hip pitch 0.05 rad 이동, z −1 cm) — 실기 전에 다리 게인 0 으로 보내는 변형을 비교할 가치가 있다.

**주의 — WALK_LOW 는 정지 상태에서 서서히 가라앉는다(2026-09-03 추가 실측).** 외부 명령이 전혀 없어도
z 가 0.859 → 0.856 → 0.852 → 0.844 → 0.836 → 0.823(9 s 간격, 가속) 로 내려가고, 10 분 방치하면 넘어진다
(z 0.33, 1.3 m 이동). 우리 홀드 명령 탓이 아니라 sim 의 내부 보행 정책 자체다. 그래서 절차는
`Arm → mode lowwalk → (2 s) → Follow` 로 전환 직후 ~30 s 안에 끝내고, 끝나면 `mode home` 또는
`SKIP_LOW=1 ./bringup.sh` 로 복구한다.

### sim 실측 3 (2026-09-03) — 양팔 앞으로 나란히 → 복귀 (영상 `sim_local/videos/armsfwd3_viser_sim.mp4`)

`IKConfig(neck_mode="fixed", waist_mode="fixed")`, 타깃 = shoulder pitch −1.45 rad·팔꿈치 −0.1 rad 의 FK 손 포즈를
관절공간 보간(smoothstep)한 원호, 3 s 올림 / 2 s 홀드 / 3 s 복귀 / 2 s 홀드, 슬루 1.0 rad/s, 벤더 게인.

| 구간 | IK 실패 | 손 오차 max | 충돌 | IK − 측정 max | 측정 shoulder / elbow | z |
|---|---|---|---|---|---|---|
| 올림 3 s | 0 / 57 | 7.6 mm | 0 | 0.101 rad | −1.25 / −0.41 | 0.854 |
| 앞 홀드 2 s | 0 / 38 | 7.9 mm | 0 | 0.046 rad | −1.29 / −0.36 | 0.852 |
| 복귀 3 s | 0 / 57 | 7.5 mm | 0 | 0.032 rad | +0.16 / −0.26 | 0.850 |
| 홈 홀드 2 s | 0 / 38 | 3.3 mm | 0 | 0.013 rad | +0.10 / −0.17 | 0.845 |

- **허리를 IK 에 열어 두면 안 된다(팔만 명령할 때).** `waist_mode="ik"` 로 같은 궤적을 주면 IK 가 허리 pitch 로
  손을 맞추고 로봇은 허리를 안 따라가서 ghost 와 실기가 어긋난다(실측 2 회차: IK−측정 0.22 rad). 팔 14축만
  명령하는 이 도구에서는 `waist_mode="fixed"` 가 맞다(CLI 옵션은 아직 없음 — 후속).
- 완전 신전 타깃(shoulder −1.5)은 손 오차 8 mm 경계에 걸려 팔꿈치가 −0.36 rad 굽은 해로 수렴한다. 도달 한계
  안쪽(−1.45)으로 줘도 같은 경향이라 "나란히" 는 팔꿈치가 약간 굽은 모양이 된다.
- viser 헤드리스 녹화(playwright chromium)는 GPU WebGL 플래그 `--use-gl=angle --use-angle=gl-egl
  --ignore-gpu-blocklist` 가 필요하다. 기본(SwiftShader)은 수 초씩 밀려 패널·자세가 실제와 어긋난 영상이 나온다.

## VR 텔레옵 (sim) — `igris-vr-teleop-sim`

아래는 초기 sim 진입점과 과거 실험 기록이다. 현재 `igris-vr-teleop`의 torso 입력,
직접 HMD yaw, roll/pitch 0 계약은 [최신 보고서](../docs/vr_torso_arm_decoupling_2026-09-13.md)를 따른다.

Quest 앱이 발행하는 pose 스트림을 받아 sim_local 안의 IGRIS-C 가 그대로 따라 움직이게 하는 원커맨드다.
위 두 도구(HMD ZMQ 추종 + 로봇 모니터)를 하나로 묶은 것이라 옵션은 스트림 주소 둘(+아래 넷)뿐이고,
나머지(엔드포인트, viser 포트, 슬루 1.0 rad/s, 벤더 soft 게인, 비명령 축 kp=kd=0, 중력 정렬 off)는
sim_local 고정값이다.

- `--mujoco` — 호스트 MuJoCo 창에 측정 로봇 + EE/타깃 프레임을 띄운다(아래 절).
- `--waist` — 허리 3축을 IK 에 열고 명령까지 한다(`waist_mode="ik"`, `command_waist=True`). 스트림의
  `head` **yaw 변화량**이 torso 목표가 되어 로봇이 상체를 돌리고, 몸 기준으로 잡은 손 타깃도 골반 원점을
  중심으로 같이 돈다(아래 6). **기본은 잠금**(위 "sim 실측 3" 참고:
  팔만 명령하면서 허리를 IK 에 열어 두면 ghost 와 실기가 어긋난다).
- `--calibrate-countdown-s` — 재-Arm 뒤 몇 초 있다가 조작자 자세를 잡을지(기본 5, `0` = 즉시).
- `--delta-scale` — 조작자 손 이동 델타에 곱하는 배율(기본 1.0 = 1:1). 로봇 팔 0.485 m 대 사람 팔
  ≈0.65 m 라 2026-09-07 세션은 절반이 도달 불가 프레임이었다. 0.75 로 줄이면 리플레이에서 로봇↔타깃
  p95 가 102 → 80 mm, 0.60 이면 44 mm 로 떨어진다. 회전은 스케일하지 않는다.

```bash
cd ~/workspace/curobo && source .venv/bin/activate
igris-vr-teleop-sim --address 192.168.99.29 --port 5557
```

**전제** — 순서대로 먼저 떠 있어야 한다.

1. sim 스택: `igris/sim_local/up.sh` → `start_sim.sh` → `SKIP_LOW=1 ./bringup.sh`(기립).
2. DDS↔ZMQ 브리지: `igris/sim_local/start_dds_bridge.sh`. 상태가 안 오면 이 명령이 한 번 대신 띄우고
   5 s 더 기다린다(그래도 없으면 에러).
3. Quest 앱이 `tcp://<Quest IP>:5557` 로 PUB 중. 스키마·프레임 규약은 "HMD ZMQ 스트림 추종" 절과
   같다(pelvis 기준, 중력 정렬). 로봇 쪽에서는 **중력 정렬 보정을 하지 않는다** — 타깃을 로봇 골반 프레임
   그대로 읽는 body-relative 방식이라 명령 경로에 IMU 가 없다(벤더 릴레이와 같음). walker 가 기울면 손도
   같이 기운다. 2026-09-04 녹화에서 골반 tilt 10° 변동이 IK 손 타깃을 중앙값 8~11 mm·최대 35 mm 움직이고
   있었다. IMU 는 `--mujoco` 창의 기울기 표시에만 쓴다.

**흐름** — 어긋나면 그 자리에서 사유를 띄우고 멈춘다.

1. `UpperBodyIK(waist_mode="fixed", neck_mode="fixed", third_keypoint="torso")` 빌드 + warmup(≈5 s).
2. 모니터 기동(viser `:8083` — 측정 로봇·IK ghost·타깃 기즈모), 상태 3 s 대기 → 없으면 브리지 → 5 s.
3. 로봇 모드 확인: `HIGH_MOTION_STANDBY`(기립)와 `WALK_LOW` 만 통과. `JOINT_HOLD`/`LOW` 면 거절한다.
4. VR 첫 프레임을 최대 10 s 기다린다(seq 만 찍는다 — 프레임이 오는지만 본다).
5. `sync_ik_to_robot()` → `arm()` → 기립 상태면 `ctl.sh mode lowwalk` 실행 후 `WALK_LOW` 를 5 s 기다림
   → **재-Arm** → `follow()`. 전환 직후 컨트롤러가 스스로 팔을 접기 때문이다(2026-09-05 실측 ~1 rad,
   매번 다른 자세). 그 움직임이 멎을 때까지(0.5 s 동안 상체 전 축 < 0.005 rad, 최대 5 s) 기다렸다가
   `sync_ik_to_robot()` → `arm()` 을 한 번 더 해서 홀드 명령을 **새 자세**로 다시 잡는다. 안 하면
   컨트롤러의 `SlowStartModule`(현재 자세 근처 명령을 기다린다)과 우리 `tracking_error` 게이트(0.5 rad)가
   같이 물려 팔이 세션 내내 안 움직인다. 로그 한 줄 `WALK_LOW entry moved the arms 1.02 rad max;
   settled in 1.4 s -- re-arming at the new pose`, 요약 `entry_arm_delta_rad`(전환이 없었으면 `None`).
6. **델타 캘리브레이션** — 재-Arm 뒤 `--calibrate-countdown-s`(기본 5 s) 동안 1 초마다 카운트다운을 찍고
   (`calibration in 3 s -- stand like the robot: arms relaxed at your sides`), 그 사이 타깃은 계속
   측정 자세에 붙여 둔다(로봇은 안 움직인다). 카운트다운이 끝난 **첫 프레임**의 조작자 자세를 그 순간의
   로봇 FK 자세에 맞춰 0 점으로 잡고 `follow()` 한다. 흡수한 오프셋을 한 줄로 찍는다
   (`calibrated: left offset 0.31 m / 62 deg, right 0.28 m / 58 deg, head yaw 12 deg, delta scale 1,
   body-relative`, 요약 `calibration`/`delta_scale`).
   즉 **조작자 프레임을 로봇 프레임에 절대 정합할 필요가 없다** — 손은 캘리브레이션 이후의 **변화량**만
   따라가고, 그 변화량은 **HMD 기준 몸 프레임에서** 잰다: 각 손을 HMD 위치에서 본 오프셋으로 바꿔 HMD yaw
   만큼 되돌린 뒤(머리 roll/pitch 는 버린다) 그 값의 델타를 쓴다. 그래서 조작자가 **몸을 돌리거나 몇 걸음
   움직여도 손은 몸 기준 그대로**이고, 로봇도 안 움직인다. 2026-09-07 세션(120 s)은 머리 yaw 가 평균 15°
   (최대 45°) 흘러 세계 기준 델타가 양손을 +y 로 0.21/0.27 m 쓸어 갔고, 로봇 오른손이 프레임의 64 % 에서
   몸 중심선 12 cm 안(|y| p50 0.10 m)에 들어와 `r_forearm ↔ torso` 자기충돌 43 프레임을 냈다. 몸 프레임으로
   재면 오른손 |y| p50 0.20 m, 12 cm 안 0 %, 충돌 0 프레임이다.
   손을 재는 그 **몸 프레임 yaw 는 HMD 의 원시 yaw 가 아니라 `TorsoYawEstimator` 가 거른 값**이다:
   HMD 는 머리 yaw 만 주고, 몸통을 돌았는지 흘긋 봤는지는 **손이 따라왔는지**로 가른다 — 왼손→오른손 벡터의
   방위(bearing)가 머리와 같은 쪽으로 |Δψ| 의 절반 넘게 돌면 몸통 회전(signature, |Δψ| > 5°). signature 가
   서면 프레임 yaw 가 머리를 따라가고(EMA 0.25 s), 흘긋 보기는 손을 건드리지 않는다. (머리→양손 중점 방위는
   팔을 내린 시작 자세에서 중점이 머리 축 2 cm 옆이라 0°/180° 로 퇴화해 세션 내내 부호가 뒤집혔다 — 0907 box 시퀀스 실측.)
   `--waist` 면 그 신호로 **허리 yaw 를 IK 밖에서 명령**한다 — |Δψ| > 20° + signature 에서 engage,
   10° 아래에서 release, EMA 0.5 s · 30°/s · ±60° 를 거쳐 `w0 − Δψ` 를 보낸다(SDK `waist_yaw` 양수 =
   로봇 오른쪽 = 세계 yaw 음수). IK 는 어느 쪽이든 허리를 **잠근 채로** 두고, **손·torso 목표는 절대 안 돌린다**
   — 회전은 로봇의 실제 허리가 세계에서 해 준다. 알려진 한계: 흘긋 보면서 양손을 같은 쪽으로 쓸면
   몸통 회전과 구분되지 않는다(3-keypoint 스트림의 한계). 스트림에 `head` 가 없으면 예전 세계 기준 델타로 되돌아간다
   (`DeltaCalibration(body_relative=False)`, 로그 `world-delta`). `--calibrate-countdown-s 0` 이면
   바로 다음 프레임에서 잡는다.
7. 루프: 프레임의 **손 포즈 둘**만 타깃으로 넣고 IK 를 풀어 팔 14축을 명령한다. 허리는 IK 에서 항상 잠겨 있고,
   `--waist` 가 없으면 로봇에서도 Arm 시점 자세 그대로 둔다. 매 프레임 두 가지를 더 거친다.
   - **점프 검사** — 직전에 **채택된** 프레임 대비 손이 0.10 m 또는 30° 넘게 튀면 트래킹 글리치로 보고
     `stop("reference_jump")` 후 그 프레임을 **버린다**(IK 에 안 들어간다). 요약 `reference_jumps`.
   - **리치 클램프** — 타깃이 어깨(P 프레임 `(-0.050, ±0.171, 0.332)`, 2026-09-04 MJCF 실측)에서
     `REACH_M = 0.485 m` 보다 멀면 같은 방향으로 구면 위에 올려 놓는다. 팔을 쭉 편 길이가 0.4865 m,
     기본 자세가 0.4842 m 라 그 사이 값이다 — 더 작게 잡으면(0.46 을 시도했다) 조작자가 움직이기도 전에
     매 프레임 손을 2.4 cm 씩 당긴다. 요약 `reach_clamped`(둘 중 하나라도 걸린 프레임 수).

**IK 연속성 (2026-09-07 리플레이 실측)** — 60 s 조작자 타깃을 폐루프로 되돌려 재본 결과다.

- **전역 재해는 가드를 달아서 쓴다** (`recovery_after_frames=0`, 모니터 `resolve_on_failure=True`
  + `branch_guard_rad=0.5`). 실패 프레임마다 `ik.reset()` + 32-seed 전역 재해를 무방비로 돌리던
  경로가 가끔 **다른 팔 가지**(118°, 잔차 272 mm)로 착지해 분당 111 회 튀었다. 이제 전역 해는 **측정
  팔에서 0.5 rad 안**일 때만 채택하고, 벗어나면 워밍스타트를 되돌려 로컬 해를 그대로 쓴다(상태 줄
  `guard=N`). 전역 재해를 아예 끄면 로컬 해가 얕은 극소점에 눌러앉아 잔차가 ~22 mm 에서 안 내려온다 —
  가드된 재해는 1–3 mm 다. 반복은 기본 100 그대로 둔다: 100·200·300 이 모두 p50 9 mm 로 같았다(리플레이).
- **충돌 프레임은 트립이 아니라 명령 유지다** (`ControlConfig(collision_hold=True)`). 해가 자기충돌
  경계에 앉으면 `collision_free` 가 프레임마다 흔들려 초당 한 번꼴로 `ik_collision` 트립이 났다
  (2026-09-07 세션에서 214 회). 이제 그런 틱은 슬루만 건너뛰고 FOLLOWING 을 유지한다 — 마지막
  충돌 없는 명령이 계속 나간다(상태 줄 `col_skips=N`). 기본값은 `False` 라 실기 모니터는 그대로 트립한다.
- **손 방향 가중치 0.1** (`hand_axes_weight=(1,1,1,.1,.1,.1)`). 1.0 이면 도달 불가한 손목 방향을 맞추려고
  위치를 27 cm 까지 희생한다. 0.1 로 내려 IK 잔차 p95 가 286 → 89 mm.
- **torso 목표는 언제나 고정이다** — 델타 캘리브레이션은 HMD yaw 변화량을 torso 목표에도 손 타깃에도
  넣지 않는다. 허리가 잠긴 채로 넣으면 따라갈 축이 없어 `head_orientation_residual` 이 프레임의 ~95 %
  에서 실패했고, 그것이 위의 전역 재해를 매 프레임 불렀다. `--waist` 는 그 대신 허리 yaw 를 **관절
  명령**으로 따로 보낸다(`RobotMonitor.set_waist_yaw_target`, roll/pitch 는 Arm 스냅샷 유지).

**벤더 구조, 벤더 게인은 아님** — 벤더 마스터암 릴레이(`igris_c_masterarm_node.cpp`)처럼 **팔 14축만** 명령하고
허리는 IK 에서도 잠그고 명령도 하지 않는다(`command_waist=False`). 릴레이의 게인(`softKpKd` 어깨 kp 10/kd 0.05,
나머지 축 kp=kd=0)은 **쓰지 않는다**: 그 값은 실기 감속기 마찰과 실기 컨트롤러에 기댄 것이라 MuJoCo 에서는
허리가 풀린다 — 2026-09-04 실측에서 kp=kd=0 허리가 −71° 로 접히며 로봇이 뒤집혔다. 그래서 팔은 sim 에서 검증된
`ARM_GAIN_INIT`, 비명령 축은 Arm 스냅샷 + 벤더 홀드 게인으로 둔다. soft 프로파일은 `ControlConfig(arm_gains=
VENDOR_SOFT_ARM_GAINS, hold_untracked=False)` 로 남아 있고 실기 검증용이다.

**MuJoCo 창(`--mujoco`)** — viser 는 그대로 두고 호스트에 MuJoCo 창을 하나 더 띄운다. 로봇은 상태
스트림의 측정 관절값으로만 움직이고(운동학만, 물리 없음), 몸체는 밝게·손은 어둡게 다시 칠한다.
골반 기울기는 IMU 에서 허리 각을 빼서 읽고, 매 프레임 발이 바닥(z=0)에 닿도록 base 를 내려놓는다 — `WALK_LOW` 에서는
무릎이 굽어서 고정 높이로 두면 로봇이 떠 보인다. 오도메트리가 없으니 base x/y 는 0 고정, 제자리에 선다.
가는 RGB 축이 **측정 EE**(`end_effector_left/right`), 굵은 RGB 축이 **VR 손 타깃**이다.
venv 에 `mujoco`+`glfw` 가 있어야 한다(`sim` extra). 창을 닫아도 텔레옵은 계속 돈다 — 그리기만 멈춘다.

**상태 줄** — 2 s 마다 한 줄.

```
vr=46 (15.1 Hz) seq=107 | hand=2.3 mm | collision_free=True col_skips=0 | FOLLOWING/trip=none | arm=0.005 waist=-- rad | tilt=0.0/-0.0° | robot=ROBOT_STATE_WALK_LOW sent=154
```

`vr` 누적 수신 프레임 수와 **최근 구간(2 s) 수신 Hz**(홀드 중에는 0 Hz, 재개하면 스트림 Hz 그대로),
`seq` 마지막 시퀀스, `resets` 퍼블리셔 재시작 감지 횟수, `hand` IK 손 잔차 중앙값, `collision_free` IK 충돌 여부,
`col_skips` 충돌로 슬루를 건너뛴 틱 수, `guard` 가지 가드가 되돌린 전역 재해 수(0 이면 안 찍힌다),
`FOLLOWING/trip` 제어 모드와 마지막 강등 사유, `arm`/`waist` 팔·허리 (IK−측정) 최대 오차, `tilt` pelvis
pitch/roll, `robot`/`sent` 로봇 모드와 누적 송신 수. **수신 Hz 가 30 Hz 스트림보다 낮은 것이 정상이다** —
루프가 프레임마다 IK 를 동기로 풀어서 solve 속도(≈15~30 Hz)로 걸러진다. 소켓이 CONFLATE 라 지연이
쌓이는 대신 seq 를 건너뛴다.

**끊김** — VR 프레임이 **1.0 s** 이상 안 오면 `stop()`(팔 목표를 마지막 명령값에서 동결, 송신은 계속)으로
내려가고, 프레임이 다시 들어오면 `follow()` 로 복귀한다(둘 다 로그 한 줄). 요약의 `holds`/`resumes` 가
그 횟수다. **퍼블리셔를 껐다 켜서 seq 가 1 부터 다시 시작해도 그대로 재개한다**(요약 `stream_resets`).

**점프 → 홀드 → 복귀(divergence latch)** — 점프는 한 프레임짜리 글리치가 아니라 **상태**다. 컨트롤러가
트래킹을 놓쳤다가 30 cm 떨어진 곳에서 다시 잡히면 그 자리에 계속 머문다. 그래서 점프를 만나면 홀드로
내려간 뒤 **그 상태를 걸어 잠그고**(점프 검사의 기억은 지운다) 들어오는 모든 프레임을 매핑·클램프해서
측정 손과의 거리만 잰다 — 시작 게이트(0.15 m·120°; 손 회전 가중치 0.1 이라 측정 손은 목표와 50~80° 어긋난 채 잘 따라가므로 45° 는 트립 뒤 복귀를 막았다, 0907 실측) 안에 들어오는 첫 프레임이 새 기준이 되면서
`reference back near the robot: FOLLOWING again` 으로 재개한다(요약 `refollows`). 막혀 있는 동안은
2 초마다 `waiting for hands near the robot's: ...` 한 줄. **조작자가 할 일은 손을 로봇 손 근처로
가져오는 것뿐이다.** (2026-09-07 이전에는 점프 프레임을 버리기만 해서 기억이 갱신되지 않았고, 한 번
놓치면 세션이 끝날 때까지 팔이 얼어붙었다.)

**트립 복귀** — 안전 게이트(`ik_residual`/`ik_collision`/`tracking_error`/`state_timeout`)로
홀드에 떨어지면, 그 조건이 모두 풀린 첫 프레임에 자동으로 `follow()` 로 돌아간다(로그 `trip <사유> cleared:
FOLLOWING again (#n)`, 요약 `refollows`). 판정은 게이트와 같은 값 — IK 충돌 없음, 손 잔차 ≤ 5 cm,
팔 (IK−측정) 오차 < 0.5 rad, 상태 나이 < 0.3 s — **에 시작 게이트가 하나 더 붙는다**: 매핑·클램프까지
끝낸 타깃이 측정 손에서 0.15 m·120° 안에 있어야 한다. 조작자가 로봇에서 멀어진 채로 복귀해 긴 슬루가
무인으로 나가는 것을 막는다. 막혀 있는 동안 2 초마다 한 줄 `waiting for hands near the robot's: left
0.32 m / 38 deg, right 0.05 m / 12 deg`. 끊김 홀드(`manual`)와 `reference_jump` 는 각각 위의 프레임 재개·복귀 경로가 처리한다 — 여기서는
손대지 않는다. 그리고 이 판정은 **버려진 프레임 이후의 낡은 solve 로는 하지 않는다**(그 짝이
2026-09-07 의 재추종 채터링 원인이었다).
트립 사유는 바뀔 때마다 요약 `trips` 에 그대로 남는다.

점프 검사 · 시작 게이트 · 리치 클램프의 아이디어는 ROBOTIS `cyclo_control`(Apache-2.0) 에서 가져왔다 —
`reference_checker_node.cpp`, `vr_controller_node.cpp` 의 startup arming, `arm_retargeting.py` 의
`_project_wrist_to_forearm_length`. 코드는 우리 numpy 구현(`igris_ik/realtime/retarget.py`)이다.

**종료** — Ctrl-C 하면 `stop()` → 요약(수신 프레임·드롭·손 잔차 p50/p95·트립 목록·지속 시간) → 소켓 정리.
**Disarm 하지 않는다**: 브리지 워치독이 마지막 명령을 계속 재발행하므로 로봇은 그 자세를 홀드한다.
완전 복귀는 조작자가 `igris/sim_local/ctl.sh mode home`.

**실기에서는 쓰지 말 것.** 이 명령은 `ctl.sh mode lowwalk` 를 스스로 실행한다 — 모니터의 안전 규칙 1
(도구는 컨트롤러 모드를 바꾸지 않는다)을 일부러 어긴 sim 전용 편의다. 실기는 `igris-robot-monitor` 로
붙고 모드는 조작자가 준다.

헤드셋 없이 확인하려면 GMR 녹화를 같은 스키마로 흘려 넣는다(두 터미널, 둘 다 cuRobo venv):

```bash
# 터미널 1: 가짜 HMD (tcp://*:5557 bind, 허리를 움직이려면 --include-hmd)
igris-vr-zmq-fake-publisher ~/workspace/Project_Humanoid/igris/sim_local/box_pickup.pkl --hz 30 --include-hmd --loop

# 터미널 2
igris-vr-teleop-sim --address 127.0.0.1 --port 5557
```

### 테스트 궤적 — `igris-vr-test-trajectory`

헤드셋도 녹화도 없이 **같은 궤적을 반복** 하고 싶을 때 쓰는 가짜 퍼블리셔다. 키프레임을 관절공간으로 잡고
그 FK 손·머리 포즈를 HMD 스키마로 내보내므로 모든 타깃이 정의상 도달 가능하다. 시작 자세 q0 는
`--state-endpoint`(기본 `tcp://172.17.0.2:5560`)에서 3 s 동안 읽은 **측정값**이고, 안 오면 기본 자세로 떨어진다.

| 구간 | 자세 |
|---|---|
| K1 | 양팔 앞으로 나란히 (shoulder pitch −1.45 rad, 팔꿈치 −0.10 rad) |
| K2 | 팔은 그대로, 허리를 로봇 **오른쪽으로 60°** (`--waist-yaw-deg`, 양수 = 오른쪽) |
| K3 | 허리는 그대로, 팔만 q0 로 내림 |
| K4 | 다시 K2 (팔 나란히 + 허리 오른쪽) |
| K5 | q0 복귀 |

각 구간은 smoothstep 3 s 이동(`--transition-s`) + 2 s 홀드(`--hold-s`), 총 ≈25 s. 끝나면 마지막 프레임을
`--tail-s`(3 s) 더 내보내고 종료한다.

```bash
# 터미널 1: 시작 파일이 생길 때까지 q0 프레임만 내보내며 대기
igris-vr-test-trajectory --start-file /tmp/traj.go

# 터미널 2: 허리까지 열고 받는다
igris-vr-teleop-sim --address 127.0.0.1 --port 5557 --waist

# 터미널 2 가 FOLLOWING 을 찍은 뒤, 터미널 3 에서 한 번
touch /tmp/traj.go
```

대기하는 동안에는 고정 q0 가 아니라 **매 프레임 측정 자세의 FK** 를 내보낸다 — 텔레옵의 IK 타깃이 로봇을
그대로 따라가므로 그 사이 컨트롤러가 팔을 움직여도(WALK_LOW 진입) 타깃이 어긋나지 않는다. 궤적은
**트리거 순간의 측정 자세**에서 만들고, 트리거 뒤 `computing N frames ...`(FK 몇 초) → `playing ...` 순으로
찍힌다. 그래서 touch 는 **텔레옵이 FOLLOWING 을 찍은 뒤에** 한다.

`--start-file` 없이 쓰면 q0 를 1 s 흘린 뒤 바로 재생한다. 진행은 `t=3.0 s  K1 arms forward` 처럼 키프레임마다
한 줄씩 찍힌다.

**좌우가 뒤집혀 보일 때.** 먼저 로봇 없이 스트림만 본다:
`python tools/zmq_probe.py --address <ip> --port <port> --seconds 5 --save probe.jsonl` — 양손을 내리고 서 있으면
JSON `left` 가 로봇의 +y(왼쪽)에 있어야 한다. −y 에 있으면 퍼블리셔가 물리 오른손을 `left` 로 보내는
것(교차)이고, 이건 퍼블리셔가 라벨을 고쳐야 한다. 그 밖에 방향이 뒤틀리면
퍼블리셔의 축 변환(Unity y-up → z-up) 문제다.

## 손 기준 솔버 계열 (`HandIK`)

`UpperBodyIK` 가 항상 허리 3 + 팔 14(+목 2)를 `end_effector_left/right`와 세 번째 keypoint 로
푸는 반면, `HandIK` 계열은 `JOINT_SETS` 가 지정한 관절 부분집합만 `l/r_hand_root` 두 개에
맞춘다. hand_root 는 **좌우 거울 규약**(palm 법선 +X, 손가락 +Z, palm center = hand_root +Z
0.125 m) 위에 정의된 프레임이고, 아래 palm·접촉·grasp 파이프라인 전부가 이 규약을 쓴다.
`UpperBodyIK`의 스트리밍 텔레옵은 2026-09-11부터 URDF의 `end_effector_left/right`를 사용한다.
`BimanualIK(..., tool_frames=HAND_TOOL_FRAMES)`도 동일한 TCP를 선택할 수 있다.
`BimanualTrajectoryPlanner.plan_move_j` / `plan_move_l`은 임의 목표의 오프라인 궤적을 생성한다.
시작 자세·시간축·최종 충돌 경로 검사와 사용 계약은
[AI Worker 알고리즘 검토](../docs/ai_worker_ik_algorithm_audit_2026-09-11.md)에 정리했다.

| 클래스 | 활성 관절 (`joint_set`) | 목표 | 툴 프레임 |
| --- | --- | --- | --- |
| `BimanualIK` = `RealtimeBimanualIK` | 팔 14 (`arms`) | 양손 6D | `hand_root` |
| `WristOrientationIK` | 손목 6 (`wrists`) | 방향만 (`position_axes_weight=(0,0,0)`) | `hand_root` |
| `WristAxisAlignmentIK` | 손목 6 (`wrists`) | 방향, base +Z 둘레 자유 (`rotation_axes_weight=(1,1,0)`) | `hand_root` |
| `WaistAssistedBimanualIK` | 팔 14 + `waist_yaw`(+`waist_pitch`) | 양손 6D + 선택적 palm-facing | `hand_root` |
| `UpperBodyIK` (기존, 불변) | 허리 3 + 팔 14 (+목 2) | 양손 6D + torso/head | `wrist_connector` |

### `HandIKConfig` 기본값이 `IKConfig` 와 다른 이유

- `rest_weight = 1.0`(`IKConfig` 는 5.0). 로컬 솔버가 `lbfgs_ik.yml`(pose 가중 10000/500,
  전역 솔버와 같은 값)로 도는데, 리타깃 yml 의 1000/100 에서는 rest 항이 파지 자세의 팔을
  기본 자세 쪽으로 수십 mm 끌어당겼다. 가중 5.0 은 같은 로컬 솔버에서도 최대 5 mm 를 남겼고,
  1.0 은 ≤ 1 mm, 0.5 는 0 mm 였다.
- `velocity_bounded_local = False`. `solve()` 한 번이 끝까지 수렴한다(3 cm 스텝에서 잔차
  0.06~0.15 mm, p50 9.1 ms / p95 9.7 ms). 속도 bound 를 켜면 같은 3 cm 스텝이 12~24 mm 를
  남기는데, palm·grasp·플래너 호출자는 목표를 cm 단위로 옮기며 한 번에 수렴하기를 기대한다.
  `UpperBodyIK` 는 스트리밍 텔레옵용이라 자기 bound 를 유지한다.

### 잠긴 관절은 시드를 따른다 (재잠금 비용)

비활성 관절은 시드 값에 고정된다. `solve()` 직전 시드의 잠긴 관절이 현재 잠금값과
`lock_tolerance_rad`(기본 1e-4)보다 크게 다르면 cuRobo kinematics 를 재생성해 다시 잠근다
(약 0.3 s). 재잠금은 warm start 를 버리므로 **다음 solve 는 전역 solve** 가 된다. 손목-only
솔버(팔꿈치 시드 −60°)와 측정 자세 기반 프리뷰가 이걸 요구한다. 로봇이 서 있는 프리뷰에서는
사실상 1회다. FK(`forward`)는 31축 전부 활성인 별도 kinematics 로 계산하므로 어떤 q 에도
정확하고 재잠금과 무관하다.

### 회전 축 가중치는 base 프레임이다

`rotation_axes_weight` 는 `q_cur·q_goal⁻¹` 의 벡터부에 곱해진다. 즉 **base(pelvis) 프레임
축**이지 목표 프레임 축이 아니다. `WristAxisAlignmentIK` 의 `(1, 1, 0)` 은 base +Z 둘레
회전을 자유롭게 두는 것이고, pelvis 가 거의 세워져 있을 때 그게 지면 법선이다. 진단은
가중치와 무관하게 **진짜 hand_root Y축 오차**를 보고한다.

### 진단에 `min_collision_distance_m` 이 없다

cuRobo 는 "충돌 없음"만 싸게 준다. 그래서 `HandIKDiagnostics`/`WaistAssistDiagnostics` 에는
원본 PyRoki 의 `min_collision_distance_m` 이 없고, 게이트는 결과의 `collision_free` 다.

### 알려진 도달 한계 — 기본 자세 대신 팔꿈치 시드에서 시작한다

패키지 기본 자세는 팔이 거의 펴져 있다(shoulder→hand 0.508 m, elbow −0.30 rad, 한계 0.0).
cuRobo 의 관절한계 비용이 팔꿈치를 한계 약 0.12 rad 앞에서 세우기 때문에 **기본 자세의 손보다
어깨에서 먼 목표는 10~20 mm 모자란다**. 또 내린 손을 안쪽으로 3 cm 옮기면 hip/thigh 구와
자기충돌한다. palm/grasp 작업은 palm 파이프라인과 프로파일 테스트가 그렇게 하듯
팔꿈치를 굽힌 시드(`hand_ground_alignment.DEFAULT_ELBOW_PITCH_RAD` = −60°)에서 시작한다
— 같은 프로파일이 그 시드에서는 0.06~0.15 mm 로 떨어진다. 원본 PyRoki 가 기본 자세에서
같은 프로파일을 통과한 것은 충돌 모델에 hip 구가 없고 관절한계를 hard constraint 로
걸었기 때문이다.

### Waist-assist

원본의 "팔 먼저, 그다음 허리" 2-stage 대신 **한 번에 푼다**(cuRobo 로컬 솔버 100 반복 +
warm start). 정책은 rest 가중으로 표현한다: `yaw_rest_weight = 1.0`,
`pitch_rest_weight_locked = 50.0`. reach 비 0.75(활성화 시작) 아래에서 pitch 표류는
40회 연속 solve 기준 0.0027 rad 로 측정됐다(`enable_waist_pitch=False` 면 pitch 는 아예
잠긴다). 실패 사유는 `hand_position_residual` / `hand_orientation_residual` / `self_collision`.

```python
from igris_ik import BimanualIK, HandIKConfig

ik = BimanualIK(HandIKConfig())
q0 = ik.default_configuration()
ik.warmup(q0)
hands = ik.forward(q0)                      # HandPoses(left, right) — hand_root
result = ik.solve(q0, hands.left, hands.right)
```

## 양손 palm 파이프라인

순수 기하 + 위 솔버 호출이다. 정본 순서는 네 단계다.

1. `solve_ground_aligned_wrists` — IMU 지면 법선에 hand_root 왼손 −Y / 오른손 +Y 를 정렬한다
   (손목 6축, 팔꿈치 시드 −60°).
2. `solve_ground_aligned_facing_palms` — 양 palm 의 +X 가 서로의 palm center 를 향하게 하고
   손가락 +Z 를 공통 투영 방향에 맞춘다.
3. `solve_minimum_motion_palm_approach` — palm center 중점을 유지한 채 최소 간격(기본 0.10 m)
   까지 대칭으로 접근한다(팔 14축).
4. `solve_parallel_palm_twist` — palm center 를 고정하고 mirrored-Y 축 둘레로 ±90° 평행 회전.

각 단계는 목표만 만드는 `*_hand_root_targets` 함수와 그걸 푸는 `solve_*` 함수로 나뉘어 있고,
`palm_center_poses` / `palm_gap_m` / `palm_facing_diagnostics` 가 진단을 준다.

## Object-centric grasp-lock 텔레옵 — `igris-live-grasp-viser`

DDS 없이 Viser 안에서만 도는 시뮬레이션이다. 상태기계는
`HAND_TELEOP → (Lock) GRASP_ALIGN(0.8 s) → OBJECT_TELEOP → (Unlock, 무점프 재중심) HAND_TELEOP`
이고, lock 시점의 object↔hand 변환을 굳혀(`RigidBimanualGrasp`) 이후 object 포즈에서 양손
목표를 재생성한다(`ObjectCentricBimanualIK` 가 좌우를 원자적으로 수락/거부).
`PalmContactModel` 은 RCV 마찰 클램프 접촉 프레임을 쓰고, `VirtualObjectFusion` 은 두
컨트롤러를 하나의 강체 object 프레임으로 융합하며 조작자 손 불일치를 경고/차단한다.

```bash
igris-live-grasp-viser --box-dimensions-m 0.30 0.20 0.15 --port 8080
```

## VIVE neutral-delta 프리뷰 — `igris-vr-neutral-viser` / `igris-vr-virtual-bridge`

읽기 전용이다. 이 경로는 **자체 ZMQ 패킷 스키마**(`schema_version` 1, role
`chest`/`left_wrist`/`right_wrist`, `wxyz`, `tracking_universe="standing"`)를 쓰고,
`igris-vr-zmq-track` / `igris-vr-teleop-sim` 이 쓰는 Quest `igris_ee_pose_v1` 스트림과
합쳐지지 않는다(합치는 것은 후속 작업). 솔버는 `BimanualIK` 를
`FixedWaistUpperBodyAdapter` 로 감싸 기존 3-pose 세션 인터페이스에 붙인다.

`UpperBodyTargets`(왼손·오른손 + 세 번째 keypoint)는 이 VIVE/텔레옵 스택이 쓰고,
`UpperBodyPoses`(chest·left·right 컨트롤러 포즈)는 grasp 스택이 쓴다. 두 타입이 공존하는
이유가 그것이다.

```bash
# 터미널 1: GMR 녹화를 가상 트래커 패킷으로 발행
igris-vr-virtual-bridge /path/to/motion.pkl --endpoint tcp://127.0.0.1:5555 --tracker-hz 90
# 터미널 2: neutral 캘리브레이션 + 고정 허리 팔 프리뷰
igris-vr-neutral-viser --endpoint tcp://127.0.0.1:5555 --mount-config identity
```

`--robot-source bridge` 를 주면 합성 home 대신 브리지 LowState 를 읽는다. 이 프로세스는
어떤 경우에도 로봇 명령을 만들지 않는다.

## 실기 palm 정렬 프리뷰 — `igris-real-palm-align-viser`

브리지 상태 스트림(`--state`, 기본 `tcp://172.17.0.2:5560`)에서 q 31축과 `imu_quat` 를 읽어
위 palm 파이프라인 4단계를 ghost 로 보여 준다. pelvis 방향은 **torso IMU 에서 측정 허리
회전을 되돌려** 구한다(`realtime.gravity.pelvis_wxyz_from_torso_imu`) — sim/실기 모두 IMU
가 torso 위에 있다는 0905 실측을 반영한 것이다. 읽기 전용이라 명령을 발행하지 않는다.

```bash
igris-real-palm-align-viser --state tcp://172.17.0.2:5560 --port 8080
```

## 양팔 궤적 계획·실행 — `igris-arm-trajectory`

`robot/` 의 프로파일 생성기(`generate_profile`, 병진/회전/원/8자/리사주)와
`BimanualTrajectoryPlanner` 를 브리지 경로로 실제 실행까지 잇는 CLI 다.

플래너는 모든 웨이포인트를 IK 로 미리 풀고, 팔 열에 필터를 건 뒤
(`TrajectoryLimits.smoothing_window_s`, 기본 0.05 s — median-3 + 중심 이동평균)
프레임마다 `ik.forward` 로 다시 검증한다. 보고되는 잔차·속도/가속·시간 스케일은 전부
**필터 뒤** 궤적의 값이다. 플래너에 넣는 솔버는 `BimanualIK(HandIKConfig(recovery_after_frames=0))`
여야 한다 — 궤적 도중의 전역(복구) solve 는 연속이 아니라 분기 점프라서 플래너가
`solver_recovery` 로 거절한다. 평활 뒤에도 솔버 노이즈에서 오는 **가속 바닥이 100 Hz 에서
0.41~0.49 rad/s²**(상한 0.50 의 82~98 %)라, 길거나 빠른 프로파일은 여전히
`time_scaling_failed` 로 떨어질 수 있다.

CLI 는 **50 Hz** 로 계획하고 재생한다(브리지의 팔 컨트롤러가 50 Hz 틱이다. 플래너 자체의
기본값은 100 Hz 그대로다). 절차는 모니터와 같다.

1. 상태 수신 확인 → `sync_ik_to_robot` → Arm.
2. `--sim` 이면 `ctl.sh mode lowwalk` → 안정 대기 → **재-Arm**(WALK_LOW 진입에서 컨트롤러가
   팔을 스스로 굽히므로 기립 스냅샷은 그 사이 어긋난다).
3. 측정 자세를 캡처로 계획 → 요약 출력 → viser ghost 프리뷰.
4. `--execute` 일 때만 재생 → 1 s 5차 블렌드로 캡처 자세 복귀 → 홀드.

로봇 모드가 `HIGH_MOTION_STANDBY` 또는 `WALK_LOW` 가 아니면 Arm 자체를 거부한다.
요약 키: `planned_duration_s`, `time_scale`, `max_position_residual_m`,
`max_joint_velocity_rad_s`, `executed`, `submitted`, `skipped`, `max_lateness_s`,
`tracking_error_rad_p50`, `tracking_error_rad_max`, `trip`.
`--log-dir` 를 주면 `ExperimentRecorder` 가 `metadata.json` + `trace.npz` 를 쓴다. trace 의
`session_state`/`trip` 열이 원본 PyRoki 의 `SessionStatus` 열을 대신한다.

```bash
# 계획 + 프리뷰만 (로봇은 홀드)
igris-arm-trajectory --profile symmetric_forward --amplitude-m 0.02 --duration-s 4 --sim
# 실제 재생
igris-arm-trajectory --profile symmetric_forward --amplitude-m 0.02 --duration-s 4 --sim \
  --execute --log-dir ./igris_arm_experiments
```

## Optional MuJoCo model

```python
from igris_ik.sim import load_fixed_hand_model

bundle = load_fixed_hand_model()
print(bundle.model.nq, bundle.model.nv, bundle.model.nu)  # 31 31 31
```

## cuRobo 모델 재생성

2026-09-13 현재 모델은 **34개 링크, 3,666개 구**다. 양쪽 elbow bracket, forearm,
wrist connector/rod, hand root와 pelvis/양쪽 hip frame·bracket의 15개 링크를 CAD 표면 기준으로 다시 피팅했다.
손은 런타임과 같은 고정 자세(MCP 10°, DIP 0°, CMC/엄지 MCP −60°)를 사용한다.
작은 구를 늘려 돌출과 누락을 함께 줄였으며, collision ignore와 링크당 5 mm 버퍼는 유지했다.
전체 빌더와 `--dense-links`도 같은 피팅 함수를 사용한다. 구 예산은 4,096개다.
`torso`와 좌우 `upper_arm`은 닫힌 CAD 내부 거리에서 1 µm를 뺀 값으로 반지름을
제한하여 구 전체가 CAD 안에 들어간다. 구 수는 각각 571/376/376개다.
내접 구만으로 남는 모서리 틈은 작은 구로 보완하며, 각 구를 4.5 mm 확장하면
분할한 모든 CAD 삼각형이 덮이는지 검사한다. 기본 구의 외부 돌출은 없지만
표면을 완전히 덮지는 않으며, 별도의 링크당 5 mm 런타임 버퍼가 이 틈을 덮는다.
Pelvis/hip은 닫힌 CAD 솔리드의 오목한 부분까지 반영하며, 피팅 여유는 8 mm다.
별도의 런타임 버퍼는 링크당 5 mm 그대로다. 피팅 후 실제 CAD 밖 돌출의 상한
(구 반지름 − 중심의 CAD 내측 여유)은 8.0–10.2 mm이며, CAD 삼각형 전체를 덮는지 검사한다.

```bash
# CPU 재피팅: 기존 모델을 복사한 뒤 지정한 사본만 수정
cp src/igris_ik/data/curobo/igris_c_rcv_hand_pelvis.yml /tmp/igris_collision_candidate.yml
# 몸통·위팔 3개 링크: CAD 내부 피팅 (CPU, 약 1분)
OPENBLAS_NUM_THREADS=1 python tools/refit_upper_body_collision.py \
  --output /tmp/igris_collision_candidate.yml --report /tmp/igris_upper_body_report.json
# elbow부터 손까지의 기존 CAD 피팅
OPENBLAS_NUM_THREADS=1 python tools/refit_lower_arm_collision.py \
  --output /tmp/igris_collision_candidate.yml --report /tmp/igris_collision_report.json
# 저장된 구의 CAD 삼각형 덮임 검사 (파일 변경 없음)
OPENBLAS_NUM_THREADS=1 python tools/refit_lower_arm_collision.py \
  --output /tmp/igris_collision_candidate.yml --check
# Pelvis/hip 5개 링크만 재피팅 (동일 사본)
OPENBLAS_NUM_THREADS=1 python tools/refit_lower_arm_collision.py \
  --output /tmp/igris_collision_candidate.yml \
  --links pelvis,l_hip_frame,r_hip_frame,l_hip_bracket,r_hip_bracket
# 위 명령에 --check를 추가하면 재피팅 없이 해당 링크를 검증한다.
```

기존 구 전체를 보존하는 10 mm 병합 실험은 별도 사본에 출력한다.
새 구의 CAD 돌출 상한만 10 mm로 제한하며, 기존 구는 축소하지 않는다.
`retained_over_limit_count`는 보수적인 거리 상한으로 10 mm를 보증하지 못한
기존 구의 수이며, 실제 돌출을 직접 측정한 값은 아니다. 중심/구 쌍을 탐색하는
탐욕적 병합이므로 전역 최소 구 개수를 보장하지 않는다.

```bash
OPENBLAS_NUM_THREADS=1 python tools/merge_enclosing_spheres.py \
  --input src/igris_ik/data/curobo/igris_c_rcv_hand_pelvis.yml \
  --output /tmp/igris_collision_merged.yml --report /tmp/igris_collision_merge.json
PYTHONPATH=tools python -c 'from merge_enclosing_spheres import self_check; self_check()'
```

구 모델 변경은 다음 프로세스 시작 시 반영된다. 실행 중인 VR에는 자동 적용되지 않는다.
실물 VR 시작 여부는 다시 수신한 hold 자세와 기존 IK·충돌·clutch 검사로 결정된다.
아래의 200/242개 구 및 250개 예산 수치는 이전 피팅의 기록이다.

패키지의 cuRobo robot YAML(`src/igris_ik/data/curobo/igris_c_rcv_hand_pelvis.yml`,
34개 링크 242개 구)은 도구로 재생성한다. GPU가 필요하고 cuRobo venv 안에서 돌린다.

```bash
python tools/build_curobo_model.py \
  --output src/igris_ik/data/curobo/igris_c_rcv_hand_pelvis.yml
```

`--sphere-density`(기본 0.08)는 250개 구 예산 안에 들어가는 최대값이다. 0.10이면
251개로 넘친다. 자기충돌 pruning이 GPU 메모리를 넘기면 `--batch-size`를 줄인다.

`--dense-links`(2026-09-07)는 큰 링크만 다시 피팅해 기존 yaml 에 끼워 넣는다. 기본 밀도의
구각(sphere hull)은 큰 링크에서 메시 AABB 를 2~3 cm 넘겨 부풀어, 팔을 몸 옆에 내린 기본
자세에서 이미 "충돌 5 mm 전"이라 실 텔레옵 120 s 재생에서 2,130 프레임 중 62 프레임이
`collision_free=False` 로 떴다(61개가 `r_forearm`↔`torso`, 침투 중앙값 −4.8 mm). MorphIt 의
protrusion weight 를 10 → 500 으로 올려 `torso`/`pelvis`/`{l,r}_hip_frame` 네 링크를 다시
피팅한 결과 구각 초과가 torso 3.1 → 0.7 cm, pelvis 3.4 → 1.2 cm, l_hip_frame 1.8 → 0.5 cm,
r_hip_frame 2.0 → 0.3 cm 로 줄었고(구 200 → 242개), 기본 자세 최근접 쌍은
`r_forearm`↔`r_hip_frame` +6.0 → +21.1 mm, `pelvis`↔`r_upper_leg` +6.0 → +19.2 mm,
`head`↔`torso` +9.3 → +27.4 mm 로 전부 1.5 cm 이상 벌어졌다. 같은 재생에서 플래그 프레임은
62 → 43 개(전부 `r_forearm`↔`torso`)로 줄었다. 남은 43개는 forearm 구각이 아직 메시를
1.2~1.4 cm 넘기기 때문이고, 예산(250)에 8개밖에 안 남아 이번에는 손대지 않았다.

```bash
python tools/build_curobo_model.py \
  --output src/igris_ik/data/curobo/igris_c_rcv_hand_pelvis.yml \
  --dense-links torso,pelvis,l_hip_frame,r_hip_frame
```

MorphIt 피팅에는 seed 가 없어 전체 재빌드는 모든 링크의 구가 매번 달라진다. `--dense-links`
는 그래서 지정한 링크만 갈아끼우고 나머지 링크·collision matrix·ignore/buffer 는 그대로 둔다.

## cuRobo 고정 커밋과 로컬 패치

백엔드는 `~/workspace/curobo` 의 커밋 `8726021`("fix robot world collision checking and
update api for warp 1.13")에 고정되어 있고, 그 위에 로컬 패치 2건이 적용되어 있다.

1. `curobo/_src/robot/parser/parser_urdf.py` — URDF `<mesh scale>`을 `CuroboMesh`에
   전달한다. 원본 파서는 scale을 버리므로 0.01 스케일로 참조된 몸체 collision 메시가
   100배로 읽혀 충돌 구가 전부 틀어진다.
2. `curobo/examples/getting_started/build_robot_model.py` — `compute_collision_matrix`에
   `--batch-size`를 노출한다. 구가 많은 로봇에서 pruning이 GPU OOM으로 죽는 것을 막는다.

`tools/build_curobo_model.py`는 1번 패치 유무와 무관하게 동작하도록 빌드 전에 메시를
미리 스케일한 임시 URDF 트리를 만들지만, 런타임 파서는 여전히 이 패치가 필요하다.

## 현재 제외 범위

- 환경 장애물 회피 — `IKConfig.scene_model` 훅만 열어 두었고 장면을 채우지 않는다.
  자기충돌만 검사한다.
- 팔↔몸통 접촉의 상단 — `torso`↔`{l,r}_shoulder_bracket`, `torso`↔`{l,r}_upper_arm`,
  `pelvis`↔`{l,r}_hip_bracket` 쌍은 모델의 `self_collision_ignore` 에 수동으로 들어가 있다.
  bracket 링크가 `--sphere-density 0.08` 에서 2 mm 짜리 퇴화 구로 피팅되어 모든 자세에서
  부모 몸체와 겹치기 때문이다. 그래서 **팔이 몸통에 닿는 것은 forearm/wrist/hand 수준에서만
  검출된다.** 어깨 bracket 이나 upper arm 이 몸통을 파고드는 자세는 자기충돌로 잡히지 않는다
  (hip 쌍은 다리가 lock 되어 있어 무의미하다). 후속 작업은 bracket·팔 링크를 고정 seed 로
  더 높은 밀도에서 다시 피팅하고 이 수동 ignore 를 제거하는 것이다.
- MPC / trajectory optimization — 프레임 단위 IK만 제공한다.
- 사람→로봇 캘리브레이션 — Quest/Pico tracker 좌표 정합은 상위 계층 몫이다.
  실시간 연결은 공개 `UpperBodyTargets` 입력 경계를 그대로 재사용한다.
- 병렬링크 가동역 — URDF의 직렬 관절 한계만 쓴다. 실기 병렬링크의 결합 가동역은
  모델링하지 않았다.
- gripper actuation, 자유 pelvis 보행·균형 제어, DDS/LowCmd 및 real robot command.
- PyRoki 원본의 **네이티브 CycloneDDS SDK 경로** — `sdk_transport`, DDS 소유권 상태기계
  `session`, `preflight`, `motion`, `igris-real-viser`, `igris-real-preflight`. cuRobo venv
  (py3.11)에서 SDK(py3.12 ABI)를 못 쓰고, 실기 명령은 이미 검증된 ZMQ↔DDS 브리지 경로
  (`robot_io`/`robot_control`/`robot_monitor`)가 맡는다.
- PyRoki 판 `UpperBodyIK`/`RealtimeUpperBodyIK` — 이 패키지의 cuRobo `UpperBodyIK` 가 대체한다.

## 측정 결과

`igris/sim_local/box_pickup.pkl`(1,397 frame, 30 fps, 31축 `dof_pos`)을 90 Hz tracker
stream 으로 wall-clock 재생한 결과다. pkl 은 git 추적 대상이 아니므로 경로로만 참조한다.

```bash
igris-vr-realtime-benchmark \
  /home/rcv/workspace/Project_Humanoid/igris/sim_local/box_pickup.pkl \
  --tracker-hz 90 --ik-deadline-ms 16.67 --json-output benchmarks/box_pickup_90hz.json
```

| 항목 | 값 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090 (driver 580.95.05) |
| cuRobo | 커밋 `8726021` + 로컬 패치 2건 |
| 충돌 구 | 200개 / 34 링크 |
| `local_num_iters` | 100 |
| `rest_weight` | 5.0 |
| `null_space_weight["arm"]` | 0.08 |

튜닝 전(`arm` 0.15) 값을 비교로 남기고, 세 번째 열은 리뷰 반영(solver 락, torso FK 생략,
rest pin 재고정)을 끝낸 뒤 같은 명령으로 다시 잰 `neck_mode="ik"` 값이다. 마지막 열은
기본값이 된 `neck_mode="fixed"`를 같은 명령으로 잰 값(2회 실행 중 2회차)이다.

| 지표 | 튜닝 전 (arm 0.15, neck ik) | 튜닝 후 (arm 0.08, neck ik) | neck ik (리뷰 반영 후) | **neck fixed (기본)** |
| --- | --- | --- | --- | --- |
| sample scheduled/produced/consumed/published | 4191 / 4191 / 4190 / 4190 | 4191 / 4191 / 4190 / 4190 | 4191 / 4191 / 4191 / 4191 | 4191 / 4191 / 4191 / 4191 |
| solve ms p50 / p95 / p99 / max | 8.400 / 11.801 / 12.840 / 19.390 | 8.854 / 9.527 / 10.279 / 16.671 | 8.591 / 9.221 / 9.776 / 15.954 | **8.212 / 9.140 / 9.857 / 14.998** |
| sample age ms p50 / p95 | 8.774 / 12.298 | 9.202 / 9.927 | 8.914 / 9.577 | **8.579 / 9.556** |
| deadline miss (16.67 ms) | 3 / 4190 | 1 / 4190 | 0 / 4191 | **0 / 4191** |
| IK failure | 1438 / 4190 (34.3%) | 65 / 4190 (1.6%) | 63 / 4191 (1.5%) | **0 / 4191 (0.0%)** |
| 최대 손 위치 잔차 | 16.73 mm | 8.61 mm | 7.57 mm | **7.83 mm** |
| 최대 머리 방향 잔차 | 0.1003 rad | 0.0594 rad | 0.0559 rad | **0.0700 rad** |
| dropped samples (mailbox) / source dropout | 1 / 0 | 1 / 0 | 0 / 0 | **0 / 0** |

neck fixed 열의 1회차는 p50/p95/p99/max 8.029 / 8.293 / 8.959 / 13.227 ms, 실패 0건으로
2회차와 같은 그림이었다. 목을 잠그면 GMR 녹화의 머리 움직임이 허리로 옮겨가고 머리 목표에
roll까지 들어오므로 **최대 머리 방향 잔차는 0.0559 → 0.0700 rad로 커지지만**(문턱 0.087은
그대로 통과) 활성 DoF가 19 → 17로 줄면서 solve 는 오히려 조금 빨라졌고, neck ik 에서 남아
있던 자기충돌 실패 63건이 0건이 되었다. 이 클립의 손 목표는 몸통과 함께 움직이므로 위
"큰 허리 회전에서의 손 편차"는 나타나지 않는다(최대 손 잔차 7.83 mm).

락은 tracker thread 의 FK 와 IK worker 의 solve 를 직렬화하지만, 이 replay 에서 지표를
악화시키지 않았다(p95 9.53 → 9.22 ms). 같은 파동에서 `torso_yaw` 힌트가 없고 가중치가 0일 때
프레임당 torso FK 한 번을 생략한 것이 상쇄분이다.

JSON 스냅샷에는 실패 사유 분해가 없다(미기록). 아래는 `neck_mode="ik"`의 같은 설정에
`on_processed` 콜백만 걸어 따로 잰 실행의 분해다.

| 구분 | arm 0.15 (n=4191) | arm 0.08 (n=4191) |
| --- | --- | --- |
| 성공 | 2745 | 4128 |
| `hand_position_residual` (단독) | 1301 | 0 |
| `hand_position_residual` + `self_collision` | 82 | 0 |
| `self_collision` 단독 | 61 | 63 |
| `head_orientation_residual` | 2 | 0 |
| 손 위치 잔차 median / p95 / max | 5.31 / 13.00 / 17.01 mm | 4.37 / 6.88 / 7.57 mm |
| local / global solve 비중 | 3910 / 281 (6.7% global) | 4190 / 1 (0.0% global) |
| 프레임당 max \|Δq\| p95 / max | 0.062 / 0.672 rad | 0.007 / 0.016 rad |

튜닝 전 실패 34%는 자기충돌이 아니라 8 mm 문턱을 살짝 넘는 손 위치 잔차였고, 빠른
구간이 아니라 느린 구간에 몰렸다(참조 모션 속도 하위 사분위 실패율 48.6% vs 상위
사분위 22.1%). 즉 추종 지연이 아니라 **팔 null-space(rest) 항이 정상상태에서 손을
패키지 기본 자세 쪽으로 끌어당기는 편차**였다. `null_space_weight["arm"]` 을 0.15 →
0.08 로 낮추자 손 위치 잔차 실패가 0이 되고(남은 63건은 전부 자기충돌), 잔차 최대값이
17.0 mm → 7.6 mm 로, 프레임당 최대 관절 점프가 0.67 rad → 0.016 rad 로 줄었다. 실패가
줄면서 global 복구 solve 도 6.7% → 0.0% 로 사라졌고, 그 무리가 만들던 전체 p95 12 ms
꼬리도 함께 없어져 p95 는 9.5 ms 가 되었다(local solve p95 는 두 설정 모두 9~9.7 ms).
더 낮은 값은 `tests/test_ik_solver.py` 가 막는다. 0.05 는 머리만 돌리는 목표에서 waist
yaw 가 5.06°까지 끌려오고(문턱 5°), 0.02 는 연속성이 0.17 rad/step(문턱 0.15), 0.0 은
도달 불가 목표에서 팔이 목표를 벗어나며 프레임당 1.0 rad 점프가 나온다. 0.08 은 세
문턱 모두 여유가 있다(waist bleed 1.88°, 연속성 0.107 rad/step, neck 배분 38.3°).

`local_num_iters` 는 100 을 유지했다. 60 으로 낮추면 local solve p95 는 9.8 → 7.1 ms 로
내려가지만 튜닝 전 기준 전체 p95 는 11.8 → 12.1 ms 로 오히려 나빠졌다. 전체 p95 를
결정하던 것은 반복 수가 아니라 global 복구 solve 비중이었고, 그건 위 잔차 편차를
없애는 쪽으로 해결됐다.

rest 목표는 solver 마다 첫 solve 직후 한 번 고정되므로 `warmup()` 은 필수다(위
"warmup은 선택이 아니다" 참조). local solve 의 속도 제한은 hard clamp 가 아니라
`cur ± v_max·dt` 로 좁힌 cspace 위치 bound 에 걸리는 soft penalty(가중치 1e4)이므로,
목표가 멀면 그 한계를 조금 넘겨서라도 계속 목표 쪽으로 움직인다.

## VLA pose action chunk → joint trajectory

`igris_ik.robot.action_chunk.ActionChunkIK`는 SDK 송신 없이 **chunk 전체를 검증한 관절
궤적**을 만든다. 기존 실험용 `BimanualTrajectoryPlanner`의 자동 시간 늘리기와 달리,
policy의 timestep을 유지하고 불가능한 요청은 `PlanFailure(sample_index, reasons)`로 거부한다.

- `PoseActionChunk.left/right`: `(K, 7)`, **torso 기준 절대** `xyz [m] + wxyz`.
  `frame="torso"`만 허용하며, 과거 pelvis 데이터는 명시적으로 변환해야 한다.
  현재 URDF의 `end_effector_left/right` 기준이며 scale은 1.0이다.
- `waist_yaw`: `(K,)`, **SDK 모터 yaw [rad]**. HMD의 기하학적 yaw를 그대로 넣는 값이 아니다.
  두 EE와 함께 같은 policy가 예측하되 팔 IK의 최적화 변수에서는 제외한다.
- 기본 `dt_s=0.05`, K=16이면 0.8초의 미래. 첫 target은 현재가 아닌 **t=0.05초**다.
- `q_start/dq_start`: 각각 SDK 순서 31개 모터 위치·속도. 새 궤적을 붙일 시점의 명령값이다.
  `q_start[1:3]=0`, `dq_start[1:3]=0`이어야 한다. 압착 중이면 measured q로 대체하지 않는다. 처음 정지한 상태에서만 속도를 0으로 준다.
- `joint_offsets`: 현재 motor → 물리 output angle 보정 31개. FK/충돌에 적용하며 모터 제한은 유지한다.

알고리즘은 **이전 해로 초기화한 cuRobo IK → horizon 전체의 가속도 최적화 → 원래 EE
목표에 대한 FK/제약 재검사**다. 시간 구간마다 일정한 가속도를 적분하므로 q와 dq가
연속인 C1 궤적이 된다. 기본 속도 0.5 rad/s, 가속도 2 rad/s²를 지키며, waist yaw는 각
action 시점에서 정확히 보존한다. 팔 후보와의 거리 및 가속도 크기를 최소화하는 convex
문제를 풀고, URDF·벤더 손목/허리 polygon 제한과 자기충돌 및 8 mm/0.08 rad EE gate를
재검사한다. 관절/polygon 극값은 구간 내부에서도 검사하고, FK/자기충돌은 최대 20 ms 및
최대 0.01 rad 이동 간격으로 샘플링한다. 박스 접촉은 자기충돌에 포함하지 않는다.

```python
import numpy as np
from igris_ik import IKConfig
from igris_ik.realtime.torso_arms import TorsoArmIK
from igris_ik.robot.action_chunk import ActionChunkIK, PoseActionChunk

# 별도 solver를 사용한다. 검증에 사용한 controller-off cost 전체는
# tools/benchmark_action_chunk.py의 IKConfig에 있다.
ik = TorsoArmIK(IKConfig(control_dt_s=.05, recovery_after_frames=0))
ik.lock_to(q_start, joint_offsets=offsets)
ik.warmup(q_start)
planner = ActionChunkIK(ik)
chunk = PoseActionChunk(left_xyz_wxyz, right_xyz_wxyz, waist_yaw_sdk, dt_s=.05)
plan = planner.plan(q_start, dq_start, chunk, joint_offsets=offsets)
q, dq, ddq = plan.sample(np.arange(0., .8, .02))  # 50 Hz 평가; SDK 송신은 하지 않는다.

# 다음 chunk를 0.4초 시점에 붙이는 경우. plan 계산 완료시각과는 별개다.
q_splice, dq_splice, _ = plan.sample(.4)
next_plan = planner.plan(q_splice, dq_splice, next_chunk, joint_offsets=offsets)
```

`plan.q_sdk/dq_sdk`는 초기 상태 포함 `(K+1,31)`, `ddq_sdk`는 `(K,31)`이다.
중간 명령은 반드시 `sample(t)`로 계산한다. 선형 q 보간은 이 궤적의 속도/가속도 계약을
보존하지 않는다. 하체·목 열은 FK를 위한 snapshot이며 **송신 대상이 아니다**.
실행 연결 시 상체 17축만 기존 guarded command 경로에 전달하고, free-base WALK_LOW는
계속 하체를 제어해야 한다. waist roll/pitch 명령은 0이다. `q_start[1:3]`도 0인 명령 상태에서 시작해야 한다.

한계: 전체 pose를 동시에 최적화하는 비선형 trajectory optimizer는 아니다. cuRobo가
선택한 branch 주변에서 시간 방향으로 다듬고, 실패하면 chunk 전체를 반환하지 않는다.
가속도는 구간 경계에서 바뀔 수 있으며 jerk 제한·연속 swept collision 보장은 없다.
양손 상대 자세 강제 제약이나 파지 힘 보장은 추가하지 않는다. 끝 속도를 강제로 0으로
만들지 않으므로 실행기는 다음 chunk 또는 검증된 감속 궤적을 준비해야 한다.

오프라인 재현 (기존 cuRobo venv의 SciPy 사용):

```bash
/home/rcv/workspace/curobo/.venv/bin/python igris/igris_curobo/tools/benchmark_action_chunk.py \
  --output outputs/action_chunk_check
```

이 명령은 GPU FK/IK/제약 검증과 JSON·NPZ 저장만 한다. MuJoCo/실기 송신은 하지 않는다.
실시간 policy 연결에는 observation/action 시각과 실제 splice deadline, 최신 base/관절
상태·backlash 재검사, 늦은 chunk 폐기, 감속 처리가 별도로 필요하다. 오프라인의 C1
연결 통과는 VLA 지연이나 SDK clipping 이후 실제 모터 궤적까지 검증한 결과가 아니다.
