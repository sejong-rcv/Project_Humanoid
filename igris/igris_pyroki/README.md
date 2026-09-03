# igris-pyroki

IGRIS-C RCV 모델의 독립적인 PyRoki 양팔 IK 라이브러리다. URDF, 108개 STL,
31축 기본 자세를 wheel에 포함하며 `igris_mit_sim`이나 IGRIS DDS SDK를 import하지
않는다.

고정-waist 양팔 solver와 torso·양손 3-pose 상지 solver를 함께 제공한다. 입력과
출력은 항상 SDK 순서의 전신 31축이다.

## 설치

```bash
python -m pip install -e .
```

MuJoCo 모델 builder도 사용하려면:

```bash
python -m pip install -e '.[sim]'
```

PyRoki는 현재 검증된 Git commit으로 고정되어 있다. 이 upstream package가 Viser를
의존성으로 제공하지만, 단순 `import igris_pyroki`는 PyRoki/Viser/MuJoCo를 즉시
import하지 않는다.

## 절대 pose IK

`Pose`는 pelvis/base frame 기준 위치(m)와 `wxyz` quaternion이다.

```python
from igris_pyroki import BimanualIK

ik = BimanualIK()
q_sdk = ik.default_configuration()
hands = ik.forward(q_sdk)

result = ik.solve(
    q_sdk,
    left=hands.left.translated([0.02, 0.0, 0.0]),
    right=hands.right,
)

if result.success:
    command = result.q_sdk       # shape=(31,), read-only
    left_arm = result.left_arm_q # shape=(7,)
else:
    print(result.reasons, result.diagnostics)
```

## 기준 자세 대비 delta IK

```python
from igris_pyroki import BimanualIK, PoseDelta

ik = BimanualIK()
q_sdk = ik.default_configuration()
result = ik.solve_delta(
    q_sdk,
    left_delta=PoseDelta([0.02, 0, 0], [1, 0, 0, 0]),
    right_delta=PoseDelta.identity(),
    reference="default",  # 또는 "current"
)
```

- `reference="default"`: package 기본 자세의 좌·우 손 FK를 기준으로 한다.
- `reference="current"`: 호출 시 전달한 `q_sdk`의 좌·우 손 FK를 기준으로 한다.
- delta는 호출마다 기준 pose에 한 번 합성되며 내부적으로 누적되지 않는다.
- 상대 회전은 quaternion 곱으로 합성한다.

## 31축 configuration

`RobotConfiguration`은 waist 3, 왼다리 6, 오른다리 6, 왼팔 7, 오른팔 7,
neck 2의 순서다. 이름 기반 입력도 지원한다. 이름 누락·추가, 잘못된 shape,
NaN/Inf는 `ValueError`다.

도달 불가, residual 초과, 자기 충돌은 정상적인 solve 결과이므로 예외 대신
`success=False`와 안정적인 `reasons`로 반환한다.

## JAX warmup

첫 solve에는 JAX compile 시간이 포함된다. 실시간 loop 전에 명시적으로 warmup한다.

```python
ik.warmup(q_sdk)
```

## Torso + 양손 3-pose IK

`UpperBodyIK`는 pelvis frame의 torso와 양손 pose를 동시에 만족하도록 waist 3축과
양팔 14축을 푼다. 입력 configuration의 하지 12축과 neck 2축은 비트 단위로
보존한다.

```python
from igris_pyroki import UpperBodyIK

ik = UpperBodyIK()
q_sdk = ik.default_configuration()
targets = ik.forward(q_sdk)
result = ik.solve(q_sdk, targets)

print(result.success, result.reasons)
print(result.q_sdk)  # waist + arms solved; legs + neck preserved
```

오프라인 재구성 품질보다 tracker loop의 bounded latency가 중요하면
`RealtimeUpperBodyIK`를 사용한다. 공개 `forward`, `solve`, `warmup`, `reset` 계약은
동일하다. torso로 waist를 먼저 풀고, 계산된 waist를 고정한 상태에서 양 wrist로
양팔을 푼다. JAXLS 반복 예산은 기본적으로 waist 2회, 양팔 3회로 제한된다.

```python
from igris_pyroki import RealtimeUpperBodyIK, RealtimeUpperBodySolverConfig

ik = RealtimeUpperBodyIK()
q_sdk = ik.default_configuration()
ik.warmup(q_sdk)  # 두 stage 모두 JIT compile
result = ik.solve(q_sdk, ik.forward(q_sdk))
```

residual 또는 충돌 검사에 실패하면 `success=False`와 원인을 반환하고, 출력의
waist·양팔은 마지막 정상값을 유지한다. 하지와 neck은 현재 입력 frame 값을 계속
통과시키므로 상지 IK 실패가 하지 replay를 정지시키지 않는다. iteration budget은
필요할 때 `RealtimeUpperBodySolverConfig(waist_max_iterations=...,`
`arm_max_iterations=...)`로 조절할 수 있다.

## GMR trajectory 재생

GMR pickle에서 `fps`, `root_pos`, `root_rot`, `dof_pos`를 검증해 읽는다. pickle은
로드 중 코드를 실행할 수 있으므로 신뢰할 수 있는 자체 생성 파일에만 사용해야 한다.

각 GMR frame을 동일 URDF로 FK하여 pelvis 기준 torso·양손 pose를 만들고,
`UpperBodyIK`로 waist와 양팔을 다시 푼다. 하지와 neck은 해당 GMR frame을 그대로
통과시킨다.

```python
from igris_pyroki import GmrTrajectory, GmrUpperBodyReplay, UpperBodyIK

trajectory = GmrTrajectory.load_pickle("igris_teleop_0068.pkl")
ik = UpperBodyIK()
replay = GmrUpperBodyReplay(ik, trajectory)
result = replay.solve_frame(0)
```

Viser에서는 기록된 world root pose에 GMR reference와 IK reconstructed robot을
겹쳐 표시한다. 현재 CPU 측정에서 전체 1,397프레임 precompute는 약 66초이며,
완료 후에는 기록된 30 Hz로 재생한다.

```bash
igris-gmr-viser /home/tjkim/Downloads/igris_teleop_0068.pkl
```

MuJoCo에서는 balance controller가 없으므로 pelvis를 고정하고, 30 Hz frame 사이를
보간한 position-PD로 GMR 하지와 IK 상지를 추종한다.

```bash
igris-gmr-mujoco /home/tjkim/Downloads/igris_teleop_0068.pkl
```

## Standalone Viser ghost

DDS 없이 transform controls와 IK ghost만 실행한다.

```bash
python examples/viser_bimanual.py
```

## RCV 양손 마찰 클램프 grasp lock

`igris-live-grasp-viser`는 DDS·LowCmd 없이 양손을 박스 양쪽에 정렬하고,
grasp lock 이후 하나의 rigid object로 조작하는 object-centric IK를 검증하는
핵심 시뮬레이션이다. 왼손·오른손의 상태는 항상 하나의 양손 candidate로
판정하며 self-collision, joint limit 등의 hard failure에서 한쪽만 적용하지
않는다.

### 실행

```bash
igris-live-grasp-viser \
  --port 8090 \
  --box-dimensions-m 0.30 0.20 0.15
```

브라우저를 자동으로 열지 않으려면 `--no-browser`를 추가한다. 터미널에
출력된 Viser URL에 접속하면 된다. 박스 크기는 object frame의
`X Y Z` 순서이며 기본값은 `0.30 0.20 0.15 m`이다.

### RCV contact frame

양손은 별도 finger closure 없이 물체의 양쪽을 누르는 마찰 클램프로
정의한다. 각 손의 contact frame은 RCV URDF의 실제 link와 joint axis에서
계산한다.

- contact origin: 비엄지 MCP/palm link `1-6`과 DIP link `1-4` 원점의 중점
- local `+Z`: `1-6 -> 1-4` 손가락 진행축
- DIP hinge axis: PyRoki URDF의 왼손·오른손 DIP joint angular twist
- local `+X`: 손가락 진행축과 DIP hinge axis로 구성한 안쪽 palm normal
- thumb `1-1`/`1-3`: 현재 contact frame 계산에 사용하지 않음

현재 시뮬레이션 hand neutral은 나머지 hand joint를 0 rad에 두고,
제조사에서 엄지 DIP로 부르는 양쪽 엄지 관절을 `-48 deg`로 편 자세다.
URDF 상 현재 캘리브레이션을 적용한 joint name은
`l/r_hand_dof_joint_cmc`이다. 실제 gripper의
clamp-ready joint pose와 실제 접촉 중심을 측정하면
동일 `rcv_friction_clamp_frames(robot, q)` 경계에 해당 `q`를 넣어 다시
캘리브레이션한다.

### 조작 순서와 제어권

1. `HAND_TELEOP`: 진한 왼손 handle과 연한 오른손 handle을 움직여 양손을
   박스 근처로 가져간다. readiness와 pose residual은 advisory며 handle
   제어권을 빼앗지 않는다.
2. 필요하면 `Reset box 35 cm from torso`로 박스를 torso `+X` 0.35 m에
   배치한다. `Place controllers at grasp sites`는 양 controller를 현재 nominal
   contact frame에 배치하는 시뮬레이션 보조 기능이며 필수 단계는 아니다.
3. `Grasp lock`을 누르면 전체 0.8초 동안 `current -> pregrasp -> contact`를
   수행한다. pregrasp는 각 contact의 바깥쪽 normal로 0.08 m 떨어진
   자세이며, 각 구간은 minimum-jerk position interpolation과 quaternion SLERP를
   사용한다.
4. 실제 이동 전에 경로를 10개 sample로 preflight한다. 전 구간의 양손 IK가
   hard gate를 통과할 때만 `GRASP_ALIGN`으로 전환한다.
5. contact에 도달하면 `OBJECT_TELEOP`으로 전환되고 양손 handle 대신 박스의
   `desired object 6D` handle이 제어권을 갖는다. 박스와 양손은 lock 시점의
   rigid transform을 유지하며 같이 움직인다.
6. `Unlock`을 누르면 현재 로봇 자세에서 controller reference를 다시 잡고
   `HAND_TELEOP`으로 복귀한다.

모드별 제어권은 `HAND_TELEOP=left+right controllers`,
`GRASP_ALIGN=contact aligner`, `OBJECT_TELEOP=desired object 6D handle`,
`FAULT_LOCKED=none`이다. waist roll/pitch는 묶고 waist yaw만 조금의 손 이동부터
보조하며, shoulder roll은 Home 자세 쪽 soft bias를 유지한다.

### 실패와 복구

- preflight 또는 정렬 중 self-collision·joint limit·solver invalid가 발생하면
  양손 candidate 전체를 거부하고 박스 lock을 캡처하지 않는다.
- preflight 실패는 `HAND_TELEOP`에 남는다. `Recover hand control`을 누르면
  마지막 정상 로봇 자세에서 controller reference를 재설정하므로 사용자가
  다른 접근 자세를 다시 시도할 수 있다.
- source/session 변경 같은 hard source fault는 `FAULT_LOCKED`로 전환한다. 원인을
  제거한 뒤 `Reset fault`로 새 reference를 캡처한다.
- orientation/position residual과 operator closure 불일치는 현재 가능성 검토를
  위한 advisory다. 단, collision·joint limit·invalid solution은 계속 hard gate다.

이 명령은 robot transport, DDS subscriber/publisher, LowCmd streamer를 생성하지 않는다.
현재 검증 범위는 RCV URDF를 사용한 PyRoki kinematic simulation과 Viser
시각화이며, 실제 접촉·마찰·토크·gripper closure를 검증한 것은 아니다.

## VR 실시간성 benchmark

실제 Pico/DDS/LowCmd를 연결하기 전에 GMR PKL을 기본 90 Hz tracker stream처럼
wall-clock 재생할 수 있다. torso와 양 wrist pose는 위치 선형 보간과 quaternion
SLERP를 사용한다. IK는 별도 worker에서 실행되며 mailbox에는 가장 최신 입력 하나만
남기므로, solver가 입력보다 느려도 오래된 frame이 누적되지 않는다.

```bash
igris-vr-realtime-benchmark \
  /home/tjkim/Downloads/igris_teleop_0068.pkl \
  --solver realtime \
  --tracker-hz 90 \
  --ik-deadline-ms 16.67 \
  --json-output benchmarks/igris_teleop_0068_realtime_90hz.json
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

주요 결과는 solve/sample-age p50·p95·p99·max, source/mailbox drop,
deadline miss, IK failure와 최대 pose residual이다. `dropped_samples`는 결함이
아니라 latency 누적을 막기 위해 의도적으로 폐기된 stale 입력 수다. Phase 1은
read-only benchmark이며 DDS, LowCmd, MuJoCo PD 또는 actuator command를 전혀
사용하지 않는다. metric percentile 원본은 최근 10,000개 scalar sample로 제한되어
장시간 실행에서도 메모리가 무한 증가하지 않는다.

`--solver realtime`이 기본값이며, 비교가 필요하면 `--solver quality`로 기존
17축 동시 solver를 선택할 수 있다. `igris_teleop_0068.pkl` 전체 4,191개 90 Hz
sample을 이 CPU에서 실행한 Phase 2 결과는 solve p50/p95/p99/max
11.37/13.50/14.58/17.20 ms, IK 실패 0회, 16.67 ms deadline miss 2회였다. 최대
손 position residual은 1.416 mm였다. 원본 측정 JSON은
`benchmarks/igris_teleop_0068_realtime_staged_90hz.json`에 있다.

### Realtime Viser overlay

같은 90 Hz replay에서 원본 GMR robot과 latest-only IK 결과를 겹쳐 보려면
`--viser`를 사용한다. 회색 반투명 robot은 GMR reference, 파란색 robot은
realtime IK ghost이며 torso와 양 wrist target frame, residual, solve time,
sample age, failure와 sequence gap을 함께 표시한다. 두 robot은 보간된 동일 GMR
root pose 아래 배치된다.

```bash
igris-vr-realtime-benchmark \
  /home/tjkim/Downloads/igris_teleop_0068.pkl \
  --solver realtime \
  --tracker-hz 90 \
  --ik-deadline-ms 16.67 \
  --viser \
  --port 8080
```

Viser URL은 터미널에 출력되며 로컬 기본 브라우저도 연다. Viser mesh 갱신은 IK
worker와 분리된 30 Hz latest-only renderer에서 수행되어 시각화 frame이 쌓이지
않는다. 다만 같은 프로세스의 CPU를 추가로 사용하므로 `--viser` 실행에서 출력되는
latency는 성능 자격 수치로 사용하지 않는다. 성능 측정은 반드시 `--viser` 없이
실행한다.

## VIVE neutral-delta read-only preview

VIVE Tracker 3.0용 첫 단계는 **명령을 내보내지 않는** 상지 preview다. SDK GUI의
`Home` 자세를 로봇 neutral로 두고, chest·왼손목·오른손목 tracker의 2초 평균을 VR
neutral로 캡처한다. 이후 chest 기준 양 wrist의 pose 변화량만 fixed-waist 양팔 IK로
보낸다. waist·하지·neck은 캡처한 로봇 neutral에 고정된다.

VR 의존성은 현재 PyRoki와 함께 검증한 Viser 범위를 유지한다.

```bash
python -m pip install -e '.[vr]'
```

실제 tracker 대신 기존 GMR pickle을 90 Hz virtual tracker stream으로 재생하려면 두
터미널을 사용한다.

터미널 1:

```bash
igris-vr-virtual-bridge \
  /home/tjkim/Downloads/igris_teleop_0068.pkl \
  --tracker-hz 90 \
  --endpoint tcp://127.0.0.1:5555
```

터미널 2:

```bash
igris-vr-neutral-viser \
  --endpoint tcp://127.0.0.1:5555 \
  --robot-source nominal \
  --target-rate-hz 100
```

`nominal`은 SDK GUI의 low-level Home 관절값을 시뮬레이션할 뿐이며 측정된 로봇 검증이
아니다. virtual bridge는 `virtual-chest`, `virtual-left`, `virtual-right` identity
mount를 사용한다. Viser에서 `Capture robot neutral`을 확인하고 `Begin VR neutral`
뒤 2초 동안 자세를 유지한 다음 `Capture VR neutral`, `Start preview` 순으로 누른다.
fault가 나면 `Reset` 후 두 neutral을 모두 다시 캡처한다.

실제 로봇 LowState와 물리 VIVE bridge를 연결할 때는 Python 3.12 SDK Pixi 환경에서
다음처럼 monitor-only viewer를 실행한다. `vive_mounts.json`에는 실제 세 tracker의
고유 serial, tracker-to-body/wrist pose와 standing universe의 축 회전 행렬을 넣어야
한다.

```bash
export CYCLONEDDS_URI="file://$(realpath ../cyclonedds.xml)"

pixi run igris-vr-neutral-viser \
  --endpoint tcp://127.0.0.1:5555 \
  --mount-config /path/to/vive_mounts.json \
  --robot-source sdk \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --target-rate-hz 100
```

이 명령은 LowCmd publisher나 streamer를 생성하지 않는다. SDK mode의 LowCmd는
상태 관찰을 위한 no-op subscriber일 뿐이고, 생성된 100 Hz 관절 target은 파란 ghost와
로그에만 반영된다. 물리 VIVE/OpenVR 수신, tracker mount 보정, 실로봇 LowState 기반
preview는 아직 현실에서 검증되지 않았다. VR target을 LowCmd로 보내는 경로는
의도적으로 구현하지 않았으며, 향후 추가하려면 먼저 현재 README의 공격적 양팔
trajectory 실기 gate를 통과하고 별도의 command activation 설계를 승인해야 한다.

이 기능의 `viser>=1.1.0,<2` 및 `pyzmq>=26,<28` 범위는 `vr` extra가 관리한다.
고정된 PyRoki commit은 `viser==0.2.23`을 요구하지 않는다. `igris_c_sdk` native
extension은 현재 Python 3.12 ABI이므로 일반 Python 3.13 환경과 혼용하지 않는다.

### TODO / 다음 검증 단계

아래 항목은 위에서 아래 순서로 진행한다. 앞 단계의 완료 조건을 만족하기 전에는
다음 단계, 특히 VR target의 LowCmd 발행으로 넘어가지 않는다.

- [x] **가상 tracker read-only 검증**
  - GMR pickle을 90 Hz tracker packet으로 재생하고 fixed-waist IK와 100 Hz target
    generator를 Viser ghost로 확인했다.
  - jitter, dropout, 150 ms timeout, latest-only queue, 속도·가속도 제한과 fault-lock을
    자동화된 replay campaign으로 검증했다.
  - 이 결과는 물리 VIVE 또는 현실 로봇 검증을 의미하지 않는다.
- [ ] **물리 VIVE/OpenVR tracker bridge 구현 및 식별 검증**
  - standing tracking universe에서 chest·왼손목·오른손목 Tracker 3.0 pose를 읽어
    현재 schema-version-1 ZMQ packet으로 전달한다.
  - tracker serial과 semantic role의 대응이 재연결·프로세스 재시작 후에도 유지되는지
    확인한다.
  - packet sequence, source timestamp, validity와 90 Hz 수신율을 기록한다.
- [ ] **tracker mount 및 neutral calibration 검증**
  - 실제 serial, tracker-to-body/wrist transform과 VR-to-robot 축 회전을
    `vive_mounts.json`으로 확정한다.
  - SDK GUI `Home`에서 robot neutral을 캡처하고, 2초간 정지한 VIVE 자세로 VR
    neutral을 캡처한다.
  - 공통 chest 이동이 wrist target에서 상쇄되고 좌·우 translation/rotation 방향과
    크기가 의도와 일치하는지 확인한다.
- [ ] **LowState 기반 read-only 현실 로봇 preview**
  - [x] Python 3.12 SDK 환경에서 solid measured robot의 관절이 실제 LowState를
    반영하는지 확인했다.
  - [ ] `rt/lowstate`의 내장 `LowState.imu_state().quaternion()`으로 호이스트 상태의
    전신 root 기울기가 실제 로봇과 지속적으로 일치하는지 확인한다. 내장 `rpy()`는
    실측상 degree이므로 직접 사용하지 않고 quaternion에서 radian 회전을 계산한다.
    pelvis-root 모델에서는 torso 기준 IMU의 고정 장착 회전 `(0°, 90°, 0°)`과 현재
    waist pitch/roll/yaw 회전을 원시 IMU quaternion에서 역으로 제거해 pelvis 자세를
    복원한다. IMU z에서 관측되는 yaw drift는 현재 그대로 표시하며, 실제 호이스트
    자세와의 지속 일치 여부가 확인되기 전까지 이 항목은 완료로 표시하지 않는다.
  - [ ] `--robot-source sdk` VR preview에서 amber IK와 blue generated ghost만 움직이며
    LowCmd publisher·streamer가 생성되지 않음을 로그와 DDS 관찰로 확인한다.
  - [ ] neutral 이탈, tracker timeout, serial/session 변경과 IK 실패가 자동 복귀 없이
    fault-lock되는지 시험한다.
- [ ] **기존 양팔 trajectory의 현실 로봇 안전 gate 완료**
  - 아래 `첫 실기 테스트 순서`에 따라 preflight, 무부하 Activate, 작은 단일 팔 이동,
    양팔 translation, rotation 및 결합 profile 순으로 수행한다.
  - command/measured 오차, fault, deadline miss와 실험 trace를 검토하고 현실 검증
    결과를 README에 기록한다.
  - 이 단계가 끝나기 전에는 현재 feature branch를 병합하거나 VR command 경로를
    구현하지 않는다.
- [ ] **센서 통합 후 통신·주기 한계 재측정**
  - VIVE tracker와 향후 센서 데이터를 함께 수신하는 조건에서 end-to-end sample age,
    IK solve time, target generator lag, LowState/LowCmd rate와 recent misses를 측정한다.
  - 현재 검증한 100 Hz command rate를 기준으로 시작하고, 측정 전에는 더 높은 주기를
    운용 요구사항으로 두지 않는다.
- [ ] **하지 controller와 상지 controller의 command ownership 설계**
  - 하지 controller가 동작하는 동안 상지 controller가 오래된 full LowCmd를 다시
    보내지 않도록 단일 writer 또는 명시적인 arbiter 구조를 결정한다.
  - 축별 소유권, timestamp/freshness, stale 상지 target 처리, fault 시 hold/release와
    controller handover 규칙을 먼저 문서화한다.
  - 현재의 “캡처 시점 하지 LowCmd 고정” 방식은 독립 하지 controller와 동시에
    사용하지 않는다.
- [ ] **VR target → LowCmd command 경로 설계 및 별도 승인**
  - 앞의 물리 tracker, read-only preview, 양팔 실기 gate와 ownership 설계가 모두
    완료된 뒤에만 진행한다.
  - read-only session과 command session의 경계를 유지하고, Preview와 Execute 사이에
    별도의 activation, workspace, dynamics, timeout 및 E-stop 운용 gate를 둔다.
  - 구현 후에도 가장 작은 단일 팔 변위부터 단계적으로 현실 검증한다.
- [ ] **후순위 기능**
  - gripper 조작과 hand command를 별도 subsystem으로 추가한다.
  - 하지 RL controller, balance, 자유 pelvis 상태와 전신 arbiter를 통합한다.
  - 이 항목들은 fixed-waist 상지 VR command 검증 범위에 포함하지 않는다.

## Real robot Viser + CycloneDDS

> **현실 로봇 검증 상태 (2026-08-30)**
>
> 기존의 제한적인 단일 팔 왕복·3축 translation 및 LowCmd 주기 시험은 별도로
> 수행됐지만, 아래에 설명한 새 양팔 6-DoF profile과
> `Plan → Preview play → Execute → Return to capture → Release control` 전체 절차는
> 아직 현실 로봇에서 수행되지 않았다. 현재 완료된 범위는 단위·통합 테스트와 실제
> URDF를 사용한 read-only dry-run이다. 따라서 이 절을 실기 검증 완료 또는 운용
> 승인으로 해석하면 안 된다. 첫 실기 테스트 절차를 통과하기 전에는 해당 브랜치를
> 병합하거나 VR command 단계로 확장하지 않는다.

`igris-real-viser`는 기존 `igris_c_sdk`의 subscriber와 C++
`MitCommandStreamer`를 그대로 사용한다. 별도의 Python DDS 구현은 포함하지 않는다.
기본 실행은 **monitor-only**이므로 LowCmd를 발행하지 않는다.

현재 제공된 `igris_c_sdk` native extension은 SDK Pixi 환경의 **Python 3.12 ABI**로
빌드되어 있다. 이 프로젝트를 개발하던 Miniforge Python 3.13에서는 그대로 import할
수 없다. Python 3.13에서 사용하려면 SDK native extension을 해당 ABI로 다시
빌드해야 한다. 현재 검증된 실행 방법은 다음과 같다.

실기 Viser UI는 `viser>=1.1.0,<2` API를 사용한다. PyRoki 고정 commit 자체는
`viser==0.2.23`을 요구하지 않으므로 예전 0.2.23 환경을 그대로 사용하면 mesh
opacity/wireframe API에서 실패한다. `pip install -e '.[robot]'`로 이 프로젝트의
호환 범위를 설치한다. native `igris_c_sdk`는 계속 Python 3.12 환경에서 실행해야
하며, 일반 개발/IK 테스트용 Python 3.13 환경의 native extension과 혼용하지 않는다.

실기 handover에는 `MitCommandStreamer.prepare()`/`start()` lifecycle이 추가된
`igris_c_sdk` compatibility wheel이 필요하다. 이전 wheel은 `Activate` 순간 DDS
publisher discovery와 발행을 동시에 시작해 discovery 지연을
`stream_deadline_misses`로 잘못 포함한다. `prepare`가 없다는 runtime error가 나면
`igris_c_sdk_public/python_compat` wheel을 Python 3.12로 다시 빌드·설치해야 한다.

전신 root 자세 preview는 이미 수신 중인 `rt/lowstate`의 내장
`LowState.imu_state().quaternion()`을 사용한다. 별도 `IMUStateSubscriber`나
`rt/imu_state` subscription은 필요하지 않다. 내장 `rpy()`는 단위가 degree인 반면
Viser는 radian을 사용하므로 직접 전달하지 않는다. 원시 orientation은 torso에 장착된
IMU frame 기준이므로 기본 장착 회전 `--imu-mount-rpy-deg 0 90 0`과 LowState의 현재
waist pitch/roll/yaw를 역변환해 pelvis root quaternion을 계산한다. IMU z의 yaw drift는
현재 제거하거나 neutral 기준으로 고정하지 않고 그대로 표시한다. D435 IMU는 camera
mount 때문에 robot body root의 fallback으로 사용하지 않는다.

```bash
cd /home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public/python
pixi run python -m pip install -e \
  /home/tjkim/workspaces/Project2026.Humanoid/igris/igris_pyroki

# 먼저 ../cyclonedds.xml의 NetworkInterface를 로봇망 NIC에 맞춘다.
export CYCLONEDDS_URI="file://$(realpath ../cyclonedds.xml)"
export LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

pixi run igris-real-viser \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --imu-mount-rpy-deg 0 90 0
```

명령 모드를 의도적으로 허용할 때만 `--enable-lowcmd`를 추가한다.

실기 테스트 전에는 먼저 publisher를 만들지 않는 read-only preflight를 통과시킨다.

```bash
pixi run igris-real-preflight \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --duration-s 5
```

`PREFLIGHT PASS`는 LowCmd·LowState가 충분히 수신되고 최근 sample이 fresh하며,
LowCmd sequence가 진행되고, 전 축 PJS, command/state position 오차 0.2 rad 이하,
캡처 LowCmd의 `dq/tau≈0` 조건이 확인됐다는 뜻이다. 이 명령은 LowCmd publisher나
streamer를 생성하지 않는다. 실패 시 `reasons=`를 해결하기 전에는 command mode로
넘어가지 않는다.

일부 기존 SDK GUI는 화면의 `Published` 카운터만 증가시키고 DDS
`LowCmd.header.seq`는 0으로 유지한다. 이 호환성이 확인된 writer에 한해서만
`--allow-static-sequence`를 명시할 수 있다. 이 옵션은 sequence 검사만 생략하며
sample freshness/rate/gap, PJS, position 오차, `dq/tau` 검사는 그대로 유지한다.
기본 동작은 계속 static sequence를 거부한다.

```bash
pixi run igris-real-preflight \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --duration-s 5 \
  --allow-static-sequence
```

실기 streamer의 `deadline_miss_count`는 프로세스 lifetime 동안 누적되므로 누적값
자체로 fault를 판단하지 않는다. `--deadline-miss-window-s`(기본 1초) 구간 안의
증가량이 `--max-deadline-miss-delta`(기본 10)를 초과할 때만
`stream_deadline_misses`로 잠근다. GUI의 `misses`는 누적값이고
`recent misses`는 현재 window 값이다. LowCmd echo timeout과 LowState timeout은
이 설정과 독립적으로 계속 적용된다.

`Capture`는 `--enable-lowcmd` 모드에서 native publisher만 미리 초기화하며 LowCmd를
발행하지 않는다. 기본 `--publisher-warmup-s 5` 동안 원격 DDS reader discovery를
끝낸다. 이 구간에는 `stream_not_warmed_up` blocker가 표시된다.

```bash
pixi run igris-real-viser \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --enable-lowcmd
```

안전한 handover 순서는 다음과 같다.

1. 로봇의 물리 E-stop을 즉시 사용할 수 있는 상태로 두고, namespace/domain과
   LowState를 확인한다.
2. Viser에서 현재 full LowCmd와 LowState가 가까울 때 `Capture`한다.
   현재 native streamer의 atomic 초기화 제약 때문에 캡처된 모든 축의 `dq/tau`가
   0에 가까운 PJS command만 허용한다. 조건을 만족하지 않으면 Capture가 거부된다.
3. 기존 writer를 계속 유지한 채 `stream_not_warmed_up` blocker가 사라질 때까지
   기다린다. 준비된 native publisher는 이 동안 sample을 전혀 발행하지 않는다.
4. 기존 LowCmd writer를 완전히 중지한다. 동시에 두 active writer를 실행하지 않는다.
5. quiet period 후 `READY`가 표시되면 `Activate`한다.
6. 이후 waist·하지·neck의 `q/dq/tau/kp/kd`는 캡처 값으로 유지하고, 양팔 14축의
   position target만 사전 검증된 fixed-waist IK trajectory로 갱신한다. 자유 transform
   control과 amber robot은 preview 전용이며 LowCmd를 발행하지 않는다.
7. 정량 profile을 고른 뒤 `Plan`으로 전체 100 Hz IK와 residual/dynamics 검사를
   완료하고 amber `Preview play`를 확인한 다음에만 `Execute`한다. 종료 후
   `Return to capture`가 완료돼야 `Release control`로 writer만 정지할 수 있다.

### 첫 실기 테스트 순서

1. 로봇 주변을 비우고, 전도·낙하·자세 붕괴가 실제로 일어나지 않도록 승인된
   기계적 지지/구속 장치에 로봇을 고정한다. 물리 E-stop 담당자를 별도로 둔다.
   본 프로그램은 torque나 mode를 설정하지 않으므로 로봇 상태는 승인된 기존
   도구로 확인한다.
2. `igris-real-preflight`를 5초 이상 실행해 `PREFLIGHT PASS`와 수치를 기록한다.
3. `--enable-lowcmd` 없이 Viser를 열어 solid measured robot이 실제 관절 움직임을
   따라가고 command ghost와 축 방향이 일치하는지 확인한 뒤 종료한다.
4. 첫 command test는 낮은 팔 속도 제한으로 시작한다.

```bash
pixi run igris-real-viser \
  --domain-id 0 \
  --namespace igris_c_IG17 \
  --enable-lowcmd \
  --arm-velocity-limit-rad-s 0.10 \
  --capture-position-tolerance-rad 0.10 \
  --fixed-axis-error-limit-rad 0.10 \
  --arm-error-limit-rad 0.20
```

5. `Capture` 후 `stream_not_warmed_up`가 사라진 것을 확인하고 기존 writer를
   중지한 뒤 `READY`를 확인한다. `Activate` 직후 target을
   움직이지 않은 채 10초간 measured/commanded 오차와 fault가 없는지 본다.
6. 첫 trajectory는 0.10 rad/s 단계의 2 mm 왕복을 `Plan → Preview play → Execute`
   순서로 수행한다. 양팔·회전·결합 profile은 앞 단계가 통과한 뒤 확장한다.
7. `unexpected_lowcmd_source`, `stream_echo_timeout`, `fixed_axis_tracking_error`,
   `arm_tracking_error`, LowState timeout 또는 예상 밖 실제 움직임이 보이면 즉시 물리
   E-stop을 사용하고 프로세스를 종료한다. ownership·tracking fault는 UI Reset으로
   재개하지 말고 원인을 제거한 새 세션에서 preflight부터 다시 시작한다.
8. 기계적 지지/구속은 무부하 Activate 10초, 좌·우 각각 5 mm 왕복, command/measured
   tracking과 모든 fault 확인이 반복해서 정상인 경우에만 별도 안전 검토 후 완화한다.

UI의 `Close`와 `Freeze`는 물리 E-stop이 아니다. 이 프로그램은 torque enable,
운용 mode 변경, BMS 또는 hand/gripper 명령을 호출하지 않는다. LowState timeout,
stream deadline miss, 외부 LowCmd 재등장, native update 오류가 발생하면 UI 상태를
`FAULT_LOCKED`로 바꾸고 새로운 IK target을 차단한다. LowCmd subscriber는 ACTIVE
중에도 유지되며 최근 보낸 complete frame과 다른 command를 외부 writer로 판단한다.
동일 command를 보내는 writer 자체를 식별하는 DDS ownership 기능은 없으므로 단일
writer 보장은 여전히 운용 조건이다. 자신이 보낸 LowCmd echo가 끊겨도 fault-lock한다.

Viser의 solid robot은 최신 `LowState.joint_state[31].q`를 30 Hz로 반영하는
`Measured (LowState)`이고, 파란 반투명 robot은 현재 합성된
`Commanded (LowCmd)`이며 amber robot은 발행되지 않는 `Preview`다. 현재 adapter가 world pelvis pose를 구독하지 않으므로
두 visual의 root pose는 고정이며 31개 관절 자세가 비교 대상이다. UI에는 fixed-axis와
arm의 최대 position tracking error도 표시한다.

C++ streamer는 이번 검증 범위에서 100 Hz로 발행한다. command-enabled 모드에서
다른 `--rate-hz`는 거부하며, 센서 통신 통합 뒤에 주기 한계를 다시 측정한다. 고정축
`dq`를 보간 속도로 덮어쓰는 native
smoothing은 강제로 끄고, 팔 위치는 Python command composer의 거리/시간 기반
velocity limit으로 제한한다. GUI heartbeat가 끊기면 native command timeout에서
마지막 position을 유지하고 `dq/tau`를 0으로 만든다.

각 Execute는 기본 `./igris_experiments` 아래에 JSON metadata와 31축 command/measured
NPZ trace를 원자적으로 기록한다. 경로는 `--experiment-log-dir`로 바꿀 수 있다.

## Optional MuJoCo model

```python
from igris_pyroki.sim import load_fixed_hand_model

bundle = load_fixed_hand_model()
print(bundle.model.nq, bundle.model.nv, bundle.model.nu)  # 31 31 31
```

## 현재 제외 범위

- gripper actuation
- 자유 pelvis 상태의 보행·균형 제어 및 lower-body RL controller
- Quest/Pico tracker coordinate calibration

실시간 Pico 연결은 공개 `UpperBodyPoses` 입력 경계를 그대로 재사용한다.
