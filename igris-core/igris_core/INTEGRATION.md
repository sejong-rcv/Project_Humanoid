# 저장소 버전 교체 — 2026-09-14

기준: [sejong-rcv/igris_core](https://github.com/sejong-rcv/igris_core), `main@099c81bf0bce0a19df6397d742b54d439977538e`, 패키지 `0.3.1`. 기존 경로를 유지해 editable import와 `real_client/run.sh` bind mount가 계속 동작한다. 중첩 Git 저장소를 추가하지 않은 소스 스냅샷이며 기준은 `UPSTREAM.json`에 기록했다.

새 버전의 real/sim backend 구분, 손 제어 API, 설정·도구·원본 테스트를 반영했다. 기존 WALK_LOW 통합을 보존하기 위해 아래 차이만 추가했다. 따라서 원격과 완전히 동일한 checkout은 아니다.

- 기존 `streaming.py`, `walk_motion.py`, `joint_trajectory.py`와 관련 테스트를 유지했다.
- 새 `robot.py`의 `Motion`에 기존 `walk_low()` factory만 추가했다. upstream의 새 real/sim 제어 흐름은 유지한다.
- 새 `sdk_backend.py`에 subset `make_lowcmd(active_indices=...)`와 SDK post2 `char[256]` frame ID 처리를 유지했다. 새 backend capability/profile 필드는 유지한다.
- `__init__.py`의 기존 streaming export와 선택 의존성 `trajectory = scipy`를 유지했다.
- 원격 `config/`는 새 버전으로 반영했다. 실기 replay가 사용하는 별도 `igris/real_client/replay_gains.toml`은 변경하지 않았다. 기존 core 설정은 교체 전 백업에서 복구할 수 있다.

교체 전 전체본, 압축 백업, 원격 대비 patch, 해시 및 검사 로그는 `outputs/igris_architecture_20260914/`에 있다. 호스트 cuRobo 환경에서 upstream + WALK_LOW 검사: **260 passed, 1 skipped, 23 subtests**. skip 1개는 저장소에 포함되지 않은 선택 native TOW3 feed 실행 파일의 직렬화 검사다. native SDK 2.1.0.post2 + ZMQ는 외부 네트워크를 차단한 `--network none` 컨테이너에서 9개 검사 통과(100 Hz 120/120 sample, 약 99.95 Hz). 기존 real_client/bridge 호스트 검사 27개 통과, native SDK 검사 4개 skip(컨테이너에서 별도 통과), GPU ActionChunk 1개는 60초 timeout이었다. **교체 전 core로 동일 테스트의 같은 timeout을 재현했다.** 따라서 GPU 경로를 해결하거나 검증 완료했다고 보지 않는다. 실기/물리 시뮬레이터는 기동하지 않았다.

아래 문서는 교체 전 연동 설계 기록이다. 첫 도입 커밋과 `0.3.0` 표기는 역사적 기록이며 현재 코드 기준은 위 `0.3.1`과 `UPSTREAM.json`이다.

---

# WALK_LOW replay 통합 — 2026-09-14

가져온 원본: [sejong-rcv/Project_Humanoid, feature/igris-core](https://github.com/sejong-rcv/Project_Humanoid/tree/a90bf43914c08941c0887204f2aaa3913ddcfab4/igris-core/igris_core).
커밋은 `a90bf43914c08941c0887204f2aaa3913ddcfab4`이며, 요청한 `igris-core/igris_core`
하위만 가져왔다. 현재 작업 브랜치를 전환하거나 기존 파일을 원격 브랜치로 덮어쓰지 않았다.

## 현재 적용 경로

100 Hz replay는 아래의 별도 `Motion.walk_low()` 경로를 사용한다. 기존 VR/chunk와
`replay-q`는 계속 50 Hz 스트리밍을 사용하며, 원본 LOW용 `Robot.motion()`도 유지한다.

```text
Cartesian에서 다듬은 기록 q → controller 제한에 맞춘 arm knot
 → JointTrajectory (전체 구간 quintic spline, 시작/끝 속도·가속도 0)
 → Motion.walk_low: servo(approach), follow_trajectory(100 Hz)
 → 현재 실측 하체를 포함한 FK·충돌 검사
 → ZMQ → sdk_zmq_bridge --command-hz 100
 → WalkLowCommandGate → SdkBackend.make_lowcmd → native DDS rt/lowcmd
```

`servo()`를 매 프레임 호출하면 각 구간 끝에서 정지하므로, replay는 한 개의 연속
`JointTrajectory`를 평가한다. 매 10 ms 다음 샘플을 송신하며 내부 waypoint에서
속도·가속도를 0으로 만들지 않는다. 관절 명령은 PJS이고 dq/tau는 기존처럼 0이다.
`Motion.walk_low`는 상체 정지 상태에서 기존 WALK_LOW에 붙는 transport adapter다.
`Robot`의 전신 acquire, power, torque, mode 전환 서비스를 호출하지 않는다.

31축 LowCmd 형식과 31축 제어권은 다르다. 이 wrapper는 허리+팔 17축만 발행하고
다리·목의 모든 필드를 0으로 유지한다. 하체는 로봇 안의 WALK_LOW policy가 담당한다.
하체가 움직였다는 이유로 원본 LOW의 stationary drift 검사를 적용하지 않지만,
현재 하체와 상체의 자기충돌 검사는 매 프레임 수행한다.

100 Hz bridge는 새 명령 도착 시 한 번씩 DDS로 전달한다. 새 명령이 30 ms 동안
없으면 마지막 유효 명령의 100 Hz hold를 재개하고, 상태·모드 소실 시 hold를 버린다.
state metadata의 command_hz/command_timing이 맞지 않으면 replay는 publisher를
열기 전에 거절한다. 따라서 사용자는 기존 bridge를 종료하고 100 Hz로 다시 켜야 한다.

**100 Hz 자체가 재생시간을 줄이지는 않는다.** 새 replay 파일은 보간곡선의 속도,
가속도, jerk를 다시 계산해 time scaling을 줄인 파일이다. 설정 주기와 실제 수신
주기는 별도로 측정한다. 실행 결과는 `outputs/motion_walk100_20260914/`에 보관한다.

### 기존 50 Hz 경로

```text
recorded q / VR / action chunk
  → 기존 IK·FK·자기충돌·trajectory executor
  → RobotCommand (SDK PJS, q[31], 50 Hz)
  → ZMQ → sdk_zmq_bridge
  → igris_core.WalkLowCommandGate
  → igris_core.SdkBackend.make_lowcmd(active_indices=UPPER_BODY_INDICES)
  → 기존 native SDK DDS publisher → rt/lowcmd
```

replay는 `igris_core`의 관절 순서와 `upper_body_gains`로
`igris/real_client/replay_gains.toml`을 읽는다. 현재 사용자가 수정한 게인은 보존했다.
통합 TOML이 원본 `config/ig17.toml`의 목·다리 기본 게인을 상속하지 않도록 했다.
VR/chunk의 IK·타깃 좌표계·게인 선택은 기존 구현을 유지한다.

원본 `Robot.motion()`은 LOW 모드에서 전신 31축을 제어하고 자체 보간·서비스를 사용한다.
현재 작업은 WALK_LOW 정책이 하체 균형을 담당하므로 이 API를 직접 호출하지 않는다.
추가한 `streaming.py`는 이미 WALK_LOW 상태인 로봇의 허리 0–2, 팔 15–28축 스트림만
검증한다. 상태·모드가 0.3초 이상 오래되면 hold를 버리고, 재진입 첫 q는 실측과 0.1 rad
이내여야 한다. 연속 q 변화량 0.3 rad, PJS, dq=0, 팔 Kd≤5 조건을 유지한다.
외부에서 고정한 손에는 HandCmd를 발행하지 않으며, 다리·목에는 q/dq/tau/kp/kd=0을 보낸다.

Kp는 유한한 음이 아닌 설정값을 사용한다. 시험 preset에서 유추했던 200 등의 상한을
벤더 제한으로 간주하지 않는다. 팔 Kd≤5는 사용자의 명시적인 제한이다.
replay의 URDF·vendor joint limits, 자기충돌, command validation 20 ms, 추종 오차,
시작 자세·속도 및 executor 지연 정지는 그대로 남아 있다.

## SDK 호환과 실행 환경

`SdkBackend.make_lowcmd()`는 연결이나 발행 없이 native 메시지를 만든다.
`active_indices`를 생략하면 원본 전신 양의 게인 계약을 유지한다.
명시적 subset에서는 나머지 축의 모든 명령 필드가 0인지 검사한다.

실제 SDK `2.1.0.post2`에서 Header.frame_id는 문자열이 아닌 `char[256]`으로 노출된다.
원본 인코더의 문자열 전달은 TypeError를 일으켰다. 배열 인코딩과 NUL 제거 디코딩을
추가하여 송신과 자기 메시지 식별이 모두 동작하도록 수정했다.

호스트의 기존 cuRobo Python 3.11 환경에 이 패키지를 editable 설치했다.
`igris/real_client/run.sh`는 소스 경로를 직접 연결하므로 다른 checkout에서도 같은 경로를 쓴다.
native SDK는 `igris-real-client:core-0.3.0`의 Ubuntu 24/Python 3.12에서 사용한다.
이미지는 기존 SDK 2.1.0.post2와 NumPy 2.4.4, websockets 16.0, pyzmq 27.1.0을 사용한다.
원본의 bundled SDK post1 wheel 및 bootstrap은 보관만 하며 이 실기 경로에 설치하지 않았다.

새 이미지 빌드는 `igris/real_client/run.sh build`로 한다.
실행 명령·NIC·namespace는 [`real_client/README.md`](../../igris/real_client/README.md)를 따른다.
이번 통합은 실행 중인 실기 bridge를 재시작하거나 물리 로봇에 명령을 보내지 않았다.

## 검증 범위

- 원본 core 테스트 70개 통과 후 통합 검증을 진행했다.
- core 단위 검사, 기존 replay/FakeRobot/충돌·시간 초과 정지 검사를 실행한다.
- 별도 `--network none` 컨테이너에서 native SDK 메시지와 DDS/ZMQ 왕복을 검사한다.
  테스트 namespace는 `vr_contract_test`/`vr_process_test`, domain은 201/202다.
- 실제 NPZ 파일의 50 Hz 재생 preflight와 SDK 관절 순서 일치를 검사한다.

이번 결과와 로그: `outputs/igris_core_integration_20260914/`.
기존 NumPy/FK 경로의 PyCapsule/SIGFPE 문제는 이번 통합으로 해결했다고 판단하지 않는다.
MuJoCo나 물리 로봇에서 새로운 성공 시퀀스를 검증한 작업도 아니다.
