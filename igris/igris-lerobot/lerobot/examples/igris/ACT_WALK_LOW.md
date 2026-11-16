# ACT → PolicyOwnedWalkRobot → WALK_LOW

2026-10-12 기준 현재 checkout의 연결 구현이다. `PolicyOwnedWalkRobot`은 SDK 클래스가 아니라
`igris_object_qp/src/igris_object_qp/walk_low_authority.py`에 있는 core Robot의 제한된 하위 클래스다.
사용자가 제조사 콘솔에서 이미 설정한 WALK_LOW에 붙으며, prepare/종료 중 mode·torque·HOME·손 서비스를 호출하지 않는다.

```mermaid
flowchart LR
    S[LowState joint_q + ROS2 RGB/pressure] --> O[PolicyContract.observation]
    O --> P[저장된 preprocessor → ACT.select_action → postprocessor]
    P --> T[PolicyStream: 학습 fps → C2 보간]
    T --> M[PolicyOwnedWalkRobot.motion / Motion.servo]
    M --> G[RolloutBackend: 최종 송신 검사]
    G --> D[CycloneDdsBackend → namespace/rt/lowcmd]
    D --> R[제조사 WALK_LOW controller]
```

실제 호출과 DDS 경계:

1. `ActInference`가 체크포인트의 config, weights, pre/post processor와 저장된 정규화를 로드한다.
   `select_action()`을 사용하므로 저장된 temporal ensemble을 유지한다. 현재 지원 조건은
   `n_obs_steps=1`, `n_action_steps=1`이다. 이전 실행기의 fresh chunk `[0,0]` 직접 선택과 다르다.
2. `PolicyContract`는 **해당 학습 데이터셋** `meta/info.json`의 state/action 이름을 각각 매핑한다.
   31D 모델은 31D state를 받지만 action의 다리·목은 버린다. 17D는 허리 3축+양팔,
   15D는 허리 yaw+양팔이다. 벡터 길이만 보고 순서를 추측하지 않는다.
3. 별도 추론 스레드가 학습 fps(현재 15 Hz)마다 새 관측과 ACT 결과를 전달한다.
   주 스레드는 C2 quintic 보간값을 이름→radian mapping으로 `motion.servo(..., duration=.01,
   interpolation='linear')`에 전달한다. backend가 호출 간 deadline을 유지해 100 Hz를 목표로 한다.
   Python/OS의 실시간성 보장은 아니며 실제 주기는 shadow/command 로그에서 확인해야 한다.
4. core가 manufacturer joint/coupled limits, 속도, 추종오차, sender gap을 검사하고 31축 LowCmd를 만든다.
   최종 송신 직전 어댑터가 상태·정책 TTL, stop-file, 다른 writer, 전체 owned 축 추종오차와 CPU self-collision을 재검사한다.
   충돌 계산에는 **현재 측정된 다리·목**을 사용한다.
5. CycloneDDS로 직접 송신한다. 별도 ZMQ bridge, SDK 프로세스, `IgrisC.send_action()`은 사용하지 않는다.
   기존 core의 31축 q/dq/tau/kp/kd 조립을 유지한다. unowned 필드를 일괄 0으로 만들지 않는다.
   제조사가 WALK_LOW 하체를 제어한다. 15D에서 제외된 허리 roll/pitch 등은 core의 시작 기준을 유지한다.
6. 정상 종료·예외 모두 로컬 publisher를 detach한다. Joint Hold/STOP 서비스를 보내지 않는다.
   제조사 제어의 실제 재개/정지 결과는 별도 확인 사항이다.

## 찾은 학습 모델

pro6000의 `/DATA/ykkim/lerobot/experiments/box_palletizing_act_20261009/groups/` 아래
`new200`/`all247` × `with_tactile`, `without_tactile`, `15d_with_tactile`, `15d_without_tactile` 8종이다.
`new200`에는 `kimyg119/box_palletizing_01_90_261008`와 `...91_200_261008`이 포함된다.
원본 31D 데이터셋을 15D/17D 체크포인트의 metadata로 넘기면 의도적으로 거부한다.

검증에 사용한 모델은 `new200/runs/with_tactile/checkpoints/epoch_050/pretrained_model`과
`new200/runs/15d_without_tactile/checkpoints/epoch_050/pretrained_model`이다. 배포 모델 선정이나
100 epoch 학습 완료를 의미하지 않는다. `last` 대신 저장이 끝난 구체적인 epoch 경로를 지정한다.

## 오프라인 check

`/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot`에서 실행한다.

```bash
uv run --no-sync python examples/igris/run_act_walk_low.py \
  --checkpoint /path/to/epoch_050/pretrained_model \
  --dataset-root /path/to/the-matching-training-dataset \
  --device cuda --frame 0 --output /tmp/act-check-new

uv run --no-sync python tests/robots/test_igris_act_policy.py
```

`check`가 기본이며 DDS·카메라·serial에 연결하지 않는다. 실제 데이터 프레임으로 weights와 정규화를
로드하고 추론 시간, 첫 action 차이, 기본 보간 guard를 보고한다. `execution_ready`는 항상 false다.
첫 자세가 허용 범위여도 jerk/가속도 제한은 별도로 실패할 수 있다. 이 검사는 self-collision이나 task 검증이 아니다.
출력 디렉터리는 새 경로여야 하며, 실패 원인도 `result.json`에 남는다.

## Shadow와 실제 실행 연결

`act_walk_low_sensors.example.yaml`을 복사해 ROS2 토픽과 sensor 0/1의 좌우 배치를 확인한다.
현재 Ubuntu 22.04 PC에서는 아래 Pixi 공통 실행기로 유선 Fast DDS와 센서 도메인 0을 적용한다.
다른 센서 도메인이면 `ROS_DOMAIN_ID`를 지정한다. 커널 조각 버퍼 설정이 복원되면
실행기가 필요한 sudo 명령을 출력하고 시작을 중단한다.
[ROS2 입력 계약](ROS2_SENSORS.md)과 [실행 명령](../../../README_COMMANDS.md)을 따른다.

- RGB는 checkpoint 크기로 area resize한다. 촉각 `/pressure`는 12행이면 위쪽 4행을 제거하고
  8행이면 그대로 사용한다. 8×32에 baseline 보정 없이 표시 EMA α=0.2와 VIRIDIS RGB를 적용한다.
  촉각 히트맵과 live 모델 입력은 80×320으로 고정하며 전체 이미지를 세로로 축소하지 않는다.
- 파생 모델의 촉각 키는 `tactile_left_heatmap`/`tactile_right_heatmap`이다.
  원본 모델이 `usb_tactile_*_heatmap`을 요구하면 YAML 이름도 `usb_tactile_*`로 맞춘다.
- 촉각 없는 모델은 YAML의 tactile 항목을 제거한다. 모델과 센서 이미지 키가 정확히 같아야 한다.
- 호스트 수신 시각을 검사한다. 개별 토픽의 동기화, 노출 지연, `/sensors/bundle`의 40ms 조건은 보장하지 않는다.

profile은 현재 core TOML이다. 예: `igris_object_qp/config/ig17.walk_low_object_qp.toml`.
실제 NIC/XML, namespace, domain, status WebSocket 주소와 게인을 검토한 경로를 전달한다.
runner는 teleop의 warning-only freshness와 완화된 속도/추종 검사를 재사용하지 않고 strict 모드,
LowState 150 ms, reject boundary와 지정 속도 제한을 적용한다.

```bash
# WALK_LOW geometry 추가 의존성 최초 설치 (기존 uv --with 의존성).
uv pip install --python .venv/bin/python scipy yourdfpy
bash ../ros2/run.sh python examples/igris/run_act_walk_low.py \
  --mode shadow --device cuda \
  --checkpoint /path/to/epoch_050/pretrained_model \
  --dataset-root /path/to/the-matching-training-dataset \
  --profile /path/to/reviewed-walk-low.toml \
  --sensors /path/to/actual-sensors.yaml \
  --stop-file /tmp/igris-act-stop \
  --pjs-provenance-confirmed --fixed-hand-geometry-confirmed \
  --seconds 10 --output /tmp/act-shadow-new
```

live 모드에서 dataset-root에는 대응하는 `meta/info.json`만 있어도 된다.
`--pjs-provenance-confirmed`는 수집 action이 absolute PJS radian이었음을 확인했을 때만 지정한다.
데이터셋의 이름/차원은 LowCmd kinematic mode를 증명하지 않는다. fixed-hand 확인은 실제 손 자세가
geometry의 고정 URDF(MCP 10°, DIP 0°, CMC −60°, thumb MCP −60°)와 일치한다는 뜻이다.
손을 제어하는 코드는 없다.

shadow는 동일한 core/geometry 검사를 수행하지만 LowCmd publisher를 만들지 않는다.
로봇이 예측 자세를 따라 움직이지 않으므로 추종 guard가 중단시킬 수 있다.
실제 실행은 현재 작업의 물리 동작 승인을 받은 뒤 `--mode execute`로 선택한다.
이 구현 작업에서는 shadow/live 하드웨어 연결과 물리 명령을 실행하지 않았다.

## 제한과 검토 결과

- 다른 teleop/rollout writer를 종료한 뒤 시작한다. 3초 quiet 검사와 writer 감지를 적용하지만
  DDS 전체에 대한 원자적 소유권 락은 아니다. 다른 writer 감지, stale, mode 변경, 추론 예외는 latch되며 자동 재시작하지 않는다.
- 기본 첫 target 차이 0.1 rad, owned 추종오차 0.15 rad, 속도 0.5 rad/s, 가속도 3 rad/s²,
  jerk 100 rad/s³다. 입력 소스 기준 `2/fps` 보간 종료 시각을 사용하므로 큰 새 target은 거부될 수 있다.
  제한을 완화하거나 별도 접근 동작을 자동 실행하지 않는다.
- 실제 epoch 50 촉각 모델의 오프라인 샘플은 추론 속도와 첫 자세 차이 검사는 통과했지만
  **기본 보간 jerk guard는 거부했다. 현재 기본값 그대로 물리 rollout 준비 완료로 판정할 수 없다.**
  보간 시간/동작 제약의 검토와 새로운 shadow 증거가 필요하다.
- geometry는 기존 buffered sphere 모델과 최대 0.01 rad 간격의 경로 샘플을 재사용한다.
  연속 충돌 증명, box/pallet 환경 충돌, 접촉/힘/미끄럼, task 성공과 복구를 검증하지 않는다.
- stop-file은 다음 송신을 차단하는 소프트웨어 중단이다. 물리 E-stop이나 보행 정지를 대체하지 않는다.

검증 artifact: `/home/rcv/workspace/Project_Humanoid/outputs/act_walk_low_20261012/REPORT.md`.
이전 2026-09-30의 `Motion.walk_low`/ZMQ 기반 실험은 해당 날짜 outputs의 역사적 증거이며,
현재 runner에서 `--manifest/--session/--state/--cmd/--gains` 인자는 더 이상 지원하지 않는다.
