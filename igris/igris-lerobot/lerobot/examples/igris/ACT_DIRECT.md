# YAML ACT inference → temporal ensemble → 100 Hz LowCmd

센서 입력은 ROS2 개별 토픽으로 전환했다. 현재 Ubuntu 22.04 PC는 Pixi Jazzy를 사용한다.
아래 ROS live 명령은 `bash ../ros2/run.sh python`으로 검증한 유선 Fast DDS 설정을 적용한다.
센서 도메인은 `ROS_DOMAIN_ID`(기본 0)를 사용하며, 커널 조각 버퍼 설정이 복원됐으면
실행기가 필요한 sudo 명령을 출력하고 시작을 중단한다. 바로 실행할 명령은
[README_COMMANDS.md](../../../README_COMMANDS.md)에 있다. `act_inference*.yaml`의 `cameras`/`tactile`에서
토픽·좌우·크기를 지정한다. [센서 계약과 환경](ROS2_SENSORS.md)을 확인한다.
GoPro는 1280×720, 촉각은 보정된 8×32이며 receiver baseline 보정은 하지 않는다.
ROS pressure가 12행이면 위쪽 4행을 제거한 `[4:12, :]`를 사용하고, 8행이면 그대로 사용한다.


`run_act_direct.py`가 LeRobot 추론과 실기 송신의 단일 진입점이다. `act_inference.yaml`의 값을 CLI flag로
덮어쓸 수 있다. 현재 체크포인트는 `new200/with_tactile/epoch_050`의 로컬 복사본이다.
체크포인트를 바꿀 때는 같은 학습 데이터셋의 `meta/info.json`과 센서 구성을 함께 바꾼다.
소스 checkout에서 실행하며, DDS IDL은 기존 `igris-lerobot/messages/` 생성본을 재사용한다.

현재 `act_inference.yaml`은 `episode5_object_qp.yaml`과 같은 완화 설정을 사용한다:
`boundary_policy: project`, `tracking_error_gate: false`, `sender_gap_gate: false`,
`max_velocity: 3.5`, `endpoint_velocity: zero`, `interpolation_delay: 0.8`.
아래의 기본값 설명은 CLI 기본값이며 이 YAML에서는 위 값으로 덮어쓴다.
목표를 기존 허용영역 안으로 투영하며 허용영역 자체를 넓히지는 않는다. 현재 자세가 영역 밖이거나
투영 전 첫 목표가 시작 오차를 초과하면 계속 거부한다. 추종오차와 송신 지연은 기록만 하고,
시작 자세·로봇 상태 freshness·전체 보간 곡선의 위치/미분 검사는 유지한다.

`act_inference.yaml`의 `policy_stale_behavior: hold`는 마지막 결과의 관측 나이가 150 ms를 넘으면
마지막 송신 위치를 100 Hz로 반복한다. 오래된 목표까지 계속 이동하지 않으며 관측 시각을 갱신하지
않는다. 새 유효 결과가 오면 유지 중인 위치와 0 속도/가속도/jerk에서 보간을 재개한다.
150 ms를 넘겨 도착한 추론 결과는 버리고 최신 관측으로 다시 추론한다. 추론 주기를 놓치거나
오래된 결과가 완성되면 temporal ensemble을 초기화해 이전 chunk의 시간축을 섞지 않는다.
대기는 실행 `seconds` 범위 내에서 계속되지만 센서 오류, 로봇 상태 단절, 작업 프로세스 종료,
E-stop 및 사용자 중단은 여전히 종료 조건이다. 유지 진입 순간 속도는 불연속일 수 있다.
`--policy-stale-behavior stop`으로 기존 동작을 선택할 수 있다(CLI 기본값).
`result.json`의 `policy_hold_commands`, `policy_hold_events`, `stale_policy_results_dropped` 및
`commands.jsonl`의 `policy_holding`, `policy_age`로 대기·복구를 확인한다.

```text
추론 프로세스 (dataset fps, 현재 15 Hz)
  LowState joint_q + RGB/tactile → 저장된 preprocessor
  → ACT.predict_action_chunk [1,30,D]
  → select_action 내부 temporal ensemble → action [1,D]
  → 저장된 postprocessor/역정규화 → 선택 관절 PJS radians
  → 관측시각·완료시각·sequence와 함께 IPC 전달

송신 프로세스 (100 Hz = 10 ms)
  최신 ensemble 목표 → core에서 이식한 OnlineJointTrajectory.retarget
  → 현재 시각에 C3 joint-space sample → 최종 검사
  → 31축 LowCmd → CycloneDDS <namespace>/rt/lowcmd
```

30개 chunk 원소를 100 Hz로 순서대로 꺼내지 않는다. `ACT.select_action()`은 저장된 temporal ensemble을
원래 학습 fps에서 한 번씩 갱신하며, 그 결과의 낮은 주기만 보간한다. `temporal_ensemble_coeff: null`은
저장된 값을 사용한다. checkpoint에 coefficient가 없으면 명시적인 override가 필요하다.

core의 재사용 범위:

- `core_trajectory.py`: 이전 core의 `OnlineJointTrajectory` 온라인 부분을 그대로 이식했다. 파일에
  원본 Git revision/path를 기록했다. 새 목표로 바뀌는 시점의 q/dq/ddq/jerk를 이어받는 7차 C3 구간이다.
  연속 목표의 차분으로 끝 속도를 추정하며, core에 있던 감속 tail도 구성한다.
- `core_safe_set.py`와 세 JSON: 현재 core의 `SafeSetPolygon` 및 허리/양손목 joint-space polygon을
  재사용한다. core와 같은 centroid 기준 0.95 수축, strict interior 계약이다.
- core의 PJS 명령 구성·상태/소유권 검사 방식을 직접 DDS 경로에 적용했다. 31축 필드와 양수 gain,
  PJS 모드 5개, sequence/header를 보존한다. 별도 core Motion 루프, ZMQ bridge, 로봇 서비스는 호출하지 않는다.

`interpolation_delay` 기본값은 0.35초다. 구간 끝을 `관측시각 + delay`에 두고, 도착 지연이 크면
연결 구간을 최소 `2/dataset_fps`초 확보한다. 이 값은 보간에 추가되는 지연이며 ACT horizon/fps를
변경하지 않는다. C3는 보간 구간의 수학적인 명령 연속성이지 실제 로봇의 부드러운 추종을 입증한 결과는 아니다.

`endpoint_velocity: difference`(기본)는 연속 목표의 차분 속도를 구간 끝 속도로 사용한다.
`--endpoint-velocity zero`는 구간 끝 속도를 0으로 두며, 도중 재계획 시 현재 q/dq/ddq/jerk는 유지한다.
목표와 끝 속도가 이전 계획과 정확히 같으면 검증된 곡선을 계속 사용한다. 같은 목표를 반복 수신해도
계획을 계속 연장하지 않으며, 수신 freshness 검사는 그대로 유지된다. `zero`도 모든 기존 제한을 적용한다.
episode 5의 현재 자세 출발 검사에서는 `zero`와 `interpolation_delay: 0.8` 조합을 사용했다.

전 구간의 위치·속도·가속도·jerk를 Bernstein 제어점의 보수적인 경계로 검사한다. 100 Hz sample 사이의
위반도 방지하려는 검사이며, 실제 최댓값보다 보수적으로 거부할 수 있다. 기본 `boundary_policy: reject`는
범위 밖 목표를 거부한다. `project`는 독립 관절을 각 축 한도 안쪽으로 보정하고, 허리/각 손목
roll-pitch를 개별 한도와 coupled polygon의 교집합으로 최근접 보정한다. 정상인 다른 관절의 목표는
보존한다. 팔꿈치 하한 보정이 필요한 경우에는 하한보다 0.02 rad 안쪽으로 되돌린다
(`-2.0 → -1.98`); 정상 범위의 `-1.995` 같은 요청은 그대로 유지한다.
`max_projection_correction_rad`는 현재 보정량 **경고 기준**이다. 기본 0.01 rad이며, 팔꿈치
하한 보정에만 0.02 rad를 더해 총 0.03 rad를 사용한다. 다른 축과 팔꿈치 상한의 경고 기준은
기본 0.01 rad다. 해당 기준을 초과해도 경고를 기록하고 보정 목표를 계속 처리한다.
설정명과 CLI `--max-projection-correction-rad`는 기존 설정과의 호환을 위해 유지한다.
목표 보정은 전체 축의 이동 비율을 축소하지 않으며, 보정 축과 최대 보정량을 기록한다.
새 곡선이 위치/미분 검사를 통과하지 못하면 `project`는 그 갱신만 버리고 이미 검증된 이전 곡선과
감속 tail을 계속 사용한다. 다음 새 추론 결과에서 다시 갱신을 시도하며 기존 곡선을 재시작하거나
속도를 즉시 0으로 만들지 않는다. 경계 목표가 반복되면 잠시 이전 목표에 머물 수 있다.
이전 검증 곡선이 없는 최초 계획, `reject` 모드 및 최종 명령 검사의 실패는 계속 중단한다.
`result.json`의 `replan_rejections`/`last_replan_error`와 command의 `trajectory_target`으로
미적용 갱신 수·이유·실제 곡선 목표를 확인한다. 이전 `PolicyStream`의 짧은 quintic
구간을 그대로 사용하지 않는다. TTL 150 ms 초과 시 기본 `stop`은 publisher를 해제하고,
`hold`는 마지막 위치를 반복 송신한다.

기본 제한: 첫 목표 차이 0.1 rad, 목표 갱신 간 차이 0.05 rad, 추종오차 0.15 rad,
속도 0.5 rad/s, 가속도 3 rad/s², jerk 100 rad/s³. 100 Hz 송신 deadline이 10 ms 넘게 지연되면 중단한다.
Python/일반 OS는 hard realtime을 보장하지 않는다. 늦어진 추론을 송신 루프에서 기다리지 않는다.

## 실행

아래 명령은 `/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot`에서 실행한다.
모든 상대 경로는 YAML 파일 위치가 아니라 이 작업 디렉터리 기준이다. 출력 디렉터리는 매번 새 경로여야 한다.

현재 YAML은 `inference_server: /home/rcv/.cache/igris-act/inference.sock`으로 GPU 상주 모델을 쓴다.
아래 서버를 한 번 띄워 유지하면 rollout 종료/재실행 때 체크포인트를 다시 GPU에 올리지 않는다.
서버는 저장된 정규화와 ACT만 유지하며 로봇·카메라·촉각에는 연결하지 않는다.
실행마다 센서 프로세스와 로봇 검사는 다시 시작하고, LowCmd quiet 3초 검사는 그대로 유지한다.

```bash
# 별도 터미널에서 한 번 실행. ready: true 이후 rollout 명령을 실행한다.
uv run --no-sync python examples/igris/serve_act.py \
  --config_path examples/igris/act_inference.yaml
```

서버는 동시에 한 실행만 허용하고 연결/종료/reset 시 temporal ensemble을 초기화한다.
가중치·정규화·dataset metadata·device·ensemble 계수가 다르면 연결을 거부하므로 모델을 바꿀 때는
서버를 종료하고 같은 YAML로 다시 시작한다. 로컬 전용 0700 디렉터리의 Unix 소켓을 사용한다.
서버 종료는 해당 터미널의 Ctrl+C(백그라운드이면 서버 PID에 `kill -TERM`)이며 GPU 메모리를 반환한다.
서버가 없거나 실패하면 rollout도 오류로 종료하고 별도 모델을 몰래 로드하지 않는다.
YAML에서 `inference_server: null`로 바꾸면 기존 실행별 모델 로딩을 사용한다.

촉각 없는 모델은 `examples/igris/act_inference_no_tactile.yaml`을 사용한다.
현재 촉각 모델과 같은 `new200`, 17D, `epoch_050`이며 입력은 640×480 RGB 카메라 3개와
17D joint state다. `tactile: {}`이므로 촉각 포트를 열지 않는다. 정규화와 dataset metadata도
해당 모델의 것을 사용한다. 별도 `no-tactile.sock`으로 두 모델을 각각 GPU에 유지할 수 있다.
`serve_act.py`와 `run_act_direct.py` 양쪽에서 이 YAML을 선택하면 된다.
실기 송신은 한 번에 하나의 rollout만 실행한다.

1 kg 데이터로 최근 학습한 모델은 아래 YAML로 선택한다. 두 모델 모두 50 epoch 학습을 완료했고,
`best_only` 보관 정책으로 남은 best checkpoint는 `epoch_020`이다. 17D state/action,
RGB 3개(640×480), 촉각 없음, 15 Hz ACT/temporal ensemble과 100 Hz 송신 설정이다.

| 데이터 구성 | YAML | GPU 서버 소켓 |
| --- | --- | --- |
| 40개 | `examples/igris/act_inference_1kg40.yaml` | `/home/rcv/.cache/igris-act/1kg40.sock` |
| 40+20개 | `examples/igris/act_inference_1kg60.yaml` | `/home/rcv/.cache/igris-act/1kg60.sock` |

1kg40 웹 버튼(시작 / 일시정지→episode 5 첫 프레임 Init Pose / 재개 / 종료)은 [ACT_WEB.md](ACT_WEB.md)를 참고한다.
`--web-port 8126`으로 켜며 모델은 GPU 서버에 유지한다.

각 YAML은 해당 모델의 정규화, dataset metadata, 실제 episode 0/frame 0 샘플을 사용한다.
서버가 종료되었으면 `serve_act.py --config_path <선택한 YAML>`을 별도 터미널에서 먼저 실행한다.
같은 YAML을 `run_act_direct.py --config_path <선택한 YAML>`에 넘기고 기존 live/DDS flag를 사용한다.
제공된 첫 프레임으로 `kg40`은 waist yaw 시작 오차 0.11125 rad 때문에 기본 0.1 rad 검사를
통과하지 못했다. 0.12 rad를 적용한 별도 shadow 검사에서만 5초/500개 명령을 확인했다.
`kg60`은 당시 0.1 rad 설정으로 같은 검사를 통과했다. 현재 시작 기준은 `kg40` 0.1 rad,
`kg60`은 사용자 요청에 따라 0.5 rad이며 접근 후 실측 도착 검사에도 같은 값이 적용된다.

```bash
# 1. 저장 샘플로 실제 ACT 추론 + 100 Hz 패킷 생성. 하드웨어/DDS 연결 없음.
uv run --no-sync python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference.yaml \
  --seconds 5 --output-dir /tmp/act-offline-001

# 2. ROS2 카메라/촉각 토픽과 XML의 유선 NIC를 실제 수집 구성에 맞춘 뒤 live shadow.
# 입력은 실물에서 받지만 LowCmd writer는 만들지 않는다.
bash ../ros2/run.sh python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference.yaml \
  --input-mode live --output-mode shadow --pjs-provenance-confirmed \
  --seconds 5 --output-dir /tmp/act-live-shadow-001

# 3. 제조사 콘솔에서 REAL WALK_LOW/토크/자세를 준비하고 다른 teleop writer를 종료한 뒤 실행.
# 이 명령은 실제 로봇에 LowCmd를 발행한다.
bash ../ros2/run.sh python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference.yaml \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --seconds 5 --output-dir /tmp/act-live-001
```

### 연속 ACT 목표 변화량 제한

`policy target step exceeds max_action_step`은 `InterpolatedTarget.submit()`의 런타임 검사다.
선택한 관절에서 직전에 수용한 목표와 새 목표의 차이 중 하나라도 YAML의 `max_action_step`
(현재 e169: `0.2` rad, 약 11.46도)를 넘으면 송신 전에 종료한다. 두 목표 모두 안전영역 보정 후
값이며, 100 Hz 보간 명령의 속도나 모델 계산 시간에 대한 검사가 아니다.
CLI `--max-action-step <rad>`로 YAML 값을 덮어쓸 수 있다. 값을 늘리면 허용하는 목표 점프도 커진다.
`waist_yaw_step_gate: false` 또는 `--no-waist-yaw-step-gate`는 이 검사에서 waist yaw만 제외한다.
기본값은 true이며 웹 catalog에서는 merged60 e50에만 false를 지정한다. 시작 오차·관절 범위·
속도·가속도·jerk·freshness 검사는 유지하며, `--waist-yaw-step-gate`로 검사를 다시 켤 수 있다.

오류에는 가장 큰 변화의 관절 이름/SDK 축, 이전 목표·보정 후 목표·보정 전 목표, 부호 있는 변화량,
제한값, 모든 초과 관절, 예측 순번 간격, 관측 간격/나이, 보정 비율이 표시된다.
ACT 수신 경로에서는 해당 예측의 실제 `inference_ms`도 포함한다. 이 메시지는 실행 디렉터리의
`result.json.error`에도 저장된다. 진단 코드 변경은 다음 클라이언트 실행부터 적용되며 resident 모델
서버를 재시작할 필요는 없다. 이미 실행 중인 클라이언트나 과거 로그의 실패 목표를 복구하지는 않는다.

### 추론 중 Viser pre-grasp 복귀와 수동 재개

`act_inference_box_pickup_head_tactile_e169.yaml`은 `pregrasp_pose: examples/igris/pre_grasp_pose.json`으로
단축키를 켠다. 다른 ACT YAML에서도 `--pregrasp-pose examples/igris/pre_grasp_pose.json`으로 켤 수 있다.
실행한 **터미널에 포커스**를 두고 키를 짧게 누른다. GUI 전역 단축키가 아니며 Enter는 필요 없다.

- `p`: ACT 결과 적용을 중단하고 이미 검증된 보간/제동 구간을 끝낸다. 양팔 gain을 0.5초 동안
  Viser READY 값으로 바꾼 뒤 저장된 pre-grasp PJS 자세로 이동한다. 이동은 최소 3초이며 설정된
  속도·가속도·jerk 제한에 따라 길어진다. 복귀 경로도 기존 관절 한계와 wrist safe set을 검사한다.
- 도착 후 대기: 실기 송신에서는 fresh LowState의 오차가 `start_tolerance` 이내로 0.25초 유지되어야 한다.
  이동 종료 후 5초 내 도착하지 못하면 오류로 종료한다. 기다리는 동안에도 같은 writer가 자세를 유지한다.
- `Space`: 대기 상태에 들어간 뒤 새로 눌러야 한다. 원래 ACT gain으로 0.5초 동안 복원하고,
  temporal ensemble과 보간 이력을 초기화한 뒤 fresh 관측으로 추론한다. 첫 예측과 실측 자세의
  시작 오차 검사를 다시 적용한다. 이전 예측과 이동 중 눌렀던 Space는 재사용하지 않는다.
- `q`, `Esc`, `Ctrl+C`: 실행 종료. 기존 stop-file/텔레메트리 검사는 복귀·대기 중에도 적용된다.

복귀와 대기는 `--seconds` 만료로 끊기지 않으며, 재개할 때마다 해당 시간의 새 실험 구간을 시작한다.
복귀 중에는 정책 학습용 프레임을 저장하지 않고 Rerun도 마지막 프레임에 머문다.
`record_dataset: true`이면 여러 재개 구간은 현재 저장기의 한 episode로 이어진다(e169 기본값).
`commands.jsonl`의 `control_phase`, `policy_generation`과 `result.json`의 `pregrasp.events`에 전환을 남긴다.
30초 넘게 기다려도 worker가 resident ACT 세션을 유지하므로 GPU 서버를 다시 띄울 필요는 없다.
준비 자세로 접근하는 episode replay에는 이 단축키가 적용되지 않는다.

자세는 실제 Viser checkout의 `/home/rcv/workspace/igris_operator_20261007/config/pre_grasp_pose.json`을
그대로 복사했다(SHA256 `d3ffe2517ac4e3eba0e6e1521450f49b9c5ee62e45b58e8c66c2fa0d85c5639e`).
READY gain은 같은 checkout의 `src/igris_object_qp/ready_gains.py`와 동일하다.
양팔 SDK 15–28만 복귀하며, **waist를 포함한 나머지 관절은 제동 완료 시의 명령을 유지**한다.
Viser와 목표 자세/gain은 같고 이동 궤적은 ACT의 C3 보간과 제한을 사용한다. 충돌 계획은 수행하지 않는다.

```bash
# 센서는 live, 명령은 shadow: 물리 동작 없음. 도착은 생성 명령의 미리보기일 뿐이다.
IGRIS_DDS_INTERFACE=enp3s0 bash ../ros2/run.sh \
  python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference_box_pickup_head_tactile_e169.yaml \
  --input-mode live --output-mode shadow --seconds 30 \
  --output-dir "/tmp/act-pregrasp-shadow-$(date +%Y%m%d-%H%M%S)"
```

실제 복귀/hold 동작은 `--output-mode dds`에서만 송신한다. Viser/다른 teleop에서 별도의 동작을
동시에 시작하면 writer 충돌 검사가 실행을 중단한다. Shadow의 `waiting`은 실측 도착 증거가 아니다.

`--pjs-provenance-confirmed`는 수집된 action의 좌표가 **absolute PJS radian**임을 확인한 뒤 지정한다.
데이터의 17D/31D 차원만으로는 이 의미가 증명되지 않는다. 자동 HOME/접근/모드 전환은 하지 않는다.

실험 flag 예:

```bash
# 같은 model/입력으로 양팔 출력만 적용, 보간 지연 0.4초, ensemble 계수 0.02.
uv run --no-sync python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference.yaml \
  --joints arms --interpolation-delay 0.4 --temporal-ensemble-coeff 0.02 \
  --output-dir /tmp/act-arms-001
```

- `input_mode`: `sample`, `live`, `episode`. `--sample`은 실제 decode된 observation NPZ다.
- `output_mode`: `shadow` 또는 `dds`. `sample + dds`는 거부한다.
- `joints`: `model`(모델의 허리/양팔), `arms`, `waist`. 학습 입력 차원은 바꾸지 않고 실제 출력 축만 고른다.
  다리·목·손가락은 ACT가 소유하지 않는다. 하체는 WALK_LOW 내부 정책이 소유한다.
- 모델 입력은 YAML `cameras`, `tactile`로 선택한다. `--sensors 다른.yaml`로 두 매핑을 한 번에 교체할 수 있다.
  체크포인트가 요구하는 센서 키는 정확히 제공해야 한다. 촉각 없는 실험은 대응 checkpoint/info와 `tactile: {}`를 사용한다.
  요구 입력을 임의의 0으로 대체하지 않는다. 촉각은 8×32 → 80×320 RGB이며, live 촉각 모델도 이 크기여야 한다.
  전체 이미지를 세로로 축소하지 않는다. 기존 전체 축소 학습 모델과 crop 입력의 성능 차이는 별도 검증 대상이다.
- `gains`: 선택된 관절 이름별 kp/kd override. 생략하면 시작 직전 controller 보고값을 유지한다.
- `Ctrl-C` 또는 `touch /tmp/igris-act-direct.stop`: 송신 중단. 다음 실행 전 원인을 확인하고 stop 파일을 직접 치운다.

## ACT rollout 시각화와 에피소드 저장

### 첫 학습 프레임 자세로 이동한 뒤 시작

`run_act_from_start.py`는 같은 inference YAML/flag를 받아 다음 순서로 실행한다.

1. `sample.npz`와 동봉 `source_receipt.json`, 학습 config의 hash/episode 목록을 검사한다.
   1kg60의 경우 실제 학습에 포함된 episode 0, frame 0의 `observation.state`가 목표다.
   모델 예측이나 기록된 `action`을 시작 자세로 대신 쓰지 않는다.
2. `move_to_saved_pose.py`로 현재 실측에서 목표까지 기본 8초 이동·3초 유지한다.
   동일 YAML의 제약·gain·소유 관절을 사용하며 전체 경로 검증과 최종 실측 도착 검사를 수행한다.
   허리·양팔만 이동하고 다리·목은 기존 소유권을 유지한다. 보간 지연 때문에 실제 단계는
   기본 약 12.6초와 연결 준비 시간이 필요하다. 이 구간은 rollout 데이터셋에 넣지 않는다.
3. 성공했을 때만 기존 `run_act_direct.py`를 호출한다. 현재 상태/첫 예측의 시작 오차 검사는
   다시 수행한다. 이동 실패 또는 이동 중 Ctrl+C이면 ACT를 시작하지 않는다.

```bash
bash ../ros2/run.sh python examples/igris/run_act_from_start.py \
  --config_path examples/igris/act_inference_1kg60.yaml \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --move-seconds 8 --hold-seconds 3 --seconds 3000 \
  --output-dir "/home/rcv/workspace/Project_Humanoid/outputs/rollouts/act-1kg60-$(date +%Y%m%d-%H%M%S)"
```

실행 폴더의 `first_training_pose.json`은 목표와 출처, `approach/arrival.json`은 도착 검사,
`rollout/`은 ACT 결과다. **저장 데이터셋은 `<output_dir>/rollout/dataset`**에 생성된다.
`--seconds`는 자세 이동 이후 ACT 시간에만 적용된다. GPU 서버와 시각화/저장은 기존 YAML 설정을
그대로 사용한다. `--initial-state <SDK 31축 JSON> --input-mode sample --output-mode shadow`는
기기 연결 없는 검증 전용이며 live/DDS와 함께 사용할 수 없다.

이 진입점은 `lerobot-record`가 아니다. 현재 저장소의 `lerobot-record`는 수집 전용이며,
일반 `lerobot-rollout`도 이 직접 DDS 송신기를 자동으로 사용하지 않는다.
`run_act_direct.py`에서 LeRobot의 Rerun 시각화와 `LeRobotDataset` 저장기를 재사용한다.
네 개의 `act_inference*.yaml`에 `display_data: true`, `record_dataset: true`를 설정했다.

### e169 head_cam / tactile attention

e169 YAML은 `head_cam_attention: true`, `tactile_attention: true`,
`display_data: true`, `record_dataset: true`다.
Rerun에는 원본 `head_cam` 옆에 `head_cam_attention` 영상이 표시되고, 같은 영상이
`<output_dir>/dataset`의 `observation.images.head_cam_attention`으로 저장된다.
`observation.head_cam_attention_mass`는 head_cam 토큰들의 원래 attention 합이다.
양쪽 tactile에는 `observation.images.tactile_left_heatmap_attention`,
`observation.images.tactile_right_heatmap_attention` 영상을 추가한다.
각 원본 pressure heatmap은 그대로 보존한다. `observation.tactile_left_heatmap_attention_mass`,
`observation.tactile_right_heatmap_attention_mass`에는 해당 영상 토큰의 원래 attention 합을 저장한다.
기존 `action`은 관측 시점의 마지막 송신 명령이며, `complementary_info.policy_action`은
해당 관측에서 나온 ensemble 목표다. Attention 영상은 체크포인트 입력에 추가하지 않는다.

마지막 decoder cross-attention의 첫 action query를 attention head 평균한 값이다.
실제 backbone 출력 크기와 체크포인트의 영상 순서로 각 영상 토큰을 찾는다.
e169의 head_cam 공간 격자는 15×20, 양쪽 tactile은 각각 3×10이다.
각각 원본 입력 크기 640×480 / 320×80으로 확대해 영상별·프레임별 min/max 스케일의
TURBO 색상과 원본을 50%씩 합성한다. Tactile attention은 8×32 taxel별 중요도가 아니다.
색상은 각 영상 안의 상대값이며, 두 영상의 빨간색을 비교해서 모달리티 중요도를 판단하지 않는다.
encoder를 거친 토큰은 다른 입력 정보도 포함하므로 인과적 픽셀 중요도나 ensemble 전체의
설명으로 해석하지 않는다. 저장 대상은 overlay 영상과 attention 합이며 원시 가중치는 아니다.
검은 어안 테두리를 마스킹하거나 attention을 안쪽으로 재분배하지 않는다. 최근 저장 프레임 3개에서
독립적인 QK softmax 계산과 hook의 오차는 1.5e-8 이하였으며, 3개 중 2개는 실제 최대 가중치가
검은 테두리 위치의 토큰에 있었다(나머지 1개는 유효 영상 영역). 이 검사는 토큰 매핑을 검증하며,
배경 픽셀의 인과적 영향까지 검증하지 않는다.

추가 forward/backward 없이 기존 forward hook으로 읽으며, 합성과 인코딩은 기록 프로세스에서 한다.
센서 프레임·policy sequence와 같은 기록 프레임에 묶어 저장한다. 추론 지연으로 ensemble이
초기화되어도 해당 프레임의 heatmap은 유지한다. Pre-grasp 이동/대기와 warmup은 기존처럼 제외한다.

코드 반영 후 **기존 추론 클라이언트를 종료한 다음 resident 서버를 한 번 재시작**해야 한다.
기존 서버는 attention 기능이 일치하지 않으면 연결 단계에서 거부된다. 같은 YAML로 재시작한다:

```bash
uv run --no-sync python examples/igris/serve_act.py \
  --config_path examples/igris/act_inference_box_pickup_head_tactile_e169.yaml
```

그 후 기존 `run_act_direct.py` 명령을 사용한다. 지속 보관할 때는 `/tmp` 대신
`--output-dir "outputs/act-box-pickup-e169-$(date +%Y%m%d-%H%M%S)"` 같은 새 경로를 지정한다.
`--no-head-cam-attention`, `--no-tactile-attention`으로 각각 끌 수 있으며, 서버 YAML의 해당
옵션도 같은 값으로 맞춘다. `--no-record-dataset`은
저장만 끄며 Rerun 표시를 켜둔 채 사용할 수 있다. 이전에 `record_dataset: false`로 실행한
영상은 소급 저장할 수 없다. `recording_result.json`의 `saved_episodes`로 실제 저장을 확인한다.

한 번 실행하면 첫 명령 발행 이후의 관측부터 종료까지 **하나의 에피소드**를 만든다.
모델 로딩·워밍업·시작 검사 구간은 제외한다. `--seconds 3000`이면 최대 3000초를 기록하며,
`Ctrl+C`, SIGTERM, stop-file 또는 제어 오류로 일찍 종료해도 이미 모인 프레임을 저장한다.
저장/인코딩이 끝나고 최종 JSON이 출력될 때까지 기다린다. 강제 종료(`kill -9`), 디스크 고장,
인코더 오류에서는 완전한 저장을 보장할 수 없다. 시작 검사에서 멈추면 저장 에피소드는 0개다.

```bash
bash ../ros2/run.sh python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference_1kg60.yaml \
  --input-mode live --output-mode dds --pjs-provenance-confirmed \
  --seconds 3000 \
  --output-dir "/home/rcv/workspace/Project_Humanoid/outputs/rollouts/act-1kg60-$(date +%Y%m%d-%H%M%S)"
```

저장 위치는 `<output_dir>/dataset`이며 Parquet, MP4, `meta/`를 갖는 LeRobot v3 데이터셋이다.
매번 새 데이터셋에 episode 0 하나를 저장한다. 기존 데이터셋에 append하거나 Hub에 업로드하지 않는다.
`--dataset-root`로 새 저장 경로를 지정할 수 있고 `--no-record-dataset`, `--no-display-data`로
각 기능을 끌 수 있다. 카메라는 추론 프로세스에서 한 번만 열고, 영상 인코딩/시각화는
별도 프로세스에서 처리한다. 저장 큐 또는 인코더가 과부하이면 누락을 숨기지 않고 오류로 중단한다.

- `observation.images.*`: 추론에 사용한 RGB/촉각 영상. GoPro도 모델 입력 크기 640×480으로 저장한다.
- `observation.state`: live 실행에서는 모델 관절 순서의 실측 PJS radians 뒤에
  `left_shoulder_roll.tau_est_Nm`, `left_shoulder_yaw.tau_est_Nm`,
  `right_shoulder_roll.tau_est_Nm`, `right_shoulder_yaw.tau_est_Nm` 4개를 붙인다.
  SDK 축 16, 17, 23, 24의 `LowState.joint_state[].tau_est`이며 위치와 같은 메시지의
  관절 추정 토크(N·m)다. 모터 토크나 LowCmd feedforward 명령이 아니다.
  현재 17D 모델은 저장 state가 21D이고, ACT 입력과 action은 기존 17D를 유지한다.
  누락/비유한 토크는 오류로 중단한다. 실측 토크가 없는 sample 실행은 위치만 저장한다.
- `action`: 관측을 읽은 직후 확인한 **가장 최근 실제 발행 PJS 명령**, 모델 action 관절 순서.
  새 ACT 예측을 적용하기 전의 명령이므로 같은 프레임의 `policy_action`과 다를 수 있다.
- `complementary_info.policy_action`: 해당 관측의 역정규화·temporal ensemble 후 ACT 예측.
  목표 투영 및 C3 보간 전 값이며 실제 실행 여부를 뜻하지 않는다.
- `complementary_info.monotonic_s`: 가장 오래된 센서 관측, 관측 읽기, 마지막 송신, 추론 완료 시각.
  LeRobot 기본 `timestamp`는 frame index / 학습 FPS(현재 15 Hz)이다. 추론 지연 때 프레임 간격이
  벌어질 수 있으므로 실제 간격은 이 별도 시각과 `recording_result.json`의 Hz/max gap을 확인한다.

100 Hz 전체 명령은 기존 `commands.jsonl`에 남는다. 영상은 추론 관측 주기로 기록하므로
100 Hz 명령 전체를 영상 프레임마다 중복 저장하지 않는다. `sample/shadow` 데이터는
`rollout_provenance.json`에 그 모드로 명시되며 실측 rollout 데이터가 아니다.
최종 `result.json`의 `recording.saved_episodes`, `frames`, `error`로 저장 결과를 확인한다.

## 저장된 15 Hz episode replay

ACT 추론 없이 저장된 `action`을 같은 `InterpolatedTarget`과 100 Hz 송신 루프에 공급한다.
`episode_replay.yaml`은 로컬 `new200/with_tactile` episode 0의 numeric export(711프레임)를 가리킨다.
원본 action에는 temporal ensemble을 추가하지 않는다. 체크포인트는 `config.json`의 관절 스키마만
읽으며 모델 가중치·GPU·카메라·촉각은 사용하지 않는다.

```bash
# 전 episode 무송신 검사: 약 48초, 실제 시간으로 100 Hz 패킷 직렬화.
uv run --no-sync python examples/igris/run_act_direct.py \
  --config_path examples/igris/episode_replay.yaml \
  --output-dir /tmp/episode-shadow-001

# 실제 송신: 준비한 REAL WALK_LOW 로봇에서 먼저 앞 5초만 실행.
uv run --no-sync --with websockets==17.0.1 python examples/igris/run_act_direct.py \
  --config_path examples/igris/episode_replay.yaml \
  --output-mode dds --pjs-provenance-confirmed \
  --seconds 5 --output-dir /tmp/episode-dds-001
```

전체 재생은 `--seconds 60`으로 실행한다. `seconds`는 최대 시간이며 마지막 frame 이후
`2 * interpolation_delay`초 동안 마지막 위치를 15 Hz로 계속 공급한 뒤 종료한다. `--seconds 5`는
중간에서 publisher를 해제하는 제한 실행이며 로봇의 제동을 수행하지 않는다. 시작자세는 첫 action에서
0.1 rad 이내여야 하고 자동 접근하지 않는다. ACT 실행 때와 동일한 관절/추종/소유권/상태 검사를 적용한다.
손가락과 물체 접촉은 replay 대상이 아니다.

episode 파일은 `episode`와 `rows`를 가진 JSON이며 `rows`에는 `episode_index`, `timestamp`,
`observation.state`, `action` 배열이 필요하다. `--episode-file`로 다른 export를 지정할 때는
관절 이름/순서가 일치하는 `dataset_info`와 체크포인트 config도 함께 지정한다. 타임스탬프 누락/중복,
다른 episode 혼입, 비정상 수치와 차원 불일치를 거부한다.

`episode + shadow`는 DDS에 연결하지 않고 직전 생성 명령을 이상적인 피드백으로 사용한다.
따라서 명령 생성·보간 검증이며 실물의 추종 검증은 아니다. `episode + dds`는 반드시 실시간 로봇
피드백을 사용한다. 기존 `sample + dds` 금지는 유지된다.

### Object-QP WALK_LOW 기준의 episode 5 replay

`episode5_object_qp.yaml`은 다음 코드에서 확인한 완화 설정을 사용한다. `igris_core`의 오류를 고친 것이
아니라, 직접 송신기의 중단 정책을 `igris_object_qp` WALK_LOW 세션과 맞춘 선택형 설정이다.

- `igris_object_qp/src/igris_object_qp/walk_low_session.py`의 `robot.motion(...)`:
  `tracking_error_gate=False`, `sender_gap_gate=False`.
- `igris_object_qp/config/ig17.walk_low_object_qp.toml`:
  `boundary_policy="project"`, `walk_low_max_velocity_rad_s=3.5`, `safe_set_coefficient=0.95`.
  `guard_mode="strict"`이므로 `research_abort_multiplier=2.0`은 적용되는 완화 배수가 아니다.
- 이전 직접 송신기는 core의 `Motion._prepare_target`처럼 전체 관절에 공통 비율을 적용했다.
  2026-11-04 수정본의 `project`는 독립 축 clipping과 연동 그룹의 polygon/box 교집합 최근접 보정을
  사용한다. 부분 소유 그룹에서는 선택하지 않은 관절값을 고정한다. 요청 목표와 보정 목표의
  축별 차이 경고 기준의 기본값은 `--max-projection-correction-rad 0.01`이다.
  팔꿈치 SDK 18/25번의 하한 보정에는 하한 +0.02 rad 목표와 기본 경고 기준 +0.02 rad를 적용한다.
  native 하한이 -2.0 rad이면 보정 목표는 -1.98 rad, 총 보정 경고 기준은 기본 0.03 rad이다.
  기준 초과 자체는 중단 사유가 아니며, 모든 초과 축을 기록하고 보정 목표를 계속 처리한다.
  직접 송신기는 부동소수점 오차에 대비해 보정 목표에만 추가 여유를 둔다: scalar limit 안쪽
  일반 scalar limit 안쪽 1e-6 rad, 팔꿈치 하한 보정 0.02 rad, 기존 0.95 coupled polygon을
  중심 기준으로 추가 0.001% 수축한 영역이다. 정상 범위의 팔꿈치 요청은 변경하지 않는다.
  원래 허용영역은 유지하며 전체 보간 곡선과 최종 명령은 계속 그 영역으로 검사한다.
  현재 명령이 원래 영역 밖이면 거부한다. 한 축이 한도 근처라는 이유로 정상 허리 yaw까지
  이전 위치로 되돌리지 않는다. 다만 보정 목표라도 전체 궤적 검사를 통과해야 실행된다.
  반복 포화 시간만으로 중단하지는 않는다. 지속 포화는 원본 목표·보정 축·추종 상태와 함께 검토한다.

| 항목 | 기존 기본값 | 새 episode 5 YAML |
| --- | --- | --- |
| 추종오차 0.15 rad 초과 | 중단 | 기록하고 계속 |
| 송신 deadline 10 ms 초과 지연 | 중단 | 기록하고 다음 주기를 10 ms 뒤로 재설정 |
| 범위 밖 목표 | 거부 | 축·연동 그룹별 보정; 기본 0.01 rad, 팔꿈치 하한 보정은 총 0.03 rad 초과 시 경고 |
| 속도 상한 | 0.5 rad/s | 3.5 rad/s |

`sender_gap_gate`는 여기서는 기존 deadline 검사를 선택한다. core의 원래 검사는 송신 간격 0.1초로
판정하므로 활성화 상태의 임계값까지 같지는 않다. 비활성화 시 밀린 명령을 연속 송신하지 않는다.
기록 시간축은 그대로 진행하며, 지연 후 큰 목표 변화나 stale 입력은 여전히 거부할 수 있다.

시작 오차 0.1 rad(투영 전 첫 목표로 검사), 갱신 간 차이 0.05 rad, 가속도 3 rad/s², jerk 100 rad/s³,
입력/LowState freshness, REAL WALK_LOW/토크/E-stop, 단독 송신기 검사는 유지한다.
core의 0.01초 최소 duration 또는 stale 경고 정책까지 복제하지 않는다. 보간 지연은 0.8초이고
전체 C3 곡선의 위치·미분 경계는 계속 검사하므로 목표 투영 후에도 곡선이 거부될 수 있다.
검증된 이전 곡선이 있으면 새 곡선만 거부하고 그 이전 곡선을 이어서 보낸다.
설정은 ACT `live` 모드에서도 같은 송신 경로에 적용된다.

`gains: {}`이므로 현재 controller의 kp/kd를 유지한다. Object-QP WALK_LOW의 어깨 gain 150/5 등은
복사하지 않았다. 추종오차 중단을 끄는 것은 추종오차 자체를 줄이지 않는다.

```bash
# 전체 오프라인 검사: DDS 연결/송신 없음, 이상적인 command-following 피드백.
uv run --no-sync python examples/igris/run_act_direct.py \
  --config_path examples/igris/episode5_object_qp.yaml \
  --output-dir "/tmp/episode5-object-qp-shadow-$(date +%Y%m%d-%H%M%S)"

# 실제 송신: 사용자 준비 후 실행. 관절 추종오차가 커져도 그 이유로 중단하지 않는다.
uv run --no-sync --with websockets==17.0.1 python examples/igris/run_act_direct.py \
  --config_path examples/igris/episode5_object_qp.yaml \
  --output-mode dds --pjs-provenance-confirmed \
  --seconds 60 --output-dir "/tmp/episode5-object-qp-dds-$(date +%Y%m%d-%H%M%S)"
```

기본 중단 정책으로 돌아가려면 `--tracking-error-gate --sender-gap-gate --boundary-policy reject --max-velocity 0.5`를
추가한다. 기존 YAML을 바꾸지 않아도 기본 정책은 그대로다.

## 저장된 실측 자세로 일회 이동

`move_to_saved_pose.py`는 현재 실측에서 저장된 `joint_q`까지 접근하는 15 Hz C3 목표를 만들고,
이 문서의 100 Hz replay 송신기로 실행한다. ACT 추론은 하지 않는다. 모델 config는 관절 스키마만 읽는다.
목표 JSON은 `joint_names`(SDK 31축 순서), `joint_q`, 선택적으로 `unit: rad`를 가진다.
기본 `episode5_object_qp.yaml`을 사용하며 `--config_path` 및 기존 송신기 flag로 덮어쓸 수 있다.

아래 목표는 과거 episode 5의 첫 **실측값**이다. 녹화된 episode 첫 action이나 제조사 INIT/HOME
명령이 아니다. 허리·양팔 17축만 목표로 적용하며 다리·목·손가락을 저장 자세로 이동시키지 않는다.
현재 controller gain을 유지하고, 자동 모드/토크 전환도 하지 않는다.

```bash
uv run --no-sync --with websockets==17.0.1 \
  python examples/igris/move_to_saved_pose.py \
  --pose-file ../../../outputs/episode_replay_100hz_20261012/episode5_initial_state_20261012_223254_142058.json \
  --move-seconds 8 --hold-seconds 3 \
  --output-mode dds --pjs-provenance-confirmed \
  --output-dir "/tmp/episode5-saved-pose-$(date +%Y%m%d-%H%M%S)"
```

8초 접근 목표와 3초 유지에 기존 보간 종료 여유 1.6초를 더해 약 12.6초 송신한다.
보간 지연 0.8초가 있으므로 실제 명령의 도착 시각은 원본 접근 목표보다 늦다.
`--seconds` 대신 `--move-seconds`와 `--hold-seconds`로 이 작업의 시간을 정한다.
최초 state는 읽기 전용 연결로 받고, 전체 경로를 오프라인 검사한 후 송신기를 시작한다.
목표를 투영해야 하거나 위치/미분 제한을 넘으면 실행을 거부한다. 송신 직전에는 다시 실측을 읽어
계획 시작 자세와 0.1 rad 이상 달라졌으면 중단한다. 시작 허용치를 올려 접근을 대신하지 않는다.

오프라인 검사는 같은 명령에서 `--output-mode shadow`를 쓰고,
`--initial-state ../../../outputs/episode_replay_100hz_20261012/dataset91_200_start_match_20261012T131817150Z/live_state.json`
을 추가한다. 이 경우 로봇에 연결하지 않는다. 저장된 initial-state와 DDS 출력의 조합은 거부한다.
`--initial-state` 없이 shadow로 실행하면 시작 자세만 실물에서 읽고 이후 명령은 송신하지 않는다.

출력 루트에는 `start_state.json`, `approach.json`, `plan.json`, `arrival.json`이 저장되고,
실제 송신기 로그는 `replay/config.json`, `replay/result.json`, `replay/commands.jsonl`에 저장된다.
`replay/result.json`의 `error: null`은 송신 루프 완료만 의미한다. 이후 `arrival.json`에 마지막
명령의 목표 도달 여부와 마지막 실측의 목표 오차를 별도로 기록한다. 명령이 목표에 도달하지 않았거나
실측 오차가 `start_tolerance`를 넘으면 이동 스크립트는 실패로 종료한다. Shadow의 도착 검사는
이상적인 오프라인 feedback이며 실물 도착 증거가 아니다. 종료는 publisher 해제이며 별도 제동을 하지 않는다.
현재 기본 완화 설정에서는 추종오차 초과로 중단하지 않으며 충돌/접촉 검사는 없다.

### Episode replay 시작 자세 준비

Replay를 준비할 때는 `--pose-file` 대신 `--episode-start`를 사용한다. YAML의 `episode_file`을
실제 replay와 같은 `EpisodeReplay`/관절 매핑으로 읽고 **첫 action**을 목표로 선택한다.
첫 `observation.state`와 과거 replay의 실측 state는 명령 목표와 다를 수 있다.
아래 명령은 첫 action까지만 이동하고 종료하며 episode 본 동작을 자동 재생하지 않는다.

```bash
uv run --no-sync --with websockets==17.0.1 \
  python examples/igris/move_to_saved_pose.py \
  --config_path examples/igris/episode5_object_qp.yaml \
  --episode-start \
  --move-seconds 8 --hold-seconds 3 \
  --output-mode dds --pjs-provenance-confirmed \
  --output-dir "/tmp/episode5-first-action-$(date +%Y%m%d-%H%M%S)"
```

`arrival.measured_within_start_tolerance: true`를 확인한 뒤 같은 YAML로 `run_act_direct.py`를 실행한다.
이 판정은 송신 중 마지막 feedback 기준이다. 다음 실행까지의 자세 변화를 보장하지 않으므로 replay는
시작 시 fresh state를 다시 검사한다. 도착 검사 실패 시 오차를 목표에 더해 보상하거나 gain/시작 허용치를
자동 변경하지 않는다. 기존 `--pose-file`은 지정한 실측 자세 비교 용도로 유지된다.

## 결과와 경계

`config.json`, `result.json`, `commands.jsonl`에 설정·모델 SHA256·송신 시각·정책 sequence/목표·실제
보간 q·보간 구간 길이·추론 시간·DDS write 수를 기록한다. shadow는 제어 권한을 획득하지 않는다.
각 command에는 최종 검사 시점의 `measured_q`, `lowstate_age`, `tracking_error_rad`,
`tracking_error_axis`, `tracking_error_exceeded`, `deadline_lateness_s`, `requested_policy_target`,
`projection_mode`, `target_projected`, `correction_axes`, `max_correction_rad`, `correction_warnings`도 기록한다.
새 방식에는 전체 축 공통 비율이 없으므로 `target_projection_fraction`은 JSON null이다.
`correction_axes`는 SDK 31축의 0-based index다. 이 보정 여부를 이동량이나 정지 여부로 해석하지 않는다.
`result.json`의 `elbow_lower_backoff_rad`와 `max_elbow_lower_projection_correction_rad`는
팔꿈치 하한 보정의 안쪽 여유 및 총 보정 경고 기준을 기록한다. 기존 `max_` 필드명은 호환을 위해
유지하며, `projection_correction_behavior`는 `project` 모드에서 `warn_and_project`, `reject`
모드에서 `reject`로 기록한다. `correction_warnings`는 기준을 초과한 모든 축의 SDK index,
관절명, 원래 목표, 보정 목표, 보정량과 경고 기준을 담는다. 경고는 위치·polygon·시작 오차·목표
변화량·궤적·추종·freshness 검사를 면제하지 않는다. 이 검사들이 거부한 목표를 실행했다고 해석하지 않는다.
result의 `tracking_error_exceeded_commands`, `late_commands`,
`projected_commands`, `correction_warning_commands`는 해당 조건에 해당하는 생성 명령 수이며
원본 frame 수가 아니다. `correction_warning_commands`는 보정량 경고를 포함한 100Hz 명령 수다.
부모/추론 프로세스 예외, stale, REAL/WALK_LOW 이탈, torque/E-stop 상태, 다른 LowCmd writer,
활성화된 gate 위반 시 자동 재시작 없이 종료한다. 종료는 publisher detach이며 물리적인 STOP/제동 보장은 아니다.

이 경로는 scalar/coupled joint limits와 추종/시간 검사를 수행하지만 self-collision/장애물/접촉을
계산하지 않는다. 손가락 서비스도 없다. 최종 실기 수신률·추종·접촉/작업 성공은 별도 검증 대상이다.
live shadow는 로봇이 예측 궤적을 따라가지 않으므로 추종오차 때문에 중단될 수 있다.

```bash
uv run --no-sync python tests/robots/test_igris_act_direct.py
uv run --no-sync python tests/robots/test_igris_act_policy.py
```

단위 시험의 DDS는 loopback NIC, domain 219, 임의의 테스트 namespace로 격리한다. 실제 로봇으로
발행하지 않는다. 측정 근거는 프로젝트 `outputs/act_direct_100hz_20261012/REPORT.md`에 기록한다.
