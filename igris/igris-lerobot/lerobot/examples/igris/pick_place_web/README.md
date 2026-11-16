# 4090 main의 정책 웹

4090의 canonical main에서 16개 정책과 관절 경계 보정 코드를 실행한다.
실행 위치는 `/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot`이다.
이 디렉터리에서 다음 한 줄로 8128 웹을 시작한다.

```bash
bash examples/igris/pick_place_web/service.sh start
```

웹 시작과 모델 로드는 로봇 이동·추론을 자동으로 시작하지 않는다.
사용자가 첫 자세 이동이나 추론 시작 버튼을 누른 뒤 기존 제어 검사를 거쳐 실행한다.

```bash
bash examples/igris/pick_place_web/service.sh status
bash examples/igris/pick_place_web/service.sh logs
bash examples/igris/pick_place_web/service.sh stop
```

터미널에서 직접 실행하려면 `bash examples/igris/pick_place_web/serve.sh`를 사용한다.
두 경로 모두 checkout을 cwd·Python source·asset root로 사용하고 `../ros2/run.sh`로 ROS 환경에 진입한다.
모델 subprocess도 같은 checkout의 `serve_act.py`와 Python source를 사용한다.
`upstream_sha256.json`의 검토된 파일 해시가 다르면 시작하지 않는다.

기본 catalog는 [main/catalog.yaml](main/catalog.yaml)이다. 제어 설정, 16개 모델 설정과 첫 자세 JSON을
같은 `main/` 디렉터리에 포함했다. 기존 모델의 순서·이름·가중치·sample·pose 값·정규화·gain을 유지한다. 큰 가중치와 sample은 기존 `.local/` 및 `outputs/` 파일을 계속 사용한다.
추가 정책 `bucheon_ep50_chunk60_17d_best`는 PRO6000에서 학습 중인
`act_chunk60_lr9e5_fp32_17d`의 **2026-11-04 best epoch 25** 고정 사본이다.
검증 `normalized_l1_first_15`는 0.12519095896549673이며, 학습이 진행되어도 이 사본을 자동 교체하지 않는다.
원본 데이터는 `Box_Palletizing_Scenario-A_Bucheon_Warehouse_Realsense`의 episode 0–49,
revision `294d1927aa407b572d8fa5d47c7806318c7faed8`다. 입력은 head·양손 카메라와 촉각 2개이며
RealSense·torque는 사용하지 않는다. 허리 3축+양팔 14축, chunk 60, FP32,
temporal ensemble 0.01과 저장된 정규화 processor를 사용한다.
init pose는 첫 학습 episode 0/frame 0의 원본 action 17D이며 sample·원본·메타데이터 해시를 검증한다.

4090 메모리 여유를 확보하기 위해 π0.5의 모델 설정은 `preload: false`다.
π0.5는 목록에 유지하고 웹의 GPU 로드 버튼으로 필요할 때 로드한다. 추가 ACT를 포함한 나머지
15개 ACT는 시작 시 자동 로드한다. π0.5를 올리기 전에는 사용하지 않는 ACT를 GPU에서 내려
메모리를 확보한다. 모델 로드·해제·선택만으로 로봇 명령을 보내지 않는다.

이전 `active_catalog.txt`는 기본 시작 경로에서 읽지 않는다. 다른 catalog를 명시하려면
`IGRIS_POLICY_CATALOG`를 사용한다. 상대 경로는 이 checkout 기준이다.

ROS 메시지 기본 prefix는 `$HOME/workspace/five_sensor_ws/install_igris6/five_sensor_msgs`다.
이 경로에는 `CameraTactileBundle6`을 포함한 설치본이 필요하며 `FIVE_SENSOR_MSGS_PREFIX`로
다른 설치 위치를 지정할 수 있다. 센서 producer 서비스는 이 웹 시작 스크립트에서 변경하지 않는다.
`IGRIS_RUNTIME_LEROBOT`는 ROS wrapper가 있는 runtime 위치만 바꾸며 source·asset root는 바꾸지 않는다.

녹화 위치는 기본 `$HOME/workspace/Project_Humanoid/.local/act_pick_place_web_20261102`이며
`IGRIS_RUNTIME_ROOT`로 변경한다. 시작할 때마다 나노초 시각을 포함한 새 `runs/` 하위 디렉터리를
선택한다. 기존 녹화 디렉터리를 재사용하지 않으며 upload index는 `recording-index/`를 유지한다.
포트는 `PICK_PLACE_WEB_PORT`로, 녹화 업로드 소유자는 `IGRIS_ROLLOUT_HUB_OWNER`로 지정한다.

- **학습 첫 프레임 자세로 이동**: 선택 모델의 pose JSON을 사용하고 도착 후 대기한다.
  `dataset_source.feature`에 기록한 action/observation 구분과 원본 sample 검증을 유지한다.
- **현재 자세에서 추론 시작**: 접근 이동 없이 첫 명령·현재 자세 차이 검사를 거쳐 실행한다.
- **감속·현재 자세 유지**: 검증된 감속 궤적을 마친 뒤 위치와 gain을 유지한다.
- **새 관측으로 추론 시작·재개**: 사용자가 요청할 때 정책 세대를 바꾸고 이전 추론을 버린다.
- **제어 종료**: writer를 종료한다. 파지를 유지하는 정책 전환에는 유지 기능을 사용한다.

원본 runner의 초기 자세 도착 후 자동 재개는 overlay에서 막는다. 웹의 명시적 재개만 사용한다.
설치 이력은 [DEPLOYMENT.md](DEPLOYMENT.md), 녹화 형식은 [RECORDING.md](RECORDING.md)에 있다.

## 관절 목표 보정 로그

웹의 진단 영역 아래에서 마지막 보정의 **보정 전·후·차이·채택된 궤적 목표·이벤트 시점의
100Hz 명령**을 비교할 수 있다. 표는 선택한 14D/17D 관절 전체를 표시하고 보정된 축만 강조한다.
입력은 chunk에서 temporal ensemble과 역정규화를 거친 현재 실행 목표이며, 미래 chunk 전체나
로봇의 측정 각도가 아니다. 예를 들어 오른팔꿈치 `-2.001144 → -1.980000rad`를 보정해도
정상 범위의 허리 목표는 변경되지 않는다.

`max_projection_correction_rad`는 중단 상한 대신 경고 기준으로 사용한다. 기본 기준은 0.01 rad,
팔꿈치 하한 보정은 안쪽 여유를 더한 0.03 rad다. 초과 시 모든 해당 관절의 보정량과 기준을
웹과 로그에 표시하고 보정 목표를 계속 처리한다. 예를 들어 `-2.010964 → -1.98rad`는
보정량 0.030964 rad 경고를 남긴다. 위치·polygon·시작·목표 변화량·궤적·추종 검사는 유지한다.

실제로 명령을 생성한 각 `(정책, 세대, 결과 번호)`에 대해 최초 보정 이벤트를 한 번 기록한다.
현재 경고·처리 상태와 이벤트 당시 기록은 분리해 표시한다. 경고가 있어도 궤적에 채택됐다는
뜻은 아니다. 궤적 검사가 거부되면 보정 후 목표와
채택된 궤적 목표가 다를 수 있으며, 지연된 첫 연결 목표는 채택 전까지 대기로 표시한다.
브라우저 조회 사이에 발생한 이벤트도 서버에 남고, 웹에는 최근 30건을 표시한다.
경과시간은 첫 ACT 명령 기록 기준이다. 실행 종료·오류 후에는 마지막 수락 목표 기록을 유지하고,
새 실행이나 모델 선택·전환 시 초기화한다. 같은 목표를 100Hz로 반복 송신해도 중복 집계하지 않는다.

전체 실행 기록은 기존 `commands.jsonl`의 `requested_policy_target`, `policy_target`,
`trajectory_target`, `q`, `correction_axes`, `correction_warnings`에서 확인한다.
`result.json`의 `correction_warning_commands`는 경고가 붙은 100Hz 명령 수이며 이벤트 수와 다르다.
웹을 새로고침해도 현재 실행의
보정 이력은 유지되며, 웹 프로세스를 재시작하면 화면 이력은 초기화된다.

로봇 없이 실행하는 경로·catalog 회귀 검사:

```bash
PYTHONPATH=src uv run --no-sync python examples/igris/pick_place_web/test_main_launch.py
```
