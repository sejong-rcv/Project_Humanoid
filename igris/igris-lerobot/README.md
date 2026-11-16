# IGRIS LeRobot

현재 통합 취득 버전과 실행 순서는 [COLLECTION_PIPELINE.md](../COLLECTION_PIPELINE.md)를 따른다.

6센서 Box Palletizing 취득의 현재 장비별·터미널별 명령은
[SIX_SENSOR_RECORDING.md](SIX_SENSOR_RECORDING.md)를 따른다.
Record Web과 기본 웹 Visualizer는 `/sensors/bundle6`의 카메라 4개(RealSense 포함)와
촉각 2개를 사용한다. 송신 소스와 ROS2 메시지 정의는 `sensor_sender/`에 포함한다.

## 핵심 코드

```text
igris-lerobot/
├── run.sh                         # 현재 checkout의 Python 실행
├── check.sh                       # CPU·오프라인 회귀 검사
├── igris_io.py                    # 로봇 DDS 상태·센서 수신
├── messages/                      # IGRIS DDS 메시지
├── ros2/                          # Pixi ROS2 환경·센서 실행기
│   ├── pixi.toml / pixi.lock
│   └── run.sh
├── lerobot/
│   ├── pyproject.toml / uv.lock    # Python 의존성
│   ├── examples/igris/
│   │   ├── run_record_web.py       # 데이터 수집 웹
│   │   ├── record_robot_local.yaml # 수집 센서·관절 설정
│   │   ├── run_act_direct.py       # 정책 추론·DDS 제어
│   │   ├── run_act_web.py          # 모델 선택·추론 웹
│   │   ├── pick_place_web/         # Pick/Place 전환·추론 기록·업로드
│   │   └── act_inference*.yaml     # 모델별 추론 설정
│   ├── src/lerobot/
│   │   ├── robots/igris_c/         # 관측·정책·궤적·녹화·웹
│   │   ├── cameras/{gopro,ros2}/   # 카메라 입력
│   │   ├── datasets/              # 데이터셋·누적 병합·IGRIS 스키마
│   │   ├── policies/              # ACT·π0.5·GR00T 등
│   │   └── scripts/               # 학습·녹화·평가 CLI
│   ├── task_decomposition/         # 관절 이벤트·깊이·물체 검출 (별도 환경)
│   └── tests/                     # 회귀 테스트
├── skill_orchestration/           # Pick/Place 감독기·오프라인 평가
└── robojev/                       # 영상 기반 성공 판정·평가 웹
```

## 실행 명령어

```bash
# 작업 위치: Project_Humanoid/igris/igris-lerobot
cd Project_Humanoid/igris/igris-lerobot

# Python 3.12 환경 설치 (uv 필요)
uv sync --project lerobot --locked --python 3.12 --extra igris --extra test

# ROS2 센서 환경 설치 (Pixi 필요)
pixi install --locked --manifest-path ros2/pixi.toml
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 net.ipv4.ipfrag_time=3

# 장비별 설정: 실제 유선 NIC와 five_sensor_msgs 설치 경로
export IGRIS_DDS_INTERFACE=eno1
export FIVE_SENSOR_MSGS_PREFIX=/path/to/five_sensor_ws/install/five_sensor_msgs
```

```bash
# 센서 시각화
bash port_visualizer.sh

# 데이터 수집 웹: http://localhost:8131
bash lerobot/examples/igris/record_web.sh --web-port 8131

# 하드웨어 연결 없이 수집 웹 미리보기
bash run.sh examples/igris/run_record_web.py \
  --preview-only --web-host 127.0.0.1 --web-port 8132
```

```bash
# Pick/Place 웹: 모델·processor·첫 프레임·catalog가 있는 기존 runtime
export IGRIS_RUNTIME_ROOT=/path/to/pick_place_runtime
export IGRIS_RUNTIME_LEROBOT=/path/to/model_and_sensor_asset_root
export IGRIS_ROLLOUT_HUB_OWNER=your_huggingface_id
uv run --project lerobot --no-sync hf auth login

# runtime의 active_catalog.txt 또는 configs/catalog.yaml 사용
# http://localhost:8128 — 실행 버튼으로 제어, 종료 및 업로드 버튼으로 private 업로드
bash lerobot/examples/igris/pick_place_web/service.sh start
bash lerobot/examples/igris/pick_place_web/service.sh status
bash lerobot/examples/igris/pick_place_web/service.sh logs
bash lerobot/examples/igris/pick_place_web/service.sh stop
```

```bash
# 저장된 관측으로 추론 검사: 로봇 송신 없음
# config의 checkpoint·dataset_info·sample은 동일 모델의 실제 파일 경로로 지정
bash run.sh examples/igris/run_act_direct.py \
  --config /path/to/inference.yaml --input-mode sample --output-mode shadow

# ACT 학습: 신규 출력 디렉터리 사용
bash run.sh -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=your_huggingface_id/your_dataset \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=/path/to/new_training_run --wandb.enable=false

# Pick/Place 감독기: 기록된 관측으로 오프라인 재생
bash run.sh -m skill_orchestration.replay_supervision \
  --data /path/to/analysis_data --progress /path/to/progress/selected.json \
  --limits /path/to/joint_limits.json --output /path/to/new_replay
```

```bash
# RoboJev 모델 설치·평가 웹: http://localhost:7860
bash robojev/setup.sh
bash robojev/service.sh start
ROBOJEV_WEB_TAILSCALE=0 bash robojev/web_service.sh start
bash robojev/web_service.sh stop
bash robojev/service.sh stop

# CPU·오프라인 회귀 검사 (실기·GPU·Hub 업로드 없음)
bash check.sh
```
