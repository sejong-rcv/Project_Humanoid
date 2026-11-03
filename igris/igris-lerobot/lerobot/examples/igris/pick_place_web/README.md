# Pick/Place 웹

```text
pick_place_web/
├── launch.py          # 소스 해시 검증·웹 실행
├── control.py         # 시작·정지·유지·모델 전환
├── entry.py           # 첫 프레임 진입 검사
├── action_poses.py    # 학습 action에서 목표 자세 생성
├── configure.py       # 검증한 모델 bundle에서 catalog 생성
├── serve.sh           # 현재 checkout 실행
├── service.sh         # systemd 사용자 서비스
└── test_*.py          # 오프라인 회귀 검사
```

```bash
# cwd: igris/igris-lerobot
export IGRIS_DDS_INTERFACE=eno1
export FIVE_SENSOR_MSGS_PREFIX=/path/to/five_sensor_ws/install/five_sensor_msgs
export IGRIS_RUNTIME_ROOT=/path/to/pick_place_runtime
export IGRIS_RUNTIME_LEROBOT=/path/to/model_and_sensor_asset_root
export IGRIS_ROLLOUT_HUB_OWNER=your_huggingface_id

# active_catalog.txt 또는 configs/catalog.yaml에서 모델·processor·첫 자세를 읽는다.
bash lerobot/examples/igris/pick_place_web/service.sh start
bash lerobot/examples/igris/pick_place_web/service.sh status
bash lerobot/examples/igris/pick_place_web/service.sh logs
bash lerobot/examples/igris/pick_place_web/service.sh stop

# 직접 실행: 현재 checkout의 소스와 ROS2 환경, 외부 모델 자산 사용
bash ros2/run.sh python lerobot/examples/igris/pick_place_web/launch.py \
  --lerobot-root "$PWD/lerobot" --asset-root "$IGRIS_RUNTIME_LEROBOT" \
  --catalog /path/to/catalog.yaml --rollout-hub-owner "$IGRIS_ROLLOUT_HUB_OWNER" \
  --input-mode sample --output-mode shadow --web-host 127.0.0.1 --web-port 8133

# 실제 로봇·모델 없이 검사
bash run.sh -m pytest -q examples/igris/pick_place_web
```

추론 기록·업로드 형식은 [RECORDING.md](RECORDING.md)를 따른다.

## ROS2 compatibility review (2026-11-03)

The shared ROS2 receiver now also accepts an explicit `CameraTactileBundle6` configuration.
Existing policy YAMLs retain the default five-sensor message type, topic and slot order.
The two receiver hashes in `upstream_sha256.json` were updated after reviewing this opt-in
extension and checking the five-sensor, six-sensor and overlay regressions. This does not
change an existing policy's image contract or select RealSense for that policy.
