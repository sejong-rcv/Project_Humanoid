# 관절 이벤트·깊이·물체 검출

```text
task_decomposition/
├── pyproject.toml / uv.lock
├── configs/
└── src/
    ├── joint_live/      # 관절·GRASP·FREE·SUDDEN_SLIP
    ├── depth_view/      # D435 RGB·깊이
    ├── detection_live/  # DART/SAM3 검출
    └── viewer/          # 센서·검출 시각화
```

```bash
# DART의 NumPy 1.x 요구 때문에 LeRobot과 별도 환경 사용
cd lerobot/task_decomposition
uv sync --locked --python 3.12
export IGRIS_DDS_INTERFACE=eno1

# configs/*.yaml의 로봇·센서 호스트와 topic을 장비에 맞게 설정
uv run --no-sync python src/joint_live/check_connection.py
uv run --no-sync python src/joint_live/joint_live.py
uv run --no-sync python src/depth_view/depth_view.py
uv run --no-sync python src/viewer/viewer.py

# CUDA와 SAM3 checkpoint 필요
mkdir -p checkpoints
ln -s /path/to/sam3.pt checkpoints/sam3.pt
uv run --no-sync python src/detection_live/detection_live.py
```
