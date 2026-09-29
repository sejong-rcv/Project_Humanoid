# IGRIS LeRobot 명령어

각 블록은 `Project_Humanoid` 저장소 루트에서 시작한다. 기록 전 YAML의 카메라·촉각 포트, GoPro IP, UMI Vive 주소와 좌우 배치를 확인한다. 기록할 때는 시각화기를 종료한다.

## 최초 환경 설치

```bash
cd igris/igris-lerobot/lerobot
uv sync --locked --extra core_scripts --python 3.12
```

## 연결 포트 확인

```bash
lsusb -t
ls -l /dev/v4l/by-path /dev/serial/by-path
```

## 5개 센서 시각화

```bash
cd igris/igris-lerobot
bash port_visualizer.sh
```

## 센서 없이 시각화기 확인

```bash
cd igris/igris-lerobot
bash port_visualizer.sh --demo
```

## UMI 기록: Vive + 로컬 카메라·촉각, Hub 업로드 없음

```bash
cd igris/igris-lerobot/lerobot
uv run --no-sync lerobot-record --config_path=examples/igris/record_umi_local.yaml --dataset.push_to_hub=false
```

## Robot 기록: DDS 상태·LowCmd + 로컬 카메라·촉각, 제어 명령 발행 없음, Hub 업로드 없음

```bash
cd igris/igris-lerobot/lerobot
uv run --no-sync lerobot-record --config_path=examples/igris/record_robot_local.yaml --dataset.push_to_hub=false
```
