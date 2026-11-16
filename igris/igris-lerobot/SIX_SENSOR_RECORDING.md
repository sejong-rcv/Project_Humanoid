> 이 문서는 2026-11-03 배포 기록이다. 현재 실행 경로·로컬 저장 정책과 6센서 선택 방법은 [COLLECTION_PIPELINE.md](../COLLECTION_PIPELINE.md)를 따른다.

# 6센서 Box Palletizing 취득 — 4090 / Igrisc

2026-11-03 검증한 구조: Igrisc의 기존 센서 취득 1개를 두 동기화기가 공유한다.
기존 `/sensors/bundle`은 5센서 모델용으로 유지하며 새 수집과 웹 Visualizer는
`/sensors/bundle6`만 사용한다. 5센서 구독자가 없으면 해당 영상의 이중 수신은 없지만,
5센서 동기화 계산은 남는다. 기존 capture 서비스를 재시작하면 촉각 영점을 다시 잡는다.

이 저장소의 `sensor_sender/`는 송신 소스·테스트·두 메시지 정의를 포함한다.
Igrisc의 검증된 배포 경로와 서비스는 그대로 보존한다. 소스 근거는 sender `1777016`,
receiver `a55e6ca`, visualizer `1677e93`이며 최신 Project_Humanoid main에 통합했다.
모델, 원본 데이터, Python 환경, 메시지 빌드 산출물은 커밋에 포함하지 않는다.

아래는 현재 장비에서 실행하는 명령이다. 수신 PC의 통합 checkout은
`/home/rcv/worktrees/igris-six-sensor-main-20261103`이며 기존 환경·pose·저장 경로를 재사용한다.
일반 clone에서는 `IGRIS_RUNTIME_LEROBOT`을 생략하면 자기 checkout을 사용한다.
로봇의 LowState/LowCmd 및 native `igris_c_IG17/sensor/d435_color` 송신과
TOW3 하드웨어 연결은 기존 운용 절차로 준비되어 있어야 한다.

## 터미널 1 — Igrisc 센서 송신

```bash
ssh Igrisc
systemctl --user start five-sensors.service six-sensor-sync.service
systemctl --user status five-sensors.service six-sensor-sync.service --no-pager
journalctl --user -u six-sensor-sync.service -f
```

`start`는 이미 실행 중인 서비스를 재시작하지 않는다. `healthy=True`, 약 15Hz,
`missing=[]`를 확인한다. `journalctl`의 Ctrl+C는 로그 보기만 종료한다.

## 터미널 2 — 수신 PC 센서 확인 (취득 전)

현재 8130 서비스가 실행 중이면 먼저 중지해 포트를 비운다.

```bash
systemctl --user stop igris-six-sensor-visualizer.service
cd /home/rcv/worktrees/igris-six-sensor-main-20261103/igris/igris-lerobot
export IGRIS_RUNTIME_LEROBOT=/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
export FIVE_SENSOR_MSGS_PREFIX=/home/rcv/worktrees/igris-six-sensor-sender/ros2_ws/install/five_sensor_msgs
export ROS_DOMAIN_ID=0
bash port_visualizer.sh
```

<http://127.0.0.1:8130>에서 카메라 4개와 촉각 2개가 LIVE인지 확인한다.
확인 후 **Ctrl+C로 종료한 다음 취득**한다. 취득 중에는 별도 센서 구독을 늘리지 않고
Record Web의 `display_data: true` Rerun 화면을 사용한다.
재부팅 후 fragment buffer 검사에 막히는 경우에만 적용한다.

```bash
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 net.ipv4.ipfrag_time=3
```

## 터미널 3 — 수신 PC Viser / TOW

현재 8127 Viser는 실행 중이므로 그대로 사용한다. 기존 세션을 정상 종료한 후
다시 실행할 때만 아래 명령을 사용한다. 로봇 제어가 가능한 프로세스다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris_object_qp
export PYTHONPATH="$PWD/src:$PWD/modules/igris_core:$PWD/modules/igris_pyroki/src:$PWD/modules/igris_teleop:$PWD/modules/rcv_hand/src"
env -u IGRIS_TEST_PARALLEL_HANDOVER -u IGRIS_TEST_TOW_OFFSET \
  PYTHONDONTWRITEBYTECODE=1 \
  /home/rcv/workspace/igris_operator_20261007/.venv/bin/python -m igris_object_qp.operator_gui \
  --config config/operator_record_tow_entry_8127.json \
  --host 0.0.0.0 --port 8127 --allow-real-hold
```

<http://127.0.0.1:8127>에서 기존 READY/TOW 연결 절차를 수행한다.
Record Web과 공유하는 mailbox는
`/home/rcv/workspace/igris_operator_20261007/artifacts/operator_events/record_handoff`다.

## 터미널 4 — 수신 PC Record Web

기존 8131의 취득·저장·업로드가 끝난 idle 상태에서 전환한다.

```bash
systemctl --user stop igris-record-realsense.service
cd /home/rcv/worktrees/igris-six-sensor-main-20261103/igris/igris-lerobot/lerobot
export IGRIS_RUNTIME_LEROBOT=/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
export FIVE_SENSOR_MSGS_PREFIX=/home/rcv/worktrees/igris-six-sensor-sender/ros2_ws/install/five_sensor_msgs
export IGRIS_DDS_INTERFACE=enp3s0
export ROS_DOMAIN_ID=0
bash examples/igris/record_web.sh --web-port 8131 \
  --tow-handoff-root /home/rcv/workspace/igris_operator_20261007/artifacts/operator_events/record_handoff
```

<http://127.0.0.1:8131>에서 새 세션 이름·에피소드 수·작업 설명을 설정하고 취득한다.
Next는 현재 에피소드를 저장한다. 종료 후 저장·비공개 누적 업로드 완료를 확인한다.
Pose/TOW 버튼은 실제 로봇을 움직이므로 운영자가 기존 안전 절차에 따라 조작한다.

- 로컬 저장: `/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot/outputs/recordings/`
- 누적 대상: `kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse_Realsense` (private)
- 15fps, RGB 4개 + 촉각 이미지 2개, 17D state/action/토크, `complementary_info.phase` 유지
- RealSense: `observation.images.realsense`, RGB 640×480
- 현재 tactile 매핑: `tactile_0 → tactile_right`, `tactile_1 → tactile_left`

## 터미널 5 — 상태 확인 (선택)

```bash
curl -fsS http://127.0.0.1:8131/status | python3 -m json.tool
```

Hub 인증은 기존 계정의 저장된 인증을 사용한다. 새 머신에서만 해당 환경의
`hf auth login`으로 준비한다. 이 실행 안내는 데이터나 모델 다운로드를 자동 수행하지 않는다.

## 복원

새 foreground Web을 Ctrl+C로 종료한 뒤 다음을 실행하면 이전 배포 경로로 돌아간다.

```bash
systemctl --user start igris-record-realsense.service
systemctl --user start igris-six-sensor-visualizer.service
```

송신기는 바꾸지 않았으므로 복원에 capture 재시작이 필요 없다. 기록 중에는 Visualizer를
함께 시작하지 않는다. 타임스탬프 매칭은 송신 30ms/수신 검증 40ms이며 물리적 동시 노출과
RealSense 광학 지연 보정까지 입증하지 않는다.
