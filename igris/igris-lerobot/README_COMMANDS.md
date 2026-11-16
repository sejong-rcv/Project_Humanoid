# IGRIS LeRobot 실행 명령

기본 센서 입력은 ROS2 카메라 3개·촉각 2개다. YAML의 left/right는 센서 0/1에 매핑한다.
실제 좌우를 확인하고 topic을 교환한다. 관절 DDS와 Vive/Quest는 기존 설정을 유지한다.
[입력 규격·환경·검증](lerobot/examples/igris/ROS2_SENSORS.md)을 먼저 확인한다.
각 블록은 `Project_Humanoid` 루트에서 시작하며, 같은 터미널에 아래 환경 설정을 적용한다.

## 환경 설정

현재 Ubuntu 22.04 PC에는 **Pixi + RoboStack Jazzy**를 설치했다. 공식 Jazzy apt 패키지는
Ubuntu 24.04용이므로 이 PC에서 `/opt/ros/jazzy/setup.bash`를 source하지 않는다.
Pixi가 Python 3.12·ROS2·Tk를 제공하고, `ros2/run.sh`가 기존 `lerobot/.venv` 패키지를 재사용한다.
새 머신에는 LeRobot `.venv`부터 준비해야 한다. `uv sync`만으로 ROS2가 설치되지는 않는다.

```bash
cd igris/igris-lerobot
pixi install --locked --manifest-path ros2/pixi.toml  # 최초 설치/복원; 현재 PC는 설치 완료
export ROS_DOMAIN_ID=0
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 net.ipv4.ipfrag_time=3
bash ros2/run.sh python -c 'import rclpy; from sensor_msgs.msg import Image, CompressedImage; print("ROS2 imports OK")'
```

센서마다 YAML의 `domain_id`를 생략하면 환경변수를 따른다. 명시하면 해당 입력은 고정한다.
`robot.domain`, ACT의 `--domain`은 관절 DDS 도메인으로 센서 ROS 도메인과 별개다.

시각화·데이터 수집·live 추론은 모두 `ros2/run.sh`의 같은 센서 환경을 사용한다.
이 실행기는 `rmw_fastrtps_cpp`와 `ros2/fastdds_sensors.xml`을 고정해 센서 통신을
**유선 `enp3s0`와 로컬 `lo`로 제한**한다. 현재 PC에서 유선·Wi-Fi 주소를 함께 광고하면
카메라 패킷 조각이 유실되는 문제가 재현됐다. Wi-Fi 자체를 끄지는 않는다.
다른 PC에서는 `ip -br address`, `ip route get <송신_PC_IP>`로 확인한 유선 NIC로 XML을 수정한다.
터미널에 남은 다른 RMW/profile은 이 실행에서 대체하고 `ROS_LOCALHOST_ONLY=0`,
`ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`을 적용한다. `ROS_DOMAIN_ID`는 지정값을 유지하며
생략하면 0이다. 관절용 `CYCLONEDDS_URI`와 `IGRIS_DDS_INTERFACE`는 유지한다.

현재 송신기의 큰 UDP 패킷은 수신 PC의 기본 4MiB 조각 버퍼를 포화시킨다.
이 PC에서는 유선 고정과 함께 다음 설정도 적용해야 한다(재부팅하면 다시 적용).
실행기는 버퍼가 128MiB 미만이거나 유지 시간이 3초 초과이면 필요한 명령을 출력하고
수집·추론을 시작하기 전에 중단한다. 실행 중 sudo를 호출하거나 시스템 설정을 변경하지 않는다.

```bash
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 net.ipv4.ipfrag_time=3
```

이 값은 시스템 전체 IPv4 조각 버퍼 한도/유지 시간이며, [진단 및 복원 방법](lerobot/examples/igris/ROS2_SENSORS.md#여러-센서가-함께-멈췄다가-복구될-때)을 참고한다.

## 송신 토픽 확인

```bash
cd igris/igris-lerobot
bash ros2/run.sh ros2 topic list --no-daemon -t
bash ros2/run.sh ros2 topic info --no-daemon -v /sensors/bundle
```

기본 녹화 설정은 `/sensors/bundle`의 `five_sensor_msgs/msg/CameraTactileBundle` 하나를
BEST_EFFORT / VOLATILE로 구독한다. 15Hz로 기록하며 USB 1에 +90ms 보정을 적용한
시각 간격을 40ms 이내로 검증한다. YAML의 카메라·촉각 topic은 bundle 내부 센서 매핑이다.
수신 PC에 USB 포트나 GoPro IP를 지정하지 않는다.

## 센서 시각화

```bash
cd igris/igris-lerobot
bash port_visualizer.sh
# 수집과 동일한 YAML로 확인
bash port_visualizer.sh --config lerobot/examples/igris/record_robot_local.yaml --domain-id 0
# ROS2/센서 없이 화면 확인
bash port_visualizer.sh --demo
```

`--domain-id`는 시각화기의 YAML/환경변수보다 우선한다.
설치된 Pixi 환경을 자동으로 선택한다. 기본 웹 서버는 `0.0.0.0:8130`에서 실행하며 SSH/TTY도 지원한다.
외부 기기의 브라우저에서 `http://<수신 PC의 IP>:8130`으로 접속한다. 같은 LAN/Wi-Fi 또는 VPN을 사용한다.
주소/포트는 `--host 0.0.0.0 --port 8130`으로 지정한다. 웹은 로그인 없는 조회 전용이므로 신뢰하는 네트워크에서 사용한다.
여러 브라우저는 하나의 ROS2 수신기를 공유한다. 별도 녹화/추론 프로세스와의 중복 구독은 여전히 피한다.
기존 Tk 창은 `--desktop`, 센서 없는 웹 검사는 `--self-test`로 실행한다.
ROS2와 LeRobot을 불러올 수 있는 Python을 `PORT_VISUALIZER_PYTHON`으로 지정할 수 있다.
현재 송신/네트워크 구성에서는 **수집·live 추론 전에 별도 port visualizer를 종료한다.**
같은 영상의 중복 구독으로 전송량이 늘면 유선·128MiB/3초 설정에서도 유실이 재현됐다.
수집·추론 중 화면 확인은 `display_data: true`의 Rerun을 사용한다. 이미 수신한 프레임을
표시하므로 별도 ROS2 영상 구독을 추가하지 않는다. USB baseline을 다시 잡지 않는다.
여러 센서가 함께 끊기면 [UDP 재조립 버퍼 진단](lerobot/examples/igris/ROS2_SENSORS.md#여러-센서가-함께-멈췄다가-복구될-때)을 확인한다.
시각화의 `STALE`은 새 메시지 대기 상태이며, 구독을 유지해 수신이 재개되면 바로 복구한다.
기존 로컬 USB 진단이 필요할 때만 `bash port_visualizer.sh --transport usb`를 사용한다.

## UMI 수집: Vive + ROS2 카메라·촉각

```bash
cd igris/igris-lerobot/lerobot
bash ../ros2/run.sh python -m lerobot.scripts.lerobot_record \
  --config_path=examples/igris/record_umi_local.yaml \
  --dataset.repo_id=local/ros2_umi --dataset.push_to_hub=false
```

YAML의 Vive endpoint를 실제 송신 주소에 맞춘다. 파일명의 `local`은 기존 호출 호환을 위해 유지했다.

## Robot 수집: 관절 DDS + ROS2 카메라·촉각

```bash
cd igris/igris-lerobot/lerobot
IGRIS_DDS_INTERFACE=enp3s0 bash ../ros2/run.sh python -m lerobot.scripts.lerobot_record \
  --config_path=examples/igris/record_robot_local.yaml \
  --dataset.repo_id=local/ros2_robot --dataset.push_to_hub=false
```

현재 PC의 관절 수신용 NIC는 `enp3s0`이다. ROS2와 bundle 메시지 환경이 필요하므로
기존 `uv run --no-sync lerobot-record` 대신 위 실행기를 사용한다. `allow_control: false`로
제어를 발행하지 않는다. 촉각은 위쪽 4행을 제외한 8×32(256값/80×320 히트맵)로 저장한다.
GoPro 720p/촉각 256값과 스키마가 다른 기존 데이터셋에는 resume하지 않는다.
YAML의 기존 업로드/에피소드 설정은 유지했으므로 위 local-only override 없이 사용할 때는 값을 확인한다.

## 센서만 수집

```bash
cd igris/igris-lerobot/lerobot
# 카메라 3개 + 촉각 2개, Vive/관절 없음
bash ../ros2/run.sh python -m lerobot.scripts.lerobot_record --config_path=examples/igris/record_sensors_30hz.yaml
# 카메라 3개만
bash ../ros2/run.sh python -m lerobot.scripts.lerobot_record --config_path=examples/igris/record_cameras.yaml
# 짧게 저장한 뒤 영상 재로딩까지 확인
bash ../ros2/run.sh python examples/igris/record_three_cameras.py --frames 90
```

`record_three_cameras.py`도 `--config`로 동일한 cameras YAML을 받는다.
기존 `--ip-address`, `--left`, `--right`, `--usb-only` 대신 YAML의 topic을 편집한다.

## ACT live 입력 확인: 제어 발행 없는 shadow

수집 action이 absolute PJS임을 확인한 경우 아래 `--pjs-provenance-confirmed`를 사용한다.

```bash
cd igris/igris-lerobot/lerobot
bash ../ros2/run.sh python examples/igris/run_act_direct.py \
  --config_path examples/igris/act_inference.yaml \
  --input-mode live --output-mode shadow --pjs-provenance-confirmed \
  --seconds 5 --output-dir "/tmp/act-live-shadow-$(date +%Y%m%d-%H%M%S)"
```

GPU 추론 서버는 기존 `serve_act.py`로 먼저 시작한다. 서버는 센서를 구독하지 않으며,
카메라·촉각을 받는 `run_act_direct.py`/`run_act_from_start.py`는 위 공통 실행기로 시작한다.
체크포인트·dataset_info·상태 연결은 [ACT_DIRECT.md](lerobot/examples/igris/ACT_DIRECT.md)의
기존 조건을 따른다. ROS2 센서 설정은 `act_inference*.yaml`에 포함된다.
별도 센서 YAML을 쓰려면 `--sensors examples/igris/act_walk_low_sensors.example.yaml`을 지정한다.
촉각 없는 모델은 해당 `act_inference_no_tactile.yaml` 또는 1kg 설정의 `tactile: {}`를 사용한다.
실제 제어 발행에 관한 기존 실행 조건과 승인 범위는 바뀌지 않았다.
