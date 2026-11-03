# ROS2 카메라·촉각 입력

데이터 수집(`igris_c`, `igris_c_upper`, `igris_c_umi`, `camera_only`), ACT의
`make_sensors`/`observe`, `port_visualizer`가 같은 ROS2 어댑터를 사용한다.
관절 LowState/LowCmd DDS와 Vive/Quest 입력·제어 경로는 기존 설정을 사용한다.

## 공통 bundle 입력 (2026-10-20)

녹화 YAML의 `robot.ros2_bundle`과 ACT YAML의 최상위 `ros2_bundle`을
`{topic: /sensors/bundle, bundle_time_offsets_ms: {usb_camera_1: 90.0}}`로 설정했다.
`CameraTactileBundle` 하나만 구독하며,
`cameras`/`tactile`의 기존 topic 값은 bundle 안의 센서와 feature 이름을 연결하는 데 쓴다.
구독은 BEST_EFFORT / VOLATILE / KEEP_LAST depth=1이다. 기존 개별 토픽 모드는
`ros2_bundle: null`로 명시해서 사용할 수 있다.

- 각 observation은 **새 bundle 하나**에서 카메라와 촉각을 함께 가져온다.
  이미 소비한 bundle을 다시 반환하지 않으며, 중단·오래된 데이터·잘못된 payload는 오류로 처리한다.
- 3개 카메라와 2개 촉각의 순서, 개별 timestamp, reference stamp를 검증한다.
  `span_ns`는 원본 timestamp 간격과 일치해야 하며, 보정값을 더한 비교 시각의 간격은 40ms 이하여야 한다.
  송신기의 실제 매칭 한도는 30ms다. 원본 header와 GoPro reference stamp는 바꾸지 않는다.
- head camera와 촉각만 쓰는 모델도 전체 bundle을 검증한 후 필요한 feature만 선택한다.
  tactile_0=왼손, tactile_1=오른손은 사용자가 실제 배선을 확인한 매핑이다.
- 모델과 데이터셋은 **15Hz**여야 한다. `record_sensors_30hz.yaml`은 기존 명령어 호환을 위해
  파일명을 유지했지만 내용은 15Hz bundle 녹화다. 이전 30Hz 데이터셋을 그대로 재개하지 않는다.
- `observation.state`, action, 기존 RGB/raw/heatmap feature 이름·shape는 유지한다.
  촉각 EMA는 각 수신 bundle에서 한 번 적용한다. UMI의 수신 timing 값은 모든 센서에 같은
  bundle 도착 시각을 기록하며 촬영 시각으로 해석하지 않는다.
- 관절 LowState와 Vive/Quest는 별도 입력이다. bundle timestamp 역시 송신기 read/decode 완료
  시각이므로 **물리적인 노출·접촉·관절 상태의 완전한 동기화를 보장하지 않는다**.

현재 송신기는 GoPro를 단일 SLICE 스레드 PyAV로 디코딩한다. 수신 LeRobot은 bundle 안의 JPEG만
디코딩하므로 GoPro USB/HTTP/UDP 디코더를 중복 실행하지 않는다. 최신성 우선 송신 설정은
`ready_queue_size: 1`, `startup_buffer_ms: 1.0`이다. 완성된 bundle은 최신 1개만 보관하며,
새 묶음이 오면 이전 대기 묶음을 대체한다. 15Hz 송신 시점에 새 묶음이 없으면 건너뛰고,
이전 프레임을 재전송하지 않는다. 센서별 매칭 이력 20개와 30ms 동기화 기준은 유지한다.
시각화·녹화·ACT는 같은 bundle을 받아 이 동작을 공유한다. 입력이 늦어지면 실제 출력 Hz도
낮아질 수 있으므로 15Hz 연속성을 보장하는 설정은 아니다.
변경 전 동일 입력 비교에서 GoPro decode 완료→bundle 송신 중앙값은 5-set에서 232ms,
1-set에서 40ms였으며, 1-set의 최대 송신 공백은 266ms였다. 이는 새 설정의 재측정값이나
촬영→화면 전체 지연이 아니다. 송신 설정 변경은 `five-sensors.service` 재시작 후 적용되며,
재시작할 때는 촉각 영점 설정을 위해 양쪽 패드를 무접촉 상태로 둔다.

USB 1과 GoPro에 같은 휴대폰 표식을 보여 35초를 기록한 결과, GoPro가 약 80~90ms 늦게
같은 장면을 보고했다. 송신기 `sync.time_offsets_ms: {usb_camera_1: 90.0}`는
USB 1의 비교 시각에 90ms를 더해 GoPro보다 앞서 읽힌 USB 프레임을 선택한다.
수신기 `bundle_time_offsets_ms`도 같은 값을 써야 하며, 시각화기는 `--config` YAML에서 읽는다.
보정값이 없는 과거 bag/송신기에 연결할 때는 해당 mapping을 `{}`로 설정한다.
USB 0과 촉각의 실제 지연은 아직 보정하지 않았다. 이 수치를 다른 센서에 복사하지 않는다.
카메라 설정·노출·디코더를 바꾸면 공통 표식으로 다시 측정한다.
USB 송신 캡처는 드라이버 버퍼 2개와 `exposure_dynamic_framerate=0`을 매 open/reconnect마다
적용한다. 자동 노출·게인은 유지하며, `v4l2-ctl` 실행/설정 확인 실패나 버퍼 협상 실패는 연결
오류로 처리한다. 버퍼 1개에서 MJPEG 디코딩 중 다음 프레임이 누락되던 문제와 자동 노출의
가변 FPS를 함께 해결한 설정이다. 두 USB의 캡처는 약 30.1fps로 확인했으며,
기존 모델의 observation/추론 및 bundle 송신 상한은 **15Hz**를 유지한다.
드라이버 작업 버퍼 2개와 완성된 bundle 대기열 1개는 별개다. 어두운 환경의 밝기 변화와
광학 동기화는 별도로 확인해야 한다.
적용·검증 결과는 [`outputs/usb_capture_fix_20261020/REPORT.md`](../../outputs/usb_capture_fix_20261020/REPORT.md)에 있다.

녹화/추론을 시작하기 전에 별도 `port_visualizer`를 종료하고 내장 Rerun을 사용한다.
두 프로그램을 동시에 켜면 bundle 구독도 두 개가 되어 네트워크 트래픽이 중복된다.
25-epoch 실행 설정을 포함한 기존 epoch_005/010/020/025 YAML에도 동일한 입력을 적용했다.
체크포인트, 게인, 동작 허용 설정은 바꾸지 않았다.

실제 센서 150프레임 녹화·재로딩과 epoch 25 모델의 live 센서 추론 150회를 확인했다.
추론 관절 입력은 저장 샘플이며 물리 제어 검증은 아니다.
근거와 검사 결과는
[`outputs/lerobot_bundle_integration_20261020/REPORT.md`](../../outputs/lerobot_bundle_integration_20261020/REPORT.md)에 있다.

## 토픽과 저장 형식

| YAML 이름 | 토픽 | 메시지 / 원본 크기 |
|---|---|---|
| `left_cam` | `/sensors/usb_camera_0/image_raw/compressed` | `sensor_msgs/msg/CompressedImage`, JPEG 640×480 |
| `right_cam` | `/sensors/usb_camera_1/image_raw/compressed` | 동일, JPEG 640×480 |
| `head_cam` | `/sensors/gopro/image_raw/compressed` | 동일, JPEG 1280×720 |
| `tactile_left` | `/sensors/tactile_0/pressure` | `sensor_msgs/msg/Image`, 32FC1 → 8×32 |
| `tactile_right` | `/sensors/tactile_1/pressure` | 동일, 32FC1 → 8×32 |

현재 촉각 배선은 0=왼손, 1=오른손으로 확인됐다. 배선을 바꾸면 **topic 값**도 함께 바꾼다.
GoPro의 720p를 1280×720으로 설정했다. JPEG 디코딩 크기가 YAML과 다르면 오류로 중단한다.
촬영 장치 번호, 포트, IP는 송신 PC에서 관리한다. 수신 PC는 USB/serial/GoPro HTTP를 열지 않는다.

- 선택 가능한 개별 토픽 모드의 QoS는 **BEST_EFFORT / VOLATILE / KEEP_LAST depth=1**이다.
  기본 bundle 구독도 위의 BEST_EFFORT 설정을 사용한다. ROS 도메인 기본값은 0이다.
  YAML에서 `domain_id`를 생략하면 `ROS_DOMAIN_ID`를 따른다. 명시하면 그 입력만 고정한다.
  visualizer의 `--domain-id`는 YAML/환경변수보다 우선한다. `robot.domain`은 기존 관절 DDS 설정이다.
- 카메라: JPEG → RGB uint8, `observation.images.{head,left,right}_cam`으로 저장한다.
- 촉각 배열은 **8행×32열**로 고정한다. 현재 송신 규격인 12행 메시지는 수신 어댑터에서
  **위쪽 4행을 제거해 `[4:12, :]`만 사용**한다. 아래쪽 행은 제거하지 않는다.
  이미 8행인 메시지는 그대로 사용한다. 다른 크기는 거부한다. YAML의 `rows: 8`은 출력 규격이다.
  12행 지원은 이 전송 경계에만 있으며 수집·시각화·모델 내부에는 12행 배열을 전달하지 않는다.
- 촉각 수치: 선택한 8×32의 보정된 0~1 값을 float32 `(256,)`의
  `observation.tactile_{left,right}_raw`에 저장한다. 이름의 `raw`는 기존 feature 이름이며 ADC가 아니다.
  기준선·threshold·scale을 수신 측에서 다시 적용하지 않는다. N/kPa 단위가 아니다.
- 촉각 모델 입력: 선택한 수신 모드의 새 pressure sample마다 EMA α=0.2를 한 번 적용하고,
  VIRIDIS RGB를 nearest로 10배 확대해 `observation.images.tactile_*_heatmap` `(80,320,3)`을 만든다.
  `heatmap_alpha`로 표시 평활화를 설정한다. 송신 측 JPEG 히트맵은 구독하지 않는다.
  송신기와 수신기의 EMA 시작점/수신 프레임 손실은 다를 수 있다.
- 기존 384값 촉각 또는 1080p GoPro 데이터셋과 스키마가 다르므로 **새 repo_id/root**로 기록한다.
  기존 기록·학습 가중치는 변환하지 않는다. 촉각을 사용하는 ACT live 설정은 checkpoint가
  `(3,80,320)`을 요구해야 하며 다른 크기는 시작 전에 거부한다. 촉각 전체 이미지를 세로로
  압축하지 않는다. RGB만 checkpoint 크기로 resize한다. 과거 전체 이미지 축소로 학습한 모델과
  이번 top-four-row crop의 입력 분포 차이 및 실제 태스크 성능은 별도로 확인해야 한다.
  USB 진단·구형 DDS 경로는 송신 단계부터 8×32만 허용한다.

## 시간·오류 처리

각 입력은 최신 메시지 하나만 보관한다. 첫 프레임은 최대 `startup_timeout_s: 10.0`초,
이후 유효 수신 나이는 `timeout_s: 0.5`초가 기본이다. ACT의 기존 더 엄격한 freshness 검사도 유지한다.
녹화·ACT의 bundle 읽기는 새 묶음을 최대 0.7초 기다린다. `record_robot_local.yaml`은
bundle의 유효 수신 나이도 `timeout_s: 0.7`초로 설정한다. 대기 한도와 수신 나이 제한은
별개이며, 이미 소비한 묶음이나 오래된 묶음을 다시 반환하지 않는다.
JPEG 손상/크기 불일치, 촉각 encoding/stride/payload/크기 불일치, NaN/Inf/0~1 범위 초과는 오류다.
부호·바이트 순서와 row padding을 검사하며 little-endian float32 `step=128`을 수신한다.
동일하거나 과거인 `header.stamp`는 무시해 freshness와 EMA를 갱신하지 않는다.
source clock이 역행하면 recorder를 다시 연결한다. 타임스탬프가 0인 메시지는 거부한다.

`async_read_with_timestamp`와 `record_timing`은 **수신 PC의 perf_counter 수신 시각**을 사용한다.
송신 PC 시각을 로봇/수신 PC monotonic clock과 빼지 않는다. 원래 ROS header는 구독기의
`source_stamp_ns`에 보관하고 순서 검사에 사용하며 데이터셋 timing 필드는 수신 시각이다.
이 검사는 송신 전 지연이나 새 timestamp로 재발행된 정지 영상을 탐지하지 않는다.

### 6센서 웹 Visualizer (2026-11-03)

새 worktree `/home/rcv/worktrees/igris-six-sensor-visualizer`의
`examples/igris/port_visualizer.sh`는 같은 worktree의 `record_robot_local.yaml`을 사용한다.
`/sensors/bundle6` (`five_sensor_msgs/msg/CameraTactileBundle6`) 하나에서
USB 카메라 2개, GoPro, RealSense D435, 촉각 2개를 받아 함께 갱신한다.
웹 화면은 카메라 4개와 촉각 2개를 표시하며 bundle 번호, 보정 후/원본 timestamp 간격을 유지한다.
RealSense는 `images[3]`, 촉각은 `pressures[0:2]`다. 좌우 이름은 Record Web YAML을 따르며
현재 `tactile_0 → tactile_right`, `tactile_1 → tactile_left`다. 화면 아래에 원본 topic도 표시한다.

```bash
IGRIS_RUNTIME_LEROBOT=/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot \
FIVE_SENSOR_MSGS_PREFIX=/home/rcv/worktrees/igris-six-sensor-sender/ros2_ws/install/five_sensor_msgs \
bash /home/rcv/worktrees/igris-six-sensor-visualizer/examples/igris/port_visualizer.sh
```

접속: `http://192.168.50.12:8130` 또는 같은 PC의 `http://127.0.0.1:8130`.
운영 프로세스는 사용자 서비스 `igris-six-sensor-visualizer.service`로 실행한다.
수집/추론 전 별도 viewer를 종료하려면 `systemctl --user stop igris-six-sensor-visualizer.service`.
기존 5센서 소스와 실행기는 그대로 보존하며 다음 명령으로 되돌린다.

```bash
systemctl --user stop igris-six-sensor-visualizer.service
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot
ROS_DOMAIN_ID=0 bash port_visualizer.sh
```

6센서는 웹 모드에서 지원한다. 기존 `--desktop`/USB/`--demo`의 5센서 동작은 유지한다.
송신기는 30ms 보정 간격으로 묶으며 수신 검증 상한은 기존 40ms다.
물리적 동시 노출이나 RealSense의 광학 지연 보정을 입증하는 값은 아니다.

### 기존 5센서 Visualizer

원래 저장소 루트의 `port_visualizer.sh`는 기본으로 `/sensors/bundle`의
**`five_sensor_msgs/msg/CameraTactileBundle`** 하나만 구독한다.
표시는 웹 서버(`0.0.0.0:8130`)가 담당하며 외부 기기에서 `http://<수신 PC IP>:8130`으로 접속한다.
브라우저마다 ROS2 구독을 만들지 않고 한 수신기의 최신 bundle과 인코딩 결과를 공유한다.
`--desktop`은 기존 Tk 화면, `--demo`는 하드웨어 없는 웹 화면이다.
수신 QoS는 **BEST_EFFORT / VOLATILE / KEEP_LAST depth=1**이다.
송신기의 RELIABLE writer와 호환되며, 최신 프레임 소비자는 손실 패킷의 재전송을 요구하지 않는다.
100Mbps 송신 링크에서 RELIABLE 수신 시 전체 트래픽 약 98Mbps와 bundle 누락을 관측했고,
BEST_EFFORT 수신 시 약 51Mbps, 약 98초간 15.00Hz·sequence 누락 0개를 확인했다.
이는 향후 무손실 보장이 아니다. 실제 손실 시 과거 프레임을 반복하거나 timeout을 늘리지 않는다.
`images[3]`은 `usb_camera_0, usb_camera_1, gopro`, `pressures[2]`는
`tactile_0=왼손, tactile_1=오른손` 순서로 해석한다. 모든 nested `header.frame_id`,
증가하는 timestamp/sequence, reference timestamp, 원본 timestamp span과 `span_ns` 일치를 검사한다.
설정된 offset을 적용한 비교 시각의 간격에는 40ms 상한을 적용한다.
하단 `aligned`와 `raw`는 각각 보정 후 간격과 원본 header 간격이다.
카메라/촉각 디코딩이 모두 성공해야 다섯 화면을 함께 갱신한다.
촉각은 위의 8×32 crop/EMA α=0.2/VIRIDIS를 bundle마다 한 번 적용한다.
화면은 새 15Hz bundle을 확인하면 다섯 패널을 함께 갱신하며,
별도 15Hz 화면 타이머 때문에 다음 프레임까지 기다리지 않는다.
화면의 Hz 숫자는 실제 새 bundle 수신률이다.
프레임이 오지 않으면 15Hz로 수신했다고 표시하지 않고 `STALE`을 표시한다.

수집·ACT 입력도 같은 bundle을 15Hz로 사용한다. viewer에서 부분 센서 YAML을 보는 경우에만
`--ros2-input individual`을 사용한다. ACT 자체는 부분 센서 구성도 bundle에서 선택한다.
bundle의 보정 후 40ms 조건은 수신 검증이며 모든 센서의 물리적 동시 노출을 보장하지 않는다.

시각화기는 수신 타임아웃 시 이미지를 지우고 `STALE`을 표시하되 ROS 구독은 유지한다.
새 메시지가 오면 즉시 복구하며, 초기 연결 실패나 잘못된 입력은 재연결한다.
recorder/ACT는 센서 오류를 호출자에 전달하며,
과거 이미지를 정상 샘플로 계속 제공하지 않는다. 한 구독기의 종료가 다른 구독기를 종료하지 않는다.
다만 현재 송신/네트워크 구성에서는 별도 시각화기와 recorder/추론기의 동시 영상 구독 시
전송량 증가와 패킷 조각 유실이 재현됐다. 수집·추론 전에 port visualizer를 종료하고,
화면은 이미 수신한 프레임을 쓰는 `display_data: true`의 Rerun으로 확인한다.

### 여러 센서가 함께 멈췄다가 복구될 때

현재 PC에서는 두 문제가 재현됐다. 유선 `192.168.50.12`와 Wi-Fi `192.168.50.182`를
함께 DDS에 광고하면 버퍼를 증설해도 카메라에 4~8초 수신 공백이 생겼다. 유선 고정으로
이를 해소했지만, 커널을 기존 4MiB/30초로 복원하자 구독 시작 시 조각 버퍼 포화와
전체 센서 중단이 다시 발생했다. 현재 송신 설정에서는 **유선 고정과 커널 조각 버퍼 설정을
함께 적용**해야 한다. 큰 JPEG의 불완전한 IP 조각이 버퍼를 채우는 것이 전체 중단의 원인이다.

시각화·녹화·live 추론의 공통 실행기 `ros2/run.sh`는 `rmw_fastrtps_cpp`와
`ros2/fastdds_sensors.xml`을 고정한다. 외부 센서 통신은
현재 검증한 `enp3s0`만 사용하고 `lo`는 로컬 테스트/프로세스 통신용이다. 일반 네트워크의
Wi-Fi 설정이나 관절 DDS의 CycloneDDS 설정은 바꾸지 않는다. 다른 머신에서는 먼저
`ip -br address`와 `ip route get <송신_PC_IP>`를 확인하고 XML의 NIC 이름을 맞춘다.
셸에 남은 다른 RMW/profile은 대체하고, localhost 제한을 해제해 SUBNET discovery를 사용한다.
센서 `ROS_DOMAIN_ID` 지정값과 관절용 `CYCLONEDDS_URI`/`IGRIS_DDS_INTERFACE`는 유지한다.
XML 변경 후에는 수신 프로그램을 재시작해야 한다.

토픽 discovery가 보이는 것만으로 정상 수신을 판정하지 않는다. 송신 측 `/sensors/sync_status`의
센서별 `source_hz`/`age_ms`와 수신 PC의 아래 값을 함께 확인한다.

```bash
cat /proc/net/sockstat
sysctl net.ipv4.ipfrag_high_thresh net.ipv4.ipfrag_time
nstat -az IpReasmReqds IpReasmOKs IpReasmFails IpReasmTimeout UdpRcvbufErrors
```

`FRAG` memory가 `ipfrag_high_thresh`에 도달하고 `IpReasmFails`가 계속 증가하면
UDP/IP 패킷 조각 재조립 버퍼가 포화된 것이다. 큰 JPEG뿐 아니라 현재 12×32 float32
전송 payload(1536 bytes)도 MTU 1500을 넘으므로 촉각까지 동시에 끊길 수 있다.
이때 freshness timeout을 늘리면 오래된 값을 정상으로 취급하므로 해결책으로 사용하지 않는다.

현재 송신기와 연결하는 이 PC에서는 센서 시작 전에 다음 값을 적용한다.
공통 실행기는 한도가 128MiB 미만이거나 유지 시간이 3초 초과이면 명령을 출력하고 중단한다.
관리자 설정을 자동 변경하지 않으며, 버퍼가 복원된 상태에서 녹화·추론이 시작되는 것을 막는다.
한도는 사전 할당량이 아니다. 두 값은 시스템 전체 IPv4 조각 재조립에 적용되며,
3초 이상 늦게 도착하는 조각은 폐기한다. 아래 명령만 실행하면 재부팅 시 원래 값으로 돌아간다.

```bash
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 net.ipv4.ipfrag_time=3
```

진단 전 값으로 복원하는 명령은 다음과 같다. 현재 송신 설정에서는 끊김이 다시 발생할 수 있다.

```bash
sudo sysctl -w net.ipv4.ipfrag_high_thresh=4194304 net.ipv4.ipfrag_time=30
```

지속적으로 조각이 유실되면 버퍼 증설만으로 충분하지 않을 수 있다. 송신 측의 UDP datagram 크기,
센서 전송량과 유선 경로를 함께 조정해야 한다. Fast DDS의 `maxMessageSize`는 송신 측에도 적용해야
전송되는 datagram 크기가 줄어든다. 수신 PC의 XML만 바꿔 송신 크기가 줄었다고 가정하지 않는다.
초기 캡처에서는 최대 약 65KB UDP datagram이 MTU 1500에서 IP 조각 45개로 나뉘었다.
2026-10-20 송신기 진단에서 외부 UDP transport의 `maxMessageSize=1400`을 적용했다.
수신기의 커널 버퍼 조건도 계속 유지한다.
근거: [ROS2 DDS tuning](https://repo.test.ros2.org/en/rolling/How-To-Guides/DDS-tuning.html),
[Fast DDS transport 설정](https://fast-dds.docs.eprosima.com/en/2.14.x/fastdds/xml_configuration/transports.html),
[Fast DDS 인터페이스 제한](https://fast-dds.docs.eprosima.com/en/2.14.x/fastdds/transport/whitelist.html).

## 실행 환경

현재 PC는 Ubuntu 22.04이며 **Pixi + RoboStack Jazzy**를 설치했다. ROS2/Python 3.12/Tk는
`igris-lerobot/ros2/.pixi/envs/default`에 있고, 재현 가능한 버전은 `ros2/pixi.lock`에 저장한다.
시스템 apt, 기존 Conda 환경, LeRobot `.venv`는 변경하지 않는다. `ros2/run.sh`는 Pixi Python을
사용하면서 LeRobot 소스와 기존 `.venv` 패키지를 로드한다. 두 환경은 같은 CPython 3.12 ABI를 사용한다.
`uv run`만으로 실행하면 ROS2가 보이지 않는다. ROS2가 필요한 명령은 아래 wrapper를 사용한다.
Rerun은 `.venv/site-packages/rerun_sdk.pth`가 추가하는 하위 경로에 설치된다.
`PYTHONPATH`는 `.pth`를 처리하지 않으므로 wrapper에서 `rerun_sdk` 경로도 전달한다.
이 경로는 ACT의 별도 녹화 worker에도 상속된다. 패키지를 중복 설치할 필요는 없다.
모델의 `usb_tactile_left/right` 이름을 쓰는 부분 inference YAML은
`--ros2-input individual --config <YAML>`로 전달할 수 있다.
bundle 기본 모드는 카메라 3개·촉각 2개를 포함한 기본 YAML을 사용한다.
`ros2/run.sh`는 `$HOME/workspace/five_sensor_ws/install/five_sensor_msgs`의
Python 3.12 메시지 패키지를 자동 로드한다. 다른 설치 경로는 `FIVE_SENSOR_MSGS_PREFIX`로 지정한다.
이 PC에서는 사용자가 지정한 `five_sensor_ws/src/five_sensor_msgs/msg/CameraTactileBundle.msg`를
Pixi의 ROS2 Jazzy 환경에서 빌드했다. 재빌드가 필요한 경우:

```bash
# igris-lerobot/에서 실행
bundle_ws="$HOME/workspace/five_sensor_ws"
bundle_python="$PWD/ros2/.pixi/envs/default/bin/python"
bash ros2/run.sh cmake -S "$bundle_ws/src/five_sensor_msgs" \
  -B "$bundle_ws/build/five_sensor_msgs" -G Ninja \
  -DCMAKE_INSTALL_PREFIX="$bundle_ws/install/five_sensor_msgs" \
  -DPython3_EXECUTABLE="$bundle_python" -DPYTHON_EXECUTABLE="$bundle_python" -DBUILD_TESTING=OFF
bash ros2/run.sh cmake --build "$bundle_ws/build/five_sensor_msgs" --parallel 4
bash ros2/run.sh cmake --install "$bundle_ws/build/five_sensor_msgs"
```

```bash
cd /path/to/Project_Humanoid/igris/igris-lerobot
pixi install --locked --manifest-path ros2/pixi.toml
export ROS_DOMAIN_ID=0
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728 net.ipv4.ipfrag_time=3
bash ros2/run.sh python -c 'import rclpy; from sensor_msgs.msg import Image, CompressedImage; print("ROS2 imports OK")'
bash port_visualizer.sh
```

시각화기는 설치된 Pixi 환경을 자동 선택한다. `PORT_VISUALIZER_PYTHON`을 명시하면 그 선택이 우선한다.
데스크톱 터미널에서 실행해야 하며, SSH/TTY의 DISPLAY 부재는 ROS 설치와 별개의 GUI 오류다.
Pixi 실행 시 `/opt/ros/.../setup.bash`로 다른 ROS 환경을 섞지 않는다.
기존 `.venv` 패키지를 갱신한 뒤에는 아래 통합 검사를 다시 실행한다.

Ubuntu 24.04에서는 공식 Jazzy apt 설치도 가능하다. 그 경우 설치 후
`source /opt/ros/jazzy/setup.bash`를 적용하고 ABI가 맞는 Python을 사용한다.
Ubuntu 22.04에 Noble apt 저장소를 추가하는 방식은 사용하지 않는다.
근거: [ROS 플랫폼 지원](https://reps.openrobotics.org/rep-2000/),
[RoboStack Pixi 설치](https://robostack.github.io/GettingStarted.html).
`rclpy`는 LeRobot의 pip/uv extra가 아니다.

아래 Docker 명령은 별도의 **가상 발행자 검증**이다. 현재 PC의 실행에는 Docker가 필요 없다.

```bash
# lerobot/에서 실행. 기존 .venv의 Python 3.12 패키지만 재사용한다.
docker run --rm --network none \
  -e LEROBOT_TEST_ROS2=1 -e ROS_DOMAIN_ID=187 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  -v "$PWD:/workspace:ro" -w /workspace ros:jazzy-ros-base \
  bash -lc 'source /opt/ros/jazzy/setup.bash; export PYTHONPATH=/workspace/src:/workspace/.venv/lib/python3.12/site-packages:$PYTHONPATH; python3 -S tests/robots/test_ros2_sensors.py Ros2WireTest -v'
```

`python3 -S`는 컨테이너의 시스템 SciPy/NumPy와 `.venv` 패키지가 섞이지 않게 한다.
위 컨테이너는 임시 데이터셋을 생성·재로딩 후 삭제한다. 실제 수집용 컨테이너는 송신기에 도달하는
네트워크, 영속 데이터셋 출력 마운트, 추론 시 GPU/체크포인트, 시각화 시 Tk/display가 필요하다.
호스트 `.venv`를 다른 머신으로 복사해 환경 설치를 대신하지 않는다.

실제 시각화·수집·추론 명령은 [README.md](../../../README.md)를 따른다.

## 검증

```bash
# lerobot/에서 실행; 로봇 domain 0과 분리한 domain 188에서 합성 센서만 발행한다.
ROS_DOMAIN_ID=188 LEROBOT_TEST_ROS2=1 \
  bash ../ros2/run.sh python tests/robots/test_ros2_sensors.py
bash ../ros2/run.sh python tests/robots/test_igris_local_sensors.py
```

오프라인 검사는 RGB 변환, JPEG 오류, 촉각 위쪽 4행 제거/8행 입력 보존/endian/stride/범위, 중복 timestamp/수신 중단,
설정 파싱과 공유 factory를 검사한다. Jazzy 검사는 실제 ROS2 발행·수신으로 5개 입력을 받아
LeRobot 데이터셋 저장·영상/수치 재로딩, ACT 관측 조립, 동시 구독, 단절/재개, 재연결과 종료를 검사한다.
합성 메시지 검증이며 실물 센서 수신률·좌우 배치·모델 예측·물리 로봇 동작 검증은 아니다.
