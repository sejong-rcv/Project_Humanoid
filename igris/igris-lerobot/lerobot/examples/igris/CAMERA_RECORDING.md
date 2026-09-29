# 카메라만 녹화하기

기존 `lerobot-record`의 녹화 루프, Rerun, 키보드 조작, 영상 인코딩,
재개 및 Hugging Face 업로드를 사용한다. `camera_only` 입력은 카메라만
연결하며 DDS, 로봇 상태, teleoperator, action은 사용하지 않는다.

```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot
uv run --no-sync lerobot-record --config_path=examples/igris/record_cameras.yaml
```

Rerun Viewer가 열리고 연결 완료 후 녹화가 바로 시작된다.
기본은 30초 × 5 에피소드, 에피소드 사이 정리 시간 10초, 목표 30fps이다.
로컬 저장만 하며, 기본 저장 위치는
`~/.cache/huggingface/lerobot/local/igris_cameras_<날짜시간>`이다.
실제 경로는 로그의 repo_id와 로컬 환경의 HF_LEROBOT_HOME 설정을 확인한다.

| 입력 | Rerun 표시 | LeRobot 데이터셋 키 |
|---|---|---|
| GoPro, 172.28.170.51 (native 1920×1080) | observation.head_cam | observation.images.head_cam |
| USB 포트 7.3 (현재 video0) | observation.left_cam | observation.images.left_cam |
| USB 포트 7.2 (현재 video2) | observation.right_cam | observation.images.right_cam |

좌우는 포트 기준 임시 배정이다. 실제 장착 방향을 보고 YAML에서 경로를 교환한다.
두 USB 카메라의 serial이 같아서 by-id 대신 by-path를 사용한다.
USB 카메라 출력은 RGB 640×480이고, GoPro USB Webcam 원본은 RGB 1920×1080이다.
GoPro 영상은 리사이즈·크롭·패딩 없이 그대로 저장한다.
각 카메라 최신 프레임을 취득하며 하드웨어 동기화는 하지 않는다.
아래 지연 보정 설정을 사용하면 최신 프레임 대신 추정 촬영 시각이 가까운 프레임을 선택한다.

- 오른쪽 화살표: 현재 녹화/정리 구간을 끝낸다.
- 왼쪽 화살표: 현재 에피소드를 버리고 다시 녹화한다.
- Esc: 현재 에피소드를 저장하고 종료한다.
- Ctrl+C는 정상 에피소드 저장 경계가 아니다. 저장하려면 Esc를 사용한다.

터미널 키보드 백엔드라면 실행 터미널에 포커스를 두고 누른다.
`gopro-webcam`과 동시 실행하지 않는다. 같은 GoPro 스트림을 각각 시작/종료한다.

## 녹화 후 업로드

먼저 로그인한다. 토큰을 명령 인자에 적지 않고 로그인 프롬프트에 입력한다.

```bash
uv run --no-sync hf auth login
uv run --no-sync lerobot-record \
  --config_path=examples/igris/record_cameras.yaml \
  --dataset.repo_id=YOUR_HF_USERNAME/igris_cameras \
  --dataset.push_to_hub=true \
  --dataset.private=true
```

이 명령은 녹화를 마친 뒤 저장된 에피소드를 private 데이터셋으로 업로드한다.
위의 첫 로컬 테스트 명령은 업로드하지 않는다.
기존 로컬 데이터만 나중에 올리려면 실제 저장 디렉터리를 지정한다.

```bash
uv run --no-sync hf upload YOUR_HF_USERNAME/igris_cameras \
  /absolute/path/to/saved/dataset --repo-type=dataset --private
```

## GoPro가 시작을 거부할 때

2026-09-09 HERO13에서 `status=4, error=7`이 재현됐다.
Auto Detect(설정 189=100)에서 Standard Lens(189=10)로 변경하면
`webcam/start`가 `status=2, error=0`으로 성공했다. 디지털 화각만 Wide로
변경하는 것으로는 해결되지 않았다. 실제 장착 렌즈와 모드를 확인한다.
드라이버는 렌즈 설정을 자동 변경하지 않는다.

`gopro-webcam`의 `Input should be 0, 1, 2 or 3 ... input_value=4`는
Python SDK 상태값 파싱 오류이다. LeRobot GoPro 드라이버는 이를 우회하지만,
카메라가 반환한 error=7이나 실제 프레임 수신 실패까지 성공으로 처리하지 않는다.

USB만 확인하려면 YAML을 복사하고 `head_cam` 항목을 제거한 뒤 그 파일로 실행한다.
카메라 하나라도 연결되지 않으면 세션 시작은 실패한다.

같은 날 GoPro의 상위 Genesys USB 3.2 허브(`2-6`)가 반복해서
disconnect/reconnect되는 현상도 확인됐다. 이때 HTTP 시작이 성공해도
영상 수신이 타임아웃되므로 케이블/포트/허브 연결을 확인해야 한다.
`journalctl -k --since '2 minutes ago'`로 USB 연결 끊김을 확인할 수 있다.

검증: USB 2대는 기존 recorder로 10초 297프레임을 저장하고 양쪽 영상의
첫/끝 프레임을 재로딩했다. Rerun 카메라 로그의 `static=True`를 제거해
시간축을 복구하고, `camera_only` 세션에서 두 영상 표시를 직접 확인했다.
GoPro 3대 동시 취득과 실제 Hub 업로드는 아직 검증되지 않았다.

## head/wrist 영상의 시간 차이 보정

기본 설정은 서로 다른 카메라의 최신 프레임을 묶는다. GoPro의 인코딩·전송·디코딩
지연이 USB 카메라보다 크면, 같은 데이터셋 프레임에서도 head가 더 과거의 장면이다.
읽기를 병렬화하거나 영상 FPS만 변경하는 것으로 이 차이를 없앨 수 없다.

1. 다른 카메라 프로그램을 종료하고 세 카메라 모두 같은 모니터를 향하게 둔다.
2. 다음 명령을 실행하고 세 카메라가 마커의 흰 테두리까지 볼 수 있도록 조정한다.

   ```bash
   uv run --no-sync python examples/igris/measure_camera_alignment.py
   ```

3. 출력된 `record_cameras_aligned.yaml` 경로로 **새 데이터셋**을 녹화한다.

   ```bash
   uv run --no-sync lerobot-record --config_path=/absolute/path/to/record_cameras_aligned.yaml
   ```

도구는 공통 마커 최소 60개(목표 120개)를 이용해 카메라 간 상대 지연을 추정한다.
지연의 5~95백분위 범위가 100ms를 넘으면 고정 보정값을 생성하지 않는다.
생성한 YAML의 `robot.camera_latency_ms`는 빠른 카메라를 기준으로 한 추가 지연이다.
수치는 측정 결과를 사용해야 하며 head에 임의로 150ms 등을 넣으면 안 된다.
새 설정은 업로드를 끈 상태로 생성된다. 기존 녹화의 `--resume`에는 사용하지 않는다.

보정 모드는 수신 완료 시각에서 측정 지연을 빼서 추정 촬영 시각을 계산한다.
가장 늦게 도착하는 스트림에 맞춰 빠른 카메라의 과거 영상을 선택하므로 전체 표시 지연은
증가한다. 버퍼는 지연값과 FPS에 따라 크기가 제한된다. 새 프레임이 끊기거나
추정 시각 차이가 `robot.max_camera_skew_ms`(기본 40ms)를 넘으면 녹화가 실패한다.

데이터셋에는 각 카메라의 `observation.<camera>_receive_time_s`와
`observation.<camera>_estimated_capture_time_s`도 저장한다(연결 시작 기준 초).
이 값은 호스트 수신 시각과 보정 추정치이며 **센서의 실제 노출 타임스탬프는 아니다**.
LeRobot의 공통 `timestamp`는 기존처럼 프레임 번호/FPS를 유지한다.

보정 후 세 카메라에 동시에 보이는 움직임/마커로 새 영상을 다시 확인해야 한다.
카메라 모드·해상도·전송 경로를 바꾸면 재측정한다. 변동 지연과 노출 타이밍 차이는
남을 수 있어 하드웨어 동기화를 보장하지 않는다. 이미 저장된 영상은 변경하지 않는다.

보정 경로의 실제 USB 테스트: 6초 180프레임 저장/재로딩 통과, 선택된 두 프레임의
호스트 수신 시각 차이 최대 10.71ms. 이 테스트는 두 지연값을 0으로 설정한 버퍼 검증이며,
실제 노출 동기화 또는 head–wrist 보정 성공을 의미하지 않는다. GoPro를 연결하고 위 마커
측정과 보정 후 영상 비교를 마쳐야 한다. USB 포트를 바꾸면 YAML의 by-path도 갱신한다.
