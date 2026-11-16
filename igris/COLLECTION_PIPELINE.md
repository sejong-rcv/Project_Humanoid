# IGRIS 데이터 취득 통합본 — 2026-11-16

이 문서가 현재 취득 실행 안내다. 과거 문서의 날짜가 붙은 배포 경로와 구분한다.
루트 `Project_Humanoid` Git 하나에 Record Web, 센서 시각화·송수신,
operator 및 operator의 네 의존 모듈을 일반 파일로 포함한다.
모델, 원본 데이터, 실행 환경, 세션 로그와 인증정보는 포함하지 않는다.

## 소스 기준

- 루트 원격 기준: `134b12c4271369f176481bd0b813521709d2db21`.
- LeRobot: Project_Humanoid의 현재 파일과 실제 `record_web.sh` 링크가 가리키는
  `igris-record-t5-storage-20261114`의 Record Web 코드·테스트를 통합했다.
- Operator: 실제 `run_operator.sh` 링크 대상의
  `fea94d11bb7bc9723d0759f8396ad8e5b3a5585b`와 로컬 DDS 설정을 포함했다.
- Core: `5b7e63239f5c5f738183a7113c669d862b0541b8`.
- PyRoki: `faffeaff7fab085f3644a175e7f3c1151fb9eed6`.
- Teleop: `2ade58afffdadf19c57c20243e80b5c5f169863d`.
- RCV hand: `f75ce16a17f188f59f2ffbae1fde493d4b737e4c`.

위 revision은 출처다. 게시본에는 경로 통합과 아래 검증 수정이 추가되어 있다.
operator의 `modules/`는 포함된 소스를 사용하며 별도 submodule 갱신이 필요 없다.
원본 작업 폴더·worktree·실행 링크는 변경하지 않았다.

## 포함한 동작

- Record Web은 `dataset.push_to_hub: false`이면 정상 종료·재시도 경로 모두
  Hub 업로드를 건너뛴다. `true`로 설정한 경우에만 finalize 후 업로드한다.
- 기본 저장 위치는 `/media/rcv/T5_EVO/dataset/igris`이며 마운트 누락 시 시작을
  거절한다. 다른 저장장치는 `--output-dir`로 명시한다.
- 현재 로컬 기본 기록은 RGB 3개 + 촉각 2개, `/sensors/bundle`, 15 Hz다.
  6센서 모니터는 RGB 4개 + 촉각 2개, `/sensors/bundle6`를 사용한다.
- 기존 GitHub의 6센서 기록은 `record_robot_six.yaml`로 선택할 수 있다.
  17D state/action/추정 토크와 `complementary_info.phase` 기능은 보존했다.
- operator의 안전영역 경계 투영과 GUI heartbeat 지연 시 HOLD 처리를 포함한다.
  취소된 자동 모션을 임의로 재개하지 않는다.
- READY pose 수신기가 상속한 수신율 상태를 갱신하지 않아 snapshot에서 발생하던
  예외를 수정했다. 하드웨어 gain 값은 변경하지 않았다.

## 환경 준비

모든 명령은 clone한 `Project_Humanoid` 루트에서 시작한다.
환경 설치는 새 기기에서만 수행한다. 현재 운영 환경을 자동으로 재설치하지 않는다.

```bash
cd igris/igris_object_qp
uv sync --locked --extra gui --extra dev --extra dds
cd ../igris-lerobot/lerobot
uv sync --locked --extra igris --extra test
cd ..
pixi install --locked --manifest-path ros2/pixi.toml
```

ROS2 메시지의 소스는 `igris/igris-lerobot/sensor_sender/ros2_ws/src`에 있다.
`build_sensor_msgs.sh`와 `ros2/README.md`를 따라 빌드하고
`FIVE_SENSOR_MSGS_PREFIX`를 해당 `five_sensor_msgs` 설치 prefix로 지정한다.
`ros2/run.sh`는 설치된 `install_igris6` 메시지를 자동으로 우선한다.

현재 게시 설정은 수신 NIC `enp3s0`, 로봇 peer `192.168.50.247`,
TOW peer `192.168.50.163`이다. 새 기기에서는 실제 NIC·주소를 확인해
operator의 `config/*tow*ig17.xml`과 `ros2/fastdds_sensors.xml`을 맞춘다.
`ros2/run.sh`는 IPv4 fragment 설정을 검사하며 필요 시 적용할 명령을 출력한다.
송신기 서비스와 로봇의 센서 발행은 별도 준비가 필요하다.

## 실행

터미널 1 — 센서 확인:

```bash
cd igris/igris-lerobot
bash port_visualizer.sh
```

`http://127.0.0.1:8130`에서 6개 센서의 수신을 확인한다.
중복 영상 구독을 피하려면 취득 전에 시각화기를 종료한다.
센서 없이 HTTP·이미지 갱신 로직을 검사하려면 `bash port_visualizer.sh --self-test`를 사용한다.

터미널 2 — operator:

```bash
cd igris/igris_object_qp
bash run_operator.sh
```

`http://127.0.0.1:8127`. 이 실행기는 실기 제어를 허용하는 기존 옵션을 유지한다.
실제 READY/TOW 연결과 모션은 운영자가 별도로 수행한다.
`IGRIS_OPERATOR_PYTHON`을 지정하면 기존 환경의 Python을 재사용할 수 있다.
기본 READY 자산은 clone에 포함된 `skills/ready_20260923.json`이다.

터미널 3 — Record Web:

```bash
cd igris/igris-lerobot/lerobot
bash examples/igris/record_web.sh --web-port 8131
```

`http://127.0.0.1:8131`. 센서 연결과 취득은 웹에서 시작한다.
기본 mailbox는 이 clone의
`igris/igris_object_qp/artifacts/operator_events/record_handoff`다.
기존 외부 operator와 연결하려면 실제 mailbox를 `--tow-handoff-root`로 지정한다.
`IGRIS_RUNTIME_LEROBOT`은 다른 기존 환경 재사용용이며 소스·설정은 실행한 clone을 따른다.

6센서로 기록하려면:

```bash
bash examples/igris/record_web.sh --web-port 8131 \
  --config_path examples/igris/record_robot_six.yaml \
  --cumulative-repo-id kimyg119/Box_Palletizing_Scenario-A_Bucheon_Warehouse_Realsense
```

두 기록 YAML 모두 기본은 로컬 저장이다. Hub 전송이 필요한 경우 선택한 YAML의
`dataset.push_to_hub`를 켜고 실제 대상·계정·공개 설정을 확인한다.

## 검증 범위와 한계

게시 worktree의 소스를 기존 Python/ROS2 환경에서 검증했다.
새 기기에서 의존성을 처음 설치하는 과정, 실제 센서 수신, 실기 모션은 이번에 실행하지 않았다.
현재 장비의 서비스 재시작과 로봇·송신기 설정 변경도 하지 않았다.

PC 센서 시각화는 `port_visualizer.sh`다. 별도의 송신기용 구형 웹 도구
`run_sensor_web.sh`는 기존 소스에 `sensor_web/` 정적 자산이 빠져 있다.
이 선택적 도구의 HTTP 테스트는 완주하지 못했으며 취득 실행 순서에 사용하지 않는다.
송신기의 capture·bundle·serialization 검사와 PC 시각화 검사는 별도로 수행한다.

2026-11-16 게시 검증 결과:

| 범위 | 결과 |
|---|---|
| Record Web·handoff·pose·ROS2 수신·데이터 스키마/누적 | 98 passed, 5 skipped |
| Operator 전체 회귀 | 1,231개 통과, 4 skipped (전체 실행 후 수정한 profile 테스트 49개 재검사 포함) |
| 공유 제어·ACT 기록·경계 검사 | 155 passed |
| 송신 capture/bundle/transport·launcher | 121개 통과 (종료 테스트 수정 후 6개 재검사 포함) |
| PC 6센서 웹 자체 검사 | snapshot·프레임 인코딩·stale 복구·복수 HTTP client·읽기 전용·정리 통과 |
| 의존성 lock / 문법 | 두 `uv lock --check --offline` 통과; Python 563개·shell 32개 구문 통과 |

송신기 전체 suite는 위 구형 웹 정적 자산 외에도 외부 참조 폴더
`from_rcv_tactile_20261015_212221`가 없어 그대로는 실패한다.
송신 핵심 검사에서는 구형 웹 테스트 파일과 이 자산들에 의존하는 9개 케이스를 제외했다.
5개의 LeRobot skip은 실제 ROS2 환경을 명시적으로 켜야 하는 검사다.
물리 로봇 명령 송신·motion 실행과 실센서 재취득은 수행하지 않았다.
