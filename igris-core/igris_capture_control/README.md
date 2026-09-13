# IGRIS-C 캡처 준비 제어

현재 구현은 CycloneDDS 수신 어댑터와 **Torque ON → HOME 도착 → Low-level 상태 확인** 모듈입니다.
실제 송신·로봇 동작·25개 캡처 자세 이동은 아직 검증하지 않았습니다.
사용자가 확인한 실기 조건은 호이스트 지지, HOME 관절값 미확정입니다.

추가된 첫 MuJoCo 토크 시험과 재현 방법은 `tools/CAPTURE_SIMULATION.md`에 있습니다. 시뮬레이터 기본 자세에서 후보 한 개의 왕복을 시험했으며, 모든 관절 0인 HOME에서는 V2 CAD와 허벅지 간섭을 확인했습니다. DDS와 제조사 서비스는 이 시험에 포함하지 않습니다.

## 순서와 완료 판정

1. 최근 `LowState`, `RobotState`와 REAL/SIM 환경을 확인합니다.
2. `SetTorque(TORQUE_ON)` 성공 응답 뒤 새 RobotState를 확인합니다. IDLE이면 `HIGH_LEVEL_JOINT_CONTROL`을 요청하고 새 `HIGH_MOTION_STANDBY` 수신을 기다립니다. 이미 HIGH 대기 상태면 전환을 생략합니다.
3. `SendControlModeCommand(MOTION_PRESET, "HOME", false)`를 호출합니다. SDK README의 STOP 복구 규칙에 따라 STOP에서는 차단되는 모드 전환을 생략하고 HOME을 요청합니다. 이 경우에도 동작 완료와 정착을 확인해야 합니다.
4. HOME 기준값이 없으면, 요청 이후 `HIGH_MOTION_ACTIVE` 관측과 현재 `HIGH_MOTION_STANDBY`를 모두 요구합니다. 관절속도 0.02 rad/s 이하, 1초 동안 위치 변화 폭 0.005 rad 이하일 때 실측 HOME 31축을 이벤트에 저장합니다. 이 값은 영점 명령이 아닙니다.
5. `SendControlModeCommand(LOW_LEVEL_JOINT_CONTROL, "", false)` 성공 뒤 새 `ROBOT_STATE_LOW` 수신을 기다립니다.

각 서비스는 한 번만 요청하며 실패·60초 단계 대기 시간 초과·0.25초보다 오래된 상태는 FAULT로 잠급니다. HOME 완료 상태를 놓쳤거나 제조사 서버가 해당 상태 전환을 발행하지 않으면 자동 통과하지 않습니다. 위 상태 전환은 SDK enum을 사용한 구현 가정이며, 실기 수신 로그로 확인해야 합니다. 서비스 호출 제한 시간은 기본 5초입니다.

`status_bits`는 원본만 기록합니다. 비트 의미가 확인되지 않아 모든 모터의 torque enabled를 판정했다고 주장하지 않습니다. FAULT는 후속 시작 명령 차단이며 물리적 정지 확인이 아닙니다. 이미 요청한 HOME이 계속 실행될 수 있습니다. 자동 torque off는 하지 않습니다.

## 오프라인 검증

프로젝트 루트에서:

```bash
python -m unittest discover -s tests -v
python -m igris_capture_control.dds --help
```

`tools/probe_sdk_contract.py`는 설치된 Python 3.12 SDK 환경에서 실행합니다. 실제 SDK 메시지 객체로 관절 매핑을 검사하며 DDS participant를 초기화하지 않습니다. SDK 환경의 lib 경로를 `LD_LIBRARY_PATH`에 지정해야 할 수 있습니다.

## 실기 수신 도구

`python -m igris_capture_control.dds --domain-id <현재 값> --namespace <현재 값> --cyclone-xml <기존 XML 파일> --output <새 JSONL 경로>`

이 CLI는 수신만 수행합니다. 서비스 클라이언트와 LowCmd publisher를 생성하지 않습니다. `configs/capture_robot.pending.json`에는 현재 SDK의 실행 설정에서 확인한 domain 0, namespace `igris_c_IG17`, `cyclonedds.xml` 경로를 기록했습니다. 해당 XML은 `enx00051bc1636f`를 통해 peer `192.168.99.17`을 지정합니다. 실기 수신으로 검증한 값은 아니므로 `live_connection_verified=false`입니다. 이 JSON을 자동으로 읽어 실행하는 CLI는 아직 없습니다.

별도의 `cyclonedds_camera.xml`은 `enp77s0`와 peer `223.195.39.183`을 사용합니다. 기본 제어 실행 스크립트는 이 카메라용 XML을 선택하지 않습니다. 두 인터페이스가 호스트에 존재하고 link UP인 것은 확인했으나 로봇 연결을 확인한 것은 아닙니다.

로그의 관절값은 `LowState.joint_state()`에서 읽은 PJS 값이며 SDK 순서에서 URDF 이름으로 변환합니다. 모터 축 `motor_state().q()`를 대신 쓰지 않습니다. 손 8축은 이 31축 메시지에 없으므로 만들지 않습니다.

로그에는 호스트 수신 시각과 원본 메시지 헤더를 별도로 저장합니다. `time_basis=host_receive_unix`, `measurement_clock_verified=false`입니다. 네트워크 지연과 원본 시계 동기화를 확인하기 전에는 이 로그의 수신 시각을 카메라 노출과 동기화된 관절 측정 시각으로 취급하면 안 됩니다. 기존 D435 pairing 도구에 바로 넣는 최종 데이터셋 형식도 아닙니다.

## 제어 루프에 연결할 API

`DdsTransport(..., execute_services=True)`로 명시적으로 생성하고 연결한 뒤 `Startup(transport, home_q=None)`을 만듭니다. `begin(transport.snapshot())`은 실제 Torque ON을 요청합니다. 이후 단일 호출 스레드에서 `tick(transport.snapshot())`을 호출하면 HOME 요청과 Low-level 전환이 순서대로 진행됩니다. 이벤트 콜백 `emit`으로 서비스 요청·응답·HOME 실측값·실패 사유를 저장할 수 있습니다.

`require_low_level(feedback)`은 새 피드백으로 Low-level 상태를 재확인하는 시작 조건입니다. 단독으로 LowCmd 발행 권한이나 궤적 안전을 보장하지 않습니다. 이 모듈은 LowCmd publisher/실시간 streamer를 포함하지 않습니다.

다음 연결 작업은 기존 native 300 Hz streamer의 명령 인계와 캡처 자세 경로 검증입니다. 검토한 25개 후보 파일의 `selection_method`에도 `no motion ordering`이라고 명시되어 있습니다. 전체 자세를 순서대로 그대로 보내지 않습니다. 실제 HOME부터 브래킷을 포함한 경로, 관절 제한·추종·토크 여유, PD 게인, 다른 LowCmd 발행자, stop/hold 동작을 확인하고 streamer를 붙여야 합니다. Low-level로 전환한 뒤 프로그램만 종료하는 실기 실행 CLI는 제공하지 않습니다.

## 확인한 로컬 근거

- SDK `python/function_api_example.py`: 서비스 API와 HOME preset.
- SDK `cyclonedds/include/igris_c_sdk/igris_c_msgs.hpp`: RobotState enum, joint/motor 분리, PJS.
- `igris_pyroki/src/igris_pyroki/constants.py`: SDK31과 URDF 관절 이름 대응.
- 기존 `curobo_igris/config/ig17_home_pose.json`: 2026-08-04 실측 기록. 현재 HOME으로 사용하지 않음.

기본 허용오차는 시작 로직의 시험 설정이며 실제 장비에서 검증된 성능 수치가 아닙니다.
