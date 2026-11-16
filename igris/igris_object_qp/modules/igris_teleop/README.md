# IGRIS Teleop

TOW3 teleoperation applications for IGRIS-C.

## 구성

- `tow3/transport/`: TOW3 `MasterArmState` CycloneDDS 수신
- `tow3/stage1/`: TOW3 pose preview와 PyRoki Stage-1 application
- `third_party/igris_core/`: IGRIS-C robot state/service/LowCmd API submodule
- `third_party/igris_pyroki/`: IGRIS-C PyRoki IK/QP submodule

`igris_c_sdk_public`와 ROS 2는 사용하지 않습니다. TOW3 입력은
CycloneDDS-Python으로 직접 수신하며, 현재 Stage-1 예제는 viewer-only라서
`LowCmd`, torque, service를 송신하지 않습니다.

## 설치

```bash
git clone --recurse-submodules https://github.com/sejong-rcv/igris_teleop.git
cd igris_teleop
git submodule update --init --recursive
uv sync --extra dev
```

기존 clone이라면 다음 명령으로 submodule을 준비합니다.

```bash
git submodule update --init --recursive
uv sync --extra dev
```

## 실행

TOW3 장치가 송신하는 `igris_c_IG18/rt/masterarmstate`를 읽습니다.
CycloneDDS XML의 peer와 로컬 네트워크 인터페이스는 장비 환경에 맞게
수정해야 합니다.

```bash
uv run python tow3/stage1/live_viser.py \
  --dds-xml tow3/stage1/tow3_cyclonedds.xml \
  --domain 0 \
  --namespace igris_c_IG18 \
  --port 8098
```

브라우저에서 `http://127.0.0.1:8098`을 엽니다. viewer에서 오른쪽 A를
누르면 현재 TOW3 자세를 anchor로 잡고 고정 waist·palm-facing IK preview를
시작합니다. 유효하지 않은 IK 결과는 마지막 유효 결과를 유지합니다.

## 테스트

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --extra dev python -m pytest -q
```

## Docs

- [설치와 submodule](docs/01-setup.md)
- [TOW3 DDS 입력](docs/02-dds-masterarm.md)
- [Stage-1 viewer와 PyRoki](docs/03-stage1-viewer.md)
- [문제 해결](docs/04-troubleshooting.md)

실제 DDS 수신은 네트워크와 TOW3 publisher가 필요합니다. 단위 테스트 통과는
실제 장비 수신이나 로봇 동작을 의미하지 않습니다.
