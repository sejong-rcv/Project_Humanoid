# 설치와 submodule

## 요구사항

- Python 3.10 이상
- [`uv`](https://docs.astral.sh/uv/)
- TOW3와 통신할 수 있는 네트워크 인터페이스

`igris_teleop`은 다음 두 저장소를 submodule로 사용합니다.

- `third_party/igris_core`: IGRIS-C의 robot state, service, `LowCmd` API
- `third_party/igris_pyroki`: IGRIS-C용 IK/QP와 robot description

TOW3 입력 경로는 `igris_c_sdk_public` 또는 ROS 2에 의존하지 않습니다.

## 새 clone

```bash
git clone --recurse-submodules https://github.com/sejong-rcv/igris_teleop.git
cd igris_teleop
uv sync --extra dev
```

## 기존 clone

```bash
git submodule sync --recursive
git submodule update --init --recursive
uv sync --extra dev
```

submodule의 현재 checkout은 상위 저장소가 기록한 commit으로 고정됩니다. 최신
submodule commit으로 임의 변경하지 말고, 변경 시 해당 저장소의 commit을 먼저
만든 뒤 이 저장소의 gitlink를 갱신합니다.

## 테스트

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --extra dev python -m pytest -q
```

이 명령은 DDS publisher 없이 실행되는 단위 테스트입니다.
