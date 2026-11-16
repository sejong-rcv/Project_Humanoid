# 📦 설치와 설정

## 의존성

`pyproject.toml`이 package metadata와 의존성을 관리합니다.

- 기본: `numpy`, `websockets`
- `[dds]`: `cyclonedds`
- `[hand]`: `dynamixel-sdk`

### uv

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e '.[dds]'
```

핸드까지 필요하면:

```bash
uv pip install -e '.[dds,hand]'
```

### pip

```bash
python -m pip install -e '.[dds]'
```

`setup.py`와 `requirements.txt`는 필요하지 않습니다. build backend와
dependency range는 `pyproject.toml`에 있습니다.

## Profile

기본 real profile:

```text
profiles/ig17.toml
```

확인할 항목:

- `robot.namespace`
- `robot.domain_id`
- `robot.cyclonedds_xml`
- `robot.status_url`
- `execution.profile = "real"`
- `execution.backend = "cyclonedds"`

CycloneDDS XML은 TOML 파일 위치를 기준으로 상대 경로를 해석합니다.
네트워크 인터페이스와 peer 설정은
[`resources/dds/cyclonedds.xml`](../resources/dds/cyclonedds.xml)에서 확인합니다.

## Python에서 설정 읽기

```python
from igris_core.core.config import load_config

config = load_config("profiles/ig17.toml")
assert config["execution"] == {
    "profile": "real",
    "backend": "cyclonedds",
}
```

`load_config()`는 알 수 없는 section/key, profile/backend 조합, 잘못된
경로를 연결 전에 거부합니다.
