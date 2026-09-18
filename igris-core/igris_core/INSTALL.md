# 설치 및 재현성 확인

`igris-core`는 제조사 Python SDK 환경에 설치해 실기를 제어하는 패키지입니다.
저장소에 들어 있는 SDK wheel은 CPython 3.12 Linux x86_64용이므로 Ubuntu 22.04의
제조사 환경을 그대로 사용하는 경로가 기본입니다.

설치 후 각 함수와 메서드를 호출하는 형태는 [API.md](API.md)를 참고하세요.

## 실기 설치

1. 제조사 SDK 저장소에서 Python 환경을 준비합니다. 경로는 설치 방식에 따라
   다르므로 실제 interpreter를 확인합니다.

   ```bash
   cd /path/to/igris_c_sdk_public/python
   pixi install
   export IGRIS_PYTHON="$PWD/.pixi/envs/default/bin/python"
   "$IGRIS_PYTHON" --version       # Python 3.12.x
   ```

2. 새 저장소를 받고, 공개 Python 의존성을 같은 환경에 설치합니다. 이미 설치된
   호환 버전은 그대로 사용됩니다.

   ```bash
   git clone https://github.com/sejong-rcv/igris_core.git
   cd igris_core
   "$IGRIS_PYTHON" -m pip install "numpy>=1.26,<3" "websockets>=14,<17"
   ```

   `websockets`는 `status_url`과 TOW3/web recording을 사용할 때 필요합니다.
   상태 확인과 LowCmd 실행만 하고 해당 기능을 쓰지 않으면 나중에 설치해도 됩니다.

3. 저장소에 고정된 SDK wheel의 SHA256을 확인하고 `igris-core`를 설치합니다.

   ```bash
   IGRIS_PYTHON="$IGRIS_PYTHON" ./scripts/bootstrap.sh
   ```

   이 스크립트는 외부 package index를 사용하지 않고 `vendor/` wheel과 현재
   저장소만 설치합니다. 따라서 제조사 환경의 Python, native library, DDS 설정은
   별도로 준비되어 있어야 합니다.

4. 설치 결과를 확인합니다.

   ```bash
   "$IGRIS_PYTHON" - <<'PY'
   import importlib.metadata
   import igris_c_sdk
   import igris_core
   print("igris_c_sdk", importlib.metadata.version("igris_c_sdk"))
   print("igris_core", importlib.metadata.version("igris-core"))
   print("sdk", igris_c_sdk.__file__)
   print("core", igris_core.__file__)
   PY
   ```

PyRoki FK/self-collision 계층을 사용할 때는 같은 `IGRIS_PYTHON`으로 별도의
`igris_pyroki` 패키지를 설치한 뒤 `config/ig17.hardware.toml`의 `safety` 설정을
확인합니다.

## 테스트 의존성 설치

테스트까지 실행하려면 다음을 추가합니다.

```bash
"$IGRIS_PYTHON" -m pip install -e ".[dev]"
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$IGRIS_PYTHON" -m pytest -q tests
```

테스트는 fake backend와 in-memory transport만 사용하므로 로봇을 움직이지 않습니다.

## 클린 환경 재현성 검사

설치 절차가 저장소만으로 재현되는지 확인하는 별도 검사입니다. Python 3.12로
임시 virtualenv를 만들고, [requirements/reproducibility-py312.txt](requirements/reproducibility-py312.txt)의
고정 dependency, 저장소의 SDK wheel, editable package를 차례로 설치한 뒤 전체
테스트를 실행합니다. 로봇이나 DDS peer에는 접속하지 않습니다.

```bash
IGRIS_REPRO_PYTHON=/home/tjkim/miniconda3/bin/python3.12 \
  ./scripts/reproducibility_check.sh
```

이 검사는 PyPI에서 공개 dependency wheel을 다운로드하므로 인터넷이 필요합니다.
생성된 임시 환경을 남겨 설치 결과를 조사하려면 `IGRIS_REPRO_KEEP=1`을 지정합니다.
