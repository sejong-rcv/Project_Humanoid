# Getting started

## 요구 환경

- Python 3.10 이상
- 기본 계산: NumPy, yourdfpy, 고정 commit의 PyRoki
- Viser: robot extra
- VR tracker bridge: vr extra
- 테스트: dev extra

패키지 의존성의 정확한 버전과 PyRoki commit은 루트의
[pyproject.toml](../pyproject.toml)을 기준으로 합니다.

## 설치

저장소 루트에서 실행합니다.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# 계산 API + pytest
python -m pip install -e '.[dev]'

# Viser/VR까지 포함
python -m pip install -e '.[robot,vr,dev]'
~~~

editable install을 사용하면 PYTHONPATH=src 없이도 package와 console script를
호출할 수 있습니다. 설치하지 않은 상태에서는 아래처럼 PYTHONPATH=src를
붙입니다.

~~~bash
PYTHONPATH=src python -c \
  "import igris_pyroki; print('igris_pyroki import: OK')"
~~~

## 첫 검증

~~~bash
PYTHONPATH=src JAX_PLATFORMS=cpu \
  python examples/solve_absolute.py

PYTHONPATH=src JAX_PLATFORMS=cpu \
  python examples/solve_delta.py

PYTHONPATH=src JAX_PLATFORMS=cpu \
  python examples/object_centric_qp_minimal.py
~~~

JAX/PyRoki 기반 IK는 첫 호출에 compilation 비용이 발생할 수 있습니다.
반복 실행에서는 solver를 만든 뒤 warmup()을 먼저 호출합니다.

## 테스트

환경에 설치된 pytest plugin이 테스트에 영향을 줄 수 있으므로 기본 검증은
plugin autoload를 끕니다.

~~~bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 JAX_PLATFORMS=cpu \
  PYTHONPATH=src python -m pytest -q
~~~

특정 기능만 확인할 때는 해당 테스트 파일을 지정합니다.

~~~bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 JAX_PLATFORMS=cpu \
  PYTHONPATH=src python -m pytest -q \
  tests/test_bimanual_object_qp.py \
  tests/test_bimanual_object_width.py
~~~

## 선택적 native SDK 환경

igris-real-preflight, igris-real-viser, igris-real-palm-align-viser,
igris-collision-editor-viser와 --robot-source sdk 옵션은 native
igris_c_sdk를 로드합니다. 이 경로는 SDK가 제공하는 Python 3.12 환경에서
실행해야 합니다.

SDK 프로젝트 또는 Pixi 환경에서 package를 설치하는 예시는 다음과 같습니다.

~~~bash
pixi run python -m pip install -e /absolute/path/to/igris_pyroki
pixi run igris-real-preflight \
  --namespace igris_c_IG17 \
  --duration-s 5
~~~

환경에 따라 pixi run 대신 SDK 환경의 Python과 console script를 사용합니다.
IGRIS_SDK_ROOT와 IGRIS_PYTHON을 사용하는 저장소 launcher도 있으므로
실제 SDK 경로는 로컬 환경에 맞게 지정합니다. SDK를 import하지 않는 offline
예제와 nominal VR preview는 일반 Python 환경에서 실행할 수 있습니다.

## 의존성 선택

- .[dev]: 계산 API와 pytest
- .[robot]: Viser 기반 box/real preview
- .[vr]: Viser와 pyzmq 기반 virtual tracker 경계
- .[robot,vr,dev]: 로컬 개발에 필요한 전체 선택 기능

## 자주 발생하는 경계

- ModuleNotFoundError: pyroki: editable install만으로는 Git dependency가
  설치되지 않은 상태일 수 있습니다. 네트워크 또는 사전 준비한 dependency를 확인합니다.
- Viser import 오류: robot extra를 설치하고, VR bridge는 vr extra도 설치합니다.
- native SDK import 오류: 일반 venv가 아니라 SDK가 요구하는 Python 3.12 환경에서
  실행합니다.
- GPU를 사용하지 않는 검증은 JAX_PLATFORMS=cpu를 명시합니다.

설치가 끝났으면 [API guide](API.md) 또는 [Runtime workflows](WORKFLOWS.md)로
이동합니다.
