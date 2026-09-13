# IGRIS Core

`igris-core`는 제조사 `igris_c_sdk` Python wheel을 transport로 사용하면서
IGRIS-C 로봇의 상태 조회와 LowCmd 동작을 `Robot`/`Motion` API로 감싸는 실행 계층입니다.
이 디렉터리는 `Project_Humanoid` 안에서 독립적으로 설치할 수 있습니다.

## 바로 실행하기

제조사가 제공한 Python 3.12 환경(기존 `igris_c_sdk_public/python/.pixi` 환경)을 준비한 뒤,
다음 명령을 실행합니다.

```bash
cd /path/to/Project_Humanoid/igris-core/igris_core
export IGRIS_PYTHON=/path/to/igris_c_sdk_public/python/.pixi/envs/default/bin/python
./scripts/bootstrap.sh
```

`bootstrap.sh`는 저장소에 포함된 SDK wheel의 SHA256을 확인하고, 외부 package index에
접근하지 않고 `igris_c_sdk`와 `igris-core`를 설치합니다. wheel은 Ubuntu 22 계열
CPython 3.12 Linux x86_64용입니다. 다른 Python/Ubuntu ABI에서는 제조사 SDK 환경을
그대로 사용해야 합니다.

설치 확인:

```bash
"$IGRIS_PYTHON" -m unittest discover -s tests -q
```

## 장비 설정

실제 장비의 namespace, domain, WebSocket 주소를
`igris_core/config/ig17.hardware.toml`에서 확인합니다. `cyclonedds_xml`은 이 TOML
파일을 기준으로 `igris_core/vendor/cyclonedds.xml`을 가리킵니다. 호스트의 Ethernet
인터페이스와 로봇 peer가 다르면 그 XML만 장비에 맞게 편집합니다.

기본 gain은 제조사 31축 배열을 유지하면서 실험으로 안정성을 확인한 양팔 preset을
적용합니다.

- shoulder pitch: Kp 200, Kd 5
- shoulder roll/yaw: Kp 150, Kd 5
- elbow pitch: Kp 250, Kd 5
- wrist yaw/roll: Kp 90, Kd 3
- wrist pitch: Kp 400, Kd 3
- neck yaw/pitch: Kp 200, Kd 3

기본 `safety = "pyroki"`는 명령 전 FK·자기충돌·관절 제한 검사를 수행합니다.
PyRoki를 설치하지 않은 제조사 환경에서는 `safety = "limits"` 또는 `"none"`을
선택할 수 있지만, 제조사 컨트롤러의 최종 제한은 계속 적용됩니다.

## 상태 조회와 실행

먼저 LowCmd를 보내지 않는 상태 조회를 수행합니다.

```bash
cd /path/to/Project_Humanoid/igris-core/igris_core
"$IGRIS_PYTHON" examples/shoulder.py \
  --config config/ig17.hardware.toml
```

호이스트가 로봇을 지지하고 동작 공간과 E-stop을 확인한 뒤에만 실행 플래그를
사용합니다. 아래 예시는 초기화(BMS+Motor, Torque ON, HOME), LOW 전환, 양쪽 어깨
pitch의 제한된 이동 후 시작 자세 복귀를 수행합니다.

```bash
"$IGRIS_PYTHON" examples/shoulder.py \
  --config config/ig17.hardware.toml \
  --execute --both-arms --delta-deg=-10
```

`duration`은 초 단위이며 quintic position blend에 사용됩니다. 다른 동작과
캘리브레이션 runner는 상위 디렉터리에서 실행합니다.

```bash
cd /path/to/Project_Humanoid/igris-core
"$IGRIS_PYTHON" tools/run_igris_core_calibration.py --pose left_info_05
```

runner는 기본적으로 plan-only입니다. 실기 플래그는 별도의 물리 준비·호이스트·E-stop
확인과 명시적 승인 뒤에만 사용합니다. 자세·경로 fixture와 상세 API는
[`igris_core/README.md`](igris_core/README.md)를 참고하세요.

## 포함 범위

소스, 설정, 테스트, 캘리브레이션 도구, CAD bracket, 제조사 SDK wheel과 실행에 필요한
소형 plan fixture를 포함합니다. 반복 생성되는 대용량 trace/video와 Python build/cache
출력은 저장소에 넣지 않습니다.

실제 로봇에 명령을 보내는 코드는 `igris_core/igris_core/robot.py`와
`igris_core/igris_core/sdk_backend.py`에 있으며, 테스트는 fake backend만 사용합니다.
