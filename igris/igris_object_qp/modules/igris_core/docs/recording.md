# 📝 관측 기록과 품질 검사

## CLI capture

`capture`는 LowState/RobotState를 기록하는 read-only 명령입니다.

```bash
python -m igris_core.io.capture /tmp/ig17-observation.jsonl \
  --duration 30 \
  --config profiles/ig17.toml
```

이 명령은 `prepare`, motion, publisher acquire, service, torque/mode 변경을
호출하지 않습니다. 기존 파일은 덮어쓰지 않습니다.

품질 보고서:

```bash
python -m igris_core.io.quality /tmp/ig17-observation.jsonl
```

`quality_status=pass` 조건에는 LowState 1건 이상, schema 오류 없음, recorder
loss 없음, 종료 health record 존재가 포함됩니다.

## Python API

```python
from igris_core import Robot

with Robot(
    config="profiles/ig17.toml",
    record_path="/tmp/ig17-observation.jsonl",
    record_metadata={"trial": "read-only"},
) as robot:
    print(robot.status())
    print(robot.recording_health())
```

기록기는 callback에서 값을 복사해 bounded queue에 넣고, 별도 writer thread가
JSONL을 씁니다. `recording_health()`에서 queue overflow, serialization/write/
flush 오류를 확인합니다.

## 기록 범위

- `lowstate`: joint/motor q, dq, tau, temperature, status bits, IMU 등
- `robotstate`: controller state와 mode telemetry
- `lowcmd`: motion session에서 local publish attempt와 command 값
- `health`: recorder 종료 상태와 오류 카운터

수신 기록은 controller가 command를 실제로 적용했다는 증거가 아닙니다.
sequence gap도 packet loss의 단독 증거로 해석하지 않습니다.
