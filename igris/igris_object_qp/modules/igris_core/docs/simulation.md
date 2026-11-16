# 🧪 Simulation

## Profile

시뮬레이터 profile은 다음 파일입니다.

```text
profiles/ig17.sim.toml
```

```bash
python examples/shoulder.py --config profiles/ig17.sim.toml
```

이 명령은 simulator profile의 상태 경로를 확인합니다. 실제 로봇에
연결하지 않습니다.

## Deterministic test transport

재현 가능한 motion smoke는 테스트에서 `DeterministicMitTransport`와
`ManufacturerSimBackend`를 명시적으로 주입합니다.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_sim_end_to_end.py -p no:cacheprovider
```

동일 seed에서는 LowCmd와 LowState sequence가 동일해야 합니다. 이 결과는
in-memory simulation 증거이며, 제조사 simulator runtime이나 실제 로봇의
안전·접촉·보행 검증으로 해석하지 않습니다.

## 코드에서 backend 주입

오프라인 테스트는 `Robot`에 backend를 직접 주입할 수 있습니다.

```python
from igris_core import DeterministicMitTransport, ManufacturerSimBackend, Robot

transport = DeterministicMitTransport(fixed_timestep_s=0.001, seed=0)
backend = ManufacturerSimBackend(
    transport=transport,
    config={
        "transport": "dds",
        "namespace": "igris_c_IG17",
        "domain_id": 0,
        "lowcmd_topic": "rt/lowcmd",
        "lowstate_topic": "rt/lowstate",
        "robotstate_topic": "rt/robotstate",
        "fixed_timestep_s": 0.001,
        "seed": 0,
    },
)

with Robot(config="profiles/ig17.sim.toml", backend=backend) as robot:
    robot.initialize()
    robot.prepare(mode="low")
```
