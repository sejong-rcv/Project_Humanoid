# Robot Agent Monitor C-lite v0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an observer-only local dashboard that deterministically replays four synthetic robot-task traces and shows explainable rule-based phase, status, reason, uncertainty, and evidence snapshots.

**Architecture:** Typed trace contracts feed either a built-in scenario source or a JSONL replay source. A stateful rule monitor evaluates each run, a loopback-only standard-library HTTP server exposes read-only JSON, and a vanilla browser page replays the precomputed samples and snapshots without a streaming backend.

**Tech Stack:** Python 3.13 standard library, dataclasses, enums, `http.server`, vanilla HTML/CSS/JavaScript, pytest 9.1.

**Spec:** `docs/superpowers/specs/2026-09-05-robot-agent-monitor-c-lite-design.md`

## Global Constraints

- Runtime code uses only the Python standard library; pytest is test-only.
- The monitor is observer-only and contains no robot, ROS, DDS, planner, controller, actuator, LLM, or MCP integration.
- The server always binds to `127.0.0.1`; there is no host override.
- Built-in traces retain data origin `SYNTHETIC`; JSONL replay changes only transport to `JSONL_REPLAY`.
- Monitor output contains no probability-like value. Every non-running decision includes exact rule evidence.
- Demo thresholds use config version `demo-v0`, are labeled `DEMO_ONLY`, and are not robot safety limits.
- Invalid traces are rejected as `TraceLoadError`; they are never converted into robot-task failure snapshots.
- All tests run without network access and without wall-clock waits for the virtual ten-second hold.
- Preserve the user-owned untracked `robot_agent_skill.md`; do not modify, stage, or claim integration with its IGRIS wrist-alignment contract in v0.

## File Structure

```text
pyproject.toml                         package metadata and pytest import path
README.md                              local quick start and validity boundary
src/robot_agent_monitor/
  __init__.py                          public package version
  __main__.py                          CLI source selection and server startup
  contracts.py                         enums, trace/output dataclasses, validation
  config.py                            immutable demo rule configuration
  sources.py                           TraceSource protocol and JSONL round trip
  scenarios.py                         deterministic built-in traces and expectations
  monitor.py                           temporal rule monitor
  server.py                            loopback HTTP API and static asset serving
  web/index.html                       dashboard structure
  web/app.js                           replay state and rendering
  web/styles.css                       dashboard presentation
tests/
  test_contracts.py                    type and field validation
  test_sources.py                      source invariants and JSONL behavior
  test_scenarios.py                    deterministic fixtures and expected outcomes
  test_monitor.py                      temporal rules and precedence
  test_server.py                       API, catalog, errors, and loopback binding
  test_dashboard.py                    static asset contract
  test_end_to_end.py                   full success replay through the API
```

---

### Task 1: Typed Trace Contracts

**Files:**
- Create: `src/robot_agent_monitor/__init__.py`
- Create: `src/robot_agent_monitor/contracts.py`
- Create: `tests/test_contracts.py`

**Interfaces:**
- Consumes: Python 3.13 standard library only.
- Produces: `ActiveSkill`, `Phase`, `MonitorStatus`, `ReasonCode`, `TransportKind`, `Signals`, `TraceSample`, `TraceRunMetadata`, `TraceRun`, `EvidenceItem`, `MonitorSnapshot`, `TraceLoadError`, and `parse_trace_sample()`.

- [ ] **Step 1: Write failing contract tests**

Create `tests/test_contracts.py` with focused examples that enforce strict JSON types, unknown-field preservation, enum values, and serialization:

```python
import math

import pytest

from robot_agent_monitor.contracts import (
    ActiveSkill,
    MonitorStatus,
    Phase,
    ReasonCode,
    TraceLoadError,
    parse_trace_sample,
)


def valid_payload() -> dict[str, object]:
    return {
        "schema_version": "0.1",
        "run_id": "run-1",
        "data_origin": "SYNTHETIC",
        "source_id": "test:run-1",
        "seq": 0,
        "t_s": 0.0,
        "active_skill": "LIFT_AND_HOLD",
        "signals": {
            "sensor_age_s": 0.01,
            "lift_delta_m": 0.0,
            "vertical_speed_mps": 0.0,
            "bilateral_grasp_confirmed": True,
            "slip_detected": False,
            "future_signal": 17,
        },
        "future_top_level": "kept",
    }


def test_parse_sample_preserves_unknown_fields() -> None:
    sample = parse_trace_sample(valid_payload(), line_number=3)
    assert sample.active_skill is ActiveSkill.LIFT_AND_HOLD
    assert sample.signals.extra == {"future_signal": 17}
    assert sample.extra == {"future_top_level": "kept"}
    assert sample.to_dict()["signals"]["future_signal"] == 17


@pytest.mark.parametrize("bad_value", [1, 0, "true"])
def test_boolean_signal_requires_json_boolean(bad_value: object) -> None:
    payload = valid_payload()
    payload["signals"]["slip_detected"] = bad_value  # type: ignore[index]
    with pytest.raises(TraceLoadError, match="slip_detected"):
        parse_trace_sample(payload, line_number=4)


@pytest.mark.parametrize("bad_value", [-0.01, math.inf, math.nan])
def test_sensor_age_must_be_finite_and_non_negative(bad_value: float) -> None:
    payload = valid_payload()
    payload["signals"]["sensor_age_s"] = bad_value  # type: ignore[index]
    with pytest.raises(TraceLoadError, match="sensor_age_s"):
        parse_trace_sample(payload)


def test_contract_enums_match_public_strings() -> None:
    assert ActiveSkill.LIFT_AND_HOLD.value == "LIFT_AND_HOLD"
    assert Phase.UNKNOWN.value == "UNKNOWN"
    assert MonitorStatus.STALLED.value == "STALLED"
    assert ReasonCode.TASK_COMPLETED.value == "TASK_COMPLETED"
```

- [ ] **Step 2: Run the contract test and confirm the expected failure**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_contracts.py
```

Expected: collection fails with `ModuleNotFoundError: No module named 'robot_agent_monitor'`.

- [ ] **Step 3: Add only the importable package boundary**

Create `src/robot_agent_monitor/__init__.py` with exactly:

```python
"""Observer-only robot-agent trace monitor."""

__version__ = "0.1.0"
```

Do not add build metadata, console entry points, or monitor thresholds in this
task. Tests use `PYTHONPATH=src` until packaging is added after the working
dashboard.

- [ ] **Step 4: Implement typed contracts and strict parsing**

In `contracts.py`, define string enums with exactly the spec values. `ReasonCode` includes `SLIP_DETECTED`, `GRASP_LOST`, `LIFT_STALLED`, `SENSOR_STALE`, `MISSING_REQUIRED_SIGNAL`, `HOLD_NOT_COMPLETED`, and `TASK_COMPLETED`.

Use frozen, slotted dataclasses with these public fields:

```python
@dataclass(frozen=True, slots=True)
class Signals:
    sensor_age_s: float | None = None
    object_visible: bool | None = None
    lift_delta_m: float | None = None
    vertical_speed_mps: float | None = None
    support_contact: bool | None = None
    bilateral_grasp_confirmed: bool | None = None
    grasp_released: bool | None = None
    slip_detected: bool | None = None
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TraceSample:
    schema_version: str
    run_id: str
    data_origin: str
    source_id: str
    seq: int
    t_s: float
    active_skill: ActiveSkill
    signals: Signals
    extra: dict[str, object] = field(default_factory=dict)
    def to_dict(self) -> dict[str, object]:
        signal_values = {
            **self.signals.extra,
            "sensor_age_s": self.signals.sensor_age_s,
            "object_visible": self.signals.object_visible,
            "lift_delta_m": self.signals.lift_delta_m,
            "vertical_speed_mps": self.signals.vertical_speed_mps,
            "support_contact": self.signals.support_contact,
            "bilateral_grasp_confirmed": self.signals.bilateral_grasp_confirmed,
            "grasp_released": self.signals.grasp_released,
            "slip_detected": self.signals.slip_detected,
        }
        return {
            **self.extra,
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "data_origin": self.data_origin,
            "source_id": self.source_id,
            "seq": self.seq,
            "t_s": self.t_s,
            "active_skill": self.active_skill.value,
            "signals": signal_values,
        }


@dataclass(frozen=True, slots=True)
class TraceRunMetadata:
    run_id: str
    data_origin: str
    source_id: str
    transport_kind: TransportKind
    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "data_origin": self.data_origin,
            "source_id": self.source_id,
            "transport_kind": self.transport_kind.value,
        }


@dataclass(frozen=True, slots=True)
class TraceRun:
    metadata: TraceRunMetadata
    samples: tuple[TraceSample, ...]


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    rule: str
    values: dict[str, object]
    def to_dict(self) -> dict[str, object]:
        return {"rule": self.rule, "values": self.values}


@dataclass(frozen=True, slots=True)
class MonitorSnapshot:
    output_schema_version: str
    monitor_kind: str
    monitor_version: str
    config_version: str
    run_id: str
    seq: int
    t_s: float
    phase: Phase
    status: MonitorStatus
    primary_reason: ReasonCode | None
    findings: tuple[str, ...]
    uncertain: bool
    uncertainty_reasons: tuple[str, ...]
    evidence: tuple[EvidenceItem, ...]
    def to_dict(self) -> dict[str, object]:
        return {
            "output_schema_version": self.output_schema_version,
            "monitor_kind": self.monitor_kind,
            "monitor_version": self.monitor_version,
            "config_version": self.config_version,
            "run_id": self.run_id,
            "seq": self.seq,
            "t_s": self.t_s,
            "phase": self.phase.value,
            "status": self.status.value,
            "primary_reason": (
                self.primary_reason.value if self.primary_reason else None
            ),
            "findings": list(self.findings),
            "uncertain": self.uncertain,
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "evidence": [item.to_dict() for item in self.evidence],
        }
```

`TraceLoadError` stores `line_number: int | None` and `reason: str`; its message is `line N: reason` when a line number exists. `parse_trace_sample(payload, line_number=None)` requires schema version `0.1`; non-empty `run_id`, `data_origin`, and `source_id`; non-negative integer `seq`; non-negative finite `t_s`; a known `active_skill`; and an object-valued `signals` field. It rejects `bool` where an integer/float is required, requires exact booleans for non-null boolean signals, requires finite non-null numeric signals, and preserves unknown fields.

- [ ] **Step 5: Run the focused test and confirm it passes**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_contracts.py
```

Expected: all tests in `tests/test_contracts.py` pass.

- [ ] **Step 6: Commit the contract slice**

```bash
git add src/robot_agent_monitor/__init__.py src/robot_agent_monitor/contracts.py tests/test_contracts.py
git commit -m "feat: add typed monitor contracts"
```

---

### Task 2: Deterministic Trace Sources and Built-in Scenarios

**Files:**
- Create: `src/robot_agent_monitor/sources.py`
- Create: `src/robot_agent_monitor/scenarios.py`
- Create: `tests/test_sources.py`
- Create: `tests/test_scenarios.py`

**Interfaces:**
- Consumes: `TraceSample`, `TraceRunMetadata`, `TraceRun`, `TraceLoadError`, `parse_trace_sample`, and `TransportKind` from Task 1.
- Produces: `TraceSource`, `ScenarioTraceSource`, `JsonlTraceSource`, `materialize_trace()`, `write_trace_jsonl()`, `ScenarioDefinition`, `SCENARIO_NAMES`, `get_scenario_definition()`, and `make_scenario_source()`.

- [ ] **Step 1: Write failing source and scenario tests**

Create `tests/test_sources.py` with JSONL round-trip and sequence-invariant tests:

```python
import json

import pytest

from robot_agent_monitor.contracts import TraceLoadError, TransportKind
from robot_agent_monitor.scenarios import make_scenario_source
from robot_agent_monitor.sources import JsonlTraceSource, materialize_trace, write_trace_jsonl


def test_jsonl_round_trip_preserves_origin_and_changes_transport(tmp_path) -> None:
    original = materialize_trace(make_scenario_source("success"))
    path = tmp_path / "success.jsonl"
    write_trace_jsonl(original, path)
    replayed = materialize_trace(JsonlTraceSource(path))
    assert replayed.samples == original.samples
    assert replayed.metadata.data_origin == "SYNTHETIC"
    assert replayed.metadata.transport_kind is TransportKind.JSONL_REPLAY


@pytest.mark.parametrize("field", ["seq", "t_s"])
def test_jsonl_rejects_non_increasing_order(tmp_path, field: str) -> None:
    run = materialize_trace(make_scenario_source("success"))
    first = run.samples[0].to_dict()
    second = run.samples[1].to_dict()
    second[field] = first[field]
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (first, second)) + "\n")
    with pytest.raises(TraceLoadError, match="strictly increasing"):
        materialize_trace(JsonlTraceSource(path))


def test_malformed_jsonl_reports_line_number(tmp_path) -> None:
    path = tmp_path / "malformed.jsonl"
    path.write_text('{"schema_version":\n', encoding="utf-8")
    with pytest.raises(TraceLoadError, match="line 1"):
        JsonlTraceSource(path)
```

Create `tests/test_scenarios.py`:

```python
from robot_agent_monitor.contracts import MonitorStatus, Phase, ReasonCode
from robot_agent_monitor.scenarios import SCENARIO_NAMES, get_scenario_definition, make_scenario_source
from robot_agent_monitor.sources import materialize_trace


EXPECTED = {
    "success": (Phase.DONE, MonitorStatus.DONE, ReasonCode.TASK_COMPLETED, False),
    "lift_stall": (Phase.LIFT, MonitorStatus.STALLED, ReasonCode.LIFT_STALLED, False),
    "slip": (Phase.LIFT, MonitorStatus.FAILED, ReasonCode.SLIP_DETECTED, False),
    "sensor_stale": (Phase.UNKNOWN, MonitorStatus.UNKNOWN, ReasonCode.SENSOR_STALE, True),
}


def test_scenario_catalog_is_exact_and_expectations_are_external() -> None:
    assert SCENARIO_NAMES == ("success", "lift_stall", "slip", "sensor_stale")
    assert {
        name: get_scenario_definition(name).expected_final for name in SCENARIO_NAMES
    } == EXPECTED
    for name in SCENARIO_NAMES:
        for sample in materialize_trace(make_scenario_source(name)).samples:
            assert "expected" not in sample.to_dict()


def test_success_uses_virtual_time_for_hold_and_setdown_dwell() -> None:
    run = materialize_trace(make_scenario_source("success"))
    assert run.samples[-1].t_s >= 16.0
    assert len(run.samples) < 20
```

- [ ] **Step 2: Run the source tests and confirm the expected failure**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_sources.py tests/test_scenarios.py
```

Expected: collection fails because `robot_agent_monitor.sources` and `robot_agent_monitor.scenarios` do not exist.

- [ ] **Step 3: Implement source materialization and JSONL validation**

In `sources.py`, define the following public signatures and behavior:

```python
class TraceSource(Protocol):
    @property
    def metadata(self) -> TraceRunMetadata:
        raise NotImplementedError

    def __iter__(self) -> Iterator[TraceSample]:
        raise NotImplementedError
```

`materialize_trace(source: TraceSource) -> TraceRun` iterates the reusable source and enforces strictly increasing `seq` and `t_s` plus constant `run_id`, `data_origin`, and `source_id`. `write_trace_jsonl(run: TraceRun, path: Path) -> None` writes compact UTF-8 JSON, one sample per line, followed by a final newline. `JsonlTraceSource(path: Path)` parses every non-empty line once using `parse_trace_sample()`, rejects an empty file, stores an immutable sample tuple, exposes its metadata with transport `JSONL_REPLAY`, and can be iterated repeatedly.

- [ ] **Step 4: Implement the exact four deterministic scenarios**

In `scenarios.py`, define `ScenarioDefinition` with `name`, `description`, `expected_final`, and a sample factory. `ScenarioTraceSource` exposes transport `BUILTIN_SCENARIO` and delegates iteration to the selected definition.

Use these decisive virtual-time samples:

```text
success:
  t=0  OBSERVE_OBJECT  sensor_age=0.01, object_visible=true
  t=1  GRASP_OBJECT    sensor_age=0.01, bilateral_grasp_confirmed=true
  t=2  LIFT_AND_HOLD   sensor_age=0.01, lift_delta=0.00, speed=0.00,
                       bilateral=true, slip=false
  t=3  LIFT_AND_HOLD   sensor_age=0.01, lift_delta=0.05, speed=0.05,
                       bilateral=true, slip=false
  t=4  LIFT_AND_HOLD   sensor_age=0.01, lift_delta=0.10, speed=0.00,
                       bilateral=true, slip=false
  t=14 LIFT_AND_HOLD   sensor_age=0.01, lift_delta=0.10, speed=0.00,
                       bilateral=true, slip=false
  t=15 SETDOWN_OBJECT  sensor_age=0.01, lift_delta=0.00, speed=0.00,
                       support=true, released=true, slip=false
  t=16 SETDOWN_OBJECT  sensor_age=0.01, lift_delta=0.00, speed=0.00,
                       support=true, released=true, slip=false

lift_stall:
  valid observe and grasp samples
  t=2 LIFT_AND_HOLD sensor_age=0.01, lift_delta=0.000, speed=0.00,
                    bilateral=true, slip=false
  t=4 LIFT_AND_HOLD sensor_age=0.01, lift_delta=0.004, speed=0.00,
                    bilateral=true, slip=false

slip:
  valid observe and grasp samples
  t=2 LIFT_AND_HOLD sensor_age=0.01, lift_delta=0.000, speed=0.00,
                    bilateral=true, slip=false
  t=3 LIFT_AND_HOLD sensor_age=0.01, lift_delta=0.050, speed=0.02,
                    bilateral=true, slip=true

sensor_stale:
  valid observe and grasp samples
  t=2 LIFT_AND_HOLD sensor_age=0.60, lift_delta=0.020, speed=0.02,
                    bilateral=true, slip=false
```

Use consecutive `seq` values beginning at zero. Every built-in sample uses
schema `0.1` and data origin `SYNTHETIC`. Metadata pairs are exactly:

```text
success      -> run_id=success-001,      source_id=built-in:success
lift_stall   -> run_id=lift-stall-001,   source_id=built-in:lift_stall
slip         -> run_id=slip-001,         source_id=built-in:slip
sensor_stale -> run_id=sensor-stale-001, source_id=built-in:sensor_stale
```

- [ ] **Step 5: Run source and scenario tests and confirm they pass**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_contracts.py tests/test_sources.py tests/test_scenarios.py
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit deterministic trace support**

```bash
git add src/robot_agent_monitor/sources.py src/robot_agent_monitor/scenarios.py tests/test_sources.py tests/test_scenarios.py
git commit -m "feat: add deterministic trace sources"
```

---

### Task 3: Stateful Rule Monitor

**Files:**
- Create: `src/robot_agent_monitor/config.py`
- Create: `src/robot_agent_monitor/monitor.py`
- Create: `tests/test_monitor.py`

**Interfaces:**
- Consumes: Task 1 contracts and Task 2 `TraceRun` fixtures.
- Produces: `MonitorConfig`, `DEMO_CONFIG`, `RuleBasedMonitor.evaluate(sample: TraceSample) -> MonitorSnapshot`, and `evaluate_run(run: TraceRun, config: MonitorConfig = DEMO_CONFIG) -> tuple[MonitorSnapshot, ...]`.

- [ ] **Step 1: Write failing end-state and precedence tests**

Create `tests/test_monitor.py`:

```python
from dataclasses import replace

from robot_agent_monitor.config import DEMO_CONFIG
from robot_agent_monitor.contracts import MonitorStatus, Phase, ReasonCode
from robot_agent_monitor.monitor import RuleBasedMonitor, evaluate_run
from robot_agent_monitor.scenarios import SCENARIO_NAMES, get_scenario_definition, make_scenario_source
from robot_agent_monitor.sources import materialize_trace


def test_all_builtin_scenarios_match_external_expectations() -> None:
    for name in SCENARIO_NAMES:
        run = materialize_trace(make_scenario_source(name))
        final = evaluate_run(run)[-1]
        expected = get_scenario_definition(name).expected_final
        assert (final.phase, final.status, final.primary_reason, final.uncertain) == expected
        if final.status is not MonitorStatus.RUNNING:
            assert final.evidence


def test_stale_slip_is_reported_but_not_confirmed_as_failure() -> None:
    run = materialize_trace(make_scenario_source("slip"))
    stale_slip = replace(
        run.samples[-1],
        signals=replace(run.samples[-1].signals, sensor_age_s=0.60),
    )
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in run.samples[:-1]:
        monitor.evaluate(sample)
    result = monitor.evaluate(stale_slip)
    assert result.status is MonitorStatus.UNKNOWN
    assert result.primary_reason is ReasonCode.SENSOR_STALE
    assert "SLIP_SIGNAL_PRESENT_BUT_STALE" in result.findings


def test_missing_required_signal_resets_hold_timer() -> None:
    run = materialize_trace(make_scenario_source("success"))
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in run.samples[:5]:
        monitor.evaluate(sample)
    missing_speed = replace(
        run.samples[5],
        signals=replace(run.samples[5].signals, vertical_speed_mps=None),
    )
    result = monitor.evaluate(missing_speed)
    assert result.phase is Phase.UNKNOWN
    assert result.primary_reason is ReasonCode.MISSING_REQUIRED_SIGNAL
    assert result.uncertain is True


def test_terminal_failure_latches_on_later_samples() -> None:
    run = materialize_trace(make_scenario_source("slip"))
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    final = None
    for sample in run.samples:
        final = monitor.evaluate(sample)
    later = replace(run.samples[-1], seq=99, t_s=99.0)
    latched = monitor.evaluate(later)
    assert final is not None
    assert latched.status is MonitorStatus.FAILED
    assert latched.primary_reason is ReasonCode.SLIP_DETECTED
    assert latched.phase is final.phase


def test_stalled_and_unknown_results_can_recover() -> None:
    stalled_run = materialize_trace(make_scenario_source("lift_stall"))
    stalled_monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in stalled_run.samples:
        stalled_monitor.evaluate(sample)
    progressed = replace(
        stalled_run.samples[-1],
        seq=stalled_run.samples[-1].seq + 1,
        t_s=stalled_run.samples[-1].t_s + 1.0,
        signals=replace(stalled_run.samples[-1].signals, lift_delta_m=0.02),
    )
    assert stalled_monitor.evaluate(progressed).status is MonitorStatus.RUNNING

    stale_run = materialize_trace(make_scenario_source("sensor_stale"))
    stale_monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in stale_run.samples:
        stale_monitor.evaluate(sample)
    fresh = replace(
        stale_run.samples[-1],
        seq=stale_run.samples[-1].seq + 1,
        t_s=stale_run.samples[-1].t_s + 1.0,
        signals=replace(stale_run.samples[-1].signals, sensor_age_s=0.01),
    )
    assert stale_monitor.evaluate(fresh).status is MonitorStatus.RUNNING


def test_grasp_lost_at_target_retains_hold_phase() -> None:
    run = materialize_trace(make_scenario_source("success"))
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in run.samples[:4]:
        monitor.evaluate(sample)
    lost = replace(
        run.samples[4],
        signals=replace(run.samples[4].signals, bilateral_grasp_confirmed=False),
    )
    result = monitor.evaluate(lost)
    assert result.phase is Phase.HOLD
    assert result.status is MonitorStatus.FAILED
    assert result.primary_reason is ReasonCode.GRASP_LOST


def test_setdown_before_hold_completion_fails() -> None:
    run = materialize_trace(make_scenario_source("success"))
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    monitor.evaluate(run.samples[0])
    monitor.evaluate(run.samples[1])
    result = monitor.evaluate(run.samples[6])
    assert result.phase is Phase.SETDOWN
    assert result.status is MonitorStatus.FAILED
    assert result.primary_reason is ReasonCode.HOLD_NOT_COMPLETED
```

- [ ] **Step 2: Run monitor tests and confirm the expected failure**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_monitor.py
```

Expected: collection fails with
`ModuleNotFoundError: No module named 'robot_agent_monitor.config'`.

- [ ] **Step 3: Add the rule configuration at its first point of use**

Create `src/robot_agent_monitor/config.py` with the immutable demo thresholds
used by the monitor and its tests:

```python
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    version: str = "demo-v0"
    demo_only: bool = True
    target_lift_m: float = 0.10
    lift_tolerance_m: float = 0.005
    hold_duration_s: float = 10.0
    sensor_stale_after_s: float = 0.50
    stall_window_s: float = 2.0
    minimum_height_progress_m: float = 0.005
    setdown_stability_s: float = 1.0
    settled_vertical_speed_mps: float = 0.01

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


DEMO_CONFIG = MonitorConfig()
```

Add these assertions to `tests/test_monitor.py`:

```python
def test_demo_config_is_explicitly_non_safety_configuration() -> None:
    assert DEMO_CONFIG.version == "demo-v0"
    assert DEMO_CONFIG.demo_only is True
    assert DEMO_CONFIG.target_lift_m == 0.10
    assert DEMO_CONFIG.hold_duration_s == 10.0
```

- [ ] **Step 4: Implement rule evaluation in the normative order**

Implement `RuleBasedMonitor` with this state:

```python
class RuleBasedMonitor:
    def __init__(self, config: MonitorConfig = DEMO_CONFIG) -> None:
        self.config = config
        self._last_skill = ActiveSkill.NONE
        self._lift_history: deque[tuple[float, float]] = deque()
        self._hold_started_at: float | None = None
        self._hold_complete = False
        self._setdown_started_at: float | None = None
        self._terminal: MonitorSnapshot | None = None

```

Add `evaluate(self, sample: TraceSample) -> MonitorSnapshot` using the rules below.

The method executes these exact checks:

1. Return a copy of a latched `DONE` or `FAILED` snapshot with the current sequence/time.
2. On active-skill change, apply the reset rules from spec section 8.1.
3. If sensor age exceeds `0.50`, emit `UNKNOWN/SENSOR_STALE`, record a stale-slip finding when applicable, and reset nonterminal histories/timers.
4. If a phase-required signal is `None`, emit `UNKNOWN/MISSING_REQUIRED_SIGNAL`, list the missing names, and reset nonterminal histories/timers.
5. During lift/setdown, fresh explicit slip emits and latches `FAILED/SLIP_DETECTED`.
6. During lift/hold, false confirmed grasp emits and latches `FAILED/GRASP_LOST`.
7. Evaluate the exact anchor-based lift-stall inequality from spec section 8.1.
8. Update the inclusive hold timer and retained `hold_complete` flag.
9. Entering setdown before `hold_complete` emits and latches `FAILED/HOLD_NOT_COMPLETED`.
10. Update the inclusive setdown dwell and latch `DONE/TASK_COMPLETED`.
11. Emit the fully specified normal phase tuple.

Create each result through one private `_snapshot()` helper so producer fields and `uncertain` invariants cannot diverge. `evaluate_run()` creates a fresh monitor per run and returns one snapshot per sample.

- [ ] **Step 5: Add boundary tests for exact target, stall, and dwell comparisons**

Extend `tests/test_monitor.py` with tests proving all time and threshold comparisons are inclusive:

```python
def test_exact_lift_boundary_enters_hold() -> None:
    run = materialize_trace(make_scenario_source("success"))
    snapshots = evaluate_run(run)
    assert snapshots[4].phase is Phase.HOLD


def test_exact_stall_window_triggers_stall() -> None:
    final = evaluate_run(materialize_trace(make_scenario_source("lift_stall")))[-1]
    assert final.status is MonitorStatus.STALLED


def test_exact_hold_and_setdown_dwell_reach_done() -> None:
    snapshots = evaluate_run(materialize_trace(make_scenario_source("success")))
    assert snapshots[5].phase is Phase.HOLD
    assert snapshots[-1].status is MonitorStatus.DONE
```

- [ ] **Step 6: Run all core monitor tests and confirm they pass**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_contracts.py tests/test_sources.py tests/test_scenarios.py tests/test_monitor.py
```

Expected: all selected tests pass with no wall-clock delay.

- [ ] **Step 7: Commit the monitor slice**

```bash
git add src/robot_agent_monitor/config.py src/robot_agent_monitor/monitor.py tests/test_monitor.py
git commit -m "feat: implement rule-based task monitor"
```

---

### Task 4: Loopback HTTP API and CLI

**Files:**
- Create: `src/robot_agent_monitor/server.py`
- Create: `src/robot_agent_monitor/__main__.py`
- Create: `tests/test_server.py`

**Interfaces:**
- Consumes: scenario catalog, JSONL source, config, `evaluate_run()`, and all `to_dict()` contracts.
- Produces: `CatalogEntry`, `build_catalog(jsonl_path: Path | None = None) -> dict[str, CatalogEntry]`, `serialize_source(source: TraceSource, config: MonitorConfig) -> dict[str, object]`, `create_server(port: int, catalog: Mapping[str, CatalogEntry], initial_scenario: str, config: MonitorConfig = DEMO_CONFIG) -> ThreadingHTTPServer`, and CLI `main(argv: Sequence[str] | None = None) -> int`.

- [ ] **Step 1: Write failing API and binding tests**

Create `tests/test_server.py`:

```python
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from robot_agent_monitor.server import build_catalog, create_server


@pytest.fixture
def running_server():
    catalog = build_catalog()
    server = create_server(port=0, catalog=catalog, initial_scenario="success")
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def get_json(server, path: str):
    host, port = server.server_address
    with urlopen(f"http://{host}:{port}{path}") as response:
        return response.status, json.load(response)


def test_server_binds_only_to_loopback(running_server) -> None:
    assert running_server.server_address[0] == "127.0.0.1"


def test_catalog_and_success_payload(running_server) -> None:
    _, catalog = get_json(running_server, "/api/scenarios")
    assert [entry["id"] for entry in catalog["scenarios"]] == [
        "success", "lift_stall", "slip", "sensor_stale"
    ]
    _, payload = get_json(running_server, "/api/scenarios/success")
    assert payload["metadata"]["data_origin"] == "SYNTHETIC"
    assert payload["metadata"]["transport_kind"] == "BUILTIN_SCENARIO"
    assert payload["snapshots"][-1]["primary_reason"] == "TASK_COMPLETED"


def test_unknown_scenario_is_json_404(running_server) -> None:
    with pytest.raises(HTTPError) as error:
        get_json(running_server, "/api/scenarios/not-present")
    assert error.value.code == 404
    assert json.loads(error.value.read())["error"] == "scenario_not_found"
```

- [ ] **Step 2: Run server tests and confirm the expected failure**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_server.py
```

Expected: collection fails because `robot_agent_monitor.server` does not exist.

- [ ] **Step 3: Implement the read-only API**

In `server.py`:

- define frozen `CatalogEntry(id: str, description: str, source: TraceSource)`;
- build the four built-ins in spec order;
- materialize and validate a `JsonlTraceSource` before adding it under fixed ID
  `jsonl-replay` when requested;
- reject `create_server()` with `ValueError` when `initial_scenario` is not a
  catalog key;
- return `{"initial_scenario": initial_scenario,
  "monitor": config.to_dict()}` from `/api/config`;
- return scenario ID, description, origin, and transport in `/api/scenarios`;
- return a dictionary with `metadata=source.metadata.to_dict()`,
  `config=config.to_dict()`, `samples=[sample.to_dict() for sample in run.samples]`,
  and `snapshots=[snapshot.to_dict() for snapshot in snapshots]` from
  `/api/scenarios/{name}`;
- serve JSON with UTF-8 and `Cache-Control: no-store`;
- return JSON 404 for unknown API routes/scenarios;
- catch unexpected API exceptions, log them server-side, and return JSON 500 without a traceback;
- instantiate `ThreadingHTTPServer(("127.0.0.1", port), handler)` directly so callers cannot select another host.

Use a handler factory closed over an immutable catalog/config instead of module-level mutable state.

- [ ] **Step 4: Implement CLI selection and early JSONL validation**

In `__main__.py`, create mutually exclusive `--scenario` and `--jsonl` options plus `--port` with default `8765`. With neither source option, select `success`. With `--jsonl`, materialize it before creating the server; print a concise `TraceLoadError` to stderr and return `2` if validation fails.

Print exactly one startup URL, then call `serve_forever()` until `KeyboardInterrupt`:

```python
def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    catalog = build_catalog(args.jsonl)
    initial = "jsonl-replay" if args.jsonl else (args.scenario or "success")
    server = create_server(args.port, catalog, initial)
    print(f"Robot Agent Monitor: http://127.0.0.1:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
```

- [ ] **Step 5: Run API tests and a compilation check**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_server.py
python3 -m compileall -q src
```

Expected: server tests pass and `compileall` exits 0.

- [ ] **Step 6: Commit the API slice**

```bash
git add src/robot_agent_monitor/server.py src/robot_agent_monitor/__main__.py tests/test_server.py
git commit -m "feat: expose local monitor API"
```

---

### Task 5: Browser Replay Dashboard

**Files:**
- Create: `src/robot_agent_monitor/web/index.html`
- Create: `src/robot_agent_monitor/web/app.js`
- Create: `src/robot_agent_monitor/web/styles.css`
- Create: `tests/test_dashboard.py`
- Modify: `src/robot_agent_monitor/server.py`

**Interfaces:**
- Consumes: `/api/config`, `/api/scenarios`, and `/api/scenarios/{name}` from Task 4.
- Produces: static routes `/`, `/app.js`, `/styles.css` and DOM IDs `scenario-select`, `play-button`, `pause-button`, `step-button`, `reset-button`, `speed-select`, `origin-badge`, `transport-badge`, `demo-badge`, `phase-value`, `status-value`, `reason-value`, `uncertainty-value`, `timeline`, `evidence-list`, and `raw-sample`.

- [ ] **Step 1: Write failing static asset tests**

Create `tests/test_dashboard.py`:

```python
from importlib.resources import files


REQUIRED_IDS = (
    "scenario-select", "play-button", "pause-button", "step-button",
    "reset-button", "speed-select", "origin-badge", "transport-badge",
    "demo-badge", "phase-value", "status-value", "reason-value",
    "uncertainty-value", "timeline", "evidence-list", "raw-sample",
)


def test_dashboard_assets_and_required_dom_ids_exist() -> None:
    web = files("robot_agent_monitor").joinpath("web")
    html = web.joinpath("index.html").read_text(encoding="utf-8")
    js = web.joinpath("app.js").read_text(encoding="utf-8")
    css = web.joinpath("styles.css").read_text(encoding="utf-8")
    for element_id in REQUIRED_IDS:
        assert f'id="{element_id}"' in html
    assert "textContent" in js
    assert "fetch(" in js
    assert ":root" in css
```

Add a server test that requests `/`, `/app.js`, and `/styles.css` and checks HTTP 200 plus the expected content type.

- [ ] **Step 2: Run dashboard tests and confirm the expected failure**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_dashboard.py tests/test_server.py
```

Expected: `test_dashboard.py` fails because the packaged web assets do not exist.

- [ ] **Step 3: Implement the single-page dashboard structure and styles**

Create semantic HTML with:

- a top header containing the title and three provenance/config badges;
- a controls row containing scenario, play, pause, step, reset, and speed;
- four current-state cards for phase, status, primary reason, and uncertainty;
- a two-column area with the timeline and evidence list;
- a collapsed-by-default raw sample `<details>` panel.

Use system fonts, a high-contrast neutral background, distinct status colors, visible keyboard focus, and responsive stacking below 800 px. Do not add external fonts, images, scripts, or stylesheets.

- [ ] **Step 4: Implement deterministic client-side replay**

In `app.js`, keep one state object:

```javascript
const state = {
  scenarios: [],
  payload: null,
  index: 0,
  timer: null,
  speed: 1,
};
```

On startup, fetch config and catalog, populate the selector, select `initial_scenario`, and load its payload. Render the sample and snapshot at the same index. Implement:

- play: advance at `500 / speed` milliseconds and stop at the final sample;
- pause: clear the active timer;
- step: pause and advance one bounded index;
- reset: pause and return to index zero;
- scenario change: pause, fetch the new payload, and reset;
- speed change: update speed and restart the timer only if replay was active;
- timeline: render one text row per snapshot and mark the current row;
- evidence: render rule and value JSON using `textContent`;
- source/config badges: render metadata and `DEMO_ONLY` without inferring trust.

Never use API strings with `innerHTML`.

- [ ] **Step 5: Serve packaged assets through an explicit allowlist**

Modify the server handler so only `/`, `/app.js`, and `/styles.css` map to the three package resources. Use `importlib.resources.files()` and fixed content types. Any other non-API path returns 404; do not implement arbitrary filesystem path serving.

- [ ] **Step 6: Run dashboard and server tests**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_dashboard.py tests/test_server.py
```

Expected: all selected tests pass.

- [ ] **Step 7: Commit the dashboard slice**

```bash
git add src/robot_agent_monitor/web src/robot_agent_monitor/server.py tests/test_dashboard.py tests/test_server.py
git commit -m "feat: add replay dashboard"
```

---

### Task 6: End-to-End Verification and Quick Start

**Files:**
- Create: `pyproject.toml`
- Create: `tests/test_end_to_end.py`
- Create: `README.md`

**Interfaces:**
- Consumes: all prior public interfaces and CLI commands.
- Produces: one verified success replay through the HTTP boundary, final package metadata, console entry point `robot-agent-monitor`, and concise operator instructions.

- [ ] **Step 1: Write the end-to-end test**

Create `tests/test_end_to_end.py` that starts an ephemeral loopback server and verifies the success trace from catalog discovery through final API output:

```python
import json
from threading import Thread
from urllib.request import urlopen

from robot_agent_monitor.server import build_catalog, create_server


def test_success_scenario_end_to_end() -> None:
    server = create_server(0, build_catalog(), "success")
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        with urlopen(f"http://{host}:{port}/api/scenarios/success") as response:
            payload = json.load(response)
        assert payload["metadata"] == {
            "run_id": "success-001",
            "data_origin": "SYNTHETIC",
            "source_id": "built-in:success",
            "transport_kind": "BUILTIN_SCENARIO",
        }
        assert payload["config"]["demo_only"] is True
        assert len(payload["samples"]) == len(payload["snapshots"])
        assert payload["snapshots"][-1]["phase"] == "DONE"
        assert payload["snapshots"][-1]["status"] == "DONE"
        assert payload["snapshots"][-1]["primary_reason"] == "TASK_COMPLETED"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
```

- [ ] **Step 2: Run the end-to-end test**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_end_to_end.py
```

Expected: the end-to-end test passes because the public fields were established and tested in Tasks 1–5.

- [ ] **Step 3: Add package metadata after the application works**

Create `pyproject.toml` only at this final integration task:

```toml
[build-system]
requires = ["setuptools>=82"]
build-backend = "setuptools.build_meta"

[project]
name = "robot-agent-monitor"
version = "0.1.0"
description = "Observer-only synthetic trace monitor for robot-agent testing"
requires-python = ">=3.13"
dependencies = []

[project.scripts]
robot-agent-monitor = "robot_agent_monitor.__main__:main"

[tool.setuptools.package-data]
robot_agent_monitor = ["web/*.html", "web/*.js", "web/*.css"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

- [ ] **Step 4: Add the quick-start document**

Create `README.md` with these commands and boundaries:

```bash
# tests
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q

# built-in scenario dashboard
PYTHONPATH=src python3 -m robot_agent_monitor --scenario success

# JSONL replay dashboard
PYTHONPATH=src python3 -m robot_agent_monitor --jsonl path/to/run.jsonl
```

State that the printed URL is loopback-only, all built-ins are synthetic, demo thresholds are not safety limits, and the application cannot command a robot.

- [ ] **Step 5: Run the complete automated and packaging verification**

Run:

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
python3 -m compileall -q src
python3 -m pip install --no-deps --no-build-isolation -e .
robot-agent-monitor --help
git diff --check
```

Expected: every pytest test passes; compilation and editable installation exit
0; `robot-agent-monitor --help` prints the CLI options; `git diff --check`
exits 0.

- [ ] **Step 6: Perform the browser acceptance check**

Run the server in a persistent terminal:

```bash
PYTHONPATH=src python3 -m robot_agent_monitor --scenario success --port 8765
```

Open `http://127.0.0.1:8765/` and verify:

1. origin `SYNTHETIC`, transport `BUILTIN_SCENARIO`, and `DEMO_ONLY` are visible;
2. all four scenarios are selectable without reloading the page;
3. play, pause, step, reset, and speed controls change the selected sample correctly;
4. `success` ends as `DONE / TASK_COMPLETED`;
5. `lift_stall` ends as `STALLED / LIFT_STALLED`;
6. `slip` ends as `FAILED / SLIP_DETECTED`;
7. `sensor_stale` ends as `UNKNOWN / SENSOR_STALE`;
8. the evidence and raw-sample panels show the values behind the selected judgment.

Stop the server with Ctrl-C after the check.

- [ ] **Step 7: Commit the verified user-facing slice**

```bash
git add pyproject.toml README.md tests/test_end_to_end.py
git commit -m "docs: add monitor quick start"
```
