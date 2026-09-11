# Robot Agent Monitor C-lite v0 Design

**Status:** Ready for user review
**Date:** 2026-09-05
**Implementation target:** Python 3.13, standard library runtime, pytest tests

## 1. Purpose

The first deliverable is an observer-only monitoring tool that lets us replay
small, deterministic robot-task traces, inspect the monitor's judgment, and
change rules together. It is not a complete robot-agent runtime.

The initial implementation provides just enough surrounding structure to
establish a stable trace boundary. Agent execution, robot control, and learned
monitoring remain later work.

## 2. Goals

1. Replay four deterministic Stage-A-like scenarios: success, lift stall,
   slip, and stale sensor data.
2. Convert every valid trace sample into an explainable monitor snapshot
   containing phase, status, primary reason, uncertainty, and cited evidence.
3. Display the trace and snapshots in a small local browser dashboard with
   replay controls.
4. Test the monitor rules against fixed expected outcomes.
5. Keep the trace-source interface replaceable so a later live telemetry
   adapter does not require changes to the monitor or dashboard contracts.

## 3. Non-goals

The v0 implementation will not include:

- ROS, DDS, robot SDK, planner, controller, or actuator integration;
- a complete Agent Tool or Skill Runtime;
- LLM, MCP, or external service integration;
- learned progress or failure models;
- calibrated success probabilities;
- a general workflow or rule engine;
- WebSocket/SSE streaming, a database, authentication, or remote hosting;
- dynamic plugin loading or implementation-hash enforcement.

## 4. Safety and Validity Boundary

The monitor is an observer. It cannot generate robot commands, approve motion,
change safety limits, or assert that a real robot is safe.

Every sample and dashboard run must retain both its data-origin label and its
transport label. The shipped scenarios use data origin `SYNTHETIC`; reading the
same data from a file changes only the transport to `JSONL_REPLAY`. The
dashboard must show both labels prominently. Synthetic results are
software-contract evidence only and must not be presented as real-robot
performance or safety evidence.

The rule thresholds in v0 are demonstration configuration, not validated robot
safety limits. A later live adapter must define signal provenance, units,
freshness, calibration, and validation before its facts can influence an agent.

## 5. Architecture

```text
ScenarioTraceSource or JsonlTraceSource
                  |
                  v
          TraceSample validation
                  |
                  v
            RuleBasedMonitor
                  |
                  v
            MonitorSnapshot
                  |
                  v
       Local HTTP API + Dashboard
```

### 5.1 Trace sources

`TraceSource` exposes run metadata and is a synchronous iterator that yields
`TraceSample` objects. v0 implements:

- `ScenarioTraceSource`: produces the four deterministic built-in scenarios
  with transport `BUILTIN_SCENARIO`;
- `JsonlTraceSource`: reads the same contract from a local JSONL file and uses
  transport `JSONL_REPLAY` without changing the original data-origin claim.

There is no live source in v0. A future source may implement the same iterator
contract or adapt live input into it.

### 5.2 Rule-based monitor

`RuleBasedMonitor` consumes samples in timestamp order and holds only the
history needed for dwell and stall rules. Given the same trace and config, it
must produce the same snapshots.

The monitor does not output probability-like values. It reports the rule that
fired and the exact input values used by that rule.

### 5.3 Local API and dashboard

A standard-library HTTP server always binds to `127.0.0.1`. It serves the
static dashboard and JSON endpoints. The dashboard fetches a complete scenario
and its precomputed snapshots, then replays them in the browser. This avoids a
streaming protocol in v0.

## 6. Trace Contract

Each JSONL line represents one synchronized sample:

```json
{
  "schema_version": "0.1",
  "run_id": "success-001",
  "data_origin": "SYNTHETIC",
  "source_id": "built-in:success",
  "seq": 12,
  "t_s": 3.0,
  "active_skill": "LIFT_AND_HOLD",
  "signals": {
    "sensor_age_s": 0.02,
    "object_visible": true,
    "lift_delta_m": 0.064,
    "vertical_speed_mps": 0.021,
    "support_contact": false,
    "bilateral_grasp_confirmed": true,
    "grasp_released": false,
    "slip_detected": false
  }
}
```

Required top-level fields are `schema_version`, `run_id`, `data_origin`,
`source_id`, `seq`, `t_s`, `active_skill`, and `signals`. Signal values may be
unavailable; missing values cause an explainable `UNKNOWN` result when the
current phase requires them.

Contract rules:

- `seq` is a non-negative, strictly increasing integer within a run;
- `t_s` is a non-negative, strictly increasing number in seconds;
- `sensor_age_s`, `lift_delta_m`, and `vertical_speed_mps` must be finite numbers;
- `sensor_age_s` must be non-negative;
- distance and speed signals use SI units;
- `lift_delta_m` is displacement along the task's declared vertical direction
  relative to the start of `LIFT_AND_HOLD`; v0 synthetic traces start it at zero;
- boolean signals must be JSON booleans, not numbers or strings;
- `active_skill` is one of `NONE`, `OBSERVE_OBJECT`, `GRASP_OBJECT`,
  `LIFT_AND_HOLD`, or `SETDOWN_OBJECT`;
- one source may not change `run_id`, `data_origin`, or `source_id` partway
  through iteration;
- unknown top-level or signal fields are preserved for display but ignored by
  v0 rules;
- a malformed JSONL line or invalid contract rejects the run with a structured
  `TraceLoadError` containing the line number and reason. Invalid input is not
  converted into a robot-task failure or a `MonitorSnapshot`.

Expected scenario outcomes are stored outside the trace consumed by the
monitor so expected labels cannot leak into monitor input.

The source exposes one `TraceRunMetadata` envelope alongside its iterator:

```json
{
  "run_id": "success-001",
  "data_origin": "SYNTHETIC",
  "source_id": "built-in:success",
  "transport_kind": "BUILTIN_SCENARIO"
}
```

The first three values are copied from and checked against the samples.
`transport_kind` is supplied by the active source implementation and is not
allowed to overwrite the samples' data-origin claim. The scenario API response
contains this metadata, the demo config, the samples, and their snapshots.

Phase-required signals are deliberately explicit:

- every sample requires `sensor_age_s`;
- `OBSERVE_OBJECT` requires `object_visible`;
- `GRASP_OBJECT` requires `bilateral_grasp_confirmed`;
- `LIFT_AND_HOLD` requires `lift_delta_m`, `vertical_speed_mps`,
  `bilateral_grasp_confirmed`, and `slip_detected`;
- `SETDOWN_OBJECT` requires `lift_delta_m`, `vertical_speed_mps`,
  `support_contact`, `grasp_released`, and `slip_detected`;
- `NONE` has no phase-specific required signal.

The boolean grasp, support, release, and slip values are upstream facts supplied
by the trace source. v0 does not infer them from raw vision, current, force, or
kinematics. A live adapter must define and validate that inference separately.

## 7. Monitor Output Contract

The monitor emits one `MonitorSnapshot` per valid sample:

```json
{
  "output_schema_version": "0.1",
  "monitor_kind": "RULE_BASED",
  "monitor_version": "0.1.0",
  "config_version": "demo-v0",
  "run_id": "success-001",
  "seq": 12,
  "t_s": 3.0,
  "phase": "LIFT",
  "status": "RUNNING",
  "primary_reason": null,
  "findings": [],
  "uncertain": false,
  "uncertainty_reasons": [],
  "evidence": [
    {
      "rule": "lift_in_progress",
      "values": {
        "lift_delta_m": 0.064,
        "target_height_m": 0.1
      }
    }
  ]
}
```

Phases are:

```text
IDLE | OBSERVE | GRASP | LIFT | HOLD | SETDOWN | DONE | UNKNOWN
```

Statuses are:

```text
RUNNING | STALLED | FAILED | DONE | UNKNOWN
```

Primary reason codes in v0 are:

```text
SLIP_DETECTED | GRASP_LOST | LIFT_STALLED | SENSOR_STALE |
MISSING_REQUIRED_SIGNAL | HOLD_NOT_COMPLETED | TASK_COMPLETED
```

`UNKNOWN` always sets `uncertain=true`. `DONE` and `FAILED` always set
`uncertain=false` because v0 emits them only from complete, fresh rule inputs.
`primary_reason` explains the selected status, while `findings` preserves other
conditions observed in the same sample.

## 8. Rule Precedence and Demo Configuration

Validation occurs before monitoring. Rules then use the following precedence so
one valid sample has an unambiguous primary result:

0. if `DONE` or `FAILED` is already latched, retain that terminal phase, status,
   primary reason, and terminal evidence;
1. stale sensor age -> `UNKNOWN / SENSOR_STALE`;
2. missing phase-required signal -> `UNKNOWN / MISSING_REQUIRED_SIGNAL`;
3. explicit fresh slip during `LIFT_AND_HOLD` or `SETDOWN_OBJECT` ->
   `FAILED / SLIP_DETECTED`;
4. lost confirmed grasp during lift or hold -> `FAILED / GRASP_LOST`;
5. lift stall -> `STALLED / LIFT_STALLED`;
6. setdown before the required hold completes ->
   `FAILED / HOLD_NOT_COMPLETED`;
7. task-completion rule -> `DONE / TASK_COMPLETED`;
8. otherwise derive the current phase and report `RUNNING`.

If stale data also contains `slip_detected=true`, the primary result remains
`UNKNOWN / SENSOR_STALE` because the slip value is not fresh. The snapshot adds
`SLIP_SIGNAL_PRESENT_BUT_STALE` to `findings` so the observation is not hidden
or treated as a confirmed failure.

The shipped demo config is:

```text
target_lift_m = 0.10
lift_tolerance_m = 0.005
hold_duration_s = 10.0
sensor_stale_after_s = 0.50
stall_window_s = 2.0
minimum_height_progress_m = 0.005
setdown_stability_s = 1.0
settled_vertical_speed_mps = 0.01
```

These values are marked `DEMO_ONLY` in the API and dashboard. They are chosen
for deterministic fixtures and are not robot safety limits.

Phase derivation is intentionally small:

- `OBSERVE_OBJECT` maps to `OBSERVE`;
- `GRASP_OBJECT` maps to `GRASP`;
- `LIFT_AND_HOLD` maps to `LIFT` until relative height reaches the configured
  target within tolerance, then maps to `HOLD`; this phase derivation is
  independent of the grasp fact, so a `GRASP_LOST` failure retains an
  unambiguous `LIFT` or `HOLD` phase;
- `SETDOWN_OBJECT` maps to `SETDOWN`;
- reaching the lift target within tolerance starts the hold timer; maintaining
  the target, confirmed bilateral grasp, and absolute vertical speed no greater
  than the configured settled-speed threshold for `hold_duration_s` marks the
  hold complete;
- after hold completion, support contact, `grasp_released=true`, and absolute
  vertical speed no greater than the configured settled-speed threshold
  continuously for `setdown_stability_s` map to `DONE`. A false
  `bilateral_grasp_confirmed` value alone never proves release.

Stall detection is implemented only for lift. It compares `lift_delta_m` over
the configured window. No generic progress scalar or setdown-stall rule is
introduced in v0.

Each run uses a fresh monitor instance. `DONE` and `FAILED` latch through the
end of that run. `STALLED` and `UNKNOWN` are non-terminal observations and may
return to `RUNNING` if later fresh samples satisfy the required rules.

### 8.1 Normative temporal semantics

Boundary comparisons are inclusive. The target is reached when:

```text
lift_delta_m >= target_lift_m - lift_tolerance_m
```

Entering `LIFT_AND_HOLD` from any other active skill clears lift history, the
hold timer, and the `hold_complete` flag. A stale or phase-incomplete sample
emits `UNKNOWN` and clears lift history plus any active dwell timer so old data
cannot complete a later time rule.

Lift stall uses the most recent earlier complete, fresh lift sample whose
timestamp is no later than `current.t_s - stall_window_s`. If such an anchor
exists, the target is not reached, and:

```text
current.lift_delta_m - anchor.lift_delta_m
    < minimum_height_progress_m
```

the output is `(LIFT, STALLED, LIFT_STALLED, false)`. A later fresh sample may
recover to `RUNNING`. Changing away from `LIFT_AND_HOLD` clears lift history.

The hold condition is:

```text
active_skill == LIFT_AND_HOLD
and target_reached
and bilateral_grasp_confirmed
and abs(vertical_speed_mps) <= settled_vertical_speed_mps
```

The first fresh sample satisfying it starts `hold_started_at`. Any subsequent
sample that does not satisfy it, or that produces `UNKNOWN`, resets the timer.
The hold becomes complete when
`current.t_s - hold_started_at >= hold_duration_s`. Once complete, the flag is
retained for the rest of the run. Leaving `LIFT_AND_HOLD` before completion
immediately resets the hold timer.

The setdown completion condition is:

```text
active_skill == SETDOWN_OBJECT
and hold_complete
and support_contact
and grasp_released
and abs(vertical_speed_mps) <= settled_vertical_speed_mps
```

The first fresh sample satisfying it starts `setdown_started_at`. Any subsequent
sample that does not satisfy it, or that produces `UNKNOWN`, resets that timer.
The task becomes terminal `DONE` when
`current.t_s - setdown_started_at >= setdown_stability_s`.
Leaving `SETDOWN_OBJECT` before completion immediately resets the setdown timer.

For all primary paths, the complete output tuple
`(phase, status, primary_reason, uncertain)` is:

```text
NONE                         -> (IDLE,    RUNNING, null,                    false)
OBSERVE_OBJECT               -> (OBSERVE, RUNNING, null,                    false)
GRASP_OBJECT                 -> (GRASP,   RUNNING, null,                    false)
LIFT_AND_HOLD below target   -> (LIFT,    RUNNING, null,                    false)
LIFT_AND_HOLD at target      -> (HOLD,    RUNNING, null,                    false)
SETDOWN_OBJECT after hold    -> (SETDOWN, RUNNING, null,                    false)
stale sample                 -> (UNKNOWN, UNKNOWN, SENSOR_STALE,            true)
missing required signal      -> (UNKNOWN, UNKNOWN, MISSING_REQUIRED_SIGNAL, true)
fresh slip                   -> (current derived phase, FAILED, SLIP_DETECTED, false)
grasp lost during lift/hold  -> (current derived phase, FAILED, GRASP_LOST, false)
lift stall                   -> (LIFT, STALLED, LIFT_STALLED, false)
premature setdown            -> (SETDOWN, FAILED, HOLD_NOT_COMPLETED, false)
completion dwell satisfied   -> (DONE, DONE, TASK_COMPLETED, false)
```

For `object_visible=false` during observation and
`bilateral_grasp_confirmed=false` during `GRASP_OBJECT`, v0 remains `RUNNING`;
it has no observation or grasp timeout rule. During `LIFT_AND_HOLD`, a fresh
`bilateral_grasp_confirmed=false` is terminal `GRASP_LOST` even when
`slip_detected=false`.

## 9. Built-in Scenarios

The scenarios are deterministic and use virtual timestamps, so the ten-second
hold does not require ten seconds of wall-clock test time.

- `success`: observe, confirm grasp, lift 0.10 m, hold for 10 virtual seconds,
  set down, confirm support and explicit release, and satisfy the setdown dwell;
  final output is `(DONE, DONE, TASK_COMPLETED, false)`;
- `lift_stall`: enter lift but fail to make minimum height progress during the
  stall window; final output is `(LIFT, STALLED, LIFT_STALLED, false)`;
- `slip`: report fresh slip before the lift target while the object is elevated;
  final output is `(LIFT, FAILED, SLIP_DETECTED, false)`;
- `sensor_stale`: exceed the configured sensor-age threshold during lift; final
  output is `(UNKNOWN, UNKNOWN, SENSOR_STALE, true)`.

## 10. Dashboard

The single local page provides:

- a scenario selector;
- play, pause, step, reset, and playback-speed controls;
- prominent data-origin and transport badges, such as
  `SYNTHETIC / BUILTIN_SCENARIO` or `SYNTHETIC / JSONL_REPLAY`;
- the current phase, status, primary reason, and uncertainty;
- a sample/snapshot timeline;
- the current evidence rules and values;
- the raw current sample for contract debugging.

The UI does not send commands or edit monitor rules. Rule/config changes are
made in code and validated by tests in v0.

## 11. HTTP Surface

The local server exposes only read operations and always binds to `127.0.0.1`.
v0 has no option to bind to a non-loopback interface:

```text
GET /                         dashboard
GET /api/config               demo monitor configuration
GET /api/scenarios            built-in scenario metadata
GET /api/scenarios/{name}     samples and monitor snapshots
```

Unknown scenarios return HTTP 404 with a JSON error. Internal failures return
HTTP 500 without a Python traceback in the response.

The four built-in scenarios are always present in the dashboard catalog.
`--scenario` selects which built-in scenario opens initially and defaults to
`success`. `--jsonl` instead validates a local file, adds it to the catalog with
the fixed ID `jsonl-replay`, and selects that entry initially:

```text
python -m robot_agent_monitor --scenario success
python -m robot_agent_monitor --jsonl path/to/run.jsonl
```

The two options are mutually exclusive. A JSONL validation error is printed as
a concise `TraceLoadError` and exits non-zero before the server starts. There is
no dashboard upload endpoint.

## 12. File Layout

```text
pyproject.toml
src/robot_agent_monitor/
  __init__.py
  __main__.py
  contracts.py
  config.py
  sources.py
  scenarios.py
  monitor.py
  server.py
  web/
    index.html
    app.js
    styles.css
tests/
  test_contracts.py
  test_scenarios.py
  test_monitor.py
  test_server.py
```

The runtime uses only the Python standard library. pytest is a development and
test dependency already available in the current environment.

## 13. Error Handling

- A malformed JSONL line reports its line number in `TraceLoadError` and rejects
  the complete run before monitoring;
- out-of-order sequence or time rejects the complete run deterministically;
- missing evidence never becomes success;
- a scenario failure is displayed as monitor output, not raised as an
  application exception;
- a source or server bug may raise an internal exception, which the CLI reports
  with a non-zero exit code;
- the dashboard remains observer-only even after a monitor failure.

## 14. Verification

Automated tests cover:

1. trace validation, including malformed and out-of-order records;
2. deterministic scenario generation;
3. final expected status, phase, and primary reason for all four scenarios;
4. rule precedence, especially stale data before phase inference and slip
   before stall;
5. evidence and findings content for every non-running decision;
6. missing-signal uncertainty without accidental success;
7. JSONL round-trip behavior;
8. local API success and error responses;
9. static dashboard asset availability.

Manual acceptance requires:

1. one command starts the loopback-only dashboard;
2. all four scenarios can be replayed without a page reload;
3. play, pause, step, reset, and speed controls work;
4. the final dashboard judgment matches the tested expected outcome;
5. data-origin, transport, and `DEMO_ONLY` threshold labels are visible;
6. the full pytest suite exits successfully.

## 15. Future Extension Boundary

The next source can be a recorded or live robot telemetry adapter, but it must
map into `TraceSample` with explicit provenance and freshness. A learned monitor
may later run in shadow mode and emit the same `MonitorSnapshot` envelope with a
different producer label. Neither extension may gain command authority through
this observer-only monitoring interface.
