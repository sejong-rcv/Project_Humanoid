# VLA Approach Monitor v0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic bilateral pre-grasp monitor that requests one idempotent simulated VLA stop, revalidates the stopped pose, and exposes `READY_STABLE` evidence to the Agent and local dashboard.

**Architecture:** Add an `approach_*` vertical slice beside the existing C-lite task monitor so its contracts and state cannot accidentally alter the existing lift/hold rules. Typed wrist-marker and torso observations feed `ApproachMonitor`; `ApproachCoordinator` owns the simulated VLA lifecycle and Agent query surface; replay sources, API endpoints, and dashboard controls expose the same deterministic results.

**Tech Stack:** Python 3.13 standard library, frozen slotted dataclasses, `StrEnum`, `Protocol`, `threading.Condition`, `http.server`, JSONL, vanilla HTML/CSS/JavaScript, pytest 9.1.

**Spec:** `docs/superpowers/specs/2026-09-05-vla-approach-monitor-design.md`

## Global Constraints

- Runtime code uses only the Python standard library; pytest is test-only.
- `READY_STABLE` means stopped-and-settled visual pre-grasp readiness, not contact, load-bearing grasp, or lift success.
- Observation adapters report facts; `ApproachMonitor` evaluates; `ApproachCoordinator` may request only VLA lifecycle stop through `VlaLifecycleAdapter`.
- No new code may publish robot, joint, torque, trajectory, grasp, ROS, DDS, camera, or hardware commands.
- The first implementation uses `SimulatedVlaAdapter`; a live VLA adapter and actual marker detector are excluded.
- Server binding remains fixed to `127.0.0.1`; HTTP routes are read-only.
- Demo configuration version is `approach-demo-v0`, is labeled `DEMO_ONLY`, and is not a live robot acceptance limit.
- Sample time and nested capture times share one monotonic clock domain; malformed values raise `TraceLoadError`, while absent observation objects produce recoverable `UNKNOWN` snapshots.
- Every snapshot with status `READY`, `SUCCEEDED`, `UNKNOWN`, or `FAILED` carries complete rule operands in evidence.
- Event IDs are monotonic per run in `run_id:N` form; do not add content hashes.
- Virtual-time state tests contain no wall-clock sleeps. The bounded Agent wait API is tested with already-published events and zero-timeout empty state.
- Preserve all existing C-lite APIs, scenarios, dashboard controls, and tests.
- Preserve unrelated user edits in `robot_agent_skill.md`; modify only the approach-monitor section when updating its implementation status.

## File Structure

```text
src/robot_agent_monitor/
  approach_contracts.py     typed approach observations, snapshots, parsing
  approach_config.py        immutable DEMO_ONLY thresholds
  approach_monitor.py       visual readiness and settle state machine
  approach_coordinator.py   simulated stop lifecycle and Agent queries
  approach_sources.py       approach run validation and JSONL transport
  approach_scenarios.py     ten deterministic built-in traces
  server.py                 additional read-only approach API routes
  __main__.py               approach replay CLI selection
  web/index.html            monitor-mode and approach evidence panels
  web/app.js                task/approach replay rendering
  web/styles.css            approach panel layout and state styling
tests/
  test_approach_contracts.py
  test_approach_monitor.py
  test_approach_coordinator.py
  test_approach_sources.py
  test_approach_scenarios.py
  test_server.py
  test_dashboard.py
  test_approach_end_to_end.py
README.md                   approach replay command and validity boundary
robot_agent_skill.md        implemented synthetic-only status and evidence
```

---

### Task 1: Typed Approach Contracts and Demo Configuration

**Files:**
- Create: `src/robot_agent_monitor/approach_contracts.py`
- Create: `src/robot_agent_monitor/approach_config.py`
- Create: `tests/test_approach_contracts.py`

**Interfaces:**
- Consumes: existing `TraceLoadError` and `TransportKind` from `robot_agent_monitor.contracts`.
- Produces: `CameraId`, `TrackingState`, `ApproachActiveSkill`, `VlaStatus`, `ApproachPhase`, `ApproachStatus`, `ApproachReason`, `MarkerObservation`, `TorsoSceneObservation`, `ApproachSample`, `ApproachEvidenceItem`, `ApproachSnapshot`, `ApproachRunMetadata`, `ApproachRun`, `StopTicket`, `parse_approach_sample()`, `ApproachConfig`, and `APPROACH_DEMO_CONFIG`.

- [ ] **Step 1: Write failing parser and serialization tests**

Create `tests/test_approach_contracts.py` with a reusable complete sample and focused validation cases:

```python
import math

import pytest

from robot_agent_monitor.approach_contracts import (
    ApproachActiveSkill,
    CameraId,
    TrackingState,
    VlaStatus,
    parse_approach_sample,
)
from robot_agent_monitor.contracts import TraceLoadError


def valid_payload() -> dict[str, object]:
    marker = {
        "schema_version": "0.1",
        "camera_id": "LEFT_WRIST",
        "frame_id": "left-1",
        "seq": 1,
        "capture_t_s": 1.00,
        "target_id": "box-left-grasp-target",
        "reference_id": "left-reference-v1",
        "tracking_state": "VISIBLE",
        "center_error_uv": [0.01, -0.02],
        "scale_error": 0.03,
        "rotation_error_rad": 0.04,
        "perspective_error": 0.02,
        "future_marker": 17,
        "quality_flags": [],
    }
    right = {**marker, "camera_id": "RIGHT_WRIST", "frame_id": "right-1"}
    return {
        "schema_version": "0.1",
        "run_id": "approach-1",
        "data_origin": "SYNTHETIC",
        "source_id": "test:approach-1",
        "seq": 1,
        "t_s": 1.05,
        "active_skill": "VLA_APPROACH",
        "left": marker,
        "right": right,
        "torso": {
            "schema_version": "0.1",
            "frame_id": "torso-1",
            "seq": 1,
            "capture_t_s": 1.01,
            "box_visible": True,
            "box_displaced_before_grasp": False,
            "scene_occluded": False,
            "quality_flags": [],
        },
        "vla_status": "RUNNING",
        "future_top": "kept",
    }


def test_parse_complete_visible_sample_and_preserve_unknown_fields() -> None:
    sample = parse_approach_sample(valid_payload(), line_number=3)
    assert sample.active_skill is ApproachActiveSkill.VLA_APPROACH
    assert sample.left is not None
    assert sample.left.camera_id is CameraId.LEFT_WRIST
    assert sample.left.tracking_state is TrackingState.VISIBLE
    assert sample.left.extra == {"future_marker": 17}
    assert sample.vla_status is VlaStatus.RUNNING
    assert sample.extra == {"future_top": "kept"}
    assert sample.to_dict()["left"]["future_marker"] == 17


def test_absent_observation_object_is_valid_runtime_input() -> None:
    payload = valid_payload()
    payload["left"] = None
    assert parse_approach_sample(payload).left is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.01])
def test_capture_time_must_be_finite_and_not_after_sample(bad: float) -> None:
    payload = valid_payload()
    payload["left"]["capture_t_s"] = bad  # type: ignore[index]
    with pytest.raises(TraceLoadError, match="capture_t_s"):
        parse_approach_sample(payload)


def test_visible_marker_requires_all_readiness_metrics() -> None:
    payload = valid_payload()
    payload["left"]["scale_error"] = None  # type: ignore[index]
    with pytest.raises(TraceLoadError, match="scale_error"):
        parse_approach_sample(payload)


def test_lost_marker_allows_null_readiness_metrics() -> None:
    payload = valid_payload()
    left = payload["left"]  # type: ignore[assignment]
    left["tracking_state"] = "LOST"
    for name in ("center_error_uv", "scale_error", "rotation_error_rad", "perspective_error"):
        left[name] = None
    assert parse_approach_sample(payload).left.tracking_state is TrackingState.LOST  # type: ignore[union-attr]
```

- [ ] **Step 2: Run the focused test and verify the expected failure**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_approach_contracts.py
```

Expected: collection fails because `robot_agent_monitor.approach_contracts` does not exist.

- [ ] **Step 3: Implement enums and frozen data contracts**

Create `approach_contracts.py` with the exact public vocabularies from the spec:

```python
class CameraId(StrEnum):
    LEFT_WRIST = "LEFT_WRIST"
    RIGHT_WRIST = "RIGHT_WRIST"

class TrackingState(StrEnum):
    VISIBLE = "VISIBLE"
    PARTIAL = "PARTIAL"
    LOST = "LOST"

class ApproachActiveSkill(StrEnum):
    NONE = "NONE"
    VLA_APPROACH = "VLA_APPROACH"

class VlaStatus(StrEnum):
    RUNNING = "RUNNING"
    STOP_REQUESTED = "STOP_REQUESTED"
    STOPPED = "STOPPED"
    STOP_FAILED = "STOP_FAILED"

class ApproachPhase(StrEnum):
    WAITING = "WAITING"
    APPROACHING = "APPROACHING"
    APPROACH_READY = "APPROACH_READY"
    VLA_STOPPING = "VLA_STOPPING"
    READY_STABLE = "READY_STABLE"
    UNKNOWN = "UNKNOWN"
    REAPPROACH_REQUIRED = "REAPPROACH_REQUIRED"

class ApproachStatus(StrEnum):
    RUNNING = "RUNNING"
    READY = "READY"
    SUCCEEDED = "SUCCEEDED"
    UNKNOWN = "UNKNOWN"
    FAILED = "FAILED"

class ApproachReason(StrEnum):
    NONE = "NONE"
    MISSING_REQUIRED_OBSERVATION = "MISSING_REQUIRED_OBSERVATION"
    STALE = "STALE"
    OBSERVATION_UNSYNCED = "OBSERVATION_UNSYNCED"
    MARKER_NOT_VISIBLE = "MARKER_NOT_VISIBLE"
    SCENE_NOT_VISIBLE = "SCENE_NOT_VISIBLE"
    BOX_DISPLACED = "BOX_DISPLACED"
    REFERENCE_VIEW_ERROR = "REFERENCE_VIEW_ERROR"
    BILATERAL_GRASP_POSE_REACHED = "BILATERAL_GRASP_POSE_REACHED"
    VLA_STOP_REQUESTED = "VLA_STOP_REQUESTED"
    VLA_STOP_TIMEOUT = "VLA_STOP_TIMEOUT"
    VLA_STOP_FAILED = "VLA_STOP_FAILED"
    POSE_LOST_AFTER_STOP = "POSE_LOST_AFTER_STOP"
    READY_STABLE = "READY_STABLE"
```

Define frozen slotted dataclasses matching the spec JSON fields. Observation and sample dataclasses each carry `extra: dict[str, object]`; `ApproachSample.left`, `.right`, and `.torso` are nullable. `ApproachSnapshot` has:

```python
@dataclass(frozen=True, slots=True)
class ApproachSnapshot:
    output_schema_version: str
    monitor_kind: str
    monitor_version: str
    config_version: str
    run_id: str
    seq: int
    t_s: float
    phase: ApproachPhase
    status: ApproachStatus
    primary_reason: ApproachReason
    transition_allowed: bool
    event_id: str | None
    uncertain: bool
    uncertainty_reasons: tuple[str, ...]
    evidence: tuple[ApproachEvidenceItem, ...]
    stop_ticket: StopTicket | None = None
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
            "primary_reason": self.primary_reason.value,
            "transition_allowed": self.transition_allowed,
            "event_id": self.event_id,
            "uncertain": self.uncertain,
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "evidence": [item.to_dict() for item in self.evidence],
            "stop_ticket": self.stop_ticket.to_dict() if self.stop_ticket else None,
        }
```

`StopTicket` contains `ticket_id`, `event_id`, and `deadline_t_s`. `ApproachRunMetadata` carries `run_id`, `data_origin`, `source_id`, and existing `TransportKind`; `ApproachRun` contains metadata and a tuple of samples.

Implement strict helper functions for exact booleans, non-empty strings, finite numbers, non-negative integer sequences, two-element `center_error_uv`, enum values, and string-list `quality_flags`. Validate `sample.t_s - capture_t_s >= 0` for every present observation. Preserve unknown fields in every nested object and at sample level. Serialize nullable observation objects as JSON null.

- [ ] **Step 4: Add the immutable demo configuration**

Create `approach_config.py`:

```python
@dataclass(frozen=True, slots=True)
class ApproachConfig:
    version: str = "approach-demo-v0"
    demo_only: bool = True
    freshness_limit_s: float = 0.20
    maximum_camera_skew_s: float = 0.05
    maximum_center_error_u: float = 0.05
    maximum_center_error_v: float = 0.05
    maximum_scale_error: float = 0.08
    maximum_rotation_error_rad: float = 0.10
    maximum_perspective_error: float = 0.08
    approach_ready_dwell_s: float = 0.40
    settle_dwell_s: float = 0.30
    vla_stop_timeout_s: float = 2.00

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

APPROACH_DEMO_CONFIG = ApproachConfig()
```

- [ ] **Step 5: Run focused and regression tests**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_approach_contracts.py tests/test_contracts.py
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit the contract slice**

```bash
git add src/robot_agent_monitor/approach_contracts.py src/robot_agent_monitor/approach_config.py tests/test_approach_contracts.py
git commit -m "feat: add approach observation contracts"
```

---

### Task 2: Deterministic Bilateral Approach Monitor

**Files:**
- Create: `src/robot_agent_monitor/approach_monitor.py`
- Create: `tests/test_approach_monitor.py`

**Interfaces:**
- Consumes: Task 1 contracts and `ApproachConfig`.
- Produces: `ApproachMonitor.evaluate(sample, stop_ticket=None) -> ApproachSnapshot`, `ApproachMonitor.latch_lifecycle_failure(sample, reason, ticket) -> ApproachSnapshot`, and `evaluate_approach_samples(samples, config) -> tuple[ApproachSnapshot, ...]`.

- [ ] **Step 1: Write failing precedence, dwell, and evidence tests**

Start `tests/test_approach_monitor.py` with these local builders so every test
uses complete synchronized observations and changes only its intended operand:

```python
from dataclasses import replace

import pytest

from robot_agent_monitor.approach_contracts import (
    ApproachActiveSkill,
    ApproachPhase,
    ApproachReason,
    ApproachSample,
    ApproachStatus,
    CameraId,
    MarkerObservation,
    TorsoSceneObservation,
    TrackingState,
    VlaStatus,
)
from robot_agent_monitor.approach_monitor import ApproachMonitor


def marker(camera: CameraId, seq: int, t_s: float, ready: bool) -> MarkerObservation:
    side = "left" if camera is CameraId.LEFT_WRIST else "right"
    return MarkerObservation(
        schema_version="0.1",
        camera_id=camera,
        frame_id=f"{side}-{seq}",
        seq=seq,
        capture_t_s=t_s,
        target_id=f"box-{side}-grasp-target",
        reference_id=f"{side}-reference-v1",
        tracking_state=TrackingState.VISIBLE,
        center_error_uv=(0.01, -0.01) if ready else (0.20, 0.0),
        scale_error=0.02,
        rotation_error_rad=0.03,
        perspective_error=0.02,
        quality_flags=(),
    )


def sample(
    seq: int,
    t_s: float,
    *,
    ready: bool,
    vla: VlaStatus = VlaStatus.RUNNING,
) -> ApproachSample:
    return ApproachSample(
        schema_version="0.1",
        run_id="test-run",
        data_origin="SYNTHETIC",
        source_id="test:approach",
        seq=seq,
        t_s=t_s,
        active_skill=ApproachActiveSkill.VLA_APPROACH,
        left=marker(CameraId.LEFT_WRIST, seq, t_s, ready),
        right=marker(CameraId.RIGHT_WRIST, seq, t_s, ready),
        torso=TorsoSceneObservation(
            schema_version="0.1",
            frame_id=f"torso-{seq}",
            seq=seq,
            capture_t_s=t_s,
            box_visible=True,
            box_displaced_before_grasp=False,
            scene_occluded=False,
            quality_flags=(),
        ),
        vla_status=vla,
    )


def make_right_stale(row: ApproachSample) -> ApproachSample:
    assert row.right is not None
    return replace(row, right=replace(row.right, capture_t_s=row.t_s - 0.21))


def make_unsynced(row: ApproachSample) -> ApproachSample:
    assert row.right is not None
    return replace(row, right=replace(row.right, capture_t_s=row.t_s - 0.06))


def make_left_lost(row: ApproachSample) -> ApproachSample:
    assert row.left is not None
    return replace(
        row,
        left=replace(
            row.left,
            tracking_state=TrackingState.LOST,
            center_error_uv=None,
            scale_error=None,
            rotation_error_rad=None,
            perspective_error=None,
        ),
    )


def make_scene_occluded(row: ApproachSample) -> ApproachSample:
    assert row.torso is not None
    return replace(row, torso=replace(row.torso, scene_occluded=True))


def make_box_displaced(row: ApproachSample) -> ApproachSample:
    assert row.torso is not None
    return replace(row, torso=replace(row.torso, box_displaced_before_grasp=True))


def monitor_at_approach_ready() -> ApproachMonitor:
    monitor = ApproachMonitor()
    monitor.evaluate(sample(0, 0.0, ready=True))
    monitor.evaluate(sample(1, 0.4, ready=True))
    return monitor


def monitor_at_stopped_settle() -> ApproachMonitor:
    monitor = monitor_at_approach_ready()
    monitor.evaluate(sample(2, 0.5, ready=True, vla=VlaStatus.STOPPED))
    return monitor
```

Then include these exact assertions:

```python
def test_ready_dwell_is_inclusive_and_emits_one_event() -> None:
    monitor = ApproachMonitor()
    assert monitor.evaluate(sample(0, 0.00, ready=True)).phase is ApproachPhase.APPROACHING
    before = monitor.evaluate(sample(1, 0.399, ready=True))
    assert before.phase is ApproachPhase.APPROACHING
    boundary = monitor.evaluate(sample(2, 0.400, ready=True))
    assert boundary.phase is ApproachPhase.APPROACH_READY
    assert boundary.status is ApproachStatus.READY
    assert boundary.event_id == "test-run:1"
    assert boundary.transition_allowed is False


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda row: replace(row, left=None), ApproachReason.MISSING_REQUIRED_OBSERVATION),
        (make_right_stale, ApproachReason.STALE),
        (make_unsynced, ApproachReason.OBSERVATION_UNSYNCED),
        (make_left_lost, ApproachReason.MARKER_NOT_VISIBLE),
        (make_scene_occluded, ApproachReason.SCENE_NOT_VISIBLE),
    ],
)
def test_unknown_precedence_resets_ready_dwell(mutate, reason) -> None:
    monitor = ApproachMonitor()
    monitor.evaluate(sample(0, 0.0, ready=True))
    unknown = monitor.evaluate(mutate(sample(1, 0.3, ready=True)))
    assert unknown.phase is ApproachPhase.UNKNOWN
    assert unknown.primary_reason is reason
    assert unknown.status is ApproachStatus.UNKNOWN
    assert unknown.uncertain is True
    resumed = monitor.evaluate(sample(2, 0.4, ready=True))
    assert resumed.phase is ApproachPhase.APPROACHING


def test_box_displacement_latches_reapproach_failure() -> None:
    monitor = ApproachMonitor()
    failed = monitor.evaluate(make_box_displaced(sample(0, 0.0, ready=True)))
    assert failed.phase is ApproachPhase.REAPPROACH_REQUIRED
    assert failed.status is ApproachStatus.FAILED
    assert failed.primary_reason is ApproachReason.BOX_DISPLACED
    assert failed.transition_allowed is False


def test_stopped_pose_must_remain_ready_for_inclusive_settle() -> None:
    monitor = monitor_at_approach_ready()
    assert monitor.evaluate(sample(3, 0.50, ready=True, vla=VlaStatus.STOPPED)).phase is ApproachPhase.VLA_STOPPING
    before = monitor.evaluate(sample(4, 0.799, ready=True, vla=VlaStatus.STOPPED))
    assert before.phase is ApproachPhase.VLA_STOPPING
    stable = monitor.evaluate(sample(5, 0.800, ready=True, vla=VlaStatus.STOPPED))
    assert stable.phase is ApproachPhase.READY_STABLE
    assert stable.status is ApproachStatus.SUCCEEDED
    assert stable.event_id == "test-run:2"
    assert stable.transition_allowed is True


def test_pose_loss_after_stopped_latches_reapproach() -> None:
    monitor = monitor_at_stopped_settle()
    failed = monitor.evaluate(sample(4, 0.6, ready=False, vla=VlaStatus.STOPPED))
    assert failed.primary_reason is ApproachReason.POSE_LOST_AFTER_STOP
    assert failed.phase is ApproachPhase.REAPPROACH_REQUIRED
```

Also assert that inactive skill returns `WAITING`, each reference error uses absolute inclusive thresholds, staleness precedes visibility, camera skew precedes marker state, torso displacement precedes reference errors, terminal snapshots retain their original event ID, and every non-running snapshot evidence contains ages, skew, tracking states, all eight visual errors with thresholds, dwell anchors, torso flags, and VLA status.

- [ ] **Step 2: Run tests and verify the expected failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_approach_monitor.py
```

Expected: collection fails because `robot_agent_monitor.approach_monitor` does not exist.

- [ ] **Step 3: Implement the rule state and evidence builder**

Create `ApproachMonitor` with these private fields and no wall-clock access:

```python
class ApproachMonitor:
    def __init__(self, config: ApproachConfig = APPROACH_DEMO_CONFIG) -> None:
        self.config = config
        self._run_id: str | None = None
        self._ready_anchor_t_s: float | None = None
        self._settle_anchor_t_s: float | None = None
        self._approach_ready_event_id: str | None = None
        self._event_sequence = 0
        self._terminal: ApproachSnapshot | None = None
```

Reject a changed `run_id` on one monitor instance with `ValueError`; a new run uses a new monitor. Implement the spec rule order as early returns. Calculate ages as `sample.t_s - capture_t_s`, skew as `max(capture_times) - min(capture_times)`, and reference readiness as the conjunction of absolute error comparisons using `<=`.

`APPROACH_READY` stores `_approach_ready_event_id` and is emitted exactly once after `sample.t_s - _ready_anchor_t_s >= approach_ready_dwell_s`. A later `STOP_REQUESTED` sample yields `VLA_STOPPING/VLA_STOP_REQUESTED`. The first ready `STOPPED` sample starts `_settle_anchor_t_s`; completion uses `>= settle_dwell_s`. Loss of reference readiness after a `STOPPED` sample latches `REAPPROACH_REQUIRED/POSE_LOST_AFTER_STOP`. `READY_STABLE`, `BOX_DISPLACED`, and lifecycle failures latch until run reset.

Build evidence through one `_operands(sample, stop_ticket)` helper so every non-running path contains the same raw values and configured bounds. `evaluate` accepts an optional `StopTicket`; post-request snapshots serialize it and include its event ID and deadline in evidence. The first `STOPPED` sample records its time as both acknowledgement time and settle anchor. `latch_lifecycle_failure` accepts only `VLA_STOP_TIMEOUT` or `VLA_STOP_FAILED`, sets phase `VLA_STOPPING`, status `FAILED`, includes the stop ticket, and allocates the next event ID.

- [ ] **Step 4: Run focused monitor tests**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_approach_monitor.py
```

Expected: all approach monitor tests pass.

- [ ] **Step 5: Commit the deterministic monitor**

```bash
git add src/robot_agent_monitor/approach_monitor.py tests/test_approach_monitor.py
git commit -m "feat: evaluate bilateral approach readiness"
```

---

### Task 3: Idempotent VLA Coordinator and Agent Queries

**Files:**
- Create: `src/robot_agent_monitor/approach_coordinator.py`
- Create: `tests/test_approach_coordinator.py`

**Interfaces:**
- Consumes: `ApproachMonitor`, `ApproachSample`, `ApproachSnapshot`, `ApproachReason`, `StopTicket`, and `VlaStatus`.
- Produces: `VlaLifecycleAdapter`, `SimulatedVlaAdapter`, `ApproachCoordinator.process(sample)`, `get_approach_snapshot()`, `wait_for_approach_event(timeout_s)`, and `get_approach_evidence(event_id)`.

- [ ] **Step 1: Write failing lifecycle and query tests**

Begin `tests/test_approach_coordinator.py` with a self-contained sample builder
and lifecycle fixtures:

```python
import pytest

from robot_agent_monitor.approach_contracts import (
    ApproachPhase,
    ApproachReason,
    ApproachSample,
    ApproachStatus,
    VlaStatus,
    parse_approach_sample,
)
from robot_agent_monitor.approach_coordinator import ApproachCoordinator, SimulatedVlaAdapter


def sample(seq: int, t_s: float, *, ready: bool, vla: VlaStatus = VlaStatus.RUNNING) -> ApproachSample:
    error = 0.01 if ready else 0.20
    def wrist(side: str) -> dict[str, object]:
        return {
            "schema_version": "0.1",
            "camera_id": f"{side.upper()}_WRIST",
            "frame_id": f"{side}-{seq}",
            "seq": seq,
            "capture_t_s": t_s,
            "target_id": f"box-{side}-grasp-target",
            "reference_id": f"{side}-reference-v1",
            "tracking_state": "VISIBLE",
            "center_error_uv": [error, 0.0],
            "scale_error": 0.02,
            "rotation_error_rad": 0.03,
            "perspective_error": 0.02,
            "quality_flags": [],
        }
    return parse_approach_sample({
        "schema_version": "0.1",
        "run_id": "test-run",
        "data_origin": "SYNTHETIC",
        "source_id": "test:approach",
        "seq": seq,
        "t_s": t_s,
        "active_skill": "VLA_APPROACH",
        "left": wrist("left"),
        "right": wrist("right"),
        "torso": {
            "schema_version": "0.1",
            "frame_id": f"torso-{seq}",
            "seq": seq,
            "capture_t_s": t_s,
            "box_visible": True,
            "box_displaced_before_grasp": False,
            "scene_occluded": False,
            "quality_flags": [],
        },
        "vla_status": vla.value,
    })


def success_samples() -> tuple[ApproachSample, ...]:
    return (
        sample(0, 0.0, ready=True),
        sample(1, 0.4, ready=True),
        sample(2, 0.5, ready=True, vla=VlaStatus.STOP_REQUESTED),
        sample(3, 0.6, ready=True, vla=VlaStatus.STOPPED),
        sample(4, 0.9, ready=True, vla=VlaStatus.STOPPED),
    )


def failure_samples() -> tuple[ApproachSample, ...]:
    return (
        sample(0, 0.0, ready=True),
        sample(1, 0.4, ready=True),
        sample(2, 0.5, ready=True, vla=VlaStatus.STOP_FAILED),
    )


def success_coordinator() -> ApproachCoordinator:
    return ApproachCoordinator(
        adapter=SimulatedVlaAdapter((
            (0.0, VlaStatus.RUNNING),
            (0.5, VlaStatus.STOP_REQUESTED),
            (0.6, VlaStatus.STOPPED),
        ))
    )
```

Then add these lifecycle and Agent-query tests:

```python
def test_ready_event_requests_exactly_one_idempotent_stop() -> None:
    adapter = SimulatedVlaAdapter(((0.0, VlaStatus.RUNNING), (0.6, VlaStatus.STOP_REQUESTED), (0.7, VlaStatus.STOPPED)))
    coordinator = ApproachCoordinator(adapter=adapter)
    coordinator.process(sample(0, 0.0, ready=True))
    ready = coordinator.process(sample(1, 0.4, ready=True))
    assert ready.phase is ApproachPhase.APPROACH_READY
    assert adapter.request_count == 1
    assert adapter.requested_event_ids == ("test-run:1",)
    coordinator.process(sample(2, 0.5, ready=True))
    assert adapter.request_count == 1


def test_stop_acknowledgement_requires_settle_before_transition() -> None:
    coordinator = success_coordinator()
    snapshots = tuple(coordinator.process(row) for row in success_samples())
    assert snapshots[-2].transition_allowed is False
    assert snapshots[-1].phase is ApproachPhase.READY_STABLE
    assert snapshots[-1].transition_allowed is True


def test_timeout_wins_only_after_polling_status_at_deadline() -> None:
    adapter = SimulatedVlaAdapter(((0.0, VlaStatus.RUNNING), (0.4, VlaStatus.STOP_REQUESTED)))
    coordinator = ApproachCoordinator(adapter=adapter)
    coordinator.process(sample(0, 0.0, ready=True))
    coordinator.process(sample(1, 0.4, ready=True))
    timed_out = coordinator.process(sample(2, 2.4, ready=True))
    assert timed_out.primary_reason is ApproachReason.VLA_STOP_TIMEOUT
    assert timed_out.status is ApproachStatus.FAILED
    assert timed_out.transition_allowed is False


def test_stop_failed_never_allows_transition() -> None:
    adapter = SimulatedVlaAdapter(((0.0, VlaStatus.RUNNING), (0.5, VlaStatus.STOP_FAILED)))
    coordinator = ApproachCoordinator(adapter=adapter)
    snapshots = tuple(coordinator.process(row) for row in failure_samples())
    assert snapshots[-1].primary_reason is ApproachReason.VLA_STOP_FAILED
    assert snapshots[-1].transition_allowed is False


def test_agent_queries_return_snapshot_event_and_exact_evidence() -> None:
    coordinator = success_coordinator()
    assert coordinator.get_approach_snapshot() is None
    assert coordinator.wait_for_approach_event(0.0) is None
    for row in success_samples():
        coordinator.process(row)
    latest = coordinator.get_approach_snapshot()
    event = coordinator.wait_for_approach_event(0.0)
    assert latest is not None and latest.phase is ApproachPhase.READY_STABLE
    assert event is not None and event.event_id == "test-run:2"
    assert coordinator.get_approach_evidence("test-run:2") == event.evidence
    with pytest.raises(KeyError):
        coordinator.get_approach_evidence("test-run:999")
```

- [ ] **Step 2: Run tests and verify the expected failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_approach_coordinator.py
```

Expected: collection fails because `robot_agent_monitor.approach_coordinator` does not exist.

- [ ] **Step 3: Implement the lifecycle protocol and simulated adapter**

Use this public protocol:

```python
class VlaLifecycleAdapter(Protocol):
    def request_stop(self, event_id: str, deadline_t_s: float) -> StopTicket:
        raise NotImplementedError
    def get_status(self, ticket: StopTicket, now_t_s: float) -> VlaStatus:
        raise NotImplementedError
```

`SimulatedVlaAdapter` accepts a non-empty strictly increasing tuple of `(t_s, VlaStatus)` entries. `get_status` returns the last scheduled status at or before `now_t_s`. `request_stop` returns the same frozen `StopTicket` for repeated calls with the same event ID, rejects a different deadline for that event, and increments `request_count` only when it creates a ticket. Ticket IDs are deterministic `sim-stop:<event_id>` strings.

- [ ] **Step 4: Implement coordinator processing and query storage**

Implement `ApproachCoordinator.__init__(adapter, config=APPROACH_DEMO_CONFIG)`,
`process(sample) -> ApproachSnapshot`,
`get_approach_snapshot() -> ApproachSnapshot | None`,
`wait_for_approach_event(timeout_s) -> ApproachSnapshot | None`, and
`get_approach_evidence(event_id) -> tuple[ApproachEvidenceItem, ...]` with the
processing rules below.

On every `process` call with a ticket, query adapter status first, replace only `sample.vla_status`, and call `monitor.evaluate(effective_sample, ticket)`. `STOP_FAILED` latches `VLA_STOP_FAILED`. At `now_t_s >= ticket.deadline_t_s`, return `VLA_STOP_TIMEOUT` only if the just-polled status is neither `STOPPED` nor `STOP_FAILED`. When the monitor first emits `APPROACH_READY`, request stop with deadline `sample.t_s + config.vla_stop_timeout_s`; return the readiness snapshot unchanged so it remains observable. Store snapshots by unique event ID and notify a `threading.Condition` only for a newly seen event ID.

`wait_for_approach_event` rejects negative timeouts, returns the latest stored event immediately when one exists, otherwise waits at most `timeout_s` and returns `None` on timeout. It never starts or stops a skill. `get_approach_evidence` returns the immutable evidence tuple or raises `KeyError`.

- [ ] **Step 5: Run coordinator and monitor tests**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_approach_coordinator.py tests/test_approach_monitor.py
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit the lifecycle slice**

```bash
git add src/robot_agent_monitor/approach_coordinator.py tests/test_approach_coordinator.py
git commit -m "feat: coordinate simulated VLA stop"
```

---

### Task 4: Approach Sources and Ten Built-in Scenarios

**Files:**
- Create: `src/robot_agent_monitor/approach_sources.py`
- Create: `src/robot_agent_monitor/approach_scenarios.py`
- Create: `tests/test_approach_sources.py`
- Create: `tests/test_approach_scenarios.py`

**Interfaces:**
- Consumes: Task 1 run contracts, Task 3 `SimulatedVlaAdapter`, and existing `TransportKind`.
- Produces: `ApproachTraceSource`, `ApproachJsonlTraceSource`, `materialize_approach_trace()`, `write_approach_jsonl()`, `ApproachScenarioDefinition`, `APPROACH_SCENARIO_NAMES`, `get_approach_scenario_definition()`, `make_approach_scenario_source()`, and `evaluate_approach_run()`.

- [ ] **Step 1: Write failing JSONL and scenario-catalog tests**

```python
EXPECTED_NAMES = (
    "approach_success",
    "left_marker_loss",
    "stale_right",
    "camera_skew",
    "box_displaced",
    "vla_stop_timeout",
    "vla_stop_failure",
    "pose_lost_after_stop",
    "dwell_boundaries",
    "stop_idempotency",
)


def test_catalog_contains_the_ten_spec_scenarios() -> None:
    assert APPROACH_SCENARIO_NAMES == EXPECTED_NAMES


def test_jsonl_round_trip_preserves_samples_and_changes_only_transport(tmp_path) -> None:
    original = materialize_approach_trace(make_approach_scenario_source("approach_success"))
    path = tmp_path / "approach.jsonl"
    write_approach_jsonl(original, path)
    replayed = materialize_approach_trace(ApproachJsonlTraceSource(path))
    assert replayed.samples == original.samples
    assert replayed.metadata.data_origin == "SYNTHETIC"
    assert replayed.metadata.transport_kind is TransportKind.JSONL_REPLAY


@pytest.mark.parametrize("name", EXPECTED_NAMES)
def test_scenario_replay_matches_declared_final_state(name: str) -> None:
    definition = get_approach_scenario_definition(name)
    run = materialize_approach_trace(make_approach_scenario_source(name))
    result = evaluate_approach_run(run)
    final = result.snapshots[-1]
    assert (final.phase, final.status, final.primary_reason, final.transition_allowed) == definition.expected_final
    assert result.adapter_request_count == definition.expected_stop_requests
```

Add rejection tests for empty JSONL, malformed JSON with line number, changed identity, non-increasing sequence/time, and changed camera identities. Expected labels live in `ApproachScenarioDefinition`, never in sample fields.

- [ ] **Step 2: Run tests and verify the expected failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_approach_sources.py tests/test_approach_scenarios.py
```

Expected: collection fails because the new source and scenario modules do not exist.

- [ ] **Step 3: Implement validated approach sources and JSONL transport**

Mirror the existing source conventions with approach-specific types:

```python
class ApproachTraceSource(Protocol):
    @property
    def metadata(self) -> ApproachRunMetadata:
        raise NotImplementedError
    def __iter__(self) -> Iterator[ApproachSample]:
        raise NotImplementedError

def materialize_approach_trace(source: ApproachTraceSource) -> ApproachRun:
    samples = tuple(source)
    if not samples:
        raise TraceLoadError("approach trace must contain at least one sample")
    first = samples[0]
    identity = (first.run_id, first.data_origin, first.source_id)
    if (source.metadata.run_id, source.metadata.data_origin, source.metadata.source_id) != identity:
        raise TraceLoadError("source metadata does not match its samples")
    previous = first
    for sample in samples[1:]:
        if (sample.run_id, sample.data_origin, sample.source_id) != identity:
            raise TraceLoadError("run_id, data_origin, and source_id must remain constant")
        if sample.seq <= previous.seq:
            raise TraceLoadError("seq must be strictly increasing")
        if sample.t_s <= previous.t_s:
            raise TraceLoadError("t_s must be strictly increasing")
        previous = sample
    return ApproachRun(metadata=source.metadata, samples=samples)

def write_approach_jsonl(run: ApproachRun, path: Path) -> None:
    rows = (json.dumps(sample.to_dict(), ensure_ascii=False) for sample in run.samples)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
```

Enforce at least one sample; constant run/data-origin/source identities; strictly increasing top-level sequence and time; and stable left/right camera IDs when those observations are present. `ApproachJsonlTraceSource` reports exact input line numbers for JSON and contract errors and preserves `data_origin` while setting transport to `JSONL_REPLAY`.

- [ ] **Step 4: Implement the ten deterministic traces and run evaluator**

`ApproachScenarioDefinition` contains `name`, `description`, `expected_final`, `expected_stop_requests`, and `sample_factory`. Every trace carries a scheduled `vla_status`; `evaluate_approach_run` constructs `SimulatedVlaAdapter(tuple((sample.t_s, sample.vla_status) for sample in run.samples))`, processes all samples through one coordinator, and returns:

```python
@dataclass(frozen=True, slots=True)
class ApproachEvaluation:
    snapshots: tuple[ApproachSnapshot, ...]
    adapter_request_count: int
```

Use virtual timestamps that explicitly cross the configured boundaries. The success trace starts ready dwell at `0.00`, reaches `APPROACH_READY` at `0.40`, receives `STOPPED` at `0.60`, and reaches `READY_STABLE` at `0.90`. The boundary trace includes `0.399/0.400` and `0.899/0.900` samples. Timeout keeps `STOP_REQUESTED` through the exact `2.40` deadline. Failure switches to `STOP_FAILED`. Pose-loss first reports `STOPPED`, then exceeds one reference-view threshold. The idempotency trace contains multiple samples between readiness and acknowledgement and expects exactly one stop request.

- [ ] **Step 5: Run source, scenario, coordinator, and contract tests**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_approach_contracts.py tests/test_approach_monitor.py tests/test_approach_coordinator.py tests/test_approach_sources.py tests/test_approach_scenarios.py
```

Expected: all selected tests pass without wall-clock delay.

- [ ] **Step 6: Commit replay fixtures**

```bash
git add src/robot_agent_monitor/approach_sources.py src/robot_agent_monitor/approach_scenarios.py tests/test_approach_sources.py tests/test_approach_scenarios.py
git commit -m "feat: add deterministic approach replays"
```

---

### Task 5: Read-only API and CLI Integration

**Files:**
- Modify: `src/robot_agent_monitor/server.py`
- Modify: `src/robot_agent_monitor/__main__.py`
- Modify: `tests/test_server.py`
- Create: `tests/test_approach_end_to_end.py`

**Interfaces:**
- Consumes: Task 4 scenario catalog, approach sources, and evaluator.
- Produces: `build_approach_catalog()`, `serialize_approach_source()`, `/api/approach/config`, `/api/approach/scenarios`, `/api/approach/scenarios/{id}`, `--approach-scenario`, and `--approach-jsonl`.

- [ ] **Step 1: Write failing API, loopback, CLI, and end-to-end tests**

```python
@pytest.fixture
def running_approach_server():
    server = create_server(
        0,
        build_catalog(),
        "success",
        build_approach_catalog(),
        "approach_success",
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_approach_config_and_catalog_routes(running_approach_server) -> None:
    _, config = get_json(running_approach_server, "/api/approach/config")
    _, catalog = get_json(running_approach_server, "/api/approach/scenarios")
    assert config["initial_scenario"] == "approach_success"
    assert config["monitor"]["version"] == "approach-demo-v0"
    assert config["monitor"]["demo_only"] is True
    assert len(catalog["scenarios"]) == 10


def test_approach_success_route_reaches_only_pregrasp_ready_stable(running_approach_server) -> None:
    _, payload = get_json(
        running_approach_server,
        "/api/approach/scenarios/approach_success",
    )
    assert len(payload["samples"]) == len(payload["snapshots"])
    assert payload["snapshots"][-1]["phase"] == "READY_STABLE"
    assert payload["snapshots"][-1]["transition_allowed"] is True
    assert payload["validity_boundary"] == "VISUAL_PREGRASP_ONLY"
    assert payload["adapter"]["request_count"] == 1


def test_unknown_approach_scenario_is_404(running_approach_server) -> None:
    with pytest.raises(HTTPError) as raised:
        get_json(running_approach_server, "/api/approach/scenarios/not-found")
    assert raised.value.code == 404


def test_cli_accepts_approach_scenario() -> None:
    args = build_parser().parse_args(["--approach-scenario", "approach_success"])
    assert args.approach_scenario == "approach_success"
```

Keep the existing task-route and bind-address assertions unchanged.

- [ ] **Step 2: Run integration tests and verify the expected failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_server.py tests/test_approach_end_to_end.py
```

Expected: tests fail because approach routes and CLI options do not exist.

- [ ] **Step 3: Add approach catalog and serializers without changing task routes**

Add `ApproachCatalogEntry` parallel to existing `CatalogEntry`. `serialize_approach_source` returns exact keys:

```python
{
    "metadata": run.metadata.to_dict(),
    "config": config.to_dict(),
    "validity_boundary": "VISUAL_PREGRASP_ONLY",
    "samples": [sample.to_dict() for sample in run.samples],
    "snapshots": [snapshot.to_dict() for snapshot in evaluation.snapshots],
    "adapter": {"kind": "SIMULATED", "request_count": evaluation.adapter_request_count},
}
```

Extend `create_server` with defaulted `approach_catalog` and `initial_approach_scenario` arguments so existing callers remain valid. Add only GET routes under `/api/approach/`; reject names containing `/`; retain the existing defensive 500 boundary and `Cache-Control: no-store`.

- [ ] **Step 4: Add mutually exclusive approach CLI selection**

Extend the existing source mutually-exclusive group with `--approach-scenario` choices and `--approach-jsonl Path`. Task and approach JSONL/scenario options cannot be combined. Build both catalogs; when an approach option is used, pass its selected initial value to the server. Keep the printed URL and loopback binding unchanged. Invalid approach JSONL returns exit code 2 with the existing `Trace load error:` prefix.

- [ ] **Step 5: Run API, CLI, and full regression tests**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_server.py tests/test_end_to_end.py tests/test_approach_end_to_end.py
```

Expected: all selected tests pass; existing `/api/scenarios/*` output remains unchanged.

- [ ] **Step 6: Commit API integration**

```bash
git add src/robot_agent_monitor/server.py src/robot_agent_monitor/__main__.py tests/test_server.py tests/test_approach_end_to_end.py
git commit -m "feat: expose approach replay API"
```

---

### Task 6: Dashboard, Documentation, and Full Acceptance

**Files:**
- Modify: `src/robot_agent_monitor/web/index.html`
- Modify: `src/robot_agent_monitor/web/app.js`
- Modify: `src/robot_agent_monitor/web/styles.css`
- Modify: `tests/test_dashboard.py`
- Modify: `README.md`
- Modify: `robot_agent_skill.md` only within `## 계획: 박스 양손 접근 완료 모니터`

**Interfaces:**
- Consumes: Task 5 read-only task and approach endpoints.
- Produces: mode-selectable replay dashboard and truthful synthetic-validation documentation.

- [ ] **Step 1: Expand the failing static dashboard contract**

Add required IDs and safe-rendering assertions:

```python
APPROACH_IDS = (
    "monitor-mode-select",
    "left-tracking-value",
    "right-tracking-value",
    "left-errors-value",
    "right-errors-value",
    "torso-validity-value",
    "freshness-value",
    "skew-value",
    "ready-dwell-value",
    "settle-dwell-value",
    "vla-status-value",
    "stop-ticket-value",
    "transition-value",
)

def test_dashboard_contains_approach_panels_and_uses_safe_text_rendering() -> None:
    web = files("robot_agent_monitor").joinpath("web")
    html = web.joinpath("index.html").read_text(encoding="utf-8")
    js = web.joinpath("app.js").read_text(encoding="utf-8")
    for element_id in APPROACH_IDS:
        assert f'id="{element_id}"' in html
    assert "textContent" in js
    assert "innerHTML" not in js
    assert "/api/approach/scenarios" in js
    assert "transition_allowed" in js
```

- [ ] **Step 2: Run the dashboard test and verify the expected failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_dashboard.py
```

Expected: the new approach element IDs are absent.

- [ ] **Step 3: Add task/approach mode selection and evidence panels**

Add `Task stage` and `VLA approach` options to `monitor-mode-select`. In JavaScript, map each mode to its config/catalog/scenario API prefix. Keep one replay clock and existing play/pause/step/reset behavior. For approach samples, render:

- left/right `tracking_state`;
- formatted center, scale, rotation, and perspective errors;
- torso box-visible/displaced/occluded flags;
- ages and skew from snapshot evidence;
- ready/settle anchor, elapsed time, and configured duration;
- raw VLA status, stop ticket, and `transition_allowed`.

Use `textContent`, `replaceChildren`, and created DOM nodes for all payload strings. Show `VISUAL_PREGRASP_ONLY` beside `DEMO_ONLY`. Hide the approach panel in task mode without deleting its DOM. Extend CSS with a responsive approach grid and status styling for `READY`, `SUCCEEDED`, `UNKNOWN`, and `FAILED`.

- [ ] **Step 4: Update README and only the planned monitor section of the skill record**

Add this runnable example and boundary to `README.md`:

```bash
python3 -m robot_agent_monitor --approach-scenario approach_success --port 8765
```

Document that all approach data and VLA acknowledgements are synthetic, marker detection and live VLA integration are absent, and `READY_STABLE` is not grasp success.

In the approach-monitor section of `robot_agent_skill.md`, change status from `PLANNED` to `IMPLEMENTED_SYNTHETIC_ONLY`, list the modules and ten replay cases, and retain the exclusions for camera transport, marker detection, live VLA, grasp, and robot hardware. Do not alter or stage unrelated palm approach/twist content unless the user has separately authorized it.

- [ ] **Step 5: Run the full automated suite**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
```

Expected: every existing and new test passes.

- [ ] **Step 6: Run CLI smoke checks**

```bash
PYTHONPATH=src python3 -m robot_agent_monitor --help
PYTHONPATH=src python3 -m robot_agent_monitor --approach-scenario approach_success --port 0
```

For the second command, confirm the startup line contains `http://127.0.0.1:` and stop it with `Ctrl-C`; do not leave a server process running.

- [ ] **Step 7: Perform browser acceptance on representative traces**

Start the loopback server on a free port, open the page, and verify:

1. `approach_success` reaches `READY_STABLE` and enables the next-skill indicator only on the final stopped-and-settled sample.
2. `left_marker_loss` shows `MARKER_NOT_VISIBLE` with `transition_allowed=false`.
3. `vla_stop_timeout` shows `VLA_STOP_TIMEOUT` with exactly one simulated stop ticket.
4. `pose_lost_after_stop` shows `POSE_LOST_AFTER_STOP` and never enables transition.
5. Switching back to task mode still replays the original `success` scenario through `DONE`.

- [ ] **Step 8: Inspect the final diff for authority violations and unrelated changes**

```bash
rg -n "rclpy|ros2|dds|publish|trajectory|torque|joint_command|hardware" src tests README.md robot_agent_skill.md
git diff --check
git status --short
```

Review every match: documentation may name excluded capabilities, but runtime approach modules must contain no robot-command path. Confirm that only the intended approach-monitor hunk is staged from `robot_agent_skill.md`.

- [ ] **Step 9: Commit the accepted UI and documentation**

```bash
git add src/robot_agent_monitor/web/index.html src/robot_agent_monitor/web/app.js src/robot_agent_monitor/web/styles.css tests/test_dashboard.py README.md
git add -p robot_agent_skill.md
git commit -m "feat: visualize VLA approach readiness"
```
