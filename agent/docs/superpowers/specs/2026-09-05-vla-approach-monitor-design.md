# VLA Approach Monitor v0 Design

**Status:** Approved architecture, pending implementation plan

**Goal:** Determine when both hands have reached their configured visual
pre-grasp targets, stop the active VLA through a deterministic lifecycle
coordinator, revalidate the stopped pose, and expose an explainable
`READY_STABLE` event to the Agent.

## 1. Scope

The first implementation extends Robot Agent Monitor C-lite. It uses typed,
synchronized observations and virtual-time traces so the monitor and VLA
lifecycle can be tested without a camera, VLA runtime, or robot.

The implementation includes:

- typed left/right wrist marker observations;
- a minimal torso scene observation;
- deterministic bilateral approach monitoring;
- a coordinator with an idempotent VLA lifecycle protocol;
- a simulated VLA adapter;
- synthetic and JSONL scenarios;
- Agent-facing query methods and read-only HTTP representations;
- dashboard replay of side readiness, dwell, lifecycle, and evidence.

The implementation excludes:

- marker design, detection, segmentation, or tracking;
- camera drivers, ROS, DDS, and live image transport;
- actual VLA process or model integration;
- grasp, clamp, trajectory, joint, or hardware commands;
- physical-contact and box-lift success claims.

The marker detector is an external dependency. It may later be implemented by
the user and documented in `robot_agent_skill.md` without changing this
monitor's authority boundary.

## 2. Intended Meaning

`READY_STABLE` means both wrists match their configured pre-grasp reference
views after the VLA has stopped. It does not mean the hands have made contact,
the grasp bears load, or the box has been lifted successfully.

The subsequent grasp-success monitor remains a separate stage and must use
post-clamp lift/hold evidence.

## 3. Architecture and Authority

```text
Left Marker Observation ---+
                            +--> ApproachMonitor --> snapshots/events --> UI
Right Marker Observation --+          |
Torso Scene Observation ----+          +--> APPROACH_READY
                                                |
                                      ApproachCoordinator
                                                |
                                     VlaLifecycleAdapter
                                                |
                                      STOPPED acknowledgement
                                                |
                                      settle revalidation
                                                |
                                         READY_STABLE
                                                |
                                      Agent query/tool surface
```

Authority rules are fixed:

1. Observation adapters only report upstream facts.
2. `ApproachMonitor` only evaluates observations.
3. `ApproachCoordinator` may request a VLA lifecycle stop through its adapter.
4. The Agent is outside the stop-timing path and only selects the next
   validated skill after `transition_allowed=true`.
5. No component in this feature can write robot hardware commands.

## 4. Input Contracts

### 4.1 MarkerObservation

```json
{
  "schema_version": "0.1",
  "camera_id": "LEFT_WRIST",
  "frame_id": "left-1024",
  "seq": 1024,
  "capture_t_s": 12.42,
  "target_id": "box-left-grasp-target",
  "reference_id": "left-reference-v1",
  "tracking_state": "VISIBLE",
  "center_error_uv": [0.018, -0.011],
  "scale_error": 0.032,
  "rotation_error_rad": 0.041,
  "perspective_error": 0.025,
  "quality_flags": []
}
```

Contract rules:

- `camera_id` is `LEFT_WRIST` or `RIGHT_WRIST`;
- timestamps and numeric errors are finite numbers;
- `center_error_uv` is a two-element normalized-image displacement;
- errors are absolute signed differences from the selected reference where
  applicable; the monitor applies absolute-value thresholds;
- `tracking_state` is `VISIBLE`, `PARTIAL`, or `LOST`;
- all readiness metrics are required when state is `VISIBLE`;
- `PARTIAL` and `LOST` never count as ready in v0;
- unknown fields are preserved for display and ignored by v0 rules.

### 4.2 TorsoSceneObservation

```json
{
  "schema_version": "0.1",
  "frame_id": "torso-2048",
  "seq": 2048,
  "capture_t_s": 12.40,
  "box_visible": true,
  "box_displaced_before_grasp": false,
  "scene_occluded": false,
  "quality_flags": []
}
```

These fields are upstream observations. The monitor does not infer them from
raw images.

### 4.3 ApproachSample

One synchronized sample contains:

```json
{
  "schema_version": "0.1",
  "run_id": "approach-success-001",
  "seq": 12,
  "t_s": 12.45,
  "active_skill": "VLA_APPROACH",
  "left": {},
  "right": {},
  "torso": {},
  "vla_status": "RUNNING"
}
```

The nested objects contain the contracts above. `vla_status` is `RUNNING`,
`STOP_REQUESTED`, `STOPPED`, or `STOP_FAILED`. The synchronized sample is the
only input to deterministic evaluation. Live adapters must construct the same
contract later.

`ApproachSample.t_s` and every nested `capture_t_s` use one monotonic clock
domain. A live adapter that receives timestamps from other clock domains must
synchronize them before creating the sample. Observation age is evaluated as
`sample.t_s - observation.capture_t_s`; negative age is invalid input.

Malformed JSON, wrong field types, non-finite values that are present, negative
ages, and invalid enum values cause a `TraceLoadError` before monitoring.
Unavailable readiness metrics may be represented as null only when the
observation is not `VISIBLE`; they are valid runtime input and lead to an
`UNKNOWN` decision rather than trace rejection.

## 5. Demo Configuration

The shipped `approach-demo-v0` configuration is only for synthetic tests:

```text
freshness_limit_s = 0.20
maximum_camera_skew_s = 0.05
maximum_center_error_u = 0.05
maximum_center_error_v = 0.05
maximum_scale_error = 0.08
maximum_rotation_error_rad = 0.10
maximum_perspective_error = 0.08
approach_ready_dwell_s = 0.40
settle_dwell_s = 0.30
vla_stop_timeout_s = 2.00
```

The API and dashboard label these values `DEMO_ONLY`. They are not robot
safety limits and must not be used for live acceptance until reference-view
trials establish measured operating bounds.

## 6. Monitor State and Rule Order

Phases are:

```text
WAITING | APPROACHING | APPROACH_READY |
VLA_STOPPING | READY_STABLE | UNKNOWN | REAPPROACH_REQUIRED
```

Rule precedence is:

1. If `READY_STABLE` is latched, retain it until the run resets.
2. If active skill is not `VLA_APPROACH`, emit `WAITING` and reset dwell.
3. A required observation object that is unavailable emits
   `UNKNOWN/MISSING_REQUIRED_OBSERVATION` and resets dwell.
4. Any observation older than `freshness_limit_s` emits `UNKNOWN/STALE`.
5. Left/right/torso timestamp skew over the configured limit emits
   `UNKNOWN/OBSERVATION_UNSYNCED`.
6. `PARTIAL` or `LOST` marker state emits `UNKNOWN/MARKER_NOT_VISIBLE`.
7. Invisible or occluded torso scene emits `UNKNOWN/SCENE_NOT_VISIBLE`.
8. Premature box displacement emits
   `REAPPROACH_REQUIRED/BOX_DISPLACED`.
9. Evaluate each wrist's reference-view errors against all thresholds.
10. If either side is outside its limits, emit `APPROACHING` and reset the
    bilateral-ready dwell.
11. If both sides and the scene remain ready for the inclusive ready dwell,
    emit one `APPROACH_READY/BILATERAL_GRASP_POSE_REACHED` event.
12. While the stop is requested, emit `VLA_STOPPING`.
13. After `STOPPED`, require both sides and the scene to remain ready for the
    inclusive settle dwell.
14. If readiness is lost after stop, emit
    `REAPPROACH_REQUIRED/POSE_LOST_AFTER_STOP`.
15. If settle dwell completes, latch `READY_STABLE` and set
    `transition_allowed=true`.

Any `UNKNOWN` resets the active ready or settle dwell. It does not manufacture
a failure or transition permission.

Snapshot `status` values are `RUNNING`, `READY`, `SUCCEEDED`, `UNKNOWN`, and
`FAILED`. The phase determines their use: `APPROACH_READY` uses `READY`,
`READY_STABLE` uses `SUCCEEDED`, missing or unusable observations use
`UNKNOWN`, `REAPPROACH_REQUIRED` and terminal lifecycle failures use `FAILED`,
and all other ordinary progress phases use `RUNNING`. A stop timeout or failure
retains phase `VLA_STOPPING` with `status=FAILED` so the failed operation remains
unambiguous.

The closed reason-code vocabulary for v0 is:

```text
NONE | MISSING_REQUIRED_OBSERVATION | STALE | OBSERVATION_UNSYNCED |
MARKER_NOT_VISIBLE | SCENE_NOT_VISIBLE | BOX_DISPLACED |
REFERENCE_VIEW_ERROR | BILATERAL_GRASP_POSE_REACHED |
VLA_STOP_REQUESTED | VLA_STOP_TIMEOUT | VLA_STOP_FAILED |
POSE_LOST_AFTER_STOP | READY_STABLE
```

`VLA_STOP_TIMEOUT` and `VLA_STOP_FAILED` are terminal for the current run.
`BOX_DISPLACED` and `POSE_LOST_AFTER_STOP` require an explicit run reset before
a new approach attempt. Observation-related `UNKNOWN` states may recover when
valid observations resume. A reset creates a new `run_id`, clears every dwell
anchor and latch, and does not reuse an earlier stop ticket.

## 7. Approach Snapshot and Evidence

Every sample produces a snapshot containing:

```json
{
  "output_schema_version": "0.1",
  "monitor_kind": "APPROACH_RULE_BASED",
  "monitor_version": "0.1.0",
  "config_version": "approach-demo-v0",
  "run_id": "approach-success-001",
  "seq": 12,
  "t_s": 12.45,
  "phase": "APPROACH_READY",
  "status": "READY",
  "primary_reason": "BILATERAL_GRASP_POSE_REACHED",
  "transition_allowed": false,
  "event_id": "approach-success-001:1",
  "uncertain": false,
  "evidence": []
}
```

Every non-running decision includes all raw and configured operands used by
the rule: timestamps, ages, skew, tracking states, each visual error and its
threshold, dwell anchors and elapsed time, torso flags, VLA status, stop ticket,
and acknowledgement time where applicable.

Event IDs are per-run monotonic identifiers such as `run_id:1`; no content
hash is required. Replaying the same run produces the same event ordering.

## 8. Deterministic Coordinator

The lifecycle protocol is:

```python
class VlaLifecycleAdapter(Protocol):
    def request_stop(self, event_id: str, deadline_t_s: float) -> StopTicket: ...
    def get_status(self, ticket: StopTicket, now_t_s: float) -> VlaStatus: ...
```

Requirements:

- repeated `request_stop` calls with one `event_id` return the same ticket;
- the coordinator never sends a second stop for the same approach event;
- a stop timeout emits `VLA_STOP_TIMEOUT` and never allows transition;
- `STOP_FAILED` emits `VLA_STOP_FAILED` and never allows transition;
- `STOPPED` begins settle revalidation rather than immediately allowing grasp;
- only `READY_STABLE` enables the next-skill gate.

The first implementation provides `SimulatedVlaAdapter` only. A live adapter
requires a separate design review of the actual VLA lifecycle API.

## 9. Agent Query Surface

The in-process interface is:

```text
get_approach_snapshot()
wait_for_approach_event(timeout_s)
get_approach_evidence(event_id)
```

The HTTP dashboard receives equivalent read-only representations. Waiting has
a bounded timeout and cannot start, stop, or command robot motion.

The Agent receives `transition_allowed=true` only after `READY_STABLE`. It may
then select the next validated grasp skill. It does not choose stop timing.

## 10. Built-in Scenarios

The implementation includes deterministic virtual-time traces for:

1. bilateral approach, stop acknowledgement, settle, and `READY_STABLE`;
2. left marker loss;
3. stale right observation;
4. camera timestamp skew;
5. premature box displacement;
6. VLA stop timeout;
7. VLA stop failure;
8. pose loss after stop;
9. exact ready-dwell and settle-dwell boundaries;
10. repeated stop request idempotency.

Expected outcomes live outside monitor inputs so labels cannot leak into rule
evaluation.

## 11. Dashboard Extension

The existing replay dashboard adds:

- left and right tracking state;
- four reference-view errors per side;
- torso scene validity;
- synchronization skew and freshness;
- ready and settle dwell progress;
- current VLA lifecycle status and stop ticket;
- `transition_allowed` and full event evidence.

The page remains local and loopback-only. API strings continue to render with
`textContent`.

## 12. Validation and Acceptance

Automated acceptance requires:

- strict parsing and unknown-field preservation;
- exact rule precedence and inclusive timing boundaries;
- no wall-clock waits in virtual-time tests;
- complete evidence for every non-running decision;
- recoverable `UNKNOWN` and `APPROACHING` states;
- no transition on timeout, stop failure, or post-stop pose loss;
- exactly one idempotent stop ticket per approach event;
- full scenario replay through the loopback API;
- dashboard rendering of readiness, lifecycle, and evidence;
- no camera, VLA, robot, ROS, DDS, or hardware dependency in tests.

Browser acceptance verifies that the success trace reaches `READY_STABLE`,
each failure/unknown trace shows its exact reason, and the next-skill indicator
is enabled only for the successful stopped-and-settled trace.
