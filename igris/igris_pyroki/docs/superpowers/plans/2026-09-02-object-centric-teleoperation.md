# Object-Centric Teleoperation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a DDS-free Viser simulation in which a virtual ArUco marker drives a rigid object after an explicit grasp-lock capture, with atomic waist-assisted bimanual IK and object-relative instrumentation.

**Architecture:** A source-independent `ObjectPoseSample` and `RigidBimanualGrasp` own the marker-to-object transform and lock session. `ObjectCentricBimanualIK` converts each locked object sample into one immutable pair of hand targets, calls the existing waist-assisted solver with palm rewriting disabled, reconstructs the object independently from both solved hands, and accepts or rejects the complete update. A separate Viser adapter supplies virtual marker samples and renders the object, frames, status, and retained last-success ghost.

**Tech Stack:** Python 3.13 in `/home/tjkim/miniforge3`, NumPy, PyRoki/JAX, Viser, `unittest`/pytest, existing `Pose`, `HandPoses`, and `WaistAssistedBimanualIK` APIs.

**Spec:** `docs/superpowers/specs/2026-09-02-object-centric-teleoperation-design.md`

## Global Constraints

- This delivery is simulation-only and must not import or construct CycloneDDS, LowCmd, MuJoCo, motor, or real-robot activation objects.
- The object frame is box-centred with robot-forward `+X`, robot-left `+Y`, and upward `+Z`.
- Default box dimensions are exactly `(0.30, 0.20, 0.15)` metres in object `X/Y/Z`.
- Pose translations are metres and quaternions use normalized `wxyz` order.
- Grasp lock is an explicit event independent of marker validity; marker visibility never creates a lock.
- Both hand targets are generated from one object sample and passed to one solver call; partial-arm acceptance is forbidden.
- Captured object-to-hand transforms are immutable until explicit unlock.
- Locked solves call the existing IK with `palm_facing_weight=0.0` so the captured grasp is authoritative.
- IK reach/collision failure retains `LOCKED` and produces `OBJECT_IK_BLOCKED`; invalid source/session ordering produces `FAULT_LOCKED` and requires explicit unlock and recapture.
- `.codex/` is user-local state and must never be staged or committed.

---

### Task 0: Freeze the Palm-Facing IK Prerequisite

**Files:**
- Modify: `CURRENT_PROGRESS.md`
- Modify: `src/igris_pyroki/cli.py`
- Modify: `src/igris_pyroki/gui/waist_assist.py`
- Modify: `src/igris_pyroki/result.py`
- Modify: `src/igris_pyroki/waist_assist.py`
- Test: `tests/test_gui_contract.py`
- Test: `tests/test_waist_assist.py`

**Interfaces:**
- Consumes: existing `WaistAssistedBimanualIK.solve(q_sdk, targets, *, palm_facing_weight: float)`.
- Produces: a committed, tested prerequisite whose locked object controller can call with `palm_facing_weight=0.0`.

- [ ] **Step 1: Inspect the prerequisite diff and exclude local state**

Run:

```bash
git status --short
git diff --check
git diff -- src/igris_pyroki/waist_assist.py src/igris_pyroki/gui/waist_assist.py src/igris_pyroki/result.py tests/test_waist_assist.py tests/test_gui_contract.py CURRENT_PROGRESS.md src/igris_pyroki/cli.py
```

Expected: only the seven tracked palm-facing files are relevant; `.codex/` remains untracked and excluded.

- [ ] **Step 2: Run the prerequisite solver tests**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_waist_assist.py \
  tests/test_upper_body_solver.py \
  tests/test_realtime_upper_body_solver.py \
  tests/test_workspace.py \
  tests/test_public_api.py
```

Expected: all tests pass, including the translated-hands palm normal and finger alignment checks.

- [ ] **Step 3: Run the prerequisite GUI tests**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_gui_contract.py
```

Expected: all GUI tests pass; the execution environment may require approval to open localhost sockets.

- [ ] **Step 4: Commit only the prerequisite**

```bash
git add CURRENT_PROGRESS.md src/igris_pyroki/cli.py \
  src/igris_pyroki/gui/waist_assist.py src/igris_pyroki/result.py \
  src/igris_pyroki/waist_assist.py tests/test_gui_contract.py \
  tests/test_waist_assist.py
git commit -m "feat(igris): constrain bimanual palms to face"
```

Expected: `.codex/` is not staged and the worktree contains no uncommitted prerequisite source changes.

---

### Task 1: Object Pose and Grasp-Lock Domain Model

**Files:**
- Create: `src/igris_pyroki/object_pose.py`
- Test: `tests/test_object_pose.py`

**Interfaces:**
- Consumes: `Pose`, `HandPoses`, `compose_pose`, `inverse_pose`, and `relative_pose`.
- Produces: `ObjectTeleopState`, `ObjectPoseSample`, `GraspLockRecord`, `ObjectTeleopFault`, and `RigidBimanualGrasp` with the exact methods below.

```python
class ObjectTeleopState(str, Enum):
    UNLOCKED = "UNLOCKED"
    LOCKED = "LOCKED"
    FAULT_LOCKED = "FAULT_LOCKED"

@dataclass(frozen=True)
class ObjectPoseSample:
    marker: Pose
    source_timestamp_s: float
    received_at_s: float
    sequence: int
    valid: bool = True
    source: str = "viser"

@dataclass(frozen=True)
class GraspLockRecord:
    session_id: int
    locked_at_s: float
    source_sequence: int
    source_timestamp_s: float
    received_at_s: float
    pose_age_s: float
    configuration_id: str
    world_marker: Pose
    marker_object: Pose
    world_object: Pose
    world_hands: HandPoses
    object_hands: HandPoses

class ObjectTeleopFault(RuntimeError):
    reason: str

class RigidBimanualGrasp:
    """Stateful rigid-grasp mapper with the signatures listed below."""
```

- `__init__(marker_object: Pose) -> None`
- `object_pose(sample: ObjectPoseSample) -> Pose`
- `place_marker_between_hands(hands: HandPoses) -> Pose`
- `capture(sample: ObjectPoseSample, hands: HandPoses, *, configuration_id: str) -> GraspLockRecord`
- `targets(sample: ObjectPoseSample) -> HandPoses`
- `unlock() -> None`

- [ ] **Step 1: Write failing validation and placement tests**

Add tests that construct the following exact samples and expectations:

```python
IDENTITY = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])

def sample(pose: Pose, sequence: int = 1) -> ObjectPoseSample:
    return ObjectPoseSample(pose, 10.0, 10.01, sequence, True, "viser")

def test_places_robot_aligned_object_between_hands():
    marker_object = Pose([0.10, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    grasp = RigidBimanualGrasp(marker_object)
    hands = HandPoses(
        Pose([0.20, 0.30, 0.40], [1.0, 0.0, 0.0, 0.0]),
        Pose([0.40, -0.10, 0.20], [1.0, 0.0, 0.0, 0.0]),
    )
    marker = grasp.place_marker_between_hands(hands)
    world_object = compose_pose(marker, marker_object)
    np.testing.assert_allclose(world_object.position, [0.30, 0.10, 0.30])
    np.testing.assert_allclose(world_object.wxyz, [1.0, 0.0, 0.0, 0.0])
```

Also assert that a non-`Pose` marker, negative timestamp, negative sequence,
empty source, and non-boolean validity each raise `ValueError` with the field
name in the message.

- [ ] **Step 2: Run the placement tests and verify failure**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_object_pose.py -k "places or validation"
```

Expected: collection or import fails because `igris_pyroki.object_pose` does not exist.

- [ ] **Step 3: Implement immutable values and placement**

Implement field validation using defensive NumPy/Pose copies already provided by
`Pose`. Compute placement as:

```python
world_object = Pose(
    0.5 * (hands.left.position + hands.right.position),
    [1.0, 0.0, 0.0, 0.0],
)
return compose_pose(world_object, inverse_pose(self.marker_object))
```

`ObjectTeleopFault.__init__(reason)` must reject an empty reason, save it on
`self.reason`, and call `super().__init__(reason)`.

- [ ] **Step 4: Write failing capture and rigid-target tests**

```python
def test_capture_and_object_motion_preserve_both_grasps():
    grasp = RigidBimanualGrasp(IDENTITY)
    lock_object = Pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0])
    lock_hands = HandPoses(
        Pose([0.3, 0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
        Pose([0.3, -0.2, 0.4], [1.0, 0.0, 0.0, 0.0]),
    )
    record = grasp.capture(sample(lock_object, 4), lock_hands,
                           configuration_id="q-home")
    moved = Pose([0.4, 0.1, 0.5], [0.9238795325, 0.0, 0.0, 0.3826834324])
    targets = grasp.targets(sample(moved, 5))
    assert record.session_id == 1
    assert grasp.state is ObjectTeleopState.LOCKED
    assert_pose_close(relative_pose(moved, targets.left), record.object_hands.left)
    assert_pose_close(relative_pose(moved, targets.right), record.object_hands.right)
```

Add tests proving:

- `targets()` while unlocked raises `ObjectTeleopFault("object_not_locked")` without changing state;
- capture with `valid=False` raises `ObjectTeleopFault("invalid_object_pose")` and enters `FAULT_LOCKED`;
- repeated or decreasing sequence after capture raises `ObjectTeleopFault("out_of_order_object_pose")` and enters `FAULT_LOCKED`;
- `unlock()` clears the record and returns to `UNLOCKED`;
- a second capture after unlock increments `session_id` and creates new immutable transforms.

- [ ] **Step 5: Run the lock tests and verify failure**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_object_pose.py -k "capture or unlocked or invalid or sequence"
```

Expected: tests fail because capture, target generation, and state transitions are not implemented.

- [ ] **Step 6: Implement capture, target generation, and state transitions**

Use these exact transform operations:

```python
world_object = self.object_pose(sample)
object_hands = HandPoses(
    relative_pose(world_object, hands.left),
    relative_pose(world_object, hands.right),
)

targets = HandPoses(
    compose_pose(world_object, self.record.object_hands.left),
    compose_pose(world_object, self.record.object_hands.right),
)
```

Capture stores `sample.sequence` as the last accepted source sequence. Every
locked target sample must have a strictly greater sequence. `unlock()` clears
both the record and last sequence but not the monotonically increasing session
counter. Populate `locked_at_s` and `received_at_s` from
`sample.received_at_s`, preserve `sample.source_timestamp_s`, and store
`pose_age_s = max(0.0, received_at_s - source_timestamp_s)` in the record.

- [ ] **Step 7: Run and commit the domain model**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_object_pose.py
git add src/igris_pyroki/object_pose.py tests/test_object_pose.py
git commit -m "feat(igris): capture rigid object grasp sessions"
```

Expected: all object-pose tests pass.

---

### Task 2: Atomic Object-Centric IK and Reconstruction Metrics

**Files:**
- Create: `src/igris_pyroki/object_control.py`
- Test: `tests/test_object_control.py`

**Interfaces:**
- Consumes: Task 1's `ObjectPoseSample`, `ObjectTeleopState`, and `RigidBimanualGrasp`; existing `RobotConfiguration`, `WaistAssistedBimanualIK`, and `WaistAssistIKResult`.
- Produces:

```python
@dataclass(frozen=True)
class ObjectTrackingError:
    position_m: float
    orientation_rad: float

@dataclass(frozen=True)
class ObjectCentricDiagnostics:
    session_id: int
    object_sequence: int
    pose_age_s: float
    left_object_error: ObjectTrackingError
    right_object_error: ObjectTrackingError
    closure_error: ObjectTrackingError
    solve_time_s: float
    accepted_count: int
    rejected_count: int
    last_success_object_sequence: int | None
    ik: WaistAssistDiagnostics | None

@dataclass(frozen=True)
class ObjectCentricIKResult:
    configuration: RobotConfiguration
    candidate_configuration: RobotConfiguration | None
    success: bool
    state: ObjectTeleopState
    reasons: tuple[str, ...]
    diagnostics: ObjectCentricDiagnostics

class ObjectCentricBimanualIK:
    """Atomic object-command controller with the signatures listed below."""
```

- `__init__(ik: WaistAssistedBimanualIK, grasp: RigidBimanualGrasp) -> None`
- `capture(sample: ObjectPoseSample, configuration: RobotConfiguration, *, configuration_id: str) -> GraspLockRecord`
- `solve(sample: ObjectPoseSample, *, expected_session_id: int | None = None) -> ObjectCentricIKResult`
- `unlock() -> None`

- [ ] **Step 1: Write failing atomic-solve tests with a spy solver**

Create a `SpyIK` whose `forward(configuration)` returns configured hands and
whose `solve(configuration, targets, *, palm_facing_weight)` records every call
and returns a deterministic `WaistAssistIKResult`.

```python
def test_locked_object_uses_one_atomic_solve_and_disables_palm_rewrite():
    controller, spy, lock_sample, moved_sample = locked_controller(success=True)
    result = controller.solve(moved_sample)
    assert result.success
    assert len(spy.calls) == 1
    _, targets, palm_weight = spy.calls[0]
    assert palm_weight == 0.0
    assert_pose_close(
        relative_pose(controller.grasp.object_pose(moved_sample), targets.left),
        controller.grasp.record.object_hands.left,
    )
    assert result.configuration is result.candidate_configuration
```

Add a rejection test where the spy returns `success=False` with
`("self_collision",)`. Assert that:

- result reasons are `("OBJECT_IK_BLOCKED", "self_collision")`;
- controller state remains `LOCKED`;
- `configuration` is the previous accepted configuration;
- `candidate_configuration` is the rejected solver candidate;
- accepted count is unchanged and rejected count increments once.

- [ ] **Step 2: Run atomic tests and verify failure**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_object_control.py -k "atomic or rejection"
```

Expected: import fails because `igris_pyroki.object_control` does not exist.

- [ ] **Step 3: Implement controller capture and atomic acceptance**

`capture()` must derive hands only through `ik.forward(configuration)`, delegate
to `grasp.capture`, and set the accepted configuration to the capture
configuration. `solve()` must call:

```python
targets = self.grasp.targets(sample)
attempt = self.ik.solve(
    self._accepted_configuration,
    targets,
    palm_facing_weight=0.0,
)
```

On success, replace `_accepted_configuration` and increment accepted count. On
IK rejection, keep the prior accepted configuration, increment rejected count,
and return the attempt as `candidate_configuration`.

- [ ] **Step 4: Write failing object-reconstruction metric tests**

Use a spy whose actual solved FK has a known `0.01 m` left X offset and a known
`0.02 rad` right Z rotation. Verify metrics are derived using:

```python
left_object = compose_pose(
    actual_hands.left,
    inverse_pose(record.object_hands.left),
)
right_object = compose_pose(
    actual_hands.right,
    inverse_pose(record.object_hands.right),
)
```

Position error is Euclidean translation distance. Orientation error is
`quaternion_angle(actual.wxyz, expected.wxyz)`. Closure error compares the two
reconstructed object poses. Assert all metrics are finite and non-negative.

Add a source-fault test where a repeated sequence is submitted. Assert no IK
call is made, state becomes `FAULT_LOCKED`, reasons equal
`("FAULT_LOCKED", "out_of_order_object_pose")`, and explicit `unlock()` is
required before another capture. Add a second test that passes an
`expected_session_id` different from `grasp.record.session_id`; it must make no
IK call and return `("FAULT_LOCKED", "grasp_session_mismatch")`.

- [ ] **Step 5: Run metric tests and verify failure**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_object_control.py -k "metric or reconstruction or source_fault"
```

Expected: assertions fail because reconstruction diagnostics and fault mapping are absent.

- [ ] **Step 6: Implement reconstruction, thresholds, and fault mapping**

Use the existing solver thresholds exactly:

```python
position_limit = float(self.ik.config.max_hand_position_error_m)
orientation_limit = float(self.ik.config.max_hand_orientation_error_rad)
```

Append `object_tracking_residual` if either reconstructed object exceeds either
limit against the commanded object. Append `bimanual_closure_residual` if the
two reconstructions exceed either limit against each other. These reasons
reject the entire candidate as `OBJECT_IK_BLOCKED` even if the inner IK reports
success.

Compute `pose_age_s = max(0.0, sample.received_at_s - sample.source_timestamp_s)`.
Validate all result dataclasses in `__post_init__`, copy tuples, and reject NaN,
negative counts, negative ages, empty reasons, or the wrong configuration/state
types. Set `last_success_object_sequence` on capture and every accepted solve;
leave it unchanged on rejected or faulted samples.

- [ ] **Step 7: Add one real-solver integration test**

```python
def test_real_waist_solver_tracks_small_rigid_object_translation():
    ik = WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    grasp = RigidBimanualGrasp(identity_pose())
    controller = ObjectCentricBimanualIK(ik, grasp)
    hands = ik.forward(q0)
    marker0 = grasp.place_marker_between_hands(hands)
    controller.capture(sample(marker0, 1), q0, configuration_id="default")
    marker1 = marker0.translated([0.05, 0.0, 0.02])
    result = controller.solve(sample(marker1, 2))
    assert result.success, result.reasons
    assert result.diagnostics.left_object_error.position_m < 1e-3
    assert result.diagnostics.right_object_error.position_m < 1e-3
    assert result.diagnostics.closure_error.position_m < 1e-3
```

- [ ] **Step 8: Run and commit the controller**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_object_pose.py tests/test_object_control.py
git add src/igris_pyroki/object_control.py tests/test_object_control.py
git commit -m "feat(igris): solve locked object grasps atomically"
```

Expected: domain, spy-controller, reconstruction, and real-solver tests pass.

---

### Task 3: Viser Object Pose Source and Lock Viewer

**Files:**
- Create: `src/igris_pyroki/gui/object_teleop.py`
- Modify: `src/igris_pyroki/gui/__init__.py`
- Test: `tests/test_gui_contract.py`

**Interfaces:**
- Consumes: Task 2's `ObjectCentricBimanualIK` and `ObjectCentricIKResult`.
- Produces:

```python
class ViserObjectPoseSource:
    """Viser marker adapter with the signatures listed below."""

class ObjectCentricIKViewer:
    """DDS-free object teleoperation viewer with the signatures listed below."""
```

- `ViserObjectPoseSource.__init__(marker_handle, *, clock=time.monotonic) -> None`
- `ViserObjectPoseSource.sample() -> ObjectPoseSample`
- `ObjectCentricIKViewer.__init__(controller: ObjectCentricBimanualIK, q_sdk: RobotConfiguration | Sequence[float], *, port: int = 8080, box_dimensions_m=(0.30, 0.20, 0.15)) -> None`
- `ObjectCentricIKViewer.place_object_between_palms() -> None`
- `ObjectCentricIKViewer.capture_grasp_lock() -> GraspLockRecord`
- `ObjectCentricIKViewer.solve_once() -> ObjectCentricIKResult`
- `ObjectCentricIKViewer.unlock() -> None`
- `ObjectCentricIKViewer.close() -> None`

- [ ] **Step 1: Write failing source and initial-placement GUI tests**

Extend `GuiContractTest`:

```python
def test_object_viewer_places_virtual_marker_between_palms_without_locking():
    ik = WaistAssistedBimanualIK()
    grasp = RigidBimanualGrasp(identity_pose())
    controller = ObjectCentricBimanualIK(ik, grasp)
    viewer = ObjectCentricIKViewer(controller, ik.default_configuration(), port=0)
    try:
        assert viewer.controller.grasp.state is ObjectTeleopState.UNLOCKED
        assert viewer.status.value == "UNLOCKED"
        hands = ik.forward(ik.default_configuration())
        np.testing.assert_allclose(
            viewer.object_pose.position,
            0.5 * (hands.left.position + hands.right.position),
        )
        assert viewer.box_dimensions_m == (0.30, 0.20, 0.15)
    finally:
        viewer.close()
```

Test `ViserObjectPoseSource.sample()` with a fake marker handle. Two calls must
produce strictly increasing sequences and finite timestamps while copying the
handle's `position` and `wxyz`.

- [ ] **Step 2: Run GUI source tests and verify failure**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_gui_contract.py -k "object_viewer or object_pose_source"
```

Expected: import fails because the viewer classes do not exist.

- [ ] **Step 3: Implement the scene and simulation source**

Follow the existing `WaistAssistedIKViewer` port-resolution and URDF-loading
pattern. Add these scene nodes:

```python
self.marker = self.server.scene.add_transform_controls(
    "/object/aruco_marker", scale=0.12
)
self.box = self.server.scene.add_box(
    "/object/box", dimensions=self.box_dimensions_m,
    color=(160, 160, 160), opacity=0.45,
)
self.object_frame = self.server.scene.add_frame("/object/frame", axes_length=0.12)
self.left_grasp_frame = self.server.scene.add_frame(
    "/object/grasp_left", axes_length=0.09, visible=False
)
self.right_grasp_frame = self.server.scene.add_frame(
    "/object/grasp_right", axes_length=0.09, visible=False
)
```

Update box/object-frame world poses from
`controller.grasp.object_pose(source.sample())`, but do not consume a new source
sequence merely to redraw. Cache one sample per marker update and pass that same
sample to every operation triggered by the update.

- [ ] **Step 4: Write failing lock, solve, and retained-ghost tests**

Tests must call public viewer methods directly rather than synthesize browser
events:

```python
record = viewer.capture_grasp_lock()
assert viewer.status.value == "LOCKED"
assert viewer.session.value == str(record.session_id)
viewer.marker.position = np.asarray(viewer.marker.position) + [0.03, 0.0, 0.0]
accepted = viewer.solve_once()
assert accepted.success
accepted_cfg = accepted.configuration.q_sdk.copy()

viewer.marker.position = np.asarray(viewer.marker.position) + [1.0, 0.0, 0.0]
rejected = viewer.solve_once()
assert not rejected.success
assert viewer.status.value == "OBJECT_IK_BLOCKED"
np.testing.assert_allclose(viewer.ghost_configuration.q_sdk, accepted_cfg)
assert "reasons=OBJECT_IK_BLOCKED" in viewer.diagnostics.value
```

The `1.0 m` move provides a deterministic unreachable command without mutating
the frozen solver configuration. Assert `Unlock` hides grasp frames, returns neutral object
colour, and changes status to `UNLOCKED` without moving the nominal robot.

- [ ] **Step 5: Run viewer behavior tests and verify failure**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_gui_contract.py -k "object_viewer"
```

Expected: tests fail because lock controls, diagnostics, and retained-ghost behavior are absent.

- [ ] **Step 6: Implement controls, callbacks, status, and diagnostics**

Add buttons named exactly `Place object between palms`, `Capture grasp & lock`,
and `Unlock`. The marker callback follows this state table:

```python
if state is ObjectTeleopState.UNLOCKED:
    redraw_object_only()
elif state is ObjectTeleopState.LOCKED:
    result = solve_once()
    update_ghost_only_if(result.success)
else:
    redraw_fault_status_without_solving()
```

Format primary diagnostics first:

```text
reasons=none | state=LOCKED | session=1 | object sequence=4 |
left object=0.0000 m,0.0000 rad | right object=0.0000 m,0.0000 rad |
closure=0.0000 m,0.0000 rad | hand position=0.0000 m |
hand orientation=0.0000 rad | solve=32.0 ms
```

Use grey `(160, 160, 160)` while unlocked, green `(70, 190, 100)` when the
current locked command is accepted, and red `(220, 70, 70)` when blocked or
faulted. The ghost updates only from `result.configuration` on success.

- [ ] **Step 7: Run and commit the viewer**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_gui_contract.py
git add src/igris_pyroki/gui/object_teleop.py src/igris_pyroki/gui/__init__.py \
  tests/test_gui_contract.py
git commit -m "feat(igris): visualize object grasp-lock teleoperation"
```

Expected: all GUI contract tests pass.

---

### Task 4: Public API and DDS-Free CLI

**Files:**
- Modify: `src/igris_pyroki/__init__.py`
- Modify: `src/igris_pyroki/cli.py`
- Modify: `pyproject.toml`
- Modify: `tests/test_public_api.py`
- Modify: `tests/test_gui_contract.py`

**Interfaces:**
- Consumes: all Task 1-3 public classes.
- Produces: lazy package exports and the command `igris-object-teleop-viser`.

- [ ] **Step 1: Write failing public API and CLI-help tests**

Add these names to the public API expectation:

```python
expected = {
    "GraspLockRecord",
    "ObjectCentricBimanualIK",
    "ObjectCentricDiagnostics",
    "ObjectCentricIKResult",
    "ObjectPoseSample",
    "ObjectTeleopFault",
    "ObjectTeleopState",
    "ObjectTrackingError",
    "RigidBimanualGrasp",
}
```

Add a subprocess help test:

```python
code = "from igris_pyroki.cli import object_teleop_viser; object_teleop_viser()"
completed = subprocess.run(
    [sys.executable, "-c", code, "--help"],
    check=False, capture_output=True, text=True, env=environment,
)
assert completed.returncode == 0
assert "--port" in completed.stdout
assert "--no-browser" in completed.stdout
assert "--box-dimensions-m" in completed.stdout
assert "DDS-free" in completed.stdout
```

- [ ] **Step 2: Run API/CLI tests and verify failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_public_api.py tests/test_gui_contract.py -k "public or object_teleop"
```

Expected: new names and CLI function are missing.

- [ ] **Step 3: Implement lazy exports and CLI**

Add `[project.scripts]`:

```toml
igris-object-teleop-viser = "igris_pyroki.cli:object_teleop_viser"
```

The CLI parser accepts:

```python
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--no-browser", action="store_true")
parser.add_argument(
    "--box-dimensions-m", type=float, nargs=3,
    default=(0.30, 0.20, 0.15), metavar=("X", "Y", "Z"),
)
```

Reject non-finite or non-positive dimensions using `parser.error`. Parse
`--help` before importing JAX, Viser, or robot-model modules. Runtime setup is:

```python
ik = WaistAssistedBimanualIK()
q0 = ik.default_configuration()
ik.warmup(q0)
grasp = RigidBimanualGrasp(
    Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
)
controller = ObjectCentricBimanualIK(ik, grasp)
viewer = ObjectCentricIKViewer(
    controller, q0, port=args.port,
    box_dimensions_m=tuple(args.box_dimensions_m),
)
```

The loop sleeps `0.05 s`; object updates are callback-driven. Keyboard interrupt
prints `Object-centric Viser stopped.` and always calls `viewer.close()`.

- [ ] **Step 4: Prove the CLI module has no robot transport dependency**

In the CLI test, patch `builtins.__import__` to fail if a module name starts
with `cyclonedds`, `igris_c_sdk`, or `mujoco`, then invoke `--help`. Also search
the new source files:

```bash
rg -n "cyclonedds|LowCmd|igris_c_sdk|mujoco" \
  src/igris_pyroki/object_pose.py \
  src/igris_pyroki/object_control.py \
  src/igris_pyroki/gui/object_teleop.py
```

Expected: the test passes and the search prints no matches.

- [ ] **Step 5: Run and commit the public entry point**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_public_api.py tests/test_gui_contract.py
git add pyproject.toml src/igris_pyroki/__init__.py src/igris_pyroki/cli.py \
  tests/test_public_api.py tests/test_gui_contract.py
git commit -m "feat(igris): expose object-centric Viser simulation"
```

Expected: API and full GUI contract tests pass.

---

### Task 5: Deterministic Object-Motion Acceptance Profiles

**Files:**
- Create: `tests/test_object_teleop_profiles.py`
- Modify: `CURRENT_PROGRESS.md`

**Interfaces:**
- Consumes: installed public object-centric API and the real waist-assisted solver.
- Produces: repeatable ideal-pose acceptance evidence for translation, rotation, round trip, and atomic rejection.

- [ ] **Step 1: Write parameterized translation and rotation profiles**

Define motions relative to the lock marker pose:

```python
TRANSLATIONS = (
    (0.03, 0.00, 0.00), (-0.03, 0.00, 0.00),
    (0.00, 0.03, 0.00), (0.00, -0.03, 0.00),
    (0.00, 0.00, 0.03), (0.00, 0.00, -0.03),
    (0.03, -0.02, 0.02),
)
ROTATION_VECTORS_RAD = (
    (0.15, 0.00, 0.00), (-0.15, 0.00, 0.00),
    (0.00, 0.15, 0.00), (0.00, -0.15, 0.00),
    (0.00, 0.00, 0.15), (0.00, 0.00, -0.15),
    (0.08, -0.06, 0.10),
)
```

Convert rotation vectors to normalized `wxyz` quaternions in a local test
helper. Start every case from a fresh default configuration and grasp lock.
Assert accepted frames meet the solver's configured position and orientation
limits for left object, right object, and closure diagnostics.

- [ ] **Step 2: Run profiles to expose reachable envelope assumptions**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_object_teleop_profiles.py -k "translation or rotation"
```

Expected: tests initially fail only where the public fixture/helper wiring is absent. If a listed profile is outside the robot's verified reachable envelope, reduce only that individual magnitude and record the measured failing reason in the test comment; do not relax solver thresholds.

- [ ] **Step 3: Add round-trip and atomic-rejection profiles**

The round trip sends a combined reachable pose and then returns to the lock pose
with increasing sequences. Assert the final joint configuration is within
`0.02 rad` maximum absolute error of the capture configuration and object
metrics remain within solver thresholds.

The rejection profile moves the object `1.0 m` forward. Assert:

```python
assert not rejected.success
assert rejected.reasons[0] == "OBJECT_IK_BLOCKED"
assert rejected.state is ObjectTeleopState.LOCKED
np.testing.assert_array_equal(
    rejected.configuration.q_sdk,
    last_accepted.configuration.q_sdk,
)
assert controller.grasp.record.session_id == captured.session_id
```

- [ ] **Step 4: Run the complete focused suite**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_object_pose.py \
  tests/test_object_control.py \
  tests/test_object_teleop_profiles.py \
  tests/test_waist_assist.py \
  tests/test_public_api.py
```

Expected: all focused non-GUI tests pass.

- [ ] **Step 5: Update current progress with an honest validation boundary**

Add a section to `CURRENT_PROGRESS.md` that states:

```text
Implemented: ideal Viser marker pose -> explicit grasp lock -> rigid bimanual
targets -> waist-assisted IK -> reconstructed object/closure diagnostics.

Validated: deterministic ideal-pose translation/rotation and atomic rejection
in kinematic simulation.

Not validated: OpenCV ArUco, camera calibration, sensor latency/noise/dropout,
object contact, gripper force, dynamics, DDS, LowCmd, or real robot execution.
```

- [ ] **Step 6: Commit the acceptance evidence**

```bash
git add tests/test_object_teleop_profiles.py CURRENT_PROGRESS.md
git commit -m "test(igris): qualify ideal object-centric IK profiles"
```

---

### Task 6: Final Regression and Manual Viser Acceptance

**Files:**
- Verify only; modify a file only when a failing test demonstrates a defect in that file.

**Interfaces:**
- Consumes: Tasks 0-5.
- Produces: test output and a running localhost Viser instance for user inspection.

- [ ] **Step 1: Run all solver and object tests**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_object_pose.py \
  tests/test_object_control.py \
  tests/test_object_teleop_profiles.py \
  tests/test_waist_assist.py \
  tests/test_upper_body_solver.py \
  tests/test_realtime_upper_body_solver.py \
  tests/test_workspace.py \
  tests/test_public_api.py
```

Expected: all listed tests pass with exit code zero.

- [ ] **Step 2: Run the complete GUI contract**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_gui_contract.py
```

Expected: all tests pass; localhost socket permission may require approval.

- [ ] **Step 3: Verify packaging and whitespace**

```bash
/home/tjkim/miniforge3/bin/python -m build
git diff --check
git status --short
```

Expected: wheel and source distribution build successfully, no whitespace
errors appear, and `.codex/` remains the only permitted untracked local entry.

- [ ] **Step 4: Start the final simulation**

```bash
/home/tjkim/miniforge3/bin/igris-object-teleop-viser --no-browser --port 8080
```

Open `http://localhost:8080/` and perform this exact sequence:

1. Confirm state `UNLOCKED` and a grey box between the palms.
2. Move and rotate the marker; confirm only the box moves and the ghost does not follow.
3. Press `Capture grasp & lock`; confirm state `LOCKED`, session `1`, and visible grasp frames.
4. Apply small X/Y/Z translations and roll/pitch/yaw rotations; confirm both hands and waist solve atomically.
5. Move the object outside the reachable workspace; confirm red object, `OBJECT_IK_BLOCKED`, explicit reason, and unchanged blue ghost.
6. Press `Unlock`; confirm the system does not continue following the marker.

- [ ] **Step 5: Record final evidence without committing runtime artifacts**

Report the exact test counts, manual sequence outcomes, maximum observed object
and closure residuals, branch name, and final commit IDs. Do not add screenshots,
logs, build products, or `.codex/` unless the user separately requests them.
