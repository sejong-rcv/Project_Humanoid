# Live-Grasp Advisory Hand-Teleop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore direct two-controller ownership in `HAND_TELEOP`, separate grasp readiness from command mode, and display every hard-valid best-effort bimanual IK candidate while treating pose-quality residuals as advisory.

**Architecture:** Keep shared `WaistAssistedBimanualIK` strict so real-robot consumers retain their safety contract. Add opt-in advisory policies only at the live-grasp session, virtual-object fusion, and object-control boundaries; only finite, joint-valid, collision-free complete candidates advance. Preserve atomic two-arm object control and represent readiness as independent diagnostic metadata.

**Tech Stack:** Python 3.13, NumPy, PyRoki/JAX, Viser 0.2.23-compatible API, `unittest`/pytest.

**Spec:** `docs/superpowers/specs/2026-09-02-live-grasp-advisory-hand-teleop-design.md`

## Global Constraints

- Simulation only: do not change DDS, LowCmd, robot activation, trajectory execution, or real-robot safety gates.
- Keep `WaistAssistedBimanualIK.solve()` strict for existing callers.
- Position, orientation, object-tracking, and closure residuals are advisory only in the opt-in live-grasp flow.
- Self-collision, non-finite state, source discontinuity, and hard joint validity remain hard rejects.
- Never accept one arm independently in `OBJECT_TELEOP`.
- In `HAND_TELEOP`, raw targets come only from controller deltas.
- Do not modify or commit the pre-existing untracked `.codex/` directory.

## File Map

- `grasp_approach.py`: geometry-only readiness classification.
- `live_grasp.py`: ownership mode, direct targets, candidate classification, lock policy.
- `vr_object_fusion.py`: opt-in advisory controller-closure fusion.
- `object_control.py`: opt-in advisory object-IK residual handling.
- `gui/live_grasp.py`: ownership, readiness, quality, warning, and hard-reason UI.
- `cli.py`: enable advisory behavior only for the DDS-free live-grasp command.
- `tests/`: deterministic contracts, real PyRoki profiles, GUI, and no-DDS checks.
- `CURRENT_PROGRESS.md`: validation boundary and current behavior.

---

### Task 1: Separate Readiness from Ownership

**Files:**
- Modify: `src/igris_pyroki/grasp_approach.py`
- Modify: `src/igris_pyroki/__init__.py`
- Test: `tests/test_grasp_approach.py`
- Test: `tests/test_public_api.py`

**Interfaces:**
- Consumes: `PalmContactModel.residuals()`.
- Produces: `GraspReadiness(str, Enum)` values `FAR`, `NEAR`, `ALIGNED`.
- Produces: `GraspEligibility.readiness: GraspReadiness`.
- Preserves: strict `GraspEligibility.ready` and `blockers` for legacy callers.

- [ ] **Step 1: Write failing readiness tests**

Add literal geometry cases to `tests/test_grasp_approach.py`:

```python
from igris_pyroki.grasp_approach import GraspReadiness

def test_readiness_is_geometry_only(self) -> None:
    result = self.controller.eligibility(
        self.nominal_wrists,
        IDENTITY,
        ik_success=False,
        sources_valid=False,
        collision_free=False,
        joint_limits_ok=False,
    )
    self.assertIs(result.readiness, GraspReadiness.ALIGNED)
    self.assertFalse(result.ready)
```

Add separate hand-derived fixtures at 30 mm and 80 mm position residual and
assert `NEAR` and `FAR`. Add `GraspReadiness` to the expected lazy public
exports in `tests/test_public_api.py`.

- [ ] **Step 2: Verify RED**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_grasp_approach.py tests/test_public_api.py
```

Expected: FAIL because the enum and result field do not exist.

- [ ] **Step 3: Implement readiness metadata**

Add:

```python
class GraspReadiness(str, Enum):
    FAR = "FAR"
    NEAR = "NEAR"
    ALIGNED = "ALIGNED"
```

Use exploratory defaults `ready_position_error_m=0.05` and
`ready_orientation_error_rad=math.radians(45.0)`. Derive readiness only from
solved-FK palm geometry:

```python
positions_near = all(r.position_m <= position_limit for r in residual_pair)
orientations_aligned = all(r.orientation_rad <= orientation_limit for r in residual_pair)
readiness = (
    GraspReadiness.ALIGNED
    if positions_near and orientations_aligned
    else GraspReadiness.NEAR
    if positions_near
    else GraspReadiness.FAR
)
```

System validity continues to affect legacy `ready`, never `readiness`.

- [ ] **Step 4: Verify GREEN and commit**

Run Step 2, then:

```bash
git add src/igris_pyroki/grasp_approach.py src/igris_pyroki/__init__.py tests/test_grasp_approach.py tests/test_public_api.py
git commit -m "refactor(igris): separate grasp readiness from ownership"
```

---

### Task 2: Restore Direct Best-Effort Hand Control and Explicit Lock

**Files:**
- Modify: `src/igris_pyroki/live_grasp.py`
- Test: `tests/test_live_grasp.py`

**Interfaces:**
- Consumes: unchanged strict `WaistAssistIKResult`.
- Produces: `LiveGraspMode` with only `HAND_TELEOP`, `OBJECT_TELEOP`, `FAULT_LOCKED`.
- Produces: `LiveGraspResult.candidate_valid: bool`, `quality_ok: bool`.
- Produces: `LiveGraspDiagnostics.grasp_readiness`, `warnings`, `hard_reasons`.
- Produces: `LiveGraspTeleopSession.can_lock: bool`.

- [ ] **Step 1: Extend the deterministic test IK**

Record every seed and target. Allow the next response to return a finite
candidate with configurable `success`, `collision_free`, and `reasons`. Keep
the fixture's FK map tied to each candidate configuration so tests exercise
real session state changes rather than mocks.

- [ ] **Step 2: Write failing ownership and advisory tests**

```python
def test_hand_mode_uses_unmodified_controller_targets(self) -> None:
    moved = make_input(
        self.nominal,
        2,
        left_delta=(0.025, 0.010, 0.0),
        right_delta=(-0.015, 0.0, 0.020),
    )
    result = self.session.update(moved)
    self.assertIs(result.mode, LiveGraspMode.HAND_TELEOP)
    np.testing.assert_allclose(self.ik.last_targets.left.position, result.raw_wrist_targets.left.position)
    np.testing.assert_allclose(self.ik.last_targets.right.position, result.raw_wrist_targets.right.position)
    np.testing.assert_array_equal(result.assisted_wrist_targets.left.position, result.raw_wrist_targets.left.position)

def test_residual_only_candidate_advances_and_becomes_next_seed(self) -> None:
    self.ik.next_reasons = ("hand_position_residual", "hand_orientation_residual")
    result = self.session.update(make_input(self.nominal, 2, left_delta=(0.20, 0, 0)))
    self.assertTrue(result.candidate_valid)
    self.assertFalse(result.quality_ok)
    self.assertEqual(result.diagnostics.hard_reasons, ())
    self.assertEqual(result.diagnostics.warnings, self.ik.next_reasons)
    np.testing.assert_array_equal(result.q_sdk, self.ik.last_candidate.q_sdk)
    self.session.update(make_input(self.nominal, 3, left_delta=(0.21, 0, 0)))
    np.testing.assert_array_equal(self.ik.seeds[-1].q_sdk, result.q_sdk)
```

Also assert `GRASP_READY` is absent from `LiveGraspMode.__members__`.

- [ ] **Step 3: Write failing lock tests**

For `FAR`, `NEAR`, and `ALIGNED`, assert mode remains `HAND_TELEOP`,
`session.can_lock` is true for a hard-valid candidate, and `lock()` captures
the current FK-derived object-to-hand transforms. Add a self-collision response
and assert `can_lock=False` plus `LiveGraspFault("candidate_hard_rejected")`.

- [ ] **Step 4: Verify RED**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_live_grasp.py
```

Expected: FAIL on the old assist blend, missing fields, retained candidate,
old mode member, and old readiness gate.

- [ ] **Step 5: Implement live-only candidate classification**

Do not modify the shared solver. In `live_grasp.py`:

```python
_ADVISORY_IK_REASONS = {
    "hand_position_residual",
    "hand_orientation_residual",
}

def _classify_ik_reasons(reasons):
    warnings = tuple(r for r in reasons if r in _ADVISORY_IK_REASONS)
    hard = tuple(r for r in reasons if r not in _ADVISORY_IK_REASONS)
    return warnings, hard
```

In `_update_hand()`, solve the raw wrists with `palm_facing_weight=0.0`.
Set `assisted_wrist_targets=raw_wrists` only for compatibility. A candidate is
valid when `attempt.collision_free and not hard_reasons`; advance both the
accepted configuration and next seed even if advisory warnings exist. Mode
always remains `HAND_TELEOP` until explicit lock.

- [ ] **Step 6: Implement explicit lock gating**

```python
@property
def can_lock(self) -> bool:
    return (
        self.mode is LiveGraspMode.HAND_TELEOP
        and self._last_result is not None
        and self._last_result.candidate_valid
    )
```

`lock()` rejects fault, non-hand mode, or a hard-rejected current candidate.
It does not inspect readiness. Preserve atomic dual capture and zero-jump
handoff.

- [ ] **Step 7: Add and pass hard-rejection coverage**

Return `self_collision` with `collision_free=False`; assert the prior complete
configuration is retained and `hard_reasons == ("self_collision",)`.

- [ ] **Step 8: Verify GREEN and commit**

Run Step 4, then:

```bash
git add src/igris_pyroki/live_grasp.py tests/test_live_grasp.py
git commit -m "feat(igris): restore advisory hand teleop ownership"
```

---

### Task 3: Add Opt-In Advisory Object Teleoperation

**Files:**
- Modify: `src/igris_pyroki/vr_object_fusion.py`
- Modify: `src/igris_pyroki/object_control.py`
- Modify: `src/igris_pyroki/live_grasp.py`
- Test: `tests/test_vr_object_fusion.py`
- Test: `tests/test_object_control.py`
- Test: `tests/test_live_grasp.py`

**Interfaces:**
- Produces: `VirtualObjectFusion(..., advisory_closure: bool = False)`.
- Produces: `VirtualObjectFusionResult.warnings: tuple[str, ...]`.
- Produces: `ObjectCentricBimanualIK(..., advisory_residuals: bool = False)`.
- Produces: `ObjectCentricIKResult.warnings: tuple[str, ...]`.
- Default constructors preserve current strict behavior.

- [ ] **Step 1: Write failing fusion policy tests**

Keep the existing strict blocked-disagreement test unchanged. Add:

```python
def test_advisory_closure_fuses_average_and_warns(self) -> None:
    fusion = VirtualObjectFusion(advisory_closure=True)
    fusion.capture(vr_sample(self.chest, self.left, self.right, 1))
    result = fusion.fuse(vr_sample(
        self.chest,
        self.left.translated([0.08, 0.0, 0.0]),
        self.right.translated([-0.08, 0.0, 0.0]),
        2,
    ))
    self.assertTrue(result.success)
    self.assertEqual(result.reasons, ())
    self.assertEqual(result.warnings, ("operator_closure_position",))
    self.assertEqual(result.motion_scale, 1.0)
```

- [ ] **Step 2: Write failing object-controller policy tests**

Keep strict-default tests unchanged. Construct an advisory controller whose
solver returns only hand residuals and whose object errors exceed threshold:

```python
controller = ObjectCentricBimanualIK(ik, grasp, advisory_residuals=True)
result = controller.solve(sample)
self.assertTrue(result.success)
self.assertEqual(result.reasons, ())
self.assertIn("hand_position_residual", result.warnings)
self.assertIn("object_tracking_residual", result.warnings)
np.testing.assert_array_equal(result.configuration.q_sdk, result.candidate_configuration.q_sdk)
```

Add a self-collision test that retains the prior atomic configuration and
returns hard reasons `("OBJECT_IK_BLOCKED", "self_collision")`.

- [ ] **Step 3: Verify RED**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_vr_object_fusion.py tests/test_object_control.py
```

Expected: FAIL on unknown opt-in arguments and missing warning fields.

- [ ] **Step 4: Implement advisory fusion**

With the default false, preserve retained strict behavior. With true, closure
threshold names become warnings, the mean left/right object estimate advances,
and `motion_scale=1.0`. Invalid sample, session change, sequence regression,
and degenerate controller geometry remain hard.

- [ ] **Step 5: Implement advisory atomic object IK**

Partition these warnings only:

```python
_ADVISORY_OBJECT_REASONS = {
    "hand_position_residual",
    "hand_orientation_residual",
    "object_tracking_residual",
    "bimanual_closure_residual",
}
```

In opt-in mode, accept and seed the entire candidate only when all reasons are
advisory and `collision_free` is true. Never partially accept an arm. Preserve
strict default results for `object_teleop_viser()` and other callers.

- [ ] **Step 6: Wire and verify live-session composition**

The live session uses an advisory object controller and requires an advisory
fusion instance. Merge fusion and object-controller warnings into live
diagnostics; propagate only source/collision/numerical failures as hard.

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_vr_object_fusion.py tests/test_object_control.py tests/test_live_grasp.py
```

Expected: all selected tests PASS, including unchanged strict-default tests.

- [ ] **Step 7: Commit**

```bash
git add src/igris_pyroki/vr_object_fusion.py src/igris_pyroki/object_control.py src/igris_pyroki/live_grasp.py tests/test_vr_object_fusion.py tests/test_object_control.py tests/test_live_grasp.py
git commit -m "feat(igris): accept advisory object teleop residuals"
```

---

### Task 4: Expose the New Contract in Viser

**Files:**
- Modify: `src/igris_pyroki/gui/live_grasp.py`
- Modify: `src/igris_pyroki/cli.py`
- Test: `tests/test_gui_contract.py`

**Interfaces:**
- Consumes: live result fields and `session.can_lock`.
- Produces: `Control owner`, `Candidate`, `IK quality`, `Grasp readiness`,
  `Warnings`, and `Hard reasons` fields.
- Preserves: `/igris` scene hierarchy and DDS-free CLI behavior.

- [ ] **Step 1: Write the failing GUI contract**

```python
self.assertEqual(viewer.mode.value, "HAND_TELEOP")
self.assertEqual(viewer.control_owner.value, "left+right controllers")
self.assertIn(viewer.candidate.value, {"VALID", "HARD_REJECTED"})
self.assertIn(viewer.ik_quality.value, {"OK", "ADVISORY"})
self.assertIn(viewer.grasp_readiness.value, {"FAR", "NEAR", "ALIGNED"})
self.assertEqual(viewer.hard_reasons.value, "none")
self.assertEqual(viewer.grasp_lock_button.disabled, not viewer.session.can_lock)
```

Move both controls, call `update_once()`, and assert a guide toggle never
rewrites their poses. Assert the editable `Enable grasp assist` control is gone.

- [ ] **Step 2: Verify RED with localhost socket permission**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_gui_contract.py -k live_grasp_viewer
```

- [ ] **Step 3: Implement display-only guidance and diagnostics**

Replace the assist checkbox with `Show grasp guides`; it changes only grasp
site visibility. Map mode to owner (`left+right controllers`, `fused object`,
`none`). Use `session.can_lock`, not readiness, for the lock button. Never
assign controller poses from periodic redraw logic.

- [ ] **Step 4: Opt in only the live CLI**

Construct `VirtualObjectFusion(advisory_closure=True)` in
`live_grasp_viser()`. Do not change `object_teleop_viser()` or real-robot entry
points.

- [ ] **Step 5: Verify GREEN and commit**

Run the focused test and full `tests/test_gui_contract.py`, then:

```bash
git add src/igris_pyroki/gui/live_grasp.py src/igris_pyroki/cli.py tests/test_gui_contract.py
git commit -m "feat(igris): show advisory live grasp ownership in Viser"
```

---

### Task 5: Qualify Real PyRoki Simulation Profiles

**Files:**
- Modify: `tests/test_live_grasp_profiles.py`
- Modify: `CURRENT_PROGRESS.md`

**Interfaces:**
- Consumes: all prior interfaces.
- Produces: real-solver evidence for direct hand control, advisory
  approximation, explicit lock, and atomic object motion.

- [ ] **Step 1: Replace obsolete mode expectations**

Pre-lock results remain `HAND_TELEOP`; assert readiness separately. Remove all
expectations that readiness is required by `session.lock()`.

- [ ] **Step 2: Add a reachable controller sweep**

Use literal `±0.02 m` controller deltas on X/Y/Z. For every frame assert mode
is `HAND_TELEOP`, configuration is finite, and any pose residual appears in
warnings rather than hard reasons.

- [ ] **Step 3: Add advisory and hard profiles**

Use one large collision-free target that exceeds pose quality and assert the
candidate advances. Use deterministic unit coverage for self-collision if no
real-solver profile produces it reliably; do not fabricate collision evidence.

- [ ] **Step 4: Run the complete changed-scope suite**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_grasp_approach.py tests/test_public_api.py tests/test_live_grasp.py tests/test_vr_object_fusion.py tests/test_object_control.py tests/test_live_grasp_profiles.py tests/test_gui_contract.py
```

Expected: all selected tests and subtests PASS. Record exact counts; do not
call the entire repository green.

- [ ] **Step 5: Perform manual Viser acceptance**

Run:

```bash
/home/tjkim/miniforge3/bin/igris-live-grasp-viser --no-browser --port 8081
```

Verify independently moving each controller, crossing readiness bands without
snap/freeze, advisory warnings without hard rejection, non-nominal explicit
lock, and atomic object translation/rotation. Record all displayed status
fields. Do not claim physical grasp or hardware safety.

- [ ] **Step 6: Update progress and verify scope**

Document the three modes, advisory readiness, strict shared solver versus
simulation opt-in policy, explicit lock, self-collision hard gate, and absence
of hardware/DDS validation. Run:

```bash
git diff --check
git status --short
```

Expected: only planned tracked files plus the pre-existing untracked `.codex/`.

- [ ] **Step 7: Commit**

```bash
git add tests/test_live_grasp_profiles.py CURRENT_PROGRESS.md
git commit -m "test(igris): qualify advisory live grasp simulation"
```

## Final Verification

- [ ] Run Task 5's complete changed-scope suite and report exact counts.
- [ ] Run `git diff --check` and confirm exit code 0.
- [ ] Confirm no unexpected tracked changes.
- [ ] Confirm Viser at the port it reports, not merely the requested port.
- [ ] Confirm no application error in the browser console; report upstream warnings separately.
- [ ] Confirm `igris-live-grasp-viser` creates no DDS participant or LowCmd writer.
- [ ] Do not push, merge, or modify PR #1 without explicit user instruction.
