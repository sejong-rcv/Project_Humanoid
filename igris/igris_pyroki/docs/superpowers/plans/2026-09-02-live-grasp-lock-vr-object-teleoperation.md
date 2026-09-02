# Live Grasp-Lock VR Object Teleoperation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a DDS-free Viser workflow that approaches a measured box with independently controlled palms, permits a zero-jump grasp lock only when contact geometry is valid, then interprets both VR controllers as one rigid desired object for atomic waist-assisted bimanual IK.

**Architecture:** Focused geometry and fusion modules remain independent of Viser and robot transport. A `LiveGraspTeleopSession` owns hand/object control modes and composes the existing `WaistAssistedBimanualIK` and `ObjectCentricBimanualIK`; a separate Viser adapter supplies ideal controller/object samples and renders every relevant frame and blocker.

**Tech Stack:** Python 3.13, NumPy, PyRoki/JAX, Viser, `unittest` through pytest, existing immutable `Pose`/`RobotConfiguration` values.

**Spec:** `docs/superpowers/specs/2026-09-02-live-grasp-lock-vr-object-teleoperation-design.md`

## Global Constraints

- This delivery is DDS-free Viser kinematic simulation only.
- The measured robot-side object pose and the VR-derived desired object pose remain distinct.
- Lock and unlock must each have a numerically zero first-step command jump.
- Grasp readiness is evaluated from solved FK palm-contact frames, never raw controller targets.
- Lock captures actual solved FK grasp transforms; nominal box grasp sites are eligibility references only.
- Locked updates generate both hands from one fused object sample and accept or reject them atomically.
- A blocked or faulted update retains the complete last-success robot configuration and desired-object pose.
- No automatic grasp, recovery, recapture, or one-controller fallback is permitted.
- The viewer and CLI must not import or construct CycloneDDS, LowCmd, MIT streaming, MuJoCo actuator, OpenVR, or OpenCV objects.
- Default box dimensions remain exactly `(0.30, 0.20, 0.15)` metres in object `X/Y/Z`.
- Default grasp-assist distances are `0.10 m` outer and `0.03 m` inner; ready limits are `0.01 m` and `10 deg` per palm.
- Default operator-closure warning/block limits are `0.015/0.030 m` and `8/15 deg`.
- Preserve the existing object-centric residual thresholds; do not relax them to make profiles pass.

## File Structure

- `src/igris_pyroki/palm_contact.py`: wrist/palm/grasp-site geometry and residual values.
- `src/igris_pyroki/grasp_approach.py`: smooth pre-lock target blending and grasp eligibility.
- `src/igris_pyroki/vr_object_fusion.py`: timestamped VR samples, chest-relative virtual-object capture, two-controller fusion, and closure gates.
- `src/igris_pyroki/live_grasp.py`: hand/object ownership state machine, zero-jump transitions, and existing IK orchestration.
- `src/igris_pyroki/gui/live_grasp.py`: Viser-only ideal input adapter and visualization.
- `tests/test_palm_contact.py`: exact contact-frame and residual tests.
- `tests/test_grasp_approach.py`: blend/readiness tests.
- `tests/test_vr_object_fusion.py`: rigid-controller fusion and rejection tests.
- `tests/test_live_grasp.py`: state transition and atomicity tests with spies plus real-solver continuity tests.
- `tests/test_live_grasp_profiles.py`: real-solver ideal translation/rotation campaign.
- Existing `src/igris_pyroki/cli.py`, `src/igris_pyroki/__init__.py`, `src/igris_pyroki/gui/__init__.py`, `pyproject.toml`, `tests/test_gui_contract.py`, and `tests/test_public_api.py`: public entry point and lazy-export integration.

---

### Task 1: Palm Contact and Box Grasp Geometry

**Files:**
- Create: `src/igris_pyroki/palm_contact.py`
- Create: `tests/test_palm_contact.py`

**Interfaces:**
- Consumes: `Pose`, `HandPoses`, `compose_pose()`, `inverse_pose()`, `quaternion_angle()`.
- Produces: `PalmContactConfig`, `PalmResidual`, `PalmContactModel.palms_from_wrists()`, `wrists_from_palms()`, `grasp_palms()`, and `residuals()`.

- [ ] **Step 1: Write failing immutable geometry tests**

```python
from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.palm_contact import PalmContactConfig, PalmContactModel


IDENTITY = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])


class PalmContactModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PalmContactConfig.for_box((0.30, 0.20, 0.15))
        self.model = PalmContactModel(self.config)

    def test_wrist_palm_round_trip_is_exact(self) -> None:
        wrists = HandPoses(
            Pose([0.30, 0.24, 0.40], IDENTITY.wxyz),
            Pose([0.30, -0.24, 0.40], IDENTITY.wxyz),
        )
        palms = self.model.palms_from_wrists(wrists)
        returned = self.model.wrists_from_palms(palms)
        np.testing.assert_allclose(returned.left.position, wrists.left.position)
        np.testing.assert_allclose(returned.right.position, wrists.right.position)
        self.assertAlmostEqual(abs(returned.left.wxyz @ wrists.left.wxyz), 1.0)
        self.assertAlmostEqual(abs(returned.right.wxyz @ wrists.right.wxyz), 1.0)

    def test_default_grasp_sites_are_on_lateral_box_faces(self) -> None:
        palms = self.model.grasp_palms(IDENTITY)
        self.assertAlmostEqual(palms.left.position[1], 0.10)
        self.assertAlmostEqual(palms.right.position[1], -0.10)
        residuals = self.model.residuals(palms, IDENTITY)
        self.assertEqual(residuals.left.position_m, 0.0)
        self.assertEqual(residuals.right.position_m, 0.0)
        self.assertLess(residuals.left.orientation_rad, 1e-12)
        self.assertLess(residuals.right.orientation_rad, 1e-12)

    def test_residual_uses_palm_contact_not_wrist_origin(self) -> None:
        nominal = self.model.grasp_palms(IDENTITY)
        displaced = HandPoses(
            nominal.left.translated([0.012, 0.0, 0.0]),
            nominal.right.translated([0.0, 0.0, -0.008]),
        )
        residuals = self.model.residuals(displaced, IDENTITY)
        self.assertAlmostEqual(residuals.left.position_m, 0.012)
        self.assertAlmostEqual(residuals.right.position_m, 0.008)
        self.assertLess(residuals.max_orientation_rad, math.radians(1e-6))
```

- [ ] **Step 2: Run the tests and confirm the missing module failure**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_palm_contact.py
```

Expected: collection fails with `ModuleNotFoundError: igris_pyroki.palm_contact`.

- [ ] **Step 3: Implement validated geometry values and transforms**

Create these exact public values in `palm_contact.py`:

```python
@dataclass(frozen=True)
class PalmContactConfig:
    wrist_palms: HandPoses
    object_grasp_sites: HandPoses

    @classmethod
    def for_box(
        cls,
        dimensions_m: Sequence[float],
        *,
        wrist_palms: HandPoses | None = None,
    ) -> "PalmContactConfig":
        dimensions = np.asarray(dimensions_m, dtype=np.float64)
        if dimensions.shape != (3,) or not np.isfinite(dimensions).all():
            raise ValueError("dimensions_m must contain three finite values")
        if np.any(dimensions <= 0.0):
            raise ValueError("dimensions_m values must be positive")
        identity = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        contacts = wrist_palms or HandPoses(identity, identity)
        half_y = float(dimensions[1] / 2.0)
        half_angle = math.pi / 4.0
        grasp_sites = HandPoses(
            Pose(
                [0.0, half_y, 0.0],
                [math.cos(half_angle), 0.0, 0.0, -math.sin(half_angle)],
            ),
            Pose(
                [0.0, -half_y, 0.0],
                [math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)],
            ),
        )
        return cls(contacts, grasp_sites)


@dataclass(frozen=True)
class PalmResidual:
    position_m: float
    orientation_rad: float


@dataclass(frozen=True)
class BimanualPalmResiduals:
    left: PalmResidual
    right: PalmResidual

    @property
    def max_position_m(self) -> float:
        return max(self.left.position_m, self.right.position_m)

    @property
    def max_orientation_rad(self) -> float:
        return max(self.left.orientation_rad, self.right.orientation_rad)


class PalmContactModel:
    def palms_from_wrists(self, wrists: HandPoses) -> HandPoses:
        return HandPoses(
            compose_pose(wrists.left, self.config.wrist_palms.left),
            compose_pose(wrists.right, self.config.wrist_palms.right),
        )

    def wrists_from_palms(self, palms: HandPoses) -> HandPoses:
        return HandPoses(
            compose_pose(palms.left, inverse_pose(self.config.wrist_palms.left)),
            compose_pose(palms.right, inverse_pose(self.config.wrist_palms.right)),
        )

    def grasp_palms(self, world_object: Pose) -> HandPoses:
        return HandPoses(
            compose_pose(world_object, self.config.object_grasp_sites.left),
            compose_pose(world_object, self.config.object_grasp_sites.right),
        )
```

`for_box()` must validate three positive finite dimensions, place sites at
`Y=+dimension_y/2` and `Y=-dimension_y/2`, and choose orientations whose local
`+X` palm normals face toward the box centre. Default wrist-to-palm transforms
are identity until measured offsets are supplied; the configuration boundary
makes that limitation explicit.

- [ ] **Step 4: Run geometry tests**

Run the Task 1 command. Expected: all tests pass.

- [ ] **Step 5: Commit the contact model**

```bash
git add src/igris_pyroki/palm_contact.py tests/test_palm_contact.py
git commit -m "feat(igris): model box palm contact frames"
```

---

### Task 2: Smooth Approach Assistance and Grasp Eligibility

**Files:**
- Create: `src/igris_pyroki/grasp_approach.py`
- Create: `tests/test_grasp_approach.py`

**Interfaces:**
- Consumes: `PalmContactModel`, `BimanualPalmResiduals`, raw palm targets, solved FK wrists, and gate booleans.
- Produces: `GraspApproachConfig`, `GraspApproachResult`, `GraspEligibility`, `GraspApproachController.assist()`, and `eligibility()`.

- [ ] **Step 1: Write failing blend and solved-FK gate tests**

```python
class GraspApproachControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.object_pose = Pose([0.40, 0.0, 0.30], [1.0, 0.0, 0.0, 0.0])
        self.contact = PalmContactModel(PalmContactConfig.for_box((0.30, 0.20, 0.15)))
        self.controller = GraspApproachController(self.contact)
        self.nominal = self.contact.grasp_palms(self.object_pose)

    def test_assist_is_zero_outside_outer_radius_and_one_inside_inner(self) -> None:
        far = HandPoses(
            self.nominal.left.translated([0.11, 0.0, 0.0]),
            self.nominal.right.translated([0.11, 0.0, 0.0]),
        )
        near = HandPoses(
            self.nominal.left.translated([0.01, 0.0, 0.0]),
            self.nominal.right.translated([0.01, 0.0, 0.0]),
        )
        self.assertEqual(self.controller.assist(far, self.object_pose).weights, (0.0, 0.0))
        assisted = self.controller.assist(near, self.object_pose)
        self.assertEqual(assisted.weights, (1.0, 1.0))
        np.testing.assert_allclose(assisted.palms.left.position, self.nominal.left.position)

    def test_midrange_weight_is_continuous_and_monotonic(self) -> None:
        weights = []
        for distance in (0.099, 0.080, 0.060, 0.040, 0.031):
            raw = HandPoses(
                self.nominal.left.translated([distance, 0.0, 0.0]),
                self.nominal.right.translated([distance, 0.0, 0.0]),
            )
            weights.append(self.controller.assist(raw, self.object_pose).weights[0])
        self.assertEqual(weights, sorted(weights))
        self.assertTrue(all(0.0 < value < 1.0 for value in weights))

    def test_readiness_uses_solved_fk_and_reports_only_failing_gates(self) -> None:
        solved_wrists = self.contact.wrists_from_palms(self.nominal)
        ready = self.controller.eligibility(
            solved_wrists,
            self.object_pose,
            ik_success=True,
            sources_valid=True,
            collision_free=True,
            joint_limits_ok=True,
        )
        self.assertTrue(ready.ready)
        self.assertEqual(ready.blockers, ())
        displaced = HandPoses(
            solved_wrists.left.translated([0.02, 0.0, 0.0]),
            solved_wrists.right,
        )
        blocked = self.controller.eligibility(
            displaced,
            self.object_pose,
            ik_success=True,
            sources_valid=True,
            collision_free=True,
            joint_limits_ok=True,
        )
        self.assertEqual(blocked.blockers, ("left_grasp_position",))
```

- [ ] **Step 2: Verify the module is missing**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_grasp_approach.py
```

Expected: collection fails on `igris_pyroki.grasp_approach`.

- [ ] **Step 3: Implement the smoothstep approach controller**

Use these public signatures:

```python
@dataclass(frozen=True)
class GraspApproachConfig:
    assist_outer_distance_m: float = 0.10
    assist_inner_distance_m: float = 0.03
    ready_position_error_m: float = 0.01
    ready_orientation_error_rad: float = math.radians(10.0)


@dataclass(frozen=True)
class GraspApproachResult:
    palms: HandPoses
    weights: tuple[float, float]


@dataclass(frozen=True)
class GraspEligibility:
    ready: bool
    blockers: tuple[str, ...]
    residuals: BimanualPalmResiduals


def _assist_weight(distance_m: float, inner_m: float, outer_m: float) -> float:
    normalized = np.clip((outer_m - distance_m) / (outer_m - inner_m), 0.0, 1.0)
    return float(normalized * normalized * (3.0 - 2.0 * normalized))
```

`assist()` interpolates position and uses `slerp_wxyz()` for orientation. Set
orientation weight to zero when translation weight is zero. `eligibility()`
converts solved wrists to palms, compares them with the nominal grasp sites,
and appends blockers in deterministic left/right/source/IK/collision/limit order.

- [ ] **Step 4: Run Task 1 and Task 2 tests together**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_palm_contact.py tests/test_grasp_approach.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit approach assistance**

```bash
git add src/igris_pyroki/grasp_approach.py tests/test_grasp_approach.py
git commit -m "feat(igris): gate grasp lock on palm alignment"
```

---

### Task 3: Chest-Relative Two-Controller Virtual Object Fusion

**Files:**
- Create: `src/igris_pyroki/vr_object_fusion.py`
- Create: `tests/test_vr_object_fusion.py`

**Interfaces:**
- Consumes: timestamped `UpperBodyPoses` where torso is the chest and left/right are VR controllers.
- Produces: `VrControllerSample`, `VirtualObjectFusionConfig`, `VirtualObjectLock`, `VirtualObjectFusionResult`, and `VirtualObjectFusion.capture()/fuse()/unlock()`.

- [ ] **Step 1: Write failing rigid motion, chest cancellation, and disagreement tests**

```python
def vr_sample(chest: Pose, left: Pose, right: Pose, sequence: int) -> VrControllerSample:
    timestamp = 10.0 + sequence * 0.01
    return VrControllerSample(
        poses=UpperBodyPoses(chest, left, right),
        source_timestamp_s=timestamp,
        received_at_s=timestamp + 0.001,
        sequence=sequence,
        valid=True,
        session_id="viser-vr-1",
    )


class VirtualObjectFusionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fusion = VirtualObjectFusion()
        self.chest = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        self.left = Pose([0.40, 0.20, 0.20], [1.0, 0.0, 0.0, 0.0])
        self.right = Pose([0.40, -0.20, 0.20], [1.0, 0.0, 0.0, 0.0])
        self.lock = self.fusion.capture(vr_sample(self.chest, self.left, self.right, 1))

    def test_equal_controller_translation_produces_same_virtual_object_delta(self) -> None:
        delta = np.asarray([0.03, -0.02, 0.01])
        result = self.fusion.fuse(vr_sample(
            self.chest,
            self.left.translated(delta),
            self.right.translated(delta),
            2,
        ))
        self.assertTrue(result.success, result.reasons)
        np.testing.assert_allclose(result.delta.position, delta, atol=1e-9)
        self.assertLess(result.closure.position_m, 1e-9)

    def test_common_chest_and_controller_motion_cancels(self) -> None:
        common = np.asarray([0.5, -0.3, 0.2])
        result = self.fusion.fuse(vr_sample(
            self.chest.translated(common),
            self.left.translated(common),
            self.right.translated(common),
            2,
        ))
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.delta.position, np.zeros(3), atol=1e-9)

    def test_blocked_disagreement_retains_last_accepted_delta(self) -> None:
        accepted = self.fusion.fuse(vr_sample(
            self.chest,
            self.left.translated([0.01, 0.0, 0.0]),
            self.right.translated([0.01, 0.0, 0.0]),
            2,
        ))
        rejected = self.fusion.fuse(vr_sample(
            self.chest,
            self.left.translated([0.08, 0.0, 0.0]),
            self.right.translated([-0.08, 0.0, 0.0]),
            3,
        ))
        self.assertFalse(rejected.success)
        self.assertIn("operator_closure_position", rejected.reasons)
        np.testing.assert_array_equal(rejected.delta.position, accepted.delta.position)
```

- [ ] **Step 2: Verify the missing fusion module failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_vr_object_fusion.py
```

Expected: collection fails on `igris_pyroki.vr_object_fusion`.

- [ ] **Step 3: Implement samples, capture records, and fusion results**

Use these signatures and defaults:

```python
@dataclass(frozen=True)
class VrControllerSample:
    poses: UpperBodyPoses
    source_timestamp_s: float
    received_at_s: float
    sequence: int
    valid: bool
    session_id: str


@dataclass(frozen=True)
class VirtualObjectFusionConfig:
    warning_position_m: float = 0.015
    block_position_m: float = 0.030
    warning_orientation_rad: float = math.radians(8.0)
    block_orientation_rad: float = math.radians(15.0)


@dataclass(frozen=True)
class OperatorClosureError:
    position_m: float
    orientation_rad: float


@dataclass(frozen=True)
class VirtualObjectLock:
    session_id: int
    source_session_id: str
    source_sequence: int
    chest_virtual_object: Pose
    virtual_object_controllers: HandPoses


@dataclass(frozen=True)
class VirtualObjectFusionResult:
    pose: Pose
    delta: Pose
    success: bool
    reasons: tuple[str, ...]
    motion_scale: float
    closure: OperatorClosureError
```

`capture()` converts controllers to chest-relative poses, constructs a
right-handed pair frame from midpoint, controller baseline, and average local
`+X` palm normals, then records object-to-controller transforms. `fuse()`
reconstructs left/right virtual objects, uses a hemisphere-safe quaternion
average, computes closure, applies the warning-to-block smooth motion scale,
and retains the last accepted pose/delta when blocked. Reject non-finite,
out-of-order, changed-session, or degenerate samples by explicit reason. The
class must never fall back to one controller.

- [ ] **Step 4: Add exact rotation and ordering cases**

Extend the test file with executable cases using this helper:

```python
def yaw_pose(value: Pose, angle: float) -> Pose:
    rotation = Pose(
        [0.0, 0.0, 0.0],
        [math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)],
    )
    return compose_pose(rotation, value)


def test_equal_controller_yaw_produces_yaw_object_delta(self):
    angle = 0.10
    result = self.fusion.fuse(vr_sample(
        self.chest, yaw_pose(self.left, angle), yaw_pose(self.right, angle), 2
    ))
    self.assertTrue(result.success, result.reasons)
    self.assertAlmostEqual(quaternion_angle(
        result.delta.wxyz,
        np.asarray([math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)]),
    ), 0.0, places=7)


def test_warning_disagreement_reduces_motion_scale_without_blocking(self):
    result = self.fusion.fuse(vr_sample(
        self.chest,
        self.left.translated([0.010, 0.0, 0.0]),
        self.right.translated([-0.010, 0.0, 0.0]),
        2,
    ))
    self.assertTrue(result.success, result.reasons)
    self.assertGreater(result.motion_scale, 0.0)
    self.assertLess(result.motion_scale, 1.0)


def test_changed_source_session_faults(self):
    value = vr_sample(self.chest, self.left, self.right, 2)
    changed = dataclasses.replace(value, session_id="viser-vr-2")
    result = self.fusion.fuse(changed)
    self.assertFalse(result.success)
    self.assertEqual(result.reasons, ("vr_session_changed",))


def test_out_of_order_sequence_faults(self):
    result = self.fusion.fuse(vr_sample(self.chest, self.left, self.right, 1))
    self.assertFalse(result.success)
    self.assertEqual(result.reasons, ("vr_sequence_not_progressing",))


def test_degenerate_controller_baseline_is_rejected_at_capture(self):
    fusion = VirtualObjectFusion()
    with self.assertRaisesRegex(ValueError, "degenerate_controller_baseline"):
        fusion.capture(vr_sample(self.chest, self.left, self.left, 1))
```

Each test must assert the exact reason and retained delta, not only `success`.

- [ ] **Step 5: Run fusion tests and commit**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_vr_object_fusion.py
git add src/igris_pyroki/vr_object_fusion.py tests/test_vr_object_fusion.py
git commit -m "feat(igris): fuse locked VR controllers as one object"
```

---

### Task 4: Live Hand-to-Object Teleoperation State Machine

**Files:**
- Create: `src/igris_pyroki/live_grasp.py`
- Create: `tests/test_live_grasp.py`

**Interfaces:**
- Consumes: `WaistAssistedBimanualIK`, `ObjectCentricBimanualIK`, `PalmContactModel`, `GraspApproachController`, `VirtualObjectFusion`, `VrControllerSample`, `ObjectPoseSample`.
- Produces: `LiveGraspMode`, `LiveGraspInput`, `LiveGraspDiagnostics`, `LiveGraspResult`, and `LiveGraspTeleopSession.update()/lock()/unlock()/reset_fault()`.

- [ ] **Step 1: Write state and zero-jump tests with deterministic IK spies**

```python
class LiveGraspSessionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ik = SpyWaistIK()
        self.contact = PalmContactModel(PalmContactConfig.for_box((0.30, 0.20, 0.15)))
        self.approach = GraspApproachController(self.contact)
        self.fusion = VirtualObjectFusion()
        self.session = LiveGraspTeleopSession(
            self.ik, self.contact, self.approach, self.fusion
        )
        self.q0 = self.ik.default_configuration()
        self.initial = make_ready_input(sequence=1)
        self.session.initialize(self.initial, self.q0)

    def test_lock_is_rejected_before_grasp_ready(self) -> None:
        blocked = self.session.update(make_far_input(sequence=2))
        self.assertIs(blocked.mode, LiveGraspMode.HAND_TELEOP)
        with self.assertRaisesRegex(LiveGraspFault, "grasp_not_ready"):
            self.session.lock()

    def test_ready_lock_has_zero_first_step_jump_and_stops_independent_ownership(self) -> None:
        ready = self.session.update(make_ready_input(sequence=2))
        self.assertIs(ready.mode, LiveGraspMode.GRASP_READY)
        locked = self.session.lock()
        np.testing.assert_array_equal(locked.configuration.q_sdk, ready.configuration.q_sdk)
        first = self.session.update(make_ready_input(sequence=3))
        np.testing.assert_array_equal(first.configuration.q_sdk, locked.configuration.q_sdk)
        self.assertIs(first.mode, LiveGraspMode.OBJECT_TELEOP)
        self.assertTrue(self.ik.last_solve_used_atomic_object_targets)

    def test_blocked_object_update_retains_complete_last_success(self) -> None:
        self.session.update(make_ready_input(sequence=2))
        self.session.lock()
        accepted = self.session.update(make_rigid_motion_input(sequence=3, dx=0.01))
        blocked = self.session.update(make_controller_disagreement_input(sequence=4))
        self.assertFalse(blocked.success)
        np.testing.assert_array_equal(blocked.configuration.q_sdk, accepted.configuration.q_sdk)
        np.testing.assert_array_equal(
            blocked.desired_object.position, accepted.desired_object.position
        )

    def test_unlock_recenters_independent_hands_without_jump(self) -> None:
        self.session.update(make_ready_input(sequence=2))
        self.session.lock()
        locked = self.session.update(make_rigid_motion_input(sequence=3, dx=0.01))
        unlocked = self.session.unlock()
        np.testing.assert_array_equal(unlocked.configuration.q_sdk, locked.configuration.q_sdk)
        first = self.session.update(make_rigid_motion_input(sequence=4, dx=0.01))
        np.testing.assert_array_equal(first.configuration.q_sdk, locked.configuration.q_sdk)
        self.assertIs(first.mode, LiveGraspMode.HAND_TELEOP)
```

The test file defines `SpyWaistIK` with `forward()`, `solve()`, `config`,
`default_configuration()`, and `to_pyroki()` so state semantics are tested
without JAX. Its `solve()` returns the supplied synthetic configuration only
when both targets are accepted together.

- [ ] **Step 2: Run the state tests and confirm the missing module failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_live_grasp.py
```

Expected: collection fails on `igris_pyroki.live_grasp`.

- [ ] **Step 3: Implement the public state/result contract**

```python
class LiveGraspMode(str, Enum):
    HAND_TELEOP = "HAND_TELEOP"
    GRASP_READY = "GRASP_READY"
    OBJECT_TELEOP = "OBJECT_TELEOP"
    FAULT_LOCKED = "FAULT_LOCKED"


class LiveGraspFault(RuntimeError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class LiveGraspInput:
    vr: VrControllerSample
    measured_object: ObjectPoseSample


@dataclass(frozen=True)
class LiveGraspDiagnostics:
    lock_blockers: tuple[str, ...]
    command_reasons: tuple[str, ...]
    palm_residuals: BimanualPalmResiduals
    operator_closure: OperatorClosureError | None
    object_diagnostics: ObjectCentricDiagnostics | None


@dataclass(frozen=True)
class LiveGraspResult:
    configuration: RobotConfiguration
    mode: LiveGraspMode
    success: bool
    desired_object: Pose | None
    raw_wrist_targets: HandPoses | None
    assisted_wrist_targets: HandPoses | None
    diagnostics: LiveGraspDiagnostics


```

Implement `LiveGraspTeleopSession.__init__(ik, contact, approach,
virtual_object, *, max_source_age_s=0.15)`, `initialize(value,
configuration)`, `update(value)`, `lock()`, `unlock()`, and `reset_fault()`.
Every public operation returns `LiveGraspResult`; rejected transition requests
raise `LiveGraspFault` with the exact failing reason.

`initialize()` captures chest-relative controller-to-current-wrist offsets.
In hand mode, `update()` maps current chest-relative controller deltas to raw
wrists, converts to palms, applies approach assistance, solves both hands once,
and evaluates readiness from solved FK. A failed hand solve retains the last
accepted configuration.

- [ ] **Step 4: Reuse the existing object controller for locked updates**

At `lock()`:

1. Require the last result to be `GRASP_READY`.
2. Capture `VirtualObjectFusion` from the exact latest VR sample.
3. Capture `ObjectCentricBimanualIK` from the exact latest measured object and
   accepted configuration.
4. Verify its capture FK equals the last accepted FK within `1e-9` position and
   orientation tolerance.
5. Store the measured object pose as `robot_object_at_lock` and enter
   `OBJECT_TELEOP` without invoking a second IK solve.

At locked `update()`:

```python
fusion = self.virtual_object.fuse(value.vr)
if not fusion.success:
    return self._retained_result(("OBJECT_INPUT_BLOCKED", *fusion.reasons))
desired_object = compose_pose(self.robot_object_at_lock, fusion.delta)
desired_marker = compose_pose(
    desired_object,
    inverse_pose(self.object_controller.grasp.marker_object),
)
sample = ObjectPoseSample(
    marker=desired_marker,
    source_timestamp_s=value.vr.source_timestamp_s,
    received_at_s=value.vr.received_at_s,
    sequence=self._next_object_command_sequence(),
    valid=True,
    source=f"vr-fused:{value.vr.session_id}",
)
result = self.object_controller.solve(
    sample,
    expected_session_id=self.object_controller.grasp.record.session_id,
)
```

Do not copy the measured ArUco pose into `desired_object`. Continue validating
its ordering, identity, and age separately for diagnostics/faulting.

- [ ] **Step 5: Implement explicit unlock and fault reset**

`unlock()` clears both grasp records, captures new controller-to-current-FK
offsets from the latest healthy input, and returns the unchanged accepted
configuration in `HAND_TELEOP`. `reset_fault()` is rejected unless chest,
controllers, measured object, and robot state are valid; it performs the same
recenter without creating a grasp. No method automatically calls either path.

- [ ] **Step 6: Run domain regression tests**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_palm_contact.py \
  tests/test_grasp_approach.py \
  tests/test_vr_object_fusion.py \
  tests/test_object_pose.py \
  tests/test_object_control.py \
  tests/test_live_grasp.py
```

Expected: all tests and subtests pass.

- [ ] **Step 7: Commit the state machine**

```bash
git add src/igris_pyroki/live_grasp.py tests/test_live_grasp.py
git commit -m "feat(igris): hand off live VR grasp control atomically"
```

---

### Task 5: DDS-Free Viser Live Grasp Viewer

**Files:**
- Create: `src/igris_pyroki/gui/live_grasp.py`
- Modify: `src/igris_pyroki/gui/__init__.py`
- Modify: `tests/test_gui_contract.py`

**Interfaces:**
- Consumes: `LiveGraspTeleopSession` and ideal Viser transform handles.
- Produces: `ViserLiveGraspSource` and `LiveGraspTeleopViewer` with `place_box_between_palms()`, `place_controllers_at_grasp_sites()`, `update_once()`, `lock()`, `unlock()`, `reset_fault()`, and `close()`.

- [ ] **Step 1: Add a failing GUI contract test using the existing fake Viser modules**

```python
def test_live_grasp_viewer_approaches_locks_moves_and_unlocks_without_dds(self):
    ik = WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    contact = PalmContactModel(PalmContactConfig.for_box((0.30, 0.20, 0.15)))
    session = LiveGraspTeleopSession(
        ik,
        contact,
        GraspApproachController(contact),
        VirtualObjectFusion(),
    )
    viewer = LiveGraspTeleopViewer(session, q0, port=0)
    try:
        viewer.place_box_between_palms()
        viewer.place_controllers_at_grasp_sites()
        ready = viewer.update_once()
        self.assertEqual(ready.mode.value, "GRASP_READY")
        self.assertFalse(viewer.grasp_lock_button.disabled)
        locked = viewer.lock()
        before = locked.configuration.q_sdk.copy()
        viewer.left_controller.position = np.asarray(
            viewer.left_controller.position
        ) + [0.01, 0.0, 0.0]
        viewer.right_controller.position = np.asarray(
            viewer.right_controller.position
        ) + [0.01, 0.0, 0.0]
        moved = viewer.update_once()
        self.assertEqual(moved.mode.value, "OBJECT_TELEOP")
        self.assertFalse(np.array_equal(moved.configuration.q_sdk, before))
        viewer.left_controller.position = np.asarray(
            viewer.left_controller.position
        ) + [0.08, 0.0, 0.0]
        viewer.right_controller.position = np.asarray(
            viewer.right_controller.position
        ) - [0.08, 0.0, 0.0]
        blocked = viewer.update_once()
        np.testing.assert_array_equal(blocked.configuration.q_sdk, moved.configuration.q_sdk)
        unlocked = viewer.unlock()
        self.assertEqual(unlocked.mode.value, "HAND_TELEOP")
    finally:
        viewer.close()
    self.assertNotIn("cyclonedds", sys.modules)
```

- [ ] **Step 2: Run only the new GUI test and verify the import failure**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_gui_contract.py -k live_grasp
```

Expected: import fails because `igris_pyroki.gui.live_grasp` is absent.

- [ ] **Step 3: Implement the ideal Viser sample adapter and scene**

Create transform controls for chest, left controller, right controller, and the
measured ArUco marker. Add frames for nominal grasp sites, raw/assisted targets,
solved palms, left/right reconstructed virtual objects, fused desired object,
and robot-reconstructed objects. Use grey for hand mode, amber for approaching,
green for ready/accepted, and red only for current blocking/fault state. Keep the
last-success blue robot ghost unchanged on every rejection.

Expose and store the exact button handles:

```python
self.grasp_assist_checkbox = self.server.gui.add_checkbox("Enable grasp assist", True)
self.grasp_lock_button = self.server.gui.add_button("Grasp lock", disabled=True)
self.unlock_button = self.server.gui.add_button("Unlock", disabled=True)
self.reset_fault_button = self.server.gui.add_button("Reset fault", disabled=True)
```

`update_once()` samples all four transforms once, calls one session update, then
redraws from that immutable result. Button callbacks must call session transition
methods and must never synthesize an extra source sample inside a lock event.

- [ ] **Step 4: Make primary diagnostics visually dominant**

Show mode, `lock_blockers`, and current `command_reasons` in separate GUI fields.
Show palm errors, operator closure, object tracking/closure, sample ages, solve
time, counters, and sequence as secondary fields. Never label all non-moving
states as `Holding`.

- [ ] **Step 5: Run the complete GUI contract**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_gui_contract.py
```

Expected: all tests pass, including the existing object and real-robot viewers.

- [ ] **Step 6: Commit the viewer**

```bash
git add src/igris_pyroki/gui/live_grasp.py src/igris_pyroki/gui/__init__.py \
  tests/test_gui_contract.py
git commit -m "feat(igris): visualize live VR grasp-lock handoff"
```

---

### Task 6: Public API, CLI, and Packaging Contract

**Files:**
- Modify: `src/igris_pyroki/__init__.py`
- Modify: `src/igris_pyroki/cli.py`
- Modify: `pyproject.toml`
- Modify: `tests/test_public_api.py`
- Modify: `tests/test_gui_contract.py`

**Interfaces:**
- Consumes: all Task 1-5 public classes.
- Produces: lazy root exports and the `igris-live-grasp-viser` console command.

- [ ] **Step 1: Add failing lazy-import and CLI-help tests**

```python
def test_root_exports_live_grasp_contract_without_viser_or_dds(self):
    import igris_pyroki
    self.assertTrue(hasattr(igris_pyroki, "LiveGraspTeleopSession"))
    self.assertTrue(hasattr(igris_pyroki, "VirtualObjectFusion"))
    self.assertTrue(hasattr(igris_pyroki, "PalmContactModel"))
    self.assertNotIn("viser", sys.modules)
    self.assertNotIn("cyclonedds", sys.modules)


def test_live_grasp_cli_help_is_transport_free(self):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    code = "from igris_pyroki.cli import live_grasp_viser; live_grasp_viser()"
    completed = subprocess.run(
        [sys.executable, "-c", code, "--help"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    self.assertEqual(completed.returncode, 0, completed.stderr)
    self.assertIn("--box-dimensions-m", completed.stdout)
    self.assertIn("DDS-free", completed.stdout)
    self.assertNotIn("cyclonedds", completed.stderr.lower())
```

Implement the CLI test using the repository's existing `argv` patch/helper
pattern rather than inventing a second command dispatcher.

- [ ] **Step 2: Verify the new export/entry point tests fail**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_public_api.py tests/test_gui_contract.py -k "live_grasp or root_exports"
```

Expected: missing export and console-function failures.

- [ ] **Step 3: Add lazy exports and the console entry**

Add to `pyproject.toml`:

```toml
igris-live-grasp-viser = "igris_pyroki.cli:live_grasp_viser"
```

`live_grasp_viser()` parses `--help`, `--port`, `--no-browser`, and
`--box-dimensions-m X Y Z` before importing JAX or Viser. It creates the contact
model, approach controller, fusion controller, waist solver, object controller,
live session, and viewer. It warms the solver once and runs the viewer tick loop
at `50 Hz`; this is UI/kinematic preview scheduling, not a declared robot command
rate.

Add lazy root exports for:

```text
PalmContactConfig PalmContactModel PalmResidual BimanualPalmResiduals
GraspApproachConfig GraspApproachController GraspApproachResult GraspEligibility
VrControllerSample VirtualObjectFusionConfig VirtualObjectFusion
VirtualObjectLock VirtualObjectFusionResult OperatorClosureError
LiveGraspMode LiveGraspInput LiveGraspDiagnostics LiveGraspResult
LiveGraspFault LiveGraspTeleopSession
```

- [ ] **Step 4: Run API and CLI contracts**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_public_api.py tests/test_gui_contract.py
```

Expected: API and CLI-help contracts pass without importing Viser or DDS during
root-module import and help parsing.

- [ ] **Step 5: Commit public integration**

```bash
git add src/igris_pyroki/__init__.py src/igris_pyroki/cli.py pyproject.toml \
  tests/test_public_api.py tests/test_gui_contract.py
git commit -m "feat(igris): expose live grasp-lock Viser simulation"
```

---

### Task 7: Real-Solver Ideal Profiles and Progress Boundary

**Files:**
- Create: `tests/test_live_grasp_profiles.py`
- Modify: `CURRENT_PROGRESS.md`

**Interfaces:**
- Consumes: the complete public simulation stack.
- Produces: measured ideal-profile acceptance evidence and an honest handoff boundary.

- [ ] **Step 1: Add real-solver zero-jump and rigid-profile tests**

Use `WaistAssistedBimanualIK` and the default robot configuration. Construct
initial controller handles from the default FK wrist poses and place the object
so the configured grasp sites coincide with the corresponding FK palm frames.
Then assert:

```python
def make_real_ready_session():
    ik = WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    wrists = ik.forward(q0)
    world_object = Pose(
        0.5 * (wrists.left.position + wrists.right.position),
        [1.0, 0.0, 0.0, 0.0],
    )
    identity = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    contact = PalmContactModel(PalmContactConfig(
        wrist_palms=HandPoses(identity, identity),
        object_grasp_sites=HandPoses(
            relative_pose(world_object, wrists.left),
            relative_pose(world_object, wrists.right),
        ),
    ))
    session = LiveGraspTeleopSession(
        ik,
        contact,
        GraspApproachController(contact),
        VirtualObjectFusion(),
    )
    vr = VrControllerSample(
        UpperBodyPoses(identity, wrists.left, wrists.right),
        source_timestamp_s=1.0,
        received_at_s=1.001,
        sequence=1,
        valid=True,
        session_id="profile-vr",
    )
    measured = ObjectPoseSample(
        marker=world_object,
        source_timestamp_s=1.0,
        received_at_s=1.001,
        sequence=1,
        valid=True,
        source="profile-object",
    )
    initial_input = LiveGraspInput(vr, measured)
    session.initialize(initial_input, q0)
    ready_input = LiveGraspInput(
        dataclasses.replace(
            vr, source_timestamp_s=1.01, received_at_s=1.011, sequence=2
        ),
        dataclasses.replace(
            measured, source_timestamp_s=1.01, received_at_s=1.011, sequence=2
        ),
    )
    return session, ready_input, q0


def test_real_solver_lock_and_unlock_are_continuous():
    session, ready_input, q0 = make_real_ready_session()
    ready = session.update(ready_input)
    locked = session.lock()
    np.testing.assert_allclose(
        locked.configuration.q_sdk, ready.configuration.q_sdk, atol=1e-9
    )
    unlocked = session.unlock()
    np.testing.assert_allclose(
        unlocked.configuration.q_sdk, locked.configuration.q_sdk, atol=1e-9
    )


def test_rigid_controller_profiles_preserve_object_grasp():
    for translation, rotation_vector in LIVE_GRASP_PROFILES:
        with self.subTest(translation=translation, rotation=rotation_vector):
            session, ready_input, _ = make_real_ready_session()
            session.update(ready_input)
            session.lock()
            result = session.update(
                rigid_controller_motion(ready_input, translation, rotation_vector)
            )
            self.assertTrue(result.success, result.diagnostics.command_reasons)
            self.assertLessEqual(
                result.diagnostics.object_diagnostics.closure_error.position_m,
                session.ik.config.max_hand_position_error_m,
            )
```

Start with the already verified object profile envelope: `+/-0.03 m` X/Y,
`+0.03/-0.01 m` Z, `+/-0.03 rad` roll, and `+/-0.15 rad` pitch/yaw. If a profile
fails, report the unchanged residual thresholds and reduce only the new
controller-motion fixture when the failure is proven to be fixture geometry;
do not weaken solver gates.

- [ ] **Step 2: Add adversarial atomic rejection cases**

Test controller separation beyond `0.030 m`, orientation disagreement beyond
`15 deg`, an unreachable `+1.0 m` object delta, out-of-order VR sequence, changed
VR session, and explicit unlock/relock. Assert the exact reason, state, session
identity, desired-object pose, and complete retained `q_sdk` for each rejection.

- [ ] **Step 3: Run the focused feature qualification**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q \
  tests/test_palm_contact.py \
  tests/test_grasp_approach.py \
  tests/test_vr_object_fusion.py \
  tests/test_live_grasp.py \
  tests/test_live_grasp_profiles.py \
  tests/test_object_pose.py \
  tests/test_object_control.py \
  tests/test_object_teleop_profiles.py \
  tests/test_waist_assist.py \
  tests/test_public_api.py
```

Expected: all tests and subtests pass. Record the exact counts in
`CURRENT_PROGRESS.md`.

- [ ] **Step 4: Update the progress document without overstating readiness**

Document the implemented path:

```text
independent ideal VR controllers
  -> soft box grasp alignment
  -> solved-FK GRASP_READY gate
  -> explicit zero-jump lock
  -> two-controller virtual-object fusion
  -> atomic object-centric waist-assisted IK
  -> explicit zero-jump unlock
  -> DDS-free Viser ghost
```

State explicitly that VIVE/OpenVR, ArUco/OpenCV, sensor realism, MuJoCo contact,
gripper force, DDS/LowCmd, and physical execution remain unimplemented and
unvalidated.

- [ ] **Step 5: Commit qualification evidence**

```bash
git add tests/test_live_grasp_profiles.py CURRENT_PROGRESS.md
git commit -m "test(igris): qualify live grasp-lock VR profiles"
```

---

### Task 8: Final Regression, Build, and Manual Viser Acceptance

**Files:**
- Verify only; do not add generated build artifacts to git.

**Interfaces:**
- Consumes: the complete feature branch.
- Produces: exact verification evidence and a running local simulator for user inspection.

- [ ] **Step 1: Run all tests in the feature boundary**

Run the Task 7 focused qualification, then run GUI tests separately with local
socket permission:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/tjkim/miniforge3/bin/python -m pytest -q tests/test_gui_contract.py
```

Expected: both commands pass. Keep the existing repository-wide preflight
timing and trajectory dry-run flakes separate; rerun failures individually and
report them exactly rather than modifying unrelated thresholds.

- [ ] **Step 2: Build wheel and source distribution without network isolation**

```bash
build_root=$(mktemp -d)
/home/tjkim/miniforge3/bin/python -m build --no-isolation \
  --skip-dependency-check --outdir "$build_root"
```

Expected: one `.whl` and one `.tar.gz`; neither is staged.

- [ ] **Step 3: Refresh the editable console command**

```bash
/home/tjkim/miniforge3/bin/python -m pip install --no-deps -e .
/home/tjkim/miniforge3/bin/igris-live-grasp-viser --help
```

Expected: help exits zero and describes a DDS-free Viser simulation.

- [ ] **Step 4: Run the manual Viser sequence**

```bash
/home/tjkim/miniforge3/bin/igris-live-grasp-viser --no-browser --port 8080
```

Verify in order:

1. Controllers independently move both wrists in `HAND_TELEOP`.
2. Entering the assist region blends palms continuously toward both box faces.
3. `Grasp lock` remains disabled until all displayed blockers clear.
4. Lock changes to `OBJECT_TELEOP` with no visible robot jump.
5. Equal controller translation moves the fused desired object, both hands, and
   permitted waist joints together.
6. Equal controller rotation preserves the captured robot grasp.
7. Deliberate controller separation/twist blocks the sample and retains the
   complete blue ghost.
8. Unlock returns to independent hand control with no visible first-step jump.
9. No DDS publisher, LowCmd streamer, MuJoCo actuator, or real-robot session is
   constructed.

- [ ] **Step 5: Inspect repository state**

```bash
git status --short
git log --oneline --decorate -10
```

Expected: only the pre-existing untracked `.codex/` directory remains; no build
artifact, trace, or cache is staged.
