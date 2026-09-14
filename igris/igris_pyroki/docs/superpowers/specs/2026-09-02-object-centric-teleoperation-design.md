# Object-Centric Teleoperation Simulation Design

Date: 2026-09-02

Status: proposed for user review

Target branch: `feat/igris-palm-facing`

## 1. Purpose

Build a simulation-only object-centric teleoperation path for IGRIS. A Viser
control supplies the same world-to-marker pose contract that a future ArUco
detector will supply. After an external grasp-lock event, the system captures
the rigid relationship between the object and both measured robot hands. All
subsequent object motion produces one atomic pair of hand targets, which the
existing waist-assisted bimanual IK solves together.

The first implementation validates kinematics and instrumentation only. It
must not create CycloneDDS participants, LowCmd writers, MuJoCo dynamics, motor
commands, or a real-robot activation path.

## 2. Scope

Included:

- a virtual ArUco marker and rigid box in Viser;
- automatic initial placement of the box between the measured FK palms;
- manual 6D adjustment of the marker pose before and after lock;
- a separate `Capture grasp & lock` event;
- lock-time capture of object-to-left-hand and object-to-right-hand transforms;
- rigid generation of both hand targets from each object pose;
- reuse of `WaistAssistedBimanualIK` for the atomic bimanual solve;
- lock, tracking, residual, timing, and failure instrumentation;
- deterministic unit and GUI contract tests;
- simulation acceptance profiles for object translation and rotation.

Excluded:

- OpenCV ArUco detection and camera calibration;
- rendering a camera image and re-detecting the virtual marker;
- physical object collision geometry or contact simulation;
- gripper closing and grasp-force control;
- torque-aware nullspace control and joint PD;
- DDS, LowCmd, and real-robot execution;
- noise, delay, and dropout injection in the first implementation. These form a
  second simulation campaign after ideal-pose acceptance.

## 3. Coordinate and pose conventions

All poses use the package's existing `Pose` convention: translation in metres
and unit quaternion in `wxyz` order.

The object frame is located at the box centre:

- `+X`: robot forward;
- `+Y`: robot left;
- `+Z`: upward.

The initial box dimensions are `0.30 x 0.20 x 0.15 m` in object `X/Y/Z`.
Dimensions are configuration values rather than assumptions used by the IK.

The marker is related to the object by a calibrated, immutable transform
`T_marker_object`. Simulation starts with the identity transform but exposes it
as configuration so a non-centred real marker can be reproduced.

The pose chain is:

```text
T_world_object = T_world_marker * T_marker_object
```

Viser's marker transform control supplies `T_world_marker`. The translucent box
and its object coordinate frame are rigid children derived from
`T_world_object`. This simulates the output contract of an ArUco detector, not
the camera image formation process.

## 4. Grasp-lock state and measurement

The session has three explicit states:

```text
UNLOCKED -> LOCKED -> FAULT_LOCKED
     ^          |
     +----------+  explicit Unlock
```

`UNLOCKED` permits object placement and marker manipulation but never commands
the IK ghost from object motion. `Capture grasp & lock` is accepted only when
the marker pose is valid and both hand FK poses are finite.

At lock time `t0`, capture one coherent sample:

```text
T_object_left_grasp(t0)
    = inverse(T_world_object(t0)) * T_world_left_hand_FK(t0)

T_object_right_grasp(t0)
    = inverse(T_world_object(t0)) * T_world_right_hand_FK(t0)
```

The transforms are immutable for the lifetime of the lock session. This means
the implementation does not require either hand to be located at a predefined
box face. It records the relationship created by the user's separate grasp
controller and lock signal.

The simulation button represents that external signal. The future real system
must inject the same event from a gripper or supervisory controller; marker
visibility alone must never imply a grasp lock.

Each lock record contains:

- monotonically increasing session ID;
- lock timestamp;
- `T_world_marker`, `T_marker_object`, and `T_world_object`;
- both world-frame hand FK poses;
- both captured object-to-hand grasp transforms;
- source timestamp and pose age;
- configuration snapshot identifier or joint configuration used for FK.

Unlock is explicit. A fault does not silently unlock or recapture the grasp.
Recovery from `FAULT_LOCKED` requires an explicit unlock followed by a new
capture.

## 5. Locked command generation

For every valid object pose in a locked session, generate both hand targets
from the same object sample:

```text
T_world_left_target
    = T_world_object * T_object_left_grasp(t0)

T_world_right_target
    = T_world_object * T_object_right_grasp(t0)
```

The two targets are an indivisible `HandPoses` value. They enter one call to
`WaistAssistedBimanualIK.solve`. No per-arm solve or partial result is accepted.

The captured grasp transforms are authoritative. The earlier palm-facing
policy is not reapplied after grasp lock because doing so would alter the
captured rigid relationship. Palm-facing may be used only to help establish a
pre-lock simulated pose; its weight is forced to zero in the locked solve.

The existing IK continues to control both arms, waist yaw, and reach-dependent
waist pitch. Waist roll, legs, neck, and gripper joints remain fixed.

## 6. Components and interfaces

### `ObjectPoseSample`

An immutable input value containing marker pose, source timestamp, receive
timestamp, validity, sequence, and source identifier. It is independent of
Viser and ArUco libraries.

### `RigidBimanualGrasp`

Owns the lock state and captured transforms. It accepts an object pose and
current hand FK at capture, then maps each locked object pose to one atomic
`HandPoses`. It has no robot model or IK dependency.

### `ObjectCentricBimanualIK`

Composes `RigidBimanualGrasp` with `WaistAssistedBimanualIK`. It owns atomic
acceptance, last-success configuration, object/grasp diagnostics, and
object-specific failure reasons. It does not own a pose source or GUI.

### `ViserObjectPoseSource`

Adapts a Viser marker transform control into `ObjectPoseSample`. It is the only
simulation-specific pose source.

### `ObjectCentricIKViewer`

Displays the marker, box, object frame, captured grasp frames, target hand
frames, nominal robot, and IK ghost. It delegates all lock and solve semantics
to the classes above.

A future `ArucoObjectPoseSource` must be able to replace
`ViserObjectPoseSource` without modifying grasp or IK classes.

## 7. Viser interaction

The viewer exposes:

- `Place object between palms`;
- editable marker 6D transform control;
- `Capture grasp & lock`;
- `Unlock`;
- read-only session state and session ID;
- read-only pose age, solve status, residuals, and reasons.

`Place object between palms` computes the object translation from the midpoint
of the current left and right hand FK positions. It assigns a robot-aligned
object orientation, then converts the object pose back through
`inverse(T_marker_object)` to position the marker control. The user may adjust
the marker before locking.

Once locked, moving the marker control updates the object pose and triggers one
atomic solve. Hand targets are displayed as read-only frames and cannot be
dragged individually. This prevents the UI from violating the rigid grasp
contract.

Visual status:

- unlocked object: neutral grey;
- locked and accepted: green;
- current command rejected: red target object;
- last accepted IK configuration: blue ghost retained in place.

## 8. Diagnostics and fault handling

Diagnostics report the primary failure reason before timing information.
Required values are:

- state and session ID;
- object source validity, sequence, timestamp, and pose age;
- left/right lock-time object-to-hand transforms;
- left/right grasp translation residual in metres;
- left/right grasp rotation residual in radians;
- object pose reconstructed independently from the actual left and right hand FK;
- each reconstructed object pose's error against the commanded marker-derived
  object pose;
- bimanual closure error between the two independently reconstructed object poses;
- maximum hand IK position and orientation residual;
- self-collision distance and IK reasons;
- solve duration and accepted/rejected counts;
- last-success object sequence.

Grasp residual compares the actual solved hand FK against the hand pose implied
by the current object pose and the captured transform. It therefore measures
object-relative tracking error, not physical contact force or real slip.
Equivalently, each actual hand reconstructs an object pose:

```text
T_world_object_from_left
    = T_world_left_hand_actual * inverse(T_object_left_grasp)

T_world_object_from_right
    = T_world_right_hand_actual * inverse(T_object_right_grasp)
```

Their individual error against `T_world_object` measures object tracking. Their
mutual difference measures bimanual closure consistency. This is the primary
object-centric instrumentation; it must be reported even though its residuals
are mathematically related to the individual hand-pose residuals.

Any of the following rejects the complete update:

- invalid or non-finite marker/object pose;
- solve attempted while unlocked;
- hand position or orientation residual beyond existing IK thresholds;
- self-collision or joint-limit failure;
- object tracking or bimanual closure residual beyond the thresholds configured
  from `max_hand_position_error_m` and `max_hand_orientation_error_rad`;
- session mismatch or out-of-order sequence.

An IK reach or collision rejection produces `OBJECT_IK_BLOCKED`, keeps the
session locked, and retains the last successful ghost. Invalid source/session
state produces `FAULT_LOCKED` and requires explicit unlock plus recapture. No
automatic recapture, partial-arm update, or silent relaxation is allowed.

## 9. Simulation acceptance

### Structural tests

- pose composition and inversion produce the expected object and hand poses;
- lock capture reproduces both lock-time hand FK poses exactly;
- subsequent object motion preserves both captured object-to-hand transforms;
- marker-to-object offsets do not change the grasp relation;
- invalid capture and stale/out-of-order sessions fail deterministically;
- locked solve never enables the palm-facing rewrite;
- no DDS or robot command module is constructed by the simulation CLI.

### Kinematic profiles

Starting from a valid locked pose, exercise:

- object translations along `+/-X`, `+/-Y`, and `+/-Z`;
- object roll, pitch, and yaw in both directions;
- combined translation and rotation;
- a reachable round trip back to the lock pose;
- an intentionally unreachable or colliding command.

For every accepted frame:

- both hand IK residuals satisfy the existing solver thresholds;
- both grasp residuals satisfy the same translation/orientation thresholds;
- both reconstructed object poses satisfy those thresholds against the command
  and against each other;
- the grasp transforms remain constant within numerical tolerance;
- neither arm is updated independently.

For every rejected frame:

- the reason is explicit;
- the last accepted ghost is unchanged;
- no replacement grasp is captured.

### Later sensor-realism campaign

After ideal-pose acceptance, replay object pose with configurable latency,
jitter, noise, and dropout. That campaign will establish filter, timeout, and
prediction requirements before connecting a real ArUco detector. It is not a
condition for the first implementation's completion.

## 10. Delivery boundary

The first delivery is complete when the ideal Viser marker pipeline supports
place, lock, rigid object manipulation, atomic bimanual IK, clear rejection,
and the stated diagnostics with passing tests. Completion does not claim
physical grasp stability, camera robustness, dynamics validation, or
real-robot readiness.
