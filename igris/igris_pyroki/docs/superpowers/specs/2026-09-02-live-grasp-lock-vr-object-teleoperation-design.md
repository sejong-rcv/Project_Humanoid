# Live Grasp-Lock VR Object Teleoperation Design

**Date:** 2026-09-02
**Status:** Proposed
**Scope:** DDS-free Viser kinematic simulation only

## 1. Purpose

Extend the existing ideal object-centric grasp-lock simulator into a continuous
teleoperation workflow:

1. The operator independently controls the robot torso reference and both
   wrists.
2. The operator approaches a tracked box with both palms.
3. The system softly aligns the palms with configured box grasp surfaces.
4. `Grasp lock` becomes available only when the solved robot palms are close
   enough to both grasp surfaces.
5. Pressing the button captures the current robot-side grasp and changes the
   interpretation of the VR controllers without changing the commanded robot
   pose.
6. After lock, the two VR controllers describe one rigid virtual object rather
   than two independent wrist targets.
7. The fused virtual-object motion drives the existing atomic object-centric
   bimanual IK.
8. Unlock returns to independent hand teleoperation without a command jump.

The first delivery proves the kinematic interaction, mode transition, frame
math, and fault behaviour in Viser. It does not command a physical robot.

## 2. System Assumption

This design uses two distinct object signals:

- **Desired object motion:** reconstructed from the operator's two VR
  controllers after grasp lock.
- **Measured robot-side object pose:** supplied in the future by the ArUco
  marker attached to the box being manipulated by the robot.

In the Viser simulation, adapters provide both signals without OpenVR or
OpenCV. The source-independent controller contracts must allow those adapters
to be replaced later.

The ArUco measurement is not fed back as its own desired pose. It establishes
the robot-side box frame at lock and later supports object tracking and slip
diagnostics. Feeding the robot-held box measurement back as its target would
only command the current pose.

## 3. Delivery Boundary

### 3.1 In scope

- Viser chest, left-controller, and right-controller transforms;
- a measured robot-side box pose and configurable box geometry;
- configured box grasp-site frames;
- configured wrist-to-palm contact frames;
- pre-lock independent hand teleoperation;
- distance-dependent soft grasp alignment;
- grasp eligibility diagnostics and button gating;
- zero-jump grasp-lock capture;
- two-controller rigid-object reconstruction and fusion;
- operator closure diagnostics;
- reuse of the existing atomic waist-assisted object-centric IK;
- zero-jump explicit unlock;
- hold-last-success and explicit fault-lock behaviour;
- deterministic unit, integration, and ideal-profile tests.

### 3.2 Out of scope

- OpenVR, SteamVR, VIVE, or ZMQ input;
- OpenCV ArUco detection or camera calibration;
- sensor noise, latency, jitter, and dropout campaigns;
- CycloneDDS, LowCmd, MIT streaming, or real-robot activation;
- MuJoCo dynamics, box contact, and collision response;
- gripper or finger actuation;
- force, torque, slip, or internal-force control;
- lower-body command ownership or an arbiter;
- automatic one-controller fallback.

## 4. Terminology and Frames

The implementation uses `Pose` values with `wxyz` quaternions and metres.
Frame notation below is explanatory; code continues to use named immutable
poses rather than matrix subclasses.

- `R`: robot world/pelvis-root frame used by the current solver;
- `C`: operator VR chest frame;
- `O`: robot-side box object frame;
- `V`: operator-side virtual object frame;
- `CL`, `CR`: left and right VR controller frames;
- `WL`, `WR`: robot left and right wrist frames;
- `PL`, `PR`: robot left and right palm-contact frames.

Configured fixed transforms:

- `T_WL_PL`, `T_WR_PR`: wrist-to-palm contact transforms;
- `T_O_GL`, `T_O_GR`: nominal object-to-left/right-grasp-site transforms;
- `M_vr_robot`: calibrated mapping for an operator-object delta into robot
  axes and scale.

The initial box keeps the existing dimensions `(0.30, 0.20, 0.15)` metres in
object `X/Y/Z`. Default grasp sites are on the two lateral box faces, but their
poses are configuration rather than hard-coded wrist orientations.

## 5. State Machine

The controller owns one explicit state machine.

### 5.1 `HAND_TELEOP`

VR controller poses independently generate the left and right palm targets.
The object is observed and rendered but does not drive the robot. Grasp
eligibility is evaluated continuously.

`APPROACHING` is a diagnostic substate of `HAND_TELEOP`, not a separate
ownership mode. It is reported when either palm has entered the configured
assist capture region.

### 5.2 `GRASP_READY`

This is still hand ownership, but all grasp gates pass and the `Grasp lock`
button is enabled. Controller motion continues to update independent hand
targets until the button event is accepted.

### 5.3 `OBJECT_TELEOP`

Independent wrist targets are disabled. Both controllers reconstruct one
operator-side virtual object pose. One fused object pose generates both robot
palm targets atomically through the existing object-centric controller.

### 5.4 `FAULT_LOCKED`

No new target is accepted. The last accepted robot configuration and desired
object ghost remain unchanged. A fault never silently changes ownership,
recaptures a grasp, or returns to `HAND_TELEOP`.

### 5.5 Transitions

```text
HAND_TELEOP --all gates pass--> GRASP_READY
GRASP_READY --gate fails------> HAND_TELEOP
GRASP_READY --Grasp lock------> OBJECT_TELEOP
OBJECT_TELEOP --Unlock--------> HAND_TELEOP
any active mode --hard fault--> FAULT_LOCKED
FAULT_LOCKED --explicit reset/unlock--> HAND_TELEOP
```

There is no automatic grasp lock and no automatic recovery.

## 6. Pre-Lock Hand Teleoperation

All operator controller poses are expressed relative to the current chest
frame before mapping to robot targets. Common motion of the operator chest is
therefore not interpreted as independent wrist motion.

The Viser adapter directly exposes chest and controller transforms. A later VR
adapter may reuse the existing neutral-calibration mapping, but that integration
is outside this delivery.

For each hand, the controller target is converted into a desired palm-contact
pose, then into a wrist target:

```text
T_R_W_des = T_R_P_des * inverse(T_W_P)
```

The existing bimanual/waist-assisted IK solves the two wrist targets together.
Grasp readiness is evaluated from the solved FK palm poses, not from unachieved
controller targets.

## 7. Nominal Grasp Geometry

Each box grasp site defines:

- a contact position on the box surface;
- a palm-normal orientation toward the object;
- an in-plane hand orientation;
- an optional non-negative clearance for visual mesh/contact calibration.

The desired world palm poses are:

```text
T_R_GL = T_R_O_measured * T_O_GL
T_R_GR = T_R_O_measured * T_O_GR
```

The palm frame, rather than the wrist joint frame or mesh origin, is used for
distance and orientation residuals. Left and right wrist-to-palm transforms are
calibrated independently.

## 8. Soft Grasp Alignment

Hard snapping at the button event is forbidden because it would create a target
jump. Alignment occurs before lock and is continuous.

For each hand:

1. Compute the translation distance between the VR-derived palm target and the
   corresponding nominal grasp site.
2. Compute the palm orientation error.
3. Convert distance into a smooth assist weight using configurable outer and
   inner radii.
4. Interpolate position linearly and orientation with quaternion SLERP from the
   VR-derived target to the grasp-site target.

Default initial simulation parameters:

- assist outer distance: `0.10 m`;
- assist inner distance: `0.03 m`;
- ready translation error: `0.01 m` per palm;
- ready orientation error: `10 deg` per palm.

These are experiment defaults, not declared physical safety limits. They remain
configuration and must be reported in the GUI and trace.

The blend weight must be continuous with zero slope at both ends. Orientation
assist remains disabled outside the translation capture region so a distant
hand is not rotated unexpectedly.

## 9. Grasp Eligibility Gate

`Grasp lock` is enabled only when all of the following are true:

- both VR controller samples and the chest sample are valid and current;
- the measured object sample is valid and current;
- the latest bimanual IK result is accepted;
- solved left and right FK palm translation residuals are within threshold;
- solved left and right FK palm orientation residuals are within threshold;
- self-collision and joint-limit diagnostics pass;
- neither source sequence has regressed or changed session unexpectedly;
- no unresolved fault exists.

The GUI reports only actual failing reasons as `lock_blockers`, for example:

```text
left_grasp_position
right_grasp_orientation
object_source_stale
ik_invalid
```

Solve time, sample counts, and cumulative misses remain secondary metrics.

## 10. Lock Capture and Continuity

When a lock request is accepted, it consumes one immutable snapshot containing:

- the latest measured robot-side object pose `T_R_O0`;
- the latest accepted robot configuration;
- left and right FK wrist and palm poses;
- current chest-relative controller poses;
- source sequences, timestamps, and session identifiers;
- the active calibration/configuration identity.

Robot-side grasp transforms are captured from actual solved FK palms:

```text
T_O_PL = inverse(T_R_O0) * T_R_PL0
T_O_PR = inverse(T_R_O0) * T_R_PR0
```

The capture does not replace them with the nominal grasp-site transforms. The
eligibility gate guarantees that the actual palms are acceptably close to the
nominal sites, while capturing actual FK guarantees continuity.

The first object-teleop target is exactly `T_R_O0`; therefore:

```text
T_R_O0 * T_O_PL == T_R_PL0
T_R_O0 * T_O_PR == T_R_PR0
```

within numerical tolerance. Any first-step discrepancy beyond tolerance rejects
the transition and enters `FAULT_LOCKED` without changing the last command.

## 11. Operator Virtual-Object Frame

At lock, a deterministic virtual-object frame `T_C_V0` is constructed from the
two chest-relative controller poses:

- origin: controller-position midpoint;
- lateral axis: normalized right-to-left controller baseline;
- forward/up orientation: derived from the calibrated controller palm
  orientations and projected orthogonally to the baseline;
- handedness: explicitly enforced;
- degeneracy: rejected when the baseline or projected orientation is too small.

The virtual object stores immutable controller grasp transforms:

```text
T_V_CL = inverse(T_C_V0) * T_C_CL0
T_V_CR = inverse(T_C_V0) * T_C_CR0
```

This frame is an operator intent frame. It is not claimed to be a metric
measurement of the robot-side physical box.

## 12. Locked Two-Controller Object Fusion

At time `t`, each controller independently reconstructs an operator virtual
object pose:

```text
T_C_V_left(t)  = T_C_CL(t) * inverse(T_V_CL)
T_C_V_right(t) = T_C_CR(t) * inverse(T_V_CR)
```

Diagnostics compare these two estimates:

- operator closure translation error;
- operator closure orientation error.

If both are within acceptance thresholds, position is combined by a weighted
mean and orientation by a hemisphere-safe quaternion/geodesic mean. Equal
weights are the initial policy. Future tracker-confidence weighting is outside
this delivery but the fusion API accepts explicit weights.

Initial simulation thresholds:

- closure warning translation: `0.015 m`;
- closure block translation: `0.030 m`;
- closure warning orientation: `8 deg`;
- closure block orientation: `15 deg`.

Between warning and block thresholds, the object-motion increment is scaled
continuously toward zero. At or beyond a block threshold, the current sample is
rejected atomically and the last accepted desired object pose is retained.
Persistent-source timeout or invalidity enters `FAULT_LOCKED`; ordinary
kinematic disagreement remains a recoverable blocked sample unless configured
otherwise.

No automatic one-controller fallback is permitted.

## 13. Mapping Operator Motion to the Robot Object

The fused virtual-object motion is used as a delta from the lock snapshot:

```text
Delta_C_V(t) = inverse(T_C_V0) * T_C_V_fused(t)
T_R_O_des(t) = T_R_O0 * M_vr_robot(Delta_C_V(t))
```

`M_vr_robot` applies the calibrated axis rotation and independent translation
and rotation scales while preserving a valid rigid transform. The identity
mapping is the Viser default.

Using a delta rather than an absolute VR world pose makes lock continuous and
avoids requiring the SteamVR world origin to coincide with the robot world.
Chest-relative controller inputs prevent common operator torso translation from
being interpreted as object motion.

## 14. Object-Centric Robot Targets

The existing captured robot-side grasp is authoritative after lock:

```text
T_R_PL_des(t) = T_R_O_des(t) * T_O_PL
T_R_PR_des(t) = T_R_O_des(t) * T_O_PR
```

These are converted back to wrist targets with the configured palm transforms
and passed together to one waist-assisted bimanual solve. Palm-facing rewrite
remains disabled after lock. Partial-arm acceptance is forbidden.

Rejected controller fusion, workspace, IK, collision, or residual checks retain
the entire last accepted robot configuration and desired-object ghost.

## 15. Unlock Continuity

Unlock ends object ownership explicitly. Applying controller-to-hand offsets
from before lock would cause a jump because the controllers moved during object
teleoperation.

At unlock, new independent hand-teleop offsets are captured between the current
controller poses and the current accepted robot FK palms. Therefore the first
post-unlock independent targets equal the current robot targets. Subsequent
controller deltas move each hand independently.

Unlock does not preserve the old object grasp session. A later object mode
requires a new `GRASP_READY` state and a new explicit lock event.

## 16. Failure Behaviour

Hard faults include:

- non-finite or malformed controller, chest, or object poses;
- source timestamp regression or session identity change while locked;
- controller or object timeout;
- invalid virtual-object frame construction at lock;
- lock continuity check failure;
- configuration/calibration identity change while locked.

Recoverable sample rejection includes:

- operator closure beyond the block threshold for an otherwise healthy source;
- object workspace rejection;
- IK residual or solver rejection for one desired sample.

Both cases retain the last accepted command. Hard faults enter `FAULT_LOCKED`;
recoverable rejection remains in `OBJECT_TELEOP` with an explicit blocked reason.
No failure path silently unlocks or recaptures.

## 17. Components

### 17.1 `PalmContactModel`

Owns wrist-to-palm transforms, object grasp sites, palm residuals, and target
conversion. It has no GUI, VR, ArUco, or solver dependency.

### 17.2 `GraspApproachController`

Blends independent palm targets toward nominal grasp sites and produces the
grasp eligibility report. It does not own the mode state.

### 17.3 `VirtualObjectFusion`

Captures controller-to-virtual-object transforms, reconstructs two object
estimates, reports operator closure, and returns one accepted fused object pose.
It has no robot IK dependency.

### 17.4 `LiveGraspTeleopSession`

Owns the state machine, immutable lock snapshot, continuity checks, source
ordering/session checks, unlock recentering, and atomic orchestration of the
existing bimanual controllers.

### 17.5 `ViserLiveGraspTeleopViewer`

Provides synthetic chest/controller/object sources and renders the interaction.
It must not import DDS, LowCmd, MuJoCo, OpenVR, or OpenCV.

## 18. Viser Interaction and Diagnostics

The viewer renders:

- measured robot-side box and object frame;
- nominal left/right box grasp-site frames;
- VR chest and both controller frames;
- raw independent palm targets;
- assisted palm targets;
- solved FK palm-contact frames;
- fused desired object frame after lock;
- left/right controller-reconstructed virtual object frames;
- last accepted robot IK ghost;
- left/right robot-reconstructed object frames.

Primary GUI fields:

- mode: `HAND_TELEOP`, `GRASP_READY`, `OBJECT_TELEOP`, or `FAULT_LOCKED`;
- `lock_blockers` or current command rejection reason;
- left/right palm translation and orientation residuals;
- operator closure translation and orientation error;
- robot object tracking and bimanual closure error;
- controller, chest, and object sample ages;
- lock session identifier and last accepted sequence.

Secondary fields include solve time, sample counts, and cumulative rejection
counts.

Buttons:

- `Place box between palms` for setup only while unlocked;
- `Enable grasp assist`;
- `Grasp lock`, enabled only in `GRASP_READY`;
- `Unlock` in `OBJECT_TELEOP`;
- `Reset fault`, which returns to unlocked hand teleoperation with recaptured
  hand offsets but does not create a grasp. Reset remains disabled until the
  chest, both controllers, robot state, and measured object source are healthy
  enough to construct those offsets.

## 19. Verification

### 19.1 Geometry unit tests

- wrist-to-palm and palm-to-wrist transforms round-trip;
- object grasp sites lie on the configured faces;
- palm translation and orientation residuals use contact frames;
- virtual-object construction is deterministic and right-handed;
- degenerate controller geometry is rejected by reason.

### 19.2 Approach tests

- assist weight is zero outside the outer radius;
- assist weight changes continuously and monotonically;
- assisted palm pose converges to the grasp site;
- orientation assist is inactive outside the capture region;
- readiness uses solved FK, not unachieved input targets;
- every failing gate appears in `lock_blockers`.

### 19.3 Transition tests

- lock is impossible before `GRASP_READY`;
- lock captures actual FK grasp transforms;
- first locked palm targets equal pre-lock FK palms;
- independent wrist ownership stops after lock;
- unlock first targets equal the last locked FK palms;
- every new lock creates a new session;
- hard faults never auto-unlock or auto-recapture.

### 19.4 Fusion tests

- rigid equal controller motion reconstructs equal object poses;
- common translation, roll, pitch, and yaw produce the expected object delta;
- chest-common motion cancels;
- small disagreement is fused;
- warning disagreement reduces motion gain;
- blocked disagreement retains the entire last accepted target;
- one invalid controller does not trigger one-handed fallback.

### 19.5 Integrated ideal profiles

From `GRASP_READY`, run:

- zero-motion lock continuity;
- `+/-X`, `+/-Y`, and verified `Z` translation;
- verified object roll, pitch, and yaw;
- combined translation/rotation;
- round-trip to the capture pose;
- deliberate controller separation/twist;
- unreachable object command;
- unlock and independent-hand continuation.

Every accepted profile must preserve immutable robot grasp transforms, satisfy
both object tracking gates, and keep operator closure within the configured
limit. Every rejected profile must retain the complete last-success robot and
object targets.

## 20. Acceptance Criteria

The delivery is complete when the Viser simulation demonstrates:

1. independent hand teleoperation into a visible box approach;
2. continuous soft alignment with no hard snap;
3. `Grasp lock` enabled only from solved palm-contact eligibility;
4. numerically zero first-step jump at lock;
5. rigid two-controller object motion after lock;
6. atomic bimanual/waist IK driven by the fused object delta;
7. explicit operator and robot closure diagnostics;
8. retained last-success targets for all rejected samples;
9. numerically zero first-step jump at unlock;
10. no DDS, LowCmd, MuJoCo actuator, or physical-robot command object created.

Passing this delivery does not claim camera, tracker, dynamics, contact, grasp
force, or real-robot readiness.
