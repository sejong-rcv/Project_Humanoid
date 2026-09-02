# IGRIS PyRoki Current Progress

Snapshot date: 2026-09-02
Development branch: `feat/igris-palm-facing`

## Current implemented path

The latest simulation-only manipulation path is:

```text
left/right 6D wrist targets
  -> optional soft palm-facing orientation relation
  -> arm-first bimanual PyRoki IK
  -> gentle waist-yaw following
  -> reach-dependent waist-pitch assistance
  -> SDK-order q
  -> DDS-free Viser kinematic ghost
```

- The arm-only stage is solved before waist pitch is recruited.
- Viser starts with `Palm-facing` enabled at full weight. Its comparison toggle
  ramps the orientation relation on/off over `0.50 s`.
  Both `hand_root` local `+X` palm normals are aimed toward the other hand. Their
  local `+Z` finger directions are also aligned to one shared projected direction,
  removing differential wrist twist so the complete palm planes face each other.
- Palm-facing is disabled automatically below `0.12 m` hand separation. Joint
  limits and self-collision remain authoritative.
- Waist yaw responds to small common hand-turn motion with a conservative follow gain.
- Waist pitch assistance is zero through a `0.75` arm-reach ratio and transitions
  smoothly to full assistance at `0.90`.
- Waist roll, both legs, neck, and gripper joints remain fixed to the input
  configuration.
- The old fixed-waist workspace is advisory in this mode. Joint limits,
  self-collision, and hand-pose residuals determine `SOLVED` versus `IK_BLOCKED`.
- `igris-waist-assisted-viser` does not construct CycloneDDS, a LowCmd writer,
  MuJoCo dynamics, or a real-robot session.

Run the current preview with:

```bash
igris-waist-assisted-viser
```

or without opening a browser:

```bash
igris-waist-assisted-viser --no-browser --port 8080
```

## Object-centric grasp-lock simulation

The ideal-pose object path is now:

```text
Viser virtual ArUco marker pose
  -> marker-to-object transform
  -> explicit Capture grasp & lock
  -> fixed object-to-left/right-hand transforms
  -> atomic waist-assisted bimanual IK
  -> left/right reconstructed object and closure diagnostics
  -> DDS-free Viser kinematic ghost
```

- `Place object between palms` initializes a robot-aligned virtual box at the
  midpoint of the current FK hands.
- `Capture grasp & lock` records the current object-to-hand transforms. Locked
  solves disable the palm-facing rewrite so these captured transforms remain
  authoritative.
- Both hands are generated from one object sample and accepted atomically.
  Rejected IK keeps the last accepted blue ghost and reports
  `OBJECT_IK_BLOCKED`; invalid ordering/session state produces `FAULT_LOCKED`.
- Each actual solved hand independently reconstructs the object pose. Left,
  right, and bimanual closure translation/orientation errors are reported.
- Deterministic ideal-pose profiles validate X/Y/Z translation, roll/pitch/yaw,
  combined motion, round trip, and atomic unreachable rejection. From the home
  grasp, verified downward translation is `-0.010 m` and verified roll is
  `+/-0.03 rad`; larger tested values exceeded unchanged solver residual gates.

Run the object-centric preview with:

```bash
igris-object-teleop-viser --no-browser --port 8080
```

## Live VR grasp-lock simulation

The new interaction path models a user approaching a box with two independent
ideal VR controllers and changing ownership only when the user explicitly locks:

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

- Wrist-to-palm transforms and box-relative left/right grasp sites are explicit.
  The packaged preview no longer fabricates a perfect initial grasp: it uses the
  configured contact frames directly.
- At startup the box center is placed once at `+0.35 m` on the initial robot
  torso X axis and then remains fixed in the world. The controllers start at the
  default FK wrists, so the initial mode is `HAND_TELEOP`, not `GRASP_READY`.
- Before lock, each controller owns one hand. Soft position/orientation alignment
  begins only inside the configured approach envelope, while readiness is decided
  from solved FK rather than requested targets.
- `Grasp lock` is enabled only in `GRASP_READY`. The transition captures both
  controller-to-virtual-object transforms and the robot object-to-hand transforms
  without changing the accepted joint configuration.
- After lock, common rigid controller motion defines one desired object delta.
  Controller disagreement is scaled in a warning band and rejected atomically at
  the closure gate. Rejected updates retain the complete last accepted joint
  command and object ghost.
- Unlock recenters independent hand control at the current accepted pose, also
  without a first-step jump. Invalid ordering or a changed source session enters
  `FAULT_LOCKED` and requires an explicit reset.
- The Viser controls are an ideal kinematic source and ideal measured-object
  plant. They do not model camera noise, contact, force, transport, or actuator
  dynamics.

Run the live interaction preview with:

```bash
igris-live-grasp-viser --no-browser --port 8080
```

## Real-robot preparation already present on this branch

- The guarded Viser real-robot workflow starts monitor-only and requires explicit
  activation before LowCmd publication.
- Measured joint state is read from LowState and displayed on the solid robot.
- Pelvis-root visualization can use the embedded LowState IMU quaternion while
  removing current waist rotation and the configured torso-to-IMU mount.
- SDK/URDF joint routing remains name-based because waist joint order differs
  between the two representations.

These items are preparation and software-level validation. They do not constitute
completed real-robot validation for the new waist-assisted controller.

## Not implemented in the current object-centric path

The following intended stack is a roadmap, not the present implementation:

```text
object task and grasp-constrained bimanual IK  [implemented kinematically]
  -> torque-aware nullspace optimization
  -> rate / acceleration / increment limits
  -> q_des, dq_des, tau_ff
  -> joint PD or MIT control
```

Specifically:

- The current waist behavior is reach/hand-motion based; it is not torque-aware
  and does not compute torque margins, `J^T F`, or a nullspace torque objective.
- The DDS-free Viser path produces kinematic joint positions only. Existing
  MuJoCo PD utilities and real LowCmd `q/dq/tau/kp/kd` transport are separate
  paths and are not connected to this controller.
- OpenCV ArUco, camera calibration, marker latency/noise/dropout, physical
  contact, gripper force, and live VR/VIVE input have not been connected.
- OpenVR/VIVE tracker acquisition, controller button bindings, real ArUco pose
  measurement, sensor timestamps, and VR-to-robot calibration are unimplemented.
- MuJoCo contact and actuator dynamics are not connected to the live grasp-lock
  path.
- The object-centric path has not been executed on the physical robot.

## Verification boundary

Focused tests cover:

- pitch-assistance blending at the `0.75` and `0.90` reach thresholds;
- small-motion waist-yaw recruitment;
- exact preservation of waist roll, legs, and neck;
- removal of the invalid fixed-waist hard gate in the waist-assisted viewer;
- local `+X` palm-normal alignment, minimum-separation disablement, GUI weight
  ramp, palm-angle error, and hand-separation diagnostics;
- DDS-free CLI help and Viser startup/diagnostics contracts;
- grasp-lock capture, ordered object samples, atomic rejection, reconstructed
  object/closure metrics, and ideal object-motion profiles;
- live hand-to-object approach, solved-FK readiness, zero-jump lock/unlock,
  rigid two-controller X/Y/Z and roll/pitch/yaw profiles, closure disagreement,
  unreachable-object rejection, and source order/session faults;
- LowState IMU conversion and guarded real-robot GUI contracts.

The 2026-09-02 focused qualification passed in bounded fresh processes:

- live domain/API contracts: `30 passed, 3 subtests passed`;
- live real-solver profiles: `7 passed, 14 subtests passed`;
- object pose: `9 passed, 7 subtests passed`;
- object controller: `8 passed`;
- existing object profiles: `4 passed, 59 subtests passed`;
- waist assistance: `11 passed`;
- Viser GUI contracts: `17 passed`.

That is `69 passed, 83 subtests passed` for the non-GUI qualification plus
`17 passed` for the socket-using GUI contracts. A single-process aggregate run
was not used as evidence because accumulated JAX/PyRoki resources terminated the
runner after 69% without an assertion report; the same suites passed in the
bounded groups above. The full repository suite remains outside this feature
qualification boundary.

## Next recommended design step

Keep this implementation as the ideal-pose kinematic baseline. Next define:

1. VIVE/OpenVR source packets, controller-button lock binding, and VR-to-robot
   neutral calibration.
2. ArUco camera calibration and marker-to-object measurement procedure.
3. Pose latency, jitter, noise, dropout, timeout, and filter acceptance.
4. Torque model, torque-margin definition, and nullspace priority.
5. MuJoCo acceptance using the actual joint PD/MIT loop before any physical
   robot command path is enabled.
