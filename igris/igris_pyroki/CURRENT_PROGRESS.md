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
- LowState IMU conversion and guarded real-robot GUI contracts.

The full 259-test suite contains a long bimanual trajectory dry-run that exceeds
the current command runner's single-call wait window. Relevant suites are run in
bounded groups and their exact results must be recorded at each handoff.

## Next recommended design step

Keep this implementation as the ideal-pose kinematic baseline. Next define:

1. ArUco camera calibration and marker-to-object measurement procedure.
2. Pose latency, jitter, noise, dropout, timeout, and filter acceptance.
3. Torque model, torque-margin definition, and nullspace priority.
4. MuJoCo acceptance using the actual joint PD/MIT loop before any physical
   robot command path is enabled.
