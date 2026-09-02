# Advisory Hand-Teleop and Grasp-Lock Design

Date: 2026-09-02

Status: approved

Target branch: `feat/igris-palm-facing`

## 1. Purpose

Restore direct two-hand ownership in the live grasp Viser simulation and make
kinematic quality errors observable without preventing exploratory motion. The
operator must be able to move both hand targets throughout `HAND_TELEOP`, see
the best collision-free IK candidate, and request a visible 0.8-second
alignment from the current FK hands to box-size-derived contact poses before
the system captures the rigid grasp.

This remains a simulation-only change. It does not weaken the existing real
robot command gates and does not create DDS or LowCmd publishers.

## 2. Problem in the current flow

Three independent concepts are currently coupled:

1. `GRASP_READY` is represented as a command-ownership mode even though it is
   only an assessment of the current hand/object relationship.
2. Grasp assist modifies both operator targets near the box, reaching full
   authority inside 3 cm. This removes direct controller ownership precisely
   where the user needs to explore a grasp.
3. The IK candidate is discarded when hand residual exceeds 8 mm or 0.08 rad.
   Those quality thresholds are stricter than the separate grasp-ready
   thresholds, so a finite, useful candidate can be held before the operator
   can inspect it.

The result is a viewer that can remain visually frozen in `HAND_TELEOP` even
though the operator is moving both controls.

## 3. State and ownership model

Only states that change command ownership remain modes:

```text
HAND_TELEOP -- Lock --> GRASP_ALIGN -- alignment complete --> OBJECT_TELEOP
     ^                    |                                      |
     +-- alignment fail --+------------- Unlock ----------------+

HAND_TELEOP, GRASP_ALIGN, or OBJECT_TELEOP -- source hard fault --> FAULT_LOCKED
```

- `HAND_TELEOP`: left and right controller deltas independently own the left
  and right wrist targets.
- `GRASP_ALIGN`: after an explicit Lock request, a minimum-jerk interpolator
  owns both wrist targets for 0.8 seconds and moves them from current solved FK
  to the box-size-derived contact poses.
- `OBJECT_TELEOP`: the fused controller-derived object delta owns one rigid
  pair of hand targets.
- `FAULT_LOCKED`: invalid or discontinuous source state prevents further
  updates until explicit reset.

`GRASP_READY` is removed from `LiveGraspMode`. Readiness becomes diagnostic
metadata and never changes target ownership:

```text
grasp_readiness = FAR | NEAR | ALIGNED
```

The initial exploratory thresholds are configurable and default to:

- `NEAR`: both palm position residuals at or below 50 mm;
- `ALIGNED`: `NEAR` plus both palm orientation residuals at or below 45 deg.

These classifications are advisory. They color guides and explain the current
geometry but do not enable, disable, accept, or reject a command.

## 4. Hand-teleop target ownership

In `HAND_TELEOP`, the raw torso-relative controller motion is always the IK
target. The grasp approach controller must not replace or blend that target.

The existing grasp sites remain visible as suggested contact frames. The
existing grasp-assist checkbox is replaced by a display-only guide toggle, or
removed if the same information is already clear from the grasp-site frames.
`Place controllers at grasp sites` remains a simulation convenience that moves
the two draggable controls once. It does not create a persistent controller,
trajectory, lock, or target override.

This preserves the invariant:

```text
while mode == HAND_TELEOP:
    operator controller motion is the sole hand target source
```

## 5. Best-effort IK acceptance

Solver output is separated into hard validity and quality diagnostics.

Hard rejection conditions:

- non-finite joint or FK values;
- solver/numerical invalidity that produces no usable candidate;
- joint values outside the model's hard limits after bounded projection;
- self-collision penetration according to the existing collision model;
- invalid, stale, discontinuous, or session-inconsistent source data.

Advisory quality conditions:

- hand position residual;
- hand orientation residual;
- object tracking residual;
- bimanual closure residual.

A finite, joint-valid, collision-free candidate is displayed and becomes the
next IK seed even when advisory residuals exceed their thresholds. This avoids
repeatedly solving from a stale accepted configuration and allows the ghost to
show the reachable approximation continuously.

The result contract must distinguish:

- `candidate_valid`: whether the configuration may be displayed/seeded;
- `quality_ok`: whether all configured residual targets are met;
- `warnings`: advisory residual names and values;
- `hard_reasons`: conditions that caused the candidate to be rejected.

The GUI must not label an advisory residual as `IK_BLOCKED`.

## 6. Contact alignment and explicit grasp lock

In simulation, Lock represents a request to complete the grasp. The user owns
both hands until the button press. The system then temporarily owns both hand
targets, aligns them to the nominal contact poses derived from the current box
dimensions, and captures the grasp only after alignment finishes.

The lock button is available when:

- VR/controller and object samples are valid and fresh;
- the current robot configuration and FK are finite;
- the current candidate is not hard-rejected.

At the button press:

1. freeze the current solved-FK wrist poses as the interpolation start;
2. compute both palm contact poses with `PalmContactModel.grasp_palms()` and
   convert them to wrist poses;
3. enter `GRASP_ALIGN` and ignore subsequent controller pose changes for hand
   target generation;
4. interpolate translation linearly with the minimum-jerk scalar
   `10u^3 - 15u^4 + 6u^5` and interpolate rotation with quaternion slerp;
5. solve one atomic bimanual candidate at every viewer update;
6. after 0.8 seconds, capture the rigid transforms from the final solved FK
   and enter `OBJECT_TELEOP`.

At completed alignment, capture:

```text
T_object_left_hand  = inverse(T_world_object) * T_world_left_hand
T_object_right_hand = inverse(T_world_object) * T_world_right_hand
```

Position and orientation residuals remain advisory during alignment. A finite,
joint-valid, collision-free candidate continues the transition even when the
contact pose is only approximately reached. A self-collision or unusable
candidate cancels the pending lock, creates no grasp record, recenters the
controller reference at the retained configuration, and returns to
`HAND_TELEOP` with an explicit alignment failure reason. Source-integrity hard
faults still enter `FAULT_LOCKED`.

Unlock from `OBJECT_TELEOP` releases both rigid grasp records, recenters the
current controllers against current solved FK, and returns ownership to
`HAND_TELEOP` without a first-frame jump.
Unlock during `GRASP_ALIGN` cancels the pending alignment without creating a
grasp record, recenters in the same way, and returns to `HAND_TELEOP`.

## 7. Object-teleop behavior

`OBJECT_TELEOP` preserves rigid bimanual ownership and atomicity. Both hand
targets still come from one desired object pose and one captured pair of
object-to-hand transforms.

For simulation feasibility review, a finite, joint-valid, collision-free
bimanual candidate is displayed even when object tracking or closure residual
is above its quality threshold. Both arms are accepted together; there is no
per-arm partial acceptance. A hard rejection retains the last hard-valid
complete configuration.

ArUco measurement remains separate from the controller-derived desired object
pose in the future real system. The current Viser marker continues to simulate
that measurement boundary only.

## 8. GUI diagnostics

The primary panel fields are:

- `Mode`: `HAND_TELEOP`, `GRASP_ALIGN`, `OBJECT_TELEOP`, or `FAULT_LOCKED`;
- `Control owner`: `left+right controllers`, `contact aligner`, `fused object`,
  or `none`;
- `Alignment`: elapsed time, normalized progress, or `inactive`;
- `Candidate`: `VALID` or `HARD_REJECTED`;
- `IK quality`: `OK` or `ADVISORY`;
- `Grasp readiness`: `FAR`, `NEAR`, or `ALIGNED`;
- `Warnings`: residual names with left/right values;
- `Hard reasons`: only genuine rejection or source-integrity reasons.

The ghost visually follows every valid candidate. Suggested grasp sites remain
separate frames so the user can compare the requested, solved, and suggested
poses without losing controller ownership.

### Handle origin colors

Viser 1.1.x does not expose a center-color property for transform controls.
Each editable handle therefore owns a non-interactive child frame at local
identity with `show_axes=False`, a visible `origin_radius`, and a role-specific
`origin_color`. Scene-tree inheritance makes the marker follow its parent
without a pose-copy loop.

Use high-contrast solid color families. For paired hand roles, left is the dark
variant and right is the light variant:

- controller: dark blue / light blue;
- contact pose: dark red / light red;
- raw hand target: dark violet / light violet;
- solved palm: dark green / light green;
- measured object and desired object: teal and orange;
- torso/chest reference: neutral grey.

No role marker uses the default yellow origin color. Child role markers have
no click callback and do not take input ownership from the parent transform
control.

## 9. Testing and acceptance

Automated tests must prove:

1. Moving either controller in `HAND_TELEOP` changes its corresponding raw
   target regardless of grasp readiness.
2. Enabling visual grasp guidance does not modify either raw target.
3. A collision-free candidate with excessive position/orientation residual is
   displayed, retained as the next seed, and reported as advisory.
4. A self-colliding or non-finite candidate is hard-rejected and does not
   replace the last hard-valid configuration.
5. `GRASP_READY` is not a `LiveGraspMode`; readiness changes do not change
   control ownership.
6. Lock enters `GRASP_ALIGN`, follows the 0.8-second minimum-jerk contact path,
   and captures only the final solved-FK object-to-hand transforms.
7. A hard alignment failure creates no grasp record and returns to
   `HAND_TELEOP`; Unlock recenters without a jump.
8. Object teleop remains atomic while reporting tracking and closure residuals
   as advisory.
9. Every handle role marker inherits its parent pose, uses the specified color
   family, and no role marker is yellow.
10. The CLI remains DDS-free and creates no LowCmd publisher.

Manual Viser acceptance checks:

- freely move each hand around and near the box without snapping or freezing;
- observe the ghost continue with the closest collision-free IK candidate;
- inspect readiness and residual changes without losing hand control;
- press Lock near the box, observe the 0.8-second contact alignment, then move
  the object in `OBJECT_TELEOP`;
- Unlock and confirm both controllers regain hand ownership without a jump;
- visually distinguish every origin marker role and left/right pair;
- confirm a deliberate collision causes a hard hold with an explicit reason.

## 10. Non-goals

- physical contact or force closure;
- automatic search for an optimal grasp pose;
- gripper actuation;
- relaxing self-collision or hard joint limits;
- changing real-robot trajectory, activation, DDS, or LowCmd safety gates;
- claiming that advisory simulation behavior is safe for hardware execution.
