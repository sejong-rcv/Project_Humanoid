# Advisory Hand-Teleop and Grasp-Lock Design

Date: 2026-09-02

Status: proposed for user review

Target branch: `feat/igris-palm-facing`

## 1. Purpose

Restore direct two-hand ownership in the live grasp Viser simulation and make
kinematic quality errors observable without preventing exploratory motion. The
operator must be able to move both hand targets throughout `HAND_TELEOP`, see
the best collision-free IK candidate, and explicitly capture the current
object-to-hand relationships without first matching one predefined grasp
orientation.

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
HAND_TELEOP -- explicit grasp lock --> OBJECT_TELEOP
     ^                                  |
     +----------- explicit unlock ------+

HAND_TELEOP or OBJECT_TELEOP -- hard fault --> FAULT_LOCKED
```

- `HAND_TELEOP`: left and right controller deltas independently own the left
  and right wrist targets.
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

## 6. Explicit grasp lock

In simulation, grasp lock represents the user's assertion that the object is
already grasped. It therefore does not require the hands to match the nominal
grasp-site orientation.

The lock button is available when:

- VR/controller and object samples are valid and fresh;
- the current robot configuration and FK are finite;
- the current candidate is not hard-rejected.

At the button press, capture the actual current transforms:

```text
T_object_left_hand  = inverse(T_world_object) * T_world_left_hand
T_object_right_hand = inverse(T_world_object) * T_world_right_hand
```

`grasp_readiness` and palm residuals remain visible as warnings in the captured
record, but they do not block the lock. The capture is atomic for both hands.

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

- `Mode`: `HAND_TELEOP`, `OBJECT_TELEOP`, or `FAULT_LOCKED`;
- `Control owner`: `left+right controllers`, `fused object`, or `none`;
- `Candidate`: `VALID` or `HARD_REJECTED`;
- `IK quality`: `OK` or `ADVISORY`;
- `Grasp readiness`: `FAR`, `NEAR`, or `ALIGNED`;
- `Warnings`: residual names with left/right values;
- `Hard reasons`: only genuine rejection or source-integrity reasons.

The ghost visually follows every valid candidate. Suggested grasp sites remain
separate frames so the user can compare the requested, solved, and suggested
poses without losing controller ownership.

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
6. Explicit lock captures the current actual object-to-hand transforms while
   readiness is `FAR`, `NEAR`, or `ALIGNED`.
7. Object teleop remains atomic while reporting tracking and closure residuals
   as advisory.
8. The CLI remains DDS-free and creates no LowCmd publisher.

Manual Viser acceptance checks:

- freely move each hand around and near the box without snapping or freezing;
- observe the ghost continue with the closest collision-free IK candidate;
- inspect readiness and residual changes without losing hand control;
- lock from a non-nominal but visually plausible grasp and move the object;
- confirm a deliberate collision causes a hard hold with an explicit reason.

## 10. Non-goals

- physical contact or force closure;
- automatic search for an optimal grasp pose;
- gripper actuation;
- relaxing self-collision or hard joint limits;
- changing real-robot trajectory, activation, DDS, or LowCmd safety gates;
- claiming that advisory simulation behavior is safe for hardware execution.
