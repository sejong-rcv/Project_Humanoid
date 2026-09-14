# IGRIS PyRoki core cleanup design

## Goal

`igris_pyroki` is still under development. Remove superseded simulation,
visualization, video, and benchmark entry points so the package foregrounds the
current object-centric bimanual grasp flow without disturbing the VR and real
robot work that will be connected later.

This is source-tree cleanup only. It does not build or publish a wheel, change
the package version, merge the feature branch, or push a commit.

## Preserved capabilities

- Core data types, robot assets, joint mapping, and bimanual/upper-body IK.
- Waist-yaw assistance, workspace checks, joint limits, and self-collision
  rejection.
- RCV friction-clamp contact frames, palm residuals, grasp approach,
  two-stage alignment, and object-centric IK.
- The `HAND_TELEOP -> GRASP_ALIGN -> OBJECT_TELEOP` ownership flow and
  `igris-live-grasp-viser`.
- VR neutral calibration, ZMQ transport, virtual tracker bridge, and the
  minimum GMR loader needed by that bridge.
- Real-robot LowState/LowCmd adapters, preflight, trajectory safety, telemetry,
  and `igris-real-viser`/`igris-real-preflight`.
- The existing rule that simulation and read-only preview do not implicitly
  create a real LowCmd publisher.

## Removed capabilities

Remove these obsolete or overlapping console scripts:

- `igris-waist-assisted-viser`
- `igris-object-teleop-viser`
- `igris-gmr-viser`
- `igris-gmr-mujoco`
- `igris-gmr-video`
- `igris-gmr-comparison-video`
- `igris-gmr-reference-video`
- `igris-vr-realtime-benchmark`

Remove their implementation modules when no preserved path imports them:

- Standalone bimanual, waist-assist, object-teleop, GMR replay, and realtime
  benchmark Viser modules.
- GMR MuJoCo replay and video-rendering modules.
- Examples and tests that exist only for the removed entry points.

The GMR trajectory loader remains because the virtual VR bridge uses it. The
general IK classes remain because they are library boundaries used by the live,
VR, and real-robot paths.

## Source and API cleanup

- Delete removed script declarations from `pyproject.toml`.
- Delete dead CLI functions and imports from `igris_pyroki.cli`.
- Delete removed GUI exports from `igris_pyroki.gui`.
- Remove public top-level exports only when their implementation is deleted and
  no preserved path consumes them.
- Remove the unused `sim` optional dependency group after confirming no
  preserved module imports MuJoCo.
- Prune README sections and commands for removed features. Keep one concise
  package overview centered on live grasp, VR preparation, and real-robot
  preparation.
- Do not rename surviving public types or reorganize the package into new
  directories during this cleanup.

## Validation

- Search for references to every deleted module, class, and console script.
- Import all preserved public APIs and CLI functions from the source checkout.
- Run focused test groups for core IK, palm/contact/alignment, live-grasp
  profiles, virtual VR bridge/neutral path, and mocked real-robot safety path.
- Run the remaining full test suite in bounded fresh processes if JAX resource
  use prevents one monolithic run.
- Run `git diff --check` and Python compile checks.
- Restart `igris-live-grasp-viser` and confirm it reaches its listening state.

## Completion boundary

The cleanup is complete when removed commands and modules have no remaining
references, all preserved-path tests pass, the live Viser starts, and the only
untracked pre-existing path remains `.codex/`. The result is shown to the user
before any push or merge.
