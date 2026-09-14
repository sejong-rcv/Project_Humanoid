---
name: robot-grasp-evidence
description: Inspect bilateral UMI-style grasp trajectory contracts and existing simulation evidence in Robot Agent. Use for relative pose chunks, grasp metrics or distinguishing IK results from contact success.
---

# Robot grasp evidence

Resolve the Robot Agent root from the user's path or this skill's resolved
location under `agent/skills/`. Read `experiments/umi_box_grasp/README.md` and
inspect the requested run's `umi_actions.json`, `metrics.json`, `trace.json` and
script hash before interpreting results. Artifacts are external to Git.

Primitive contracts in `experiments/umi_box_grasp/umi_box_grasp.py`:

- `encode_chunk` / `decode_chunk`: reconstruct a future world pose from the
  corresponding hand's fixed chunk-start anchor and relative SE(3) pose.
  Future waypoints are not incremental deltas to integrate recursively.
- `sample_poses`: interpolate the timestamped future poses.
- `ContinuousIK`: a MuJoCo-Jacobian solver tied to the current robot model,
  TCP, limits and solver settings; do not call it generic PyRoki validation.

The focused contract test is:

```bash
python experiments/umi_box_grasp/test_contract.py
```

First inspect imports and select an existing environment with the documented
dependencies. This test checks pose/chunk mathematics; it does not execute the
full physics experiment. Do not run `umi_box_grasp.py` merely to inspect an
existing result. A new dynamic simulation requires task-scoped authority and a
new output directory; preserve running processes and previous results.

For grasp evidence, connect hold-interval bilateral contact, table clearance,
slip and tracking errors to their actual trace timestamps. Inspect which
collisions were enabled, assumed friction, TCP/contact-pad definition, reset and
fixture constraints. A rising target or rendered box is insufficient evidence.

`robot_agent_skill.md` separately documents external IGRIS PyRoki wrist/palm
functions. Verify that external checkout and its API before reuse; the document
alone is not an implementation shipped in this project. Neither those pose
solutions nor this simulation grant live robot authority.
