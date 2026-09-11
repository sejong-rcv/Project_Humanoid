# UMI-style bilateral box grasp on IGRIS

This is a bounded **synthetic task-space demonstration → relative trajectory
chunks → continuous IK → torque-controlled MuJoCo** experiment. It does not
run a learned UMI policy or replay an actual human UMI recording.

The 16-second sequence approaches a 22 × 28 × 18 cm, 0.4 kg box, clamps its
sides, raises the palm targets 6 cm, holds, lowers, releases, and retreats.
The original `igris_pyroki` RCV-hand asset is loaded read-only. No DDS or robot
interface is imported. All generated assets live in this workspace.

## UMI-style contract

Each 0.25-second chunk contains future timestamped left/right SE(3) poses in
the corresponding hand's frame at the chunk start:

`T_world_tcp(t) = T_world_tcp(chunk_start) @ T_relative(t)`

These are relative trajectory poses, not step-by-step integrated deltas.
Future waypoints are retained and played at 60 Hz. `umi_actions.json` stores
the input and frame convention. The per-hand aperture channel is explicitly
`null`: the fixed RCV fingers do not implement UMI's parallel-gripper aperture.
Grasping here is a bilateral palm clamp, driven by the two EE trajectories.
Synthetic chunk anchors come from the demonstration; this is not a closed-loop
policy inference or observation-latency-matching experiment.

The TCP is hand-root offset `[0.040, 0, 0.145]` m, at the inner surface of a
declared contact-pad proxy. This is an experimental mounting definition,
not a measured robot TCP calibration.

## IK and simulation

`ContinuousIK` is a new warm-started damped least-squares solver using the
exact MuJoCo arm Jacobians. It uses four iterations per update, both 7-axis
arms, URDF joint limits with 0.005 rad margin, and a 1.5 rad/s command bound.
It reuses the IGRIS asset, but **does not benchmark the existing PyRoki/JAX
solver**. Fixed joints are held by simulated fixture constraints.

The 2100 Hz simulator interpolates the 60 Hz joint targets and applies
MIT-style position/velocity feedback plus simulated bias compensation,
clipped to the packaged actuator torque limits. The box is a free rigid body
with gravity and friction contacts. There is no weld or object pose playback
in the physics run. Robot state is assigned only at reset; the separate video
renderer replays recorded simulation states.

Contact pads use assumed friction 1.2 and elliptic friction cones. A comparison
with the initial contact solver exposed box slip/tilt and persistent table
contact. The final solver uses five no-slip iterations; acceptance requires
bilateral contact and table clearance during the raised hold, not merely a
visual upward displacement.

Robot mesh self-collisions and robot/table collision responses are disabled
in this derivative. Only the declared pads, box, and table participate in the
grasp contact model. This is not physical-hand fidelity, whole-body collision
validation, or hardware safety evidence. Contact-induced EE displacement is
expected because the palm targets intentionally compress 12 mm into each box
side to generate a clamping force; report this separately from free-space
tracking accuracy.

## Run

From `/home/tjkim/Documents/ChatGPT/Robot Agent`:

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public/python/.pixi/envs/default/bin/python \
  experiments/umi_box_grasp/umi_box_grasp.py \
  --output artifacts/umi_box_grasp_20260910/final --paced
```

Use `--no-video` for a physics-only run. The fixed source asset path is defined
by `PYROKI_ROOT` in the script. Runtime dependencies already available in that
environment: NumPy, SciPy, MuJoCo, OpenCV; video uses system ffmpeg and EGL.

Focused input-contract tests:

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public/python/.pixi/envs/default/bin/python \
  experiments/umi_box_grasp/test_contract.py
```

## Evidence

The `final` output directory contains the MP4, key frames, scene XML,
`umi_actions.json`, `metrics.json`, `trace.json`, and full-state `replay.npz`.
`metrics.json` includes the generating script hash. Timing is measured on this
machine for this one trajectory; rendering happens after the timing run.
`ik_deadline_misses` counts IK compute overruns. The separate
`scheduled_completion_misses` measures wall-clock completion of IK + physics
against each 16.67 ms deadline. Neither proves hard real-time scheduling or
sensor-to-real-actuator latency.

UMI references:
- https://umi-gripper.github.io/umi.pdf
- https://github.com/real-stanford/universal_manipulation_interface
