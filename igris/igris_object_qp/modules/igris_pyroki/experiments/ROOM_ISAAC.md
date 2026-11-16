# Room Isaac baseline — 2026-09-10

Set `ROOM_ISAAC_SOURCE` to the external `room_real2sim/run_isaac.py` and
`ROOM_ISAAC_SCENE` to its `room_corner_igris.usd`. That USD is the approved
test environment (90 degree corner, 20 cm floor-origin
distance to each front face, 920 x 700 mm rolltainer). This replaces the
previous 8098 schematic as the environment reference, not as a physical survey.

From this package directory:

```bash
bash scripts/run_room_isaac.sh                  # 5 seconds PhysX + four camera PNGs
bash scripts/run_room_isaac.sh --physics-only   # 5 seconds PhysX, no capture
bash scripts/run_room_isaac.sh --gui            # native Isaac window; initially stopped
```

Each launch prints a new `igris_experiments/room_isaac_*` output directory.
Default runtime: IsaacLab's existing Python / Isaac Sim 5.1.0.0.
Set `IGRIS_ISAAC_PYTHON` to the IsaacLab Python when it is not on `PATH`. The supplied source was written
for 6.0. The read-only adapter handles optional engine selection, annotator
detach by path, and the legacy close signature. No packages were changed.
The original USD and runner remain untouched. This launcher has no DDS or
PyRoki imports and does not command hardware.

## Fresh baseline

`igris_experiments/room_isaac_1oYoKv/simulation_validation.json`:
240 Hz / 5 seconds, process exit 0, `pass=true`, four renders saved.
38 boxes remained stacked; maximum displacement from authored pose 1.994 mm.
Free-base robot pelvis moved 25.663 mm and remained upright by the supplied
height/orientation criterion. These are neutral-drive results, not manipulation
or long-duration balance validation. The original stage has unusually stiff
leg/waist drives (20000 / 1000); this is not real-robot PD equivalence.

An earlier render run (`room_isaac_c8ApBG`) failed at annotator detach and
shutdown; retain it as failure evidence, not a passing result. The subsequent
physics-only run (`room_isaac_UdlC8O`) also emitted shutdown API errors and is
not the clean baseline even though its process reported exit 0.

## Measured snapshot / pregrasp screen — 2026-09-11

```bash
bash scripts/run_room_isaac.sh --physics-only --capture-ik-state
# Use ik_snapshot.json from the output directory printed above:
bash scripts/run_room_pregrasp.sh /absolute/path/ik_snapshot.json --box Pallet_Cap
```

`experiments/room_isaac_capture.py` reads all 31 articulation q in radians by
joint name and pelvis/torso/hand-root world poses after settling. It exports
all 213 environment colliders: 156 cubes and 57 cylinders enclosed as OBBs.
222 individual robot mesh OBBs follow the nearest movable body; USD fingers
stay in the captured geometry, independent of PyRoki's default finger angles.
Unrecognized environment colliders prevent the offline checker from running.

`experiments/check_room_ik.py` checks USD/URDF FK before candidate solving.
It keeps waist/legs/neck fixed, uses the approved edited self-collision model,
and tests two horizontal box-face directions with elbow seeds 0/-60/-90 deg.
Palm centers use hand-root +Z 0.125 m, +X inward, left -Y/right +Y up, with
50 mm pre-contact gap. A candidate must pass endpoint IK, 5 mm environment
clearance, self-collision path and a 0.5 degree sampled joint path screen.
These OBB tests are conservative geometric screens, not exact mesh distance.
Environment collision is NOT yet an optimization cost or a detour planner.

Fresh snapshot: `igris_experiments/room_isaac_Pnn1nV/ik_snapshot.json`.
Capture process exit 0. Max FK position error 1.18e-7 m and orientation
1.96e-7 rad. Initial environment lower-bound clearance 26.857 mm.

- `pregrasp_report.json`: original Pallet_Cap run, 6/6 rejected. Better family
  has left position residual 18.55 mm and self-collision; thumb OBB overlaps
  the target box. Total 14.15 s, first solve including compile 10.74 s,
  later solves 0.074–0.248 s (not realtime performance validation).
- `pregrasp_Pallet_C1_L4.json`: nearby lower box, 6/6 rejected. Forearm or palm
  OBB intersects the cap or neighboring carton; IK also fails.
- Both reports keep `execution_allowed=false`. No candidate was sent to Isaac
  drives, no GUI motion/trajectory controller and no hardware path were added.

## Environment optimization + waist yaw — 2026-09-11

```bash
bash scripts/run_room_pregrasp.sh /absolute/path/ik_snapshot.json --environment-ik
bash scripts/run_room_pregrasp.sh /absolute/path/ik_snapshot.json --environment-ik --staged --gap-m .10
```

`experiments/room_environment_ik.py` adds differentiable OBB environment and
self-collision residuals to the pose objective. Fifteen variables: waist yaw
and 14 arm q. All other joints are retained exactly. Three nearest obstacles
per robot mesh are refreshed for three bounded least-squares rounds. JAX
provides the Jacobian; SciPy applies joint bounds. Full 213-obstacle checks
remain mandatory after solving; active-pair costs alone cannot authorize a
path. This is a local search, not a completeness guarantee or a timing gate.

The same snapshot produced six rejected 50 mm gap candidates. The better
family still had up to 23.52 mm position error, 0.2253 rad orientation error,
and a -0.848 mm environment OBB gap at left forearm / rolltainer side tube.
`pregrasp_Pallet_Cap_environment.json` stores the detailed results.

The 100 mm gap trial also rejected six candidates and a lifted-hand
intermediate target (+80 mm X, +150 mm Z in pelvis frame). This target was
not a successful preset; it is saved only as a failed search attempt in
`pregrasp_Pallet_Cap_environment_staged_gap100.json`.

**Additional start-state blocker:** the original snapshot has approximately
-0.64 mm self-proxy clearance at left hand-root / left hip-bracket, although
the *environment* OBB gap is +26.857 mm. Thus its first path sample does not
meet the existing 5 mm self-clearance gate. No thresholds were relaxed,
collision shapes shrunk, or robot/scene poses altered to hide this issue.

No new motion was sent to Isaac or hardware. Next isolate start-state
hand/hip proxy versus actual geometry, then establish a collision-valid
initial preparation state before further route search. Rejected candidates
do NOT prove the task unreachable. The open GUI is unchanged and does not
automatically consume offline candidate files.
# Shoulder-back / elbow-fold route probe (2026-09-11)

## Follow-up: mesh refinement and folded IK seeds

The original coarse-proxy rejection below is retained for comparison. A new,
explicit `--mesh-refinement` mode certified the shoulder-first folding segment
on the same frozen snapshot without lowering the 5 mm gate:

```bash
bash scripts/run_room_fold.sh igris_experiments/room_isaac_Pnn1nV/ik_snapshot.json \
  --mesh-refinement --order shoulder_first
bash scripts/run_room_pregrasp.sh igris_experiments/room_isaac_Pnn1nV/ik_snapshot.json \
  --environment-ik --folded-seeds
```

- Folding: 242 samples, all accepted, minimum self clearance **5.016 mm**,
  minimum environment separation **26.857 mm**. This is nominal sampled
  kinematics only; the very small margin above 5 mm is not hardware readiness.
- `fold_shoulder60_elbow-60_refined_shoulder_first.json` contains every q,
  original proxy distance, refined pair evidence, and full environment check.
  `execution_allowed` remains false. No Isaac dynamics/playback was executed.
- Folded endpoint IK seeds: 12 candidates in 19.74 s, none accepted. Best
  position residuals were 9.33/23.52 mm; its left forearm OBB still overlaps
  `Rolltainer/Chassis/Side1_Tube0` by the SAT test. Folded **seeding** is not
  a waypoint/path planner and does not prove a route to the grasp target.

`room_mesh_certificate.py` exports all 164 mesh pieces attached to the two hip
brackets and two wrist connectors, using the captured local transforms (not
unsettled authored USD body transforms). The exported `hip_hand_meshes.npz`
and JSON metadata bind to the snapshot and archive hashes. Export runs with
Isaac's USD Python libraries; it opens no simulator and does not edit the USD.

For same-side hip/hand proxy pairs only, the offline checker first proves
separation of the complete mesh-piece convex hulls. If that separation is
positive but under 5 mm, a recursive triangle partition gives tighter convex
cells. Every original triangle belongs to a cell; no mesh regions are removed.
Plane gaps are recomputed from vertices independently of optimizer status.
Possible overlap/containment is rejected, not treated as a surface-distance
pass. All other self pairs and all environment checks remain unchanged.

The single-hull lower bounds of 3.10/2.94 mm were inconclusive, **not measured
physical clearances**. The more detailed hip/palm cell check certified
6.75/6.71 mm for those visual meshes; the full 164-piece check is the evidence
used by the refined folding result. The actual global minimum along the route
remains 5.016 mm. Geometry refinement was not enabled for the endpoint IK cost.

Remaining: find a feasible grasp-target configuration and a collision-checked
connection from the folded posture, then separately validate simulation tracking.

## Original coarse-proxy probe

User-proposed intermediate posture: retract shoulders first, fold elbows, then
approach the carton. This probe checks only the **retraction/folding segment**;
it does not yet establish a path from the folded posture to the grasp target.

```bash
bash scripts/run_room_fold.sh igris_experiments/room_isaac_Pnn1nV/ik_snapshot.json
```

Only SDK joints 15/22 (shoulder pitch) and 18/25 (elbow pitch) change;
all other captured joints remain exact. Defaults are shoulder +60 deg and
elbow -60 deg, with 0.5 deg maximum sampling steps. +60 deg is the shoulder
model limit, not a deployment preset. Report contains every sampled q and
clearance, includes the initial state, and always sets `execution_allowed=false`.

Measured offline results in `fold_shoulder60_elbow-60.json`:

- Folded endpoint: self proxy clearance 7.86 mm, environment OBB clearance
  38.68 mm; both exceed the existing 5 mm screen.
- Shoulder-first and simultaneous routes: environment minimum 26.86 mm;
  self minimum -0.637 mm at the captured initial hand/hip proxy pair.
- Elbow-first route: environment minimum -159.29 mm and self minimum -24.61 mm.
  Negative OBB distances indicate bounding-shape overlap, not measured mesh
  penetration depth.
- All routes remain rejected by the full existing screen. No initial sample
  is skipped and no collision shapes or thresholds are relaxed.

Additional initial-state shape check: the captured left hip OBB versus all
left wrist/fixed-hand mesh OBBs has a positive separation lower bound of
0.825 mm. This does not certify the required 5 mm margin and is not a reason
to bypass the self-collision gate. Narrower geometry validation remains needed.

No Isaac motion playback, balance/contact validation, or hardware commands
were performed by this probe. `tests/test_room_fold.py` protects fixed joints,
sampling/ordering, and rejection of an invalid start despite a valid endpoint.
