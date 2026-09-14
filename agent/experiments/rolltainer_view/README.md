# Rolltainer research experiments

최신 물류 작업 사이클 재생은 [CYCLE_REPLAY.md](CYCLE_REPLAY.md)를 사용합니다.
다음 명령은 저장된 인식·촉각 입력만 읽는 CPU 재생입니다.

```bash
python experiments/rolltainer_view/render_cycle_sequence_video.py \
  --data-root /path/to/rolltainer-recording \
  --out artifacts/cycle-replay
```

아래에는 초기 시야·기하·인식 실험의 기록과 실행법을 보존합니다.
외부 로봇 모델, 카메라, GPU 또는 별도 데이터가 필요한 실험은 최신 재생과 구분합니다.

## Rolltainer placement: static visibility probe

Run from the Robot Agent workspace:

```bash
python experiments/rolltainer_view/probe.py
```

This research probe uses MuJoCo, NumPy, SciPy and OpenCV. It reads the existing
IGRIS MJCF and drawing camera configuration without modifying their source project.
Results are regenerated in `results/`. No hardware or VLA interface is used.

## Inputs and explicit assumptions

- Target box: 230 mm lateral × 151 mm fore-aft × 60 mm high.
- Rolltainer: 800 mm wide × 1100 mm deep × 1700 mm tall, open front.
- Existing load: solid level block with top at 860 mm. Actual box seams,
  unevenness, deformation, wheels and exact cage geometry are not modeled.
- Placement target is centered laterally, 150 mm behind the rolltainer front.
- Front edge world X: 200, 300, 450, 600 mm relative to the source robot frame.
  These are assumed placements, not measured torso-to-cart clearances.
- Source fixed-base robot; waist and neck at zero. Camera world height is
  1473.388 mm in this model. The camera drawing prior uses downward pitch 54°.
- RGB projection: nominal 42° vertical FOV, rendered at 640×360.
- Actual arm geometry/kinematics, but RCV hands hidden. Two assumed 80×24×90 mm
  clamp pads replace them. Their centers are wrist-local (0, 0, -100) mm.
- Approach: box 60 mm closer and 120 mm above the final pose. Release snapshot:
  each pad 100 mm farther laterally and 50 mm toward the robot. No transition
  trajectory, clamp force or physics is simulated.

## Observations from this run

At front X=200 mm, all three arm IK snapshots fit the requested pad positions
and orientations to numerical tolerance. All 315 sampled target top-face points
are visible **under the renderer clipping convention**. The rendered target
occupies about 34,310 pixels during approach and 21,194 after placement.

Around the target, sampled support visibility is approximately 30% during
approach, 78% after placement, and 86% after lateral hand clearance. Approach
and placement sample domains differ slightly due to clipping the neighborhood
at the cart front; the placed/clear comparison uses exactly the same domain.

At front X=300 mm, placed pad error is about 27 mm per hand and orientation
error about 7.9°. At 450/600 mm, errors are much larger. These sampled IK failures
do not prove no other posture can reach; torso and wrist choices were fixed.
They must not be presented as executable placements.

## Critical optical-path limitation

The drawing-derived camera lies inside the nominal head shell in this MJCF.
An unclipped center ray hits the head before reaching the box. The RGB renderer
near plane (~32.6 mm) clips that shell, making a plausible ego image. Visibility
sampling starts at the same near plane to agree with the image. The report
records both conventions, including the raw first-hit body and distance.

Therefore this is evidence of **conditional framing**, not confirmation that
the modeled physical camera aperture is unobstructed. Verify optical center,
head datum and actual camera opening before claiming real visibility.

No stereo depth, minimum reliable sensor distance, reflection, condensation,
detector/tracker performance, contact, collision, torque or balance validation
is included. The bright target color is illustrative; no visual detector was
evaluated. IK residuals are pose-fit checks, not motion feasibility checks.

## Outputs

- `results/front_200_sequence.jpg`: external and ego snapshots, left to right
  approach / placement / hand clearance.
- `results/overview.jpg`: all four front-distance conditions.
- `results/report.json`: assumptions, provenance hash, per-frame counts,
  sampled visibility, raw optical-path hits and IK residuals.
- `results/scene.xml`: regenerated scene with absolute source mesh paths.

The next useful check is real ego RGB-D at the placed/hand-clear stages,
including the calibrated camera pose and actual clamp geometry.

## RGB-D shadow replay (second iteration)

```bash
python experiments/rolltainer_view/replay.py
python experiments/rolltainer_view/replay.py --replay-only
python -m unittest discover -s experiments/rolltainer_view -p test_shadow.py
```

`replay.py` generates seven 4.9-second, 10 Hz sequences and stores actual
rendered RGB/depth arrays, intrinsics, camera transform and pad FK in NPZ files.
The second command consumes only those saved arrays. `shadow.py` receives no
scenario labels, target pose, MuJoCo segmentation or completion annotations.
Target ground truth is stored separately and used only for error evaluation.

The baseline segments the distinctive red target and brown support by HSV,
associates successive target components in 3D, deprojects depth, checks the
known upright box size and estimates its top and support-plane heights.
It uses ideal synchronized root-from-camera transforms to compensate neck
movement. This is color-specific tracking, not a general object detector.

Temporal checks require 0.4 seconds of supported-looking placement, both pad
clearances at least 15 mm, then 0.8 seconds of continuous clear/stable evidence.
Movement exceeding 15 mm after placement is flagged until the episode is
reset. Missing observations revoke the candidate and reset dwell. Timestamp
gaps above 250 ms cannot count as observed stability. These are initial
research thresholds, not sensor-calibrated limits.

Observed development-scenario results:

- Normal and moving-head cases: visual placement-stop candidate at 1.7 s,
  visual completion candidate at 3.0 s.
- Hand-following and scripted lateral sliding: `PLACEMENT_MOVED`, no completion
  candidate at any time.
- One hand remains: waits for hand clearance, no completion candidate.
- Target occlusion and target depth dropout from 2.2 s: `UNCERTAIN`, no completion
  candidate. Occlusion is an injected image/depth patch, not a modeled obstacle.
- 343 total frames; center-position error on valid frames has a per-case median
  of approximately 2.1 mm, maximum below 3 mm. This is synthetic accuracy only.
- Five behavioral tests cover continuous dwell, unilateral contact, observation
  loss, motion after placement and non-contiguous/out-of-order timestamps.

All outputs retain `authority=NONE` and `task_done=false`. A visual completion
candidate does not confirm load transfer, physical release, target-cell identity
or full footprint support. The current shadow implementation is an independent
experiment and is not wired into the Stage-A executive or a VLA stop interface.

Additional limitations: inherited head-shell/near-clip issue; ideal extrinsics;
fixed robot root; upright box and level support; proxy clamp geometry; scripted
kinematic motion without contact dynamics. Depth uses 1 mm quantization and 2%
random invalid pixels, **not** a calibrated RealSense noise model. Similar-color
objects, tracker identity swaps, tilting boxes, real depth noise and moving-base
pose errors have not been evaluated. These seven scenarios are development
checks, not held-out accuracy estimates.

Files in `shadow_results/` include H.264 MP4 clips, sequence contact sheets,
per-frame observation/judgment traces, replay NPZ files and `summary.json`.

## RGB-only real-image probe (depth deferred by user)

```bash
python experiments/rolltainer_view/rgb_patch_probe.py
```

Uses two saved real-camera recordings: the September 9 box scene and September
10 floor scene. A visible printed lower-box face is manually initialized at
`(80,258,448,322)` in the first box frame. This is an experimental reference
surface, not a designation of the user's 230×151×60 mm transfer target.

SIFT reference matching plus RANSAC homography, inlier coverage and projected
polygon checks confirmed the patch in 19/20 box frames and 0/20 floor frames.
The rejected box frame remains `REFERENCE_NOT_CONFIRMED`; it is not filled in
with a prior position. All 40 records retain `task_done=false`, `stop_vla=false`.

This is an in-sample appearance sanity check. It does not validate general box
detection, continuous occlusion recovery, physical stability or reidentification
of similar boxes. The two recordings are separate sessions, not consecutive
frames of a box disappearing. Results and annotated frames are in
`rgb_only_results/`. Existing production observer/executive modules and remote
camera settings were not changed in this iteration.
