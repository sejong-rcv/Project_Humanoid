# Full-cycle observer draft (2026-09-10)

`APPROACH -> CHECK_GRASP -> TRANSPORT -> CHECK_RELEASE -> RETURN_HOME -> APPROACH`

Observation-only integration for `kimyg119/UMI_test_v1_20260910_173715`, revision
`a93878fbd7f3f4ca2c7028da88be51a10b49ffba`. No robot commands, VLA stop authority,
training promotion, or edits to historical labels. Every result is `UNREVIEWED`,
`training_eligible=false`, `task_done=false`.

## Current minimal task view (2026-09-11, v6)

`task_state_replay.py --out logistics_cycle_v6` reads the preserved v5 observer report and
adds separate `task_state`, `task_label`, and `task_state_source` fields. Direct zone
observations remain unchanged, including UNKNOWN. Task history supplies interpretation;
TRANSPORT_PENDING_LIFT is displayed as the inferred task "롤테이너로 이송", not as verified lift.
Unobserved lift, release-location uncertainty, physical success flags and training exclusion
are preserved. Unknown phase inputs can inherit the existing task state within a cycle;
without supporting history they remain UNRESOLVED. A new cycle resets this interpretation.

The v6 video shows only the task label, time, and original hand/box masks. It omits raw
UNKNOWN/status panels, IDs, tracked background points, counters, sensor values and the
five-step navigation strip. Necessary exceptions remain visible during release checking:
"릴리즈 · 위치 미확정" or "릴리즈 · 구역 오류 확인 필요". Complete diagnostics remain in JSON;
no earlier report/video or human labels are deleted. This change does not create new
physical lift evidence, improve detection recall, or issue any robot/VLA command.

Run `./dart_venv/bin/python -m unittest test_task_state_labels` for the six task-view tests.

## Inputs and interpretation

- Frozen `tactile_visual_fusion_v3` supplies DART hands/box evidence and fused tactile events.
- Same target reacquired before release remains one cycle; its movement anchor is preserved.
- Current transport start uses remembered confirmed grasp plus coherent horizontal background
  motion for 0.2s, following the planned fixed-head / torso-yaw-only workflow. EE displacement
  is retained as diagnostic output, not a transport-start gate.
- The future lift-tracker input is independent. Without it, motion only enters
  TRANSPORT_PENDING_LIFT, never confirmed TRANSPORT. No upward axis or box lift is invented
  from the current uncalibrated EE pose columns.
- Temporary visual occlusion and intermediate UNKNOWN zone do not erase task history.
  Explicit TRACK_LOST_UNRESOLVED blocks a *new* transport start until grasp reconfirmation;
  a previously established transport phase remains latched with uncertainty.
- Fusion release is required before return. Missing/unknown tracking never counts as release.
- User-approved home definition: empty-handed return to PALLET after release, not a
  particular EE pose. The empty post-release phase is RETURN_HOME without requiring EE travel.
- Home/return completion requires PALLET + valid stable background tracking from the same
  reference + no near-held box continuously for 0.5 seconds. Then latch APPROACH until a new
  grasp; moving hands do not send the observer back to RETURN_HOME.
- Unknown zone, missing/unstable tracks, reference switch, non-empty evidence and observation
  gaps reset the dwell. Legacy pose-home evidence cannot complete a return.
- Pose samples use latest `observation.sensor_bundle_time_s <= image_receive_time_s`,
  age <=0.1 seconds. No per-EE receive time or calibrated acquisition synchronization exists here.
- `APPROACH` before grasp is task intent, not an independently measured approach completion.
- Same-recording zone evidence is joined by dataset revision, frame and image-receive time.
  Missing zone inputs stay UNKNOWN. Old-video BootsTAP scores are not reused.
  `롤테이너로 이송` describes configured intent, not verified direction.
  Release outside the known rolltainer destination needs review; unknown zone is not success.

## Historical v1 replay (before the updated home definition)

`logistics_cycle_v1/preview.mp4`: H.264, 640x700, 970 frames, 97 seconds.
`report.json`, `events.csv`, `segments.csv`, `cycles.csv` are separate draft artifacts;
`provenance.json` hashes exact input reports, pose parquet, source video and integration code.
Report frame records carry video-relative seconds. Cycle summary `*_seconds` values are
image-receive-clock seconds, not video offsets.

10 fused grasp events become 6 cycle candidates plus 4 same-target reconfirmations.
Transport begins at video seconds 9.7, 25.7, 42.2, 56.9, 71.7, 87.0.
5 release candidates at 34.3, 49.3, 64.9, 79.4, 93.6 are followed by return-intent candidates
at 34.9, 49.9, 65.4, 79.9, 94.3. The first cycle is `RELEASE_UNRESOLVED`;
the other five are `HOME_UNRESOLVED` because home has not been defined.
These are algorithm outputs, not ground-truth accuracy or six successful transfers.

Tests: 12 full-cycle/alignment tests and 43 existing tactile/vision/zone/label tests pass.
Manually inspected transport, release and post-release transition images for cycle 2.
This historical output is preserved unchanged. Current code no longer uses its pose-home
definition; code hashes in historical provenance identify that earlier revision, not current code.

## Same-recording zone/stability adapter

`zone_tactile_probe.py` uses provisional PALLET frame 210 (7s, source pickup view) and
ROLLTAINER frame 510 (17s, destination release view). It excludes exact DART hand/arm masks
and the manipulated box mask, samples all 70 whole-view points per bank, and keeps all queries.
Reference box pixels select actual DART instances, not manually filled exclusion polygons.
Both reference banks must be enrolled before zone output; earlier frames remain UNKNOWN.
These assistant-enrolled references have not been independently user-verified.

BootsTAP visibility >0.5 plus the established geometric check (3 inliers, 10% ratio,
area 1800px², minimum span 45px) filters evidence after tracking. Zone confirmation retains
the 10-inlier floor, 1.8 margin, and two consecutive observations.

`pallet_stability.py` compares identical, continuously usable geometric-inlier IDs, not
changing point-set centroids. Initial research thresholds are p90 step displacement <=4px
and p90 within-window excursion <=8px over 0.5s at 640x480, at least 3 common points and
10% common ratio. Cumulative slow drift cannot pass solely because each step is small.
The state machine separately requires 0.5s of continuous valid stable PALLET evidence.
Thresholds and provisional reference labels need human/video review; this is not physical
placement or world-position validation.

## v2 replay result (before yaw-specific transport logic)

`zone_tactile_v1` is a superseded diagnostic: its rolltainer exclusion pixel selected an
underlying box. Visual inspection and DART instance masks identified the mismatch.
`zone_tactile_v2` corrects only that reference selection to pixel (315,245), excluding the
newly placed box instance. Source PALLET points and tracking/zone thresholds are unchanged.

`logistics_cycle_v2/preview.mp4` is the updated 97s / 970-frame H.264 640x700 replay.
All five fused releases are preserved. RETURN_HOME starts at 34.4, 49.4, 65.0, 79.5, 93.7s.
With the initial 4px-step / 8px-window stability thresholds, no return reaches the 0.5s
completion gate: 0 HOME/APPROACH transitions. The first cycle remains RELEASE_UNRESOLVED;
the five released cycles remain HOME_UNRESOLVED, never promoted to successful tasks.

Zone totals: unknown 714 / pallet 117 / rolltainer 139 observations, including UNKNOWN
before 17s reference enrollment. After the five releases, PALLET observation counts before
the next grasp/end are 25, 0, 1, 1, 0. Thus later returns cannot be fixed merely by relaxing
the stability threshold. In the first released cycle, stable samples at 39.9 and 40.0s are
too short; track loss at 40.1s resets the dwell.

A CPU-only sensitivity replay of identical cached tracks and fused events found:
4/8px gives no home candidates; 6/16px and 8/24px each give one candidate at 38.6s.
The 0.5s dwell, zone criteria and visibility requirements are unchanged in this comparison.
No relaxed setting was promoted to the default. This separates early stability-threshold
sensitivity from the later reference/zone reacquisition failure.

65 targeted unit/regression tests passed. Both new provenance manifests match their current
inputs/code at verification time. Existing v1 videos and prior human labels were not changed.
Remaining research decision: review 38.6s as a possible return boundary and improve/reference-
refresh zone reacquisition for later cycles before claiming reliable full-cycle labels.

## Yaw-specific iteration: current v5

`yaw_transport.py` compares same-reference, common geometric-inlier IDs across adjacent
observations. Minimum 3 spatially spread points, >=10% common ratio, hull area >=1800px²,
and minimum span 45px. At 640x480, initial heuristic thresholds are median |vx| >=50px/s,
|vx| >=2 * median |vy|, and >=75% agreeing horizontal signs. Speed uses actual image-receive
time differences, not an assumed frame period. The state requires the same reference/sign
for 0.2s. A bank is selected by support, not by which exceeds the motion threshold.

This estimates horizontal image motion, not calibrated yaw or world travel. Direction to
ROLLTAINER comes from the fixed task route; it is not derived from a calibrated flow sign.
The current recording does not independently validate the planned fixed-head/yaw-only robot setup.

Lift input contract to `CycleObserver.step`: `lift_evidence` contains `valid`, `lifted`,
`target_id`, `observed_at_s` in the observer clock. It must match the active box, be no older
than 0.1s, not be future-dated, and be observed after grasp. Valid lifted=true latches the
historical lift event; confirmed transport requires subsequent horizontal evidence.
`None` is unknown; explicit lifted=false blocks transport start. A raw tracker-position
adapter, upward axis/frame/units, baseline, and lift-height threshold remain to be connected
when the user supplies tracker data. The current replay supplies None for every frame.

Expected-destination tracking examines the rolltainer bank independently of intermediate
zone classification. It retains the >=10-inlier quality floor and tests temporal stability
for 0.5s. It emits a destination-arrival candidate, not physical placement success. Release
location is assessed separately: rolltainer -> DESTINATION_RELEASE_CANDIDATE; PALLET ->
WRONG_ZONE_FAILURE_CANDIDATE; UNKNOWN -> LOCATION_UNRESOLVED. Unknown-location releases carry
a review reason for possible early release/grasp slip, not a diagnosis or definite failure.

`logistics_cycle_v3` is the diagnostic requiring current-frame visual hold; this unnecessarily
blocked starts under temporary occlusion. `v4` retained grasp indefinitely, exposing a false
19.8s start after the first cycle's missed release. `v5` distinguishes transient UNKNOWN_VISUAL
from explicit TRACK_LOST_UNRESOLVED. Regression tests cover both cases.

Current `logistics_cycle_v5/preview.mp4`: H.264 640x700, 970 frames / 97 seconds.
Horizontal transport candidates at 28.0 and 45.5s; destination-arrival candidates at 33.3 and
47.2s. The 28.0s candidate occurs during UNKNOWN zone, as intended. All six cycles retain
UNKNOWN lift status and zero confirmed lifted transports. Five releases remain unchanged:
two destination-location candidates and three unknown-location releases. No wrong-zone
failure was emitted; the first cycle still has no confirmed release. Home completion remains
unconfirmed under the unchanged conservative stability settings.

80 targeted tests pass. Input/code hashes, full video length and no-success/no-training
promotion were verified. Candidate frames 28.0/33.3s and unknown-location release 64.9s were
visually inspected. This is partial observer evidence, not a complete validated task labeler.
No ArUco detector or physical marker was added in this iteration.

## Startup-intent iteration: v8

`task_state_labels.py` now separates pre-grasp `MOVE_TO_PALLET` from post-release
`RETURN_HOME`. Initialization requires either an explicit `--initial-empty-hands`
start condition or current fusion evidence: two observed hands, both valid tactile
states OFF, no confirmed/pending grasp, and no fresh box clamped between the hands.
Missing box detections alone do not initialize the route. The route is task intent,
not observed PALLET location. Once initialized, same-reference valid PALLET background
stability for 0.5 seconds latches APPROACH. Zone/track loss, reference switches, and
timestamp gaps reset the dwell; grasp evidence supersedes startup.

`logistics_cycle_v8/preview.mp4` preserves the restored v7 diagnostics and both point
banks, adding an initial-travel stage. Sensor-only replay: 0–4.4s initial evidence
unresolved, 4.4–8.0s MOVE_TO_PALLET, then CHECK_GRASP. All 970 original v5 frame fields
are unchanged, and task states from 8.0s onward match v7. 98 targeted tests pass.
The video is H.264, 640x700, 970 frames / 97 seconds; provenance hashes were checked.

This iteration does not implement reference preregistration or cross-view rematching.
The cached references are still enrolled at 7s and 17s, with both required by the old
zone classifier. Therefore the real clip has no initial PALLET arrival confirmation;
the 0.5s startup transition is unit-tested but not demonstrated with prerecorded
references. All outputs remain observation-only, UNREVIEWED, not training-eligible.

Reproduce with `./dart_venv/bin/python task_state_replay.py --out <new-directory>`.
Add `--initial-empty-hands` only to explicitly declare that starting condition; it is
recorded separately from sensor evidence and permits initial route labeling at 0s.
Previous artifacts and human labels were not overwritten.

## Reproduce

From `experiments/rolltainer_view`, run:

```sh
./dart_venv/bin/python zone_tactile_probe.py --prepare-body
./dart_venv/bin/python zone_tactile_probe.py --out zone_tactile_next
./dart_venv/bin/python logistics_cycle_replay.py --out logistics_cycle_next --zone-report zone_tactile_next/report.json
./dart_venv/bin/python -m unittest test_logistics_cycle test_yaw_transport test_pallet_stability test_tactile_contact test_tactile_visual_fusion test_fusion_visual_tracks test_logistics_labels test_zone_dense_points test_zone_reference test_zone_reacquire test_grasp_band
```

Body preparation is a one-time cache step and refuses to overwrite the existing body cache.
The old `--home-reference` replay flag is removed; the standalone pose comparison helper is
retained for historical unit coverage but is not wired to current home completion.
