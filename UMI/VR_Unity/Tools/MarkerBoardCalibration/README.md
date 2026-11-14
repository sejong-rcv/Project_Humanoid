# MarkerBoard Calibration

These two Quest scenes separate three rigid transforms:

- `X = T_M_W`: the fixed mount from the selected `WorldAnker` tracker to ArUco marker 0.
- `Y = T_Q_L`: the current Quest-world alignment from Lighthouse standing space.
- `K = T_L_F`: the registered fixed-marker pose in Lighthouse standing space.

The marker configuration is fixed: OpenCV `DICT_6X6_100`, marker ID `0`, side length `0.08 m`. The tracker role must be exactly `WorldAnker`; a role is not treated as a unique device identity, so the saved tracker serial is also checked.

## Scene 1: MarkerBoard Calibration

Use this scene once for the rigid WorldAnker-to-marker mount.

1. Rigidly attach marker 0 to the tracker, keep both visible, and press **X** until the intended `WorldAnker` serial is selected.
2. Press **A** to immediately record one latest valid marker/tracker pair. There is no stationary timer or multi-frame averaging. Missing, stale, or already captured images produce an explicit failure instead of a queued capture.
3. Capture varied orientations about different axes. There is no 12-pose quota; solving still requires at least three geometrically informative poses. One pose or single-axis motion cannot determine both unknown transforms.
4. Press **Y** to solve and save `X`. Inconsistent samples are excluded using a majority-consensus fit; the status reports the rejected count. With too few samples, outlier rejection is not reliable: capture additional varied poses if solving fails. Press **B** only to reset in-memory samples; it does not erase saved files.

The camera pose belongs to the image capture, before asynchronous marker detection. Tracker history is interpolated around the image's local capture/submission time, with freshness and history-gap guards. These are Quest-local observation times, not synchronized camera/SteamVR hardware timestamps: motion and transport delay can still cause systematic error that outlier rejection cannot remove. Avoid rapid motion or blur for accurate calibration. CoordinateCalibration retains its existing stationary registration checks.

After **Solve + save** succeeds, this scene previews the saved WorldAnker mesh and RGB axes directly from the detected marker: `T_Quest_WorldAnker = T_Quest_Marker * X`. The HUD says `VIVE marker-driven: ACTIVE`. ZMQ poses no longer position this preview, so it also works with the sender disconnected. Missing/stale marker or Quest tracking loss hides it; marker reacquisition restores it. The saved mount survives recenter/sample reset during this scene visit, but is not applied to a different selected tracker. This is a marker-derived rigid-mount check, not CoordinateCalibration's global Lighthouse alignment or independent tracker ground truth.

Both scenes request the largest supported left-camera resolution by pixel count. The top-right **Raw camera** control shows or hides that live texture without stopping marker detection. Aim at a button and press that controller's index trigger, or aim with a tracked hand and index-pinch: selection executes immediately, and hover alone never executes. X/A/Y/B shortcuts remain available. A successful selection briefly marks its target green with `OK`.

## Scene 2: Coordinate Calibration

Use this scene to align the current Quest world and optionally register a fixed marker.

On entry, the saved mount X is loaded automatically. Before Y is applied, detecting marker0 immediately displays just the saved WorldAnker at `T_Quest_Marker * X`, with its mesh and RGB axes; no button, fixed-marker K or live ZMQ tracker is required for this preview. `X LOADED / Y NOT APPLIED` and `VIVE marker-driven: ACTIVE` distinguish it from Lighthouse alignment. Missing/stale marker or Quest tracking hides this preview. Once registration/reapply applies Y, visualization switches to all fresh ZMQ trackers using Y and no longer requires marker visibility.

1. Secure marker 0 at its final fixed location before registration. It must remain at exactly that pose relative to Lighthouse standing space afterward.
2. With the saved WorldAnker/marker assembly visible and stationary at that fixed marker, press **X**. The scene applies `Y = A * X * inverse(B)` and saves `K = B * inverse(X)`, where `A` is the marker pose in Quest world and `B` is the WorldAnker pose in Lighthouse standing space.
3. On later runs, marker-only reapply uses **A** and `Y = A * inverse(K)`. The WorldAnker is not required for this step.
4. If the tracker stream/session changes while the physical Lighthouse standing origin is unchanged, press **Y** to explicitly confirm that fact before reuse. If the standing origin actually changed, register again with **X**. Press **B** only to clear the in-memory `Y`; it does not delete `X` or `K`.

Quest recenter invalidates the applied `Y`, but does not erase the physical mount `X` or fixed-marker registration `K`. Until a new alignment is valid, the HUD must say `NOT APPLIED`/pending and previously aligned tracker geometry stays hidden.

After registration or marker reapply succeeds, the current `Y`, averaged detected marker pose, and stream/origin metadata are retained in memory across scene changes, including StartScene. DataCollection (HMD Igris C) automatically consumes this result on entry. All valid incoming trackers use `T_Q_Tracker = Y * T_L_Tracker` after the shared SteamVR-to-Unity basis conversion; neither the old HMD/VIVE calibration JSON nor a live HMD-mounted Unassigned tracker is used.

The HMD scene places the robot pelvis relative to that registered marker: project marker +Z onto the floor to obtain heading (use marker +X if +Z is vertical), then rotate the offset `(-0.50, 0, +0.50)` metres by that upright heading and add the marker position. Override the resulting world Y with the existing fixed pelvis height, `0.86 m`. The robot stays upright, faces the marker-derived heading, and does not follow later HMD movement. **Update pelvis** repeats this same marker-relative placement. The former Reapply VIVE button now opens **CoordinateCalibration**.

The runtime handoff is not written to disk: app restart, Quest recenter/tracking-origin loss, pause/focus loss, a new calibration operation, or a different received stream/origin invalidates it. Go back to CoordinateCalibration and apply again. Stream interruption alone hides stale tracker geometry but retains Y; recovery with the same metadata resumes. With no valid Y the HMD scene hides the robot and tracker geometry and pauses robot-base pose publishing, rather than using old calibration or an HMD-relative fallback. X and K remain saved. This software robot placement is not a measured physical robot-pelvis calibration.

## Saved data

Tracker-marker data is stored separately from HMD/VIVE and UMI calibration data under:

```text
Application.persistentDataPath/MarkerBoardCalibration/
Application.persistentDataPath/CoordinateCalibration/
```

`X` is saved as `MarkerBoardCalibration/<UTC>_calibration_<id>/markerboard_calibration.json`; `K` is saved as `CoordinateCalibration/<UTC>_registration_<id>/coordinate_calibration_registration.json`. They are validated separately with schema/convention, marker dictionary/ID/size, WorldAnker serial, and stream/origin metadata. Missing, malformed, non-finite, corrupt, or configuration-mismatched data is rejected without falling back to an older value or claiming `APPLIED`. See [all artifact paths and legacy migration](../../docs/SCENE_ARTIFACTS.md).

The existing `HmdViveCalibrationCaptures` tree is not read, overwritten, or deleted by these scenes.

## Verification and build

With Unity 6000.0.61f1 open on `UMI/VR_Unity` and not in Play Mode:

1. Choose **Tools > MarkerBoard Calibration > Verify scenes and behavior**, or create `Temp/MarkerBoardCalibrationChecks/run.request` and refresh Assets.
2. Read `Temp/MarkerBoardCalibrationChecks/results.txt`. Success ends with `PASS ALL`; any exception or failed assertion writes `FAIL` and is never converted to a green result.
3. Choose **Tools > MarkerBoard Calibration > Build Android APK**, or create `Temp/MarkerBoardCalibrationChecks/build.request` and refresh Assets. The APK is `Temp/DataCollection.apk`; build details are in `Temp/MarkerBoardCalibrationChecks/build-results.txt`.

The dedicated verification uses deterministic synthetic rigid transforms for numerical and state-machine checks, plus freshly rendered Editor screenshots for every enumerated UI state. It verifies transform algebra, rejection behavior, persistence contracts, UI input/rays, and scene/build wiring. Synthetic checks do **not** establish physical marker size, camera calibration, tracker latency, rigid-mount accuracy, or worn-Quest overlay accuracy. Those require a real fixed marker, a real WorldAnker assembly, and user-observed device captures.
