# HMD / VIVE rigid calibration

This is the archived HMD/VIVE workflow, disabled in the current build. Current scenes and artifacts are documented in [scene naming rules](../../docs/SCENE_ARTIFACTS.md); the shared USB helper is in [DataCollection](../DataCollection/README.md). Historical verification receipts below retain their original paths.

Scene: `Assets/PassthroughCameraApiSamples/HmdViveCalibration/HmdViveCalibration.unity`.
The existing StartScene menu lists this scene. It receives VIVE poses only; it does not publish robot commands or alter UMI calibration.

## Quest USB connection

The [connection helper](../DataCollection/connect_quest_usb.sh) sets up the app's VIVE input and trajectory output over USB. Choose the calibration or streaming scene on Quest after it starts; the HMD / VIVE capture procedure below is a separate workflow.

Requirements: the Windows ZMQ publisher is running on port `5555`, Quest is connected by USB with debugging authorized, and `adb`, `socat`, `nc`, `lsof`, `awk`, and `pkill` are available on the Mac's `PATH`.

1. Stop any previous manually started `socat` relay with `Ctrl+C` in its terminal. The helper requires its Mac listening port to be free and does not stop an existing listener.
2. From `UMI/VR_Unity`, run:

   ```bash
   bash Tools/DataCollection/connect_quest_usb.sh
   ```

3. Keep that terminal open. On Quest, open the desired scene and check `VIVE LIVE` and the required tracker's valid status. Successful connection setup alone does not establish live pose reception or calibration accuracy.
4. Press `Ctrl+C` in the terminal to disconnect. The helper stops its relay and removes only the port mappings it created; matching mappings that already existed are preserved.

**The helper restarts the app in USB mode (`vive_tracker_usb=true`), clearing unsaved in-app calibration samples and session state. Save needed results before running it. Saved calibration files are preserved.**

It automatically configures:

| Purpose | Connection |
| --- | --- |
| Windows tracker relay | Mac `127.0.0.1:5555` -> Windows `223.195.39.191:5555` via `socat` |
| Quest tracker input | Quest `127.0.0.1:5555` -> Mac `127.0.0.1:5555` via `adb reverse` |
| Mac trajectory input | Mac `127.0.0.1:5557` -> Quest port `5557` via `adb forward` |

`adb reverse` reaches a port on the Mac; `socat` supplies the onward connection to Windows. A Mac subscriber's ability to receive Windows data does not itself provide that relay. For trajectory reception, connect the Mac subscriber to `tcp://127.0.0.1:5557` and enter the app's trajectory streaming scene.

Defaults can be overridden with environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `WINDOWS_HOST` | `223.195.39.191` | Windows publisher address; its port stays `5555` |
| `QUEST_SERIAL` | `2G0YC5ZH2D01TD` | USB device selected by `adb -s` |
| `MAC_TRACKER_PORT` | `5555` | Mac relay port; the Quest input port stays `5555` |

For example, prefix the launch command with `WINDOWS_HOST=192.168.0.10` when the sender address changes. Run `bash Tools/DataCollection/connect_quest_usb.sh --help` for usage without starting a connection.

If setup fails, check the reported cause: a missing command, USB authorization/device selection, Windows port reachability, an occupied Mac relay port, or a conflicting existing port mapping. The helper refuses conflicting mappings instead of replacing them. If setup fails after creating resources, it cleans up its own relay and mappings.

## Capture

1. Rigidly attach one tracker to the HMD. Both must track throughout capture. Put Quest and the sender on the same reachable LAN. The scene manager endpoint defaults to `tcp://223.195.39.197:5555` (`vive.trackers`, exact two-part ZMQ messages).
2. Enter **HmdViveCalibration**. Only trackers whose JSON `role` is exactly `Unassigned` are eligible. A valid eligible tracker is automatically selected; press **X** to cycle eligible serials if there is more than one. Role is a selection filter, not an identity: the selected serial stays fixed across frames. Missing/null/other roles are not implicitly Unassigned. Check its status is OK and HMD is TRACKED. Before a successful solve/save, the live tracker meshes/axes are an **unaligned preview**, not a physical overlay.
3. Hold the assembly still, press **A**, and wait for `Captured`. One sample averages at least 12 distinct received messages over 0.8 seconds. Motion above 6 mm / 1 degree restarts the window; capture times out after 8 seconds.
4. Repeat for at least **12 distinct orientations**, varying pitch, yaw and roll. Turn slowly and comfortably, then stop before capture. Repeated orientations within 8 degrees are rejected. Do not recenter either tracking system or move the tracker relative to the HMD.
5. Press **Y** to solve and save. On successful save the scene immediately applies `T_Quest_SteamVrUnity` to every valid tracker mesh/axis and displays `APPLIED (saved solve)`. **B** clears in-memory samples, not saved files or the applied alignment. The left controller menu button returns to StartScene. Alternatively, point a controller at an on-screen button for 2 seconds to activate it.

Selecting another tracker, HMD tracking/focus loss, or a detected SteamVR stream/origin change clears the current sample set. Missing, invalid or stale tracker poses cannot be captured. Quest recenter is disabled while this scene runs and restored on exit; an undetected external change of either tracking origin still requires manual reset.

If the selected tracker's role changes away from Unassigned, its selection and sample set are cleared. Saved JSON records both `tracker_serial` and `tracker_role`.

Both Quest controllers display their raw, physical-left/right axes: +X red, +Y green, +Z blue, length 14 cm. Their real position and orientation are used without UMI calibration, mounting correction or side swapping. A controller's axes hide when that controller is not connected/tracked or HMD tracking/focus is unavailable.

Visible pointing rays are separate from those axes: left magenta, right cyan, 4 mm wide, up to 4 m. They follow the same raw controller forward direction as button hit testing and stop at the nearest calibration button. Hold the ray over a button for 2 seconds to activate it. An untracked controller's ray and hover input are disabled; tracking recovery restores the ray.

## Reception status

The calibration HUD uses font size 40 at scale 0.006 (25% larger than 0.0048). Its head-relative anchor is (-0.49, 0.35, 1.1) metres, lowered 10 cm from the enlarged HUD's initial position. Only the status text is enlarged; button and controller label sizes are unchanged. Tracker rows show roles, not serials, and are no longer truncated to the first three trackers. Serial identity remains unchanged internally and in saved calibration JSON.

`VIVE LIVE/STALE`, `seq`, and `age` describe accepted incoming messages, independently of pose validity. `RX Hz` is measured on the receive thread over approximately one second; `frames` counts accepted messages since this receiver started. Duplicate sequences and malformed messages do not refresh age or increase this counter. A new stream resets sequence and role caches. After 150 ms without a new valid message, poses become unavailable and displayed rate is zero. On initial reception/recovery the rate needs one second to settle.

Check both `LIVE` and `Unassigned: OK` before capturing. A live stream can still contain an invalid or disconnected tracker. Missing trackers retain their role label with `MISSING`; absent roles display `Unknown role`. The calibration scene emits the same role-only status to Unity logs every five seconds for device-side monitoring.

For a Quest reception check, enter this scene and remain there for at least 30 seconds. Read `npx -y @meta-quest/hzdb log -d <device-id> -n 1000 -t Unity --json` and look for `HmdViveCalibration reception:`. Confirm increasing sequence/frame counters, low age and `Unassigned: OK` across the interval. USB connection or successful APK launch alone does not establish scene reception.

## Result and coordinate direction

`T_A_B` maps coordinates **from B into A**. HMD means `CenterEyeAnchor`, not a headset shell/model pivot.

- `T_HMD_Tracker`: the fixed mounting transform, expressed in Unity-converted local bases.
- `T_Tracker_HMD`: its inverse.
- `T_Quest_SteamVrUnity`: world alignment for the captured origin sessions only. Do not reuse after recenter/restart.

SteamVR native data is converted with `p=(x,y,-z)`, `q=(-x,-y,z,w)`. All saved positions are metres; quaternions are `[x,y,z,w]`. Do not apply the saved matrices directly to unconverted SteamVR coordinates.

For each stationary sample, `A=T_Quest_HMD`, `B=T_SteamVrUnity_Tracker`. The solver estimates `X=T_HMD_Tracker` and `Y=T_Quest_SteamVrUnity` from `A X = Y B`. Relative motions produce `A_ij X = X B_ij`. This separates the unknown world alignment from the rigid mount. Multiple nonparallel rotation axes are necessary for observability; see the [official OpenCV hand-eye calibration documentation](https://docs.opencv.org/4.12.0/d9/d0c/group__calib3d.html). No OpenCV dependency is added by this scene.

PC and Quest clocks are not assumed synchronized. Stationary windows reduce pose-pair timing error but are not hardware synchronization. The solver rejects poorly conditioned motions and excessive fit residuals (RMS above 20 mm / 2 degrees, or maximum above 40 mm / 4 degrees). These thresholds are acceptance guards, not a claim of measurement accuracy.

Each successful solve creates a unique directory containing `calibration.json` and `samples.json` under:

```text
Application.persistentDataPath/HmdViveCalibrationCaptures/<timestamp_id>/
```

On Quest this is normally `/sdcard/Android/data/<application-id>/files/HmdViveCalibrationCaptures/`. The exact directory is logged as `HmdViveCalibration saved ...`. Every save creates a new folder; existing IGRIS/UMI calibration files are not overwritten. The VIVE visualization in HmdIgrisTrajectory now loads the latest saved mount as described below; robot placement and ZMQ output are unchanged.

## Applying a saved calibration in HMD Igris

On scene entry, HmdIgrisTrajectory reads `calibration.json` from the newest timestamp-named save directory. Its lowered HUD reports `NOT APPLIED`, `LOADED / NOT APPLIED`, or `APPLIED`, plus the selected source folder. Missing/unreadable files and incompatible pose contracts are not reported as applied; there is no silent fallback to an older file.

Keep the **same saved Unassigned tracker rigidly attached to the HMD in the same mounting position**. A different tracker with the same role is not a substitute. With valid HMD and tracker tracking, hold still for 0.8 seconds (at least 12 distinct messages). The app reuses the saved mount `X = T_HMD_Tracker` but recomputes current world alignment `Y = T_Quest_HMD * X * inverse(T_SteamVrUnity_Tracker)`. This avoids blindly reusing a world transform from an earlier Quest session or a differently placed scene rig. The stored JSON is not modified during reanchoring.

Once applied, every valid tracker's world pose is `Y * ToUnityPose(rawSteamVrPose)`; the previous head-front preview offset is no longer used. `APPLIED` describes the coordinate transform, not current tracking validity: stale/invalid tracker poses still hide their mesh. While a loaded calibration is waiting for reanchoring, meshes are hidden rather than displayed at unaligned preview positions.

Quest recenter notifications, HMD tracking/focus loss, and a changed sender stream/origin invalidate world alignment and require another stationary window. A SteamVR recenter that does not change any stream metadata cannot be detected from this protocol; restart the sender or re-enter the scene to reanchor. Changing the physical mount requires a new calibration. Numerical fit error, tracker tracking quality, and headset tracking accuracy limit physical overlay accuracy; an `APPLIED` label is not a measurement of actual overlap.

Endpoint update verified on 2026-09-10 at 16:27-16:30 KST: the Unity receiver received five OK trackers from `tcp://223.195.39.197:5555` and selected Unassigned serial `LHR-E9594765`. Compilation and existing checks passed. The rebuilt APK contains the new address in both HmdIgrisTrajectory and HmdViveCalibration, and was installed on Quest 3 with existing app data preserved (package update time 16:29:56). Quest-side reception in the calibration scene and physical calibration accuracy still require device interaction. Receipt: `Temp/HmdViveCalibrationChecks/endpoint-update-results.txt`.

## Build, deploy and verification

Alignment integration verified on 2026-09-10 at 17:46 KST: 61 Unity assertions and two independent reviews of 45 fresh render states passed. APK build succeeded (0 errors, 387 warnings) and was installed on Quest with existing data preserved. The existing 23-sample calibration JSON remains present and unchanged in size/modification time. Physical overlay accuracy is not established by these synthetic checks; user-owned live checks remain separate. Receipt: `Temp/HmdViveCalibrationChecks/alignment-update-results.txt`. Older verification notes below describe behavior before this integration.

Status update verified on 2026-09-10 at 17:01 KST: 43 deterministic Unity assertions and two independent reviews of all 37 fresh render states passed. Android build succeeded (0 errors, 2 warnings), then installed with app data preserved (package update time 17:01:02). A local 30-second live probe received 900 messages at 29.99 Hz, but observed stale intervals and invalid Unassigned poses, so live continuous-valid health did not pass. The user is handling Quest-side reception verification. Receipt: `Temp/HmdViveCalibrationChecks/status-update-results.txt`.

Ray fix verified on 2026-09-10 at 16:39-16:40 KST: failing-first Unity tests now pass, and both independent visual reviews passed all 32 fresh render states. Android build succeeded (0 errors, 2 warnings). After initial ADB non-detection, macOS USB and ADB both recognized Quest 3, and the same ray-fix APK was installed successfully with app data preserved (package update time 16:47:15). Launch succeeded. No cable fault or exact cause of the earlier non-detection is established; physical controller pointing remains unverified. Receipt: `Temp/HmdViveCalibrationChecks/ray-update-results.txt`.

Use the project's Unity version from `ProjectSettings/ProjectVersion.txt` (tested: 6000.0.61f1).

1. In Unity choose **Tools > HMD VIVE Calibration > Verify scene and solver**. This runs the real Unity C# solver, stationary collector, JSON output, rejection cases, controller-ray dwell tests, loopback reception loss/recovery checks and a 30-second actual live subscriber probe. The live check reports failure if reception goes stale or no valid Unassigned pose is available at a sampled point; this can expose sender/tracking problems independently of local fixture results. Synthetic pose data is labelled as such. Artifacts: `Temp/HmdViveCalibrationChecks/`.
2. Choose **Tools > HMD VIVE Calibration > Build Android APK**. This builds the enabled scene list, including the existing StartScene. APK: `Temp/HmdViveCalibration.apk`; build report: `Temp/HmdViveCalibrationChecks/build-results.txt`.
3. Connect Quest USB and allow USB debugging. Install without clearing existing app data:

```sh
npx -y @meta-quest/hzdb device list --json
npx -y @meta-quest/hzdb app install -r Temp/HmdViveCalibration.apk
```

Editor renders and exact synthetic ground-truth recovery do not validate headset optics, controller hardware, real clock/transport latency, or the physical mounting transform. A wearer must complete the capture procedure on the actual rigid assembly and inspect the saved fit residuals before using it for robot alignment.

Verified on 2026-09-10 at 16:18 KST: Unity compilation, synthetic solver/capture/rejection checks, exact Unassigned selection/cycling/role-change handling, and raw controller axis checks passed. Twenty-five Editor render states passed independent UI reviews. The receiver got no fresh ZMQ frame during this round's five-second probe; live reception is not verified by this run. Android APK build succeeded (0 errors, 387 whole-project warnings, 1 minute 5 seconds). It was installed on a USB-connected Quest 3 while preserving app data; on-device package update time is 16:20:33. Actual foreground is the Unity application, and a fresh device screenshot shows StartScene with the HmdViveCalibration menu entry. New-scene Quest controller interaction and real worn-device calibration accuracy remain unverified. HmdIgris does not automatically load/apply the saved alignment. Detailed receipts are under `Temp/HmdViveCalibrationChecks/`.
