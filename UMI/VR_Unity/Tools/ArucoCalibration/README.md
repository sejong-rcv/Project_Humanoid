# ArUco Calibration Workflow

This folder contains the offline tools for the custom `ArucoCalibration` and `PoseLogger` scenes.

The goal is to estimate the rigid transform between an ArUco marker and a Quest controller, then verify it by projecting the calibrated controller axes back onto the captured passthrough camera images.

## Unity Scenes

`ArucoCalibration`

- Added to `StartScene`.
- Captures both Quest passthrough cameras when the user presses right-controller `B` or left-controller `Y`.
- Saves one session folder every time the scene is entered.
- Saves PNG images and pose metadata only. Raw `.rgba` saving is disabled by default because the Python tools use PNG and raw frames make device pulls much slower.

`PoseLogger`

- Added to `StartScene`.
- Does not save files.
- Logs head, left controller, right controller, left camera, and right camera poses to adb logcat.
- Logs controller button events separately.

## Quest Capture Path

Unity writes captures under:

```text
Application.persistentDataPath/ArucoCalibrationCaptures
```

For this project's Android package, that is typically:

```text
/sdcard/Android/data/com.samples.passthroughcamera/files/ArucoCalibrationCaptures
```

Each scene entry creates one session folder:

```text
20260605_120000/
  left_001.png
  right_001.png
  left_002.png
  right_002.png
  metadata.json
  poses.txt
```

`metadata.json` is the main machine-readable file. It contains an array of captures with head pose, left/right controller poses, left/right camera poses, camera intrinsics, timestamps, and image filenames.

`poses.txt` is a human-readable dump of the same pose data for quick inspection.

## ADB File Management

Pull only the session folder you just captured. Do not pull the entire `ArucoCalibrationCaptures` root into an existing local `ArucoCalibrationCaptures` folder, or you can create this nested duplicate:

```text
ArucoCalibrationCaptures/ArucoCalibrationCaptures/...
```

Useful commands:

```bash
APP_ID=com.samples.passthroughcamera
REMOTE=/sdcard/Android/data/$APP_ID/files/ArucoCalibrationCaptures
LOCAL=/Users/sungmincho-kor/Git/Unity-PassthroughCameraApiSamples/VR_Unity/ArucoCalibrationCaptures
```

List sessions on the Quest, newest first:

```bash
adb shell "ls -1t /sdcard/Android/data/com.samples.passthroughcamera/files/ArucoCalibrationCaptures"
```

Pull only the newest session:

```bash
LATEST=$(adb shell "ls -1t /sdcard/Android/data/com.samples.passthroughcamera/files/ArucoCalibrationCaptures | head -n 1" | tr -d '\r')
mkdir -p /Users/sungmincho-kor/Git/Unity-PassthroughCameraApiSamples/VR_Unity/ArucoCalibrationCaptures
adb pull "/sdcard/Android/data/com.samples.passthroughcamera/files/ArucoCalibrationCaptures/$LATEST" "/Users/sungmincho-kor/Git/Unity-PassthroughCameraApiSamples/VR_Unity/ArucoCalibrationCaptures/$LATEST"
```

Delete one old Quest session:

```bash
adb shell "rm -rf /sdcard/Android/data/com.samples.passthroughcamera/files/ArucoCalibrationCaptures/20260605_052602"
```

Delete all Quest capture sessions after they are safely pulled and verified:

```bash
adb shell "rm -rf /sdcard/Android/data/com.samples.passthroughcamera/files/ArucoCalibrationCaptures/*"
```

Local captures are ignored by git via `.gitignore`.

## Python Dependencies

Use an environment that has OpenCV with the ArUco module:

```bash
python3 -m pip install opencv-contrib-python numpy
```

If `cv2.aruco` is missing, `opencv-python` is not enough. Use `opencv-contrib-python`.

## Marker Settings

The active marker settings are controlled by constants at the top of each Python file, not by command-line flags.

For the current workflow, check and edit these constants before running:

- `DICTIONARY`
- `MARKER_ID`
- `MARKER_SIZE_METERS`
- `TARGET_CONTROLLER`
- `CAMERA` or `CAMERAS`

Example marker choices used during this work:

```text
DICTIONARY = "DICT_6X6_100"
MARKER_ID = 0
```

`MARKER_SIZE_METERS` must be the physical side length of the black marker square in meters.

The table marker used by the trajectory tools is:

```text
DICTIONARY = "DICT_6X6_100"
TABLE_MARKER_ID = 1
TABLE_MARKER_SIZE_METERS = 0.08
```

## Tool Roles

`show_aruco_axes.py`

- Opens one saved session.
- Detects the configured ArUco marker in PNG images.
- Draws the marker border and marker 3D axes in an OpenCV window.
- Use this first to confirm that detection works before calibration.

Run:

```bash
python3 Tools/ArucoCalibration/show_aruco_axes.py ArucoCalibrationCaptures/20260605_052602
```

Keys:

```text
n / space / right-arrow: next image
p / a: previous image
q / esc: quit
```

`calibrate_controller_marker.py`

- Opens one saved session.
- Detects the marker in both left and right camera PNG images.
- Uses the saved Quest camera poses to convert marker pose into Quest/Unity world coordinates.
- Uses the saved controller pose to estimate the controller-to-marker transform.
- Combines both left and right camera detections for the selected `--target`.

Run:

```bash
python3 Tools/ArucoCalibration/calibrate_controller_marker.py ArucoCalibrationCaptures/20260605_052602 --target left
python3 Tools/ArucoCalibration/calibrate_controller_marker.py ArucoCalibrationCaptures/20260605_052602 --target right
```

If multiple ArUco detections are visible, the script shows a preview image with
numbered detections like `1: id=0`. Choose in the OpenCV window by pressing the
number key or clicking the marker. If the same ID appears multiple times, choose
the numbered detection for the controller marker. To pre-filter candidates by
ID, pass the marker ID directly:

```bash
python3 Tools/ArucoCalibration/calibrate_controller_marker.py ArucoCalibrationCaptures/20260605_052602 --target left --marker-id 0
```

If that ID appears more than once in a camera image, the script still shows the
OpenCV selection window for that image.

Output:

```text
controller_marker_calibration_left_controller.json
controller_marker_calibration_right_controller.json
```

depending on `--target`. If `--target` is omitted, the script uses `TARGET_CONTROLLER`.

`project_controller_axes.py`

- Reads the calibration JSON.
- Detects the marker again in each PNG.
- Projects the calibrated controller coordinate axes back onto the original PNG images.
- This is the visual sanity check that the calibrated controller frame lands on the physical controller.
- If the calibration JSON contains the previously selected marker pixel centers,
  duplicate marker IDs are resolved from those centers. Otherwise, duplicate
  detections are selected in the OpenCV window by pressing a number key or
  clicking the marker.

Run:

```bash
python3 Tools/ArucoCalibration/project_controller_axes.py ArucoCalibrationCaptures/20260605_052602 --target left
python3 Tools/ArucoCalibration/project_controller_axes.py ArucoCalibrationCaptures/20260605_052602 --target right
```

Output:

```text
controller_axes_reprojection/
  left_controller/
    left_001_controller_axes.png
    right_001_controller_axes.png
    ...
  right_controller/
    left_001_controller_axes.png
    right_001_controller_axes.png
    ...
```

`detect_table_marker_references.py`

- Opens one `ArucoTrajectoryCapture` session.
- Detects the configured table ArUco marker in each saved reference PNG.
- Saves annotated reference images with the detected marker border and table axes.
- Writes `table_marker_references.json` with per-reference `camera_table` and `world_table` poses.

Run:

```bash
python3 Tools/ArucoCalibration/detect_table_marker_references.py ArucoTrajectoryCaptures/20260608_120000
```

Output:

```text
table_marker_references.json
table_marker_reference_detections/
  reference_000_left_table_marker.png
  reference_000_right_table_marker.png
  ...
```

`project_table_trajectory.py`

- Opens one `ArucoTrajectoryCapture` session.
- Detects the table marker in the reference PNGs.
- Reads `controller_marker_calibration_<target_controller>.json`.
- Applies the saved controller-to-marker transform to every recorded target-controller pose.
- Converts the trajectory into the table-marker coordinate frame.
- Projects a side-by-side pair image for each reference: direct controller pose on
  the left, calibrated controller-marker pose on the right.
- Draws a point and coordinate axes for every projected trajectory sample, with
  text labels only on the start and end points.

Before running, edit the constants at the top of the file:

```text
TARGET_CONTROLLER
CONTROLLER_CALIBRATION_PATH
DICTIONARY
TABLE_MARKER_ID
TABLE_MARKER_SIZE_METERS
```

If `CONTROLLER_CALIBRATION_PATH = None`, the script looks for
`controller_marker_calibration_<target_controller>.json` in the trajectory session folder or its parent folder.

Run:

```bash
python3 Tools/ArucoCalibration/project_table_trajectory.py ArucoTrajectoryCaptures/20260608_120000
```

Output:

```text
trajectory_in_table_marker.json
table_trajectory_reprojection/
  reference_000_left_trajectory_pair.png
  reference_000_right_trajectory_pair.png
  ...
```

## Coordinate Frames

The important JSON fields are:

`camera_marker`

- Marker pose relative to the passthrough camera for that single image.
- This changes whenever the headset/camera moves.
- Useful for OpenCV pose estimation debugging, but not ideal for comparing captures directly.

`world_controller`

- Selected controller pose in Quest/Unity world coordinates.
- Comes from the Unity camera rig/controller anchor.

`world_marker`

- ArUco marker pose in Quest/Unity world coordinates.
- Computed as:

```text
T_world_marker = T_world_camera * T_camera_marker
```

`world_marker_minus_controller_m`

- `world_marker.position - world_controller.position`.
- This is the marker offset from the controller in Quest/Unity world axes.

`world_distance_m`

- Euclidean distance between marker origin and controller origin in meters.

`controller_marker`

- `T_controller_marker = inverse(T_world_controller) * T_world_marker`.
- Marker pose in the controller coordinate frame.

`marker_controller`

- Inverse of `controller_marker`.
- Controller pose in the marker coordinate frame.
- This is the most intuitive field when treating the ArUco marker as the origin.

Distance can be computed with either OpenCV or NumPy:

```python
distance_m = cv2.norm(marker_world_pos, controller_world_pos, cv2.NORM_L2)
distance_m = np.linalg.norm(marker_world_pos - controller_world_pos)
```

OpenCV estimates marker pose in the camera frame with `solvePnP`; it does not know Quest world coordinates by itself. Quest world positions come from combining OpenCV pose with Unity/Quest camera and controller poses.

## PoseLogger adb Logs

Enter the `PoseLogger` scene from `StartScene`.

Filter logs:

```bash
adb logcat -s Unity | grep 'POSE_'
```

Pose logs are printed at 5 Hz by default:

```text
POSE_LOG sample=12 unity_time=3.421000 head.valid=1 head.pos=(...) head.quat_xyzw=(...) left_controller.valid=1 ...
```

Controller events are printed when buttons go down/up:

```text
POSE_EVENT button=left_y action=down unity_time=4.120000
POSE_EVENT button=left_y action=up unity_time=4.220000
```

Logged event names:

```text
left_x
left_y
left_index_trigger
left_hand_trigger
left_thumbstick
right_a
right_b
right_index_trigger
right_hand_trigger
right_thumbstick
menu
```

If `left_camera.valid=0` or `right_camera.valid=0`, the passthrough camera stream is not ready yet. Wait until the camera starts.

## Recommended Workflow

1. Build and run the app on Quest 3 / Quest 3S.
2. Open `ArucoCalibration` from `StartScene`.
3. Enter the scene once per calibration session.
4. Press right-controller `B` or left-controller `Y` while looking at the marker.
5. Pull only the newest session folder with adb.
6. Run `show_aruco_axes.py` to confirm marker detection.
7. Set `TARGET_CONTROLLER` and `MARKER_SIZE_METERS` in `calibrate_controller_marker.py`.
8. Run `calibrate_controller_marker.py`.
9. Run `project_controller_axes.py` to visually verify the result.
10. Delete old Quest sessions after the local data is verified.
