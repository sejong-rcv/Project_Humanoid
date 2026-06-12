# UMI ArUco Pipeline Usage

Quest 파일 이동은 `adb`만 사용한다.

## 1. 전체 파이프라인

```text
UMI calibration
  Unity ArucoCalibration
  -> adb pull calibration session
  -> calibrate_controller_marker.py
  -> controller_marker_calibration_{left/right}_controller.json

Trajectory capture
  Unity ArucoTrajectoryCapture
  -> reference image + recording trajectory + camera image PNG 저장
  -> adb pull trajectory session
  -> detect_table_marker_references.py, optional
  -> project_table_trajectory.py
  -> trajectory_in_table_marker.json + reprojection images
```

## 2. UMI Calibration

### 2.1 Capture

Unity `StartScene`에서 `ArucoCalibration` 선택.

UMI는 움직이지 않는다. UMI와 controller를 결합한 뒤, UMI marker를 여러 각도에서 촬영한다.

### 2.2 Pull

```bash
adb pull /storage/emulated/0/Android/data/com.samples.passthroughcamera/files/ArucoCalibrationCaptures/{session_id} {target_path}
```

### 2.3 UMI marker axes 확인, 생략 가능

```bash
python Tools/ArucoCalibration/show_aruco_axes.py {target_path}
```

### 2.4 Calibration

```bash
python Tools/ArucoCalibration/calibrate_controller_marker.py {target_path}
```

산출물:

```text
{target_path}/controller_marker_calibration_{left/right}_controller.json
```

### 2.5 Controller axes reprojection 확인, 생략 가능

```bash
python Tools/ArucoCalibration/project_controller_axes.py {target_path}
```

산출물:

```text
{target_path}/controller_axes_reprojection/
```

## 3. Trajectory Capture

### 3.1 Scene 진입

Unity `StartScene`에서 target mode를 골라 `ArucoTrajectoryCapture` 진입.

```text
ArucoTrajectoryCapture Left
ArucoTrajectoryCapture Right
ArucoTrajectoryCapture Both
```

### 3.2 Reference image capture

Table에 marker를 고정하고, trajectory를 reprojection하고자 하는 각도에서 reference image를 촬영한다.

Reference 촬영 버튼에 ray를 2초 동안 올려두면 촬영된다.

### 3.3 Recording

Recording 버튼에 ray를 2초 동안 올려두면 recording 준비가 시작된다.

3초 countdown 뒤 trajectory와 camera image PNG 저장이 시작된다.

다시 Recording 버튼에 ray를 2초 동안 올려두면 즉시 stop하고 저장한다.

Stop할 때 해당 recording의 마지막 3초는 잘라낸다.

Trajectory 시각화는 recording 중 실시간으로 만들지 않고, stop 후 한 번 생성한다.

같은 reference image session 안에서 recording은 여러 번 반복할 수 있다.

Session 중 recenter가 감지되면 session을 저장하고 `StartScene`으로 돌아간다.

### 3.4 Video pull, 선택 가능

비교를 위해 Quest 동영상을 같이 찍었으면 pull한다.

```bash
adb pull /sdcard/Oculus/VideoShots/{video_name}
```

### 3.5 Trajectory session pull

```bash
adb pull /storage/emulated/0/Android/data/com.samples.passthroughcamera/files/ArucoTrajectoryCaptures/{session_id} {target_path}
```

## 4. Trajectory Session 산출물

```text
{target_path}/
  session.json
  reference_*.png
  recording_000/
    trajectory.json
    left_camera/
      000000.png
      000001.png
      ...
  recording_001/
    trajectory.json
    left_camera/
      ...
```

`session.json`

- session 전체 metadata
- reference image metadata
- recording 목록
- 모든 trajectory sample

`recording_XXX/trajectory.json`

- 해당 recording 하나의 trajectory sample만 따로 저장
- stop 시 마지막 3초가 잘린 뒤의 sample만 포함

`recording_XXX/left_camera/*.png`

- recording sample마다 저장한 camera image
- format은 `png`
- width/height는 각 sample의 `saved_camera_image.width`, `saved_camera_image.height`를 사용

## 5. Timestamp 기준

Trajectory sample 하나는 같은 순간에 묶인 상태 row다.

각 sample에는 공통으로 아래 값이 저장된다.

```text
sample_index
unity_time
realtime_since_startup
recording_time_since_start
saved_utc
left_controller
right_controller
left_camera
right_camera
saved_camera_image
```

Camera image timestamp:

- `saved_camera_image.camera_timestamp`: PCA SDK의 latest camera image timestamp
- `saved_camera_image.image_png`: 저장된 PNG 파일 경로
- `saved_camera_image.timestamp_ns_monotonic`: PCA SDK 내부 monotonic timestamp
- `saved_camera_image.timestamp_seconds_monotonic`: controller pose query에 쓰는 시간

Controller pose timestamp:

- camera monotonic timestamp가 있으면 `OVRPlugin.GetNodePoseStateAtTime(timestamp_seconds_monotonic, ControllerLeft/Right)`로 가져온다.
- 없으면 `OVRPlugin.GetNodePoseStateImmediate(...)`로 fallback한다.
- 실제 사용한 방식은 `left_controller.pose_source`, `right_controller.pose_source`에 저장된다.

Camera pose:

- `left_camera`, `right_camera`는 PCA SDK `GetCameraPose()` 결과다.
- PCA SDK 내부에서도 같은 monotonic timestamp로 head pose를 조회한 뒤 camera lens offset을 적용한다.

주의:

- Recording PNG는 background writer queue에서 저장된다.
- `GetColors()` pixel readback은 아직 sample 시점에 수행되므로 실제 60Hz 유지 여부는 Quest에서 저장된 sample 간격으로 확인해야 한다.
- Runtime status의 `png_queue`가 계속 증가하면 PNG writer가 저장 속도를 따라가지 못하는 상태다.
- Runtime status text는 recording 중 0.25초마다 갱신한다. 매 frame UI string 갱신은 하지 않는다.
- Recording 중 `session.json` / `recording_XXX/trajectory.json` periodic flush는 기본 off다. Stop, recenter, reference capture 시점에는 저장한다.
- `Both` mode에서도 한 sample row 안에 left/right controller를 같이 저장한다.

## 6. Table Marker 확인, 생략 가능

```bash
python Tools/ArucoCalibration/detect_table_marker_references.py {target_path}
```

산출물:

```text
{target_path}/table_marker_references.json
{target_path}/table_marker_reference_detections/
```

이 단계는 확인용이다. 실제 projection은 다음 단계에서 table marker를 다시 detect한다.

## 7. Trajectory Reprojection

Calibration 없이 실행하면 controller trajectory를 그대로 table marker 기준으로 시각화한다.

```bash
python Tools/ArucoCalibration/project_table_trajectory.py {target_path}
```

하나의 calibration 파일을 줄 수도 있다.

```bash
python Tools/ArucoCalibration/project_table_trajectory.py \
  {target_path} \
  {calibration_file_path}
```

Left/right calibration을 따로 줄 수도 있다.

```bash
python Tools/ArucoCalibration/project_table_trajectory.py \
  {target_path} \
  --left-calibration {left_calibration_file_path} \
  --right-calibration {right_calibration_file_path}
```

산출물:

```text
{target_path}/trajectory_in_table_marker.json
{target_path}/table_trajectory_reprojection/
{target_path}/table_trajectory_reprojection/calibrated_trajectory_in_table_marker.json
{target_path}/recording_XXX/calibrated_trajectory_in_table_marker.json
```

`trajectory_in_table_marker.json`

- direct controller trajectory
- calibration 적용 trajectory
- table marker 기준 transform

`table_trajectory_reprojection/`

- reference image 위에 direct trajectory와 calibrated trajectory를 나란히 그린 이미지

`recording_XXX/calibrated_trajectory_in_table_marker.json`

- 각 recording 폴더의 `trajectory.json`을 base로 만든 calibrated trajectory
- top-level과 `trajectory` 배열 형식은 `recording_XXX/trajectory.json`과 동일하게 유지
- `trajectory[*].left_controller`, `trajectory[*].right_controller`는 table marker 기준 calibrated pose로 변환
- robot end-effector 등 record 단위 후처리에 사용

## 8. Python 파일별 사용법

### 8.1 `show_aruco_axes.py`

UMI calibration capture session에서 ArUco marker 축을 화면에 띄워 확인한다.

입력:

```text
ArucoCalibrationCaptures/{session_id}/metadata.json
ArucoCalibrationCaptures/{session_id}/*_camera image
```

실행:

```bash
python Tools/ArucoCalibration/show_aruco_axes.py {calibration_session_path}
```

산출물:

```text
파일 저장 없음. OpenCV preview window에서 확인.
```

키:

```text
n / space: next
p: previous
q / esc: quit
```

### 8.2 `calibrate_controller_marker.py`

UMI marker와 controller 사이의 rigid transform을 계산한다.

입력:

```text
ArucoCalibrationCaptures/{session_id}/metadata.json
ArucoCalibrationCaptures/{session_id}/*_camera image
```

실행:

```bash
python Tools/ArucoCalibration/calibrate_controller_marker.py \
  {calibration_session_path} \
  --target right
```

옵션:

```text
--target left|right
--marker-id {aruco_marker_id}
```

산출물:

```text
{calibration_session_path}/controller_marker_calibration_left_controller.json
{calibration_session_path}/controller_marker_calibration_right_controller.json
```

중요 필드:

```text
summary.mean_controller_marker
samples[*].world_controller
samples[*].world_marker
samples[*].controller_marker
```

### 8.3 `project_controller_axes.py`

Calibration 결과를 원본 calibration 이미지 위에 다시 투영해서 controller axes가 맞는지 확인한다.

입력:

```text
{calibration_session_path}/metadata.json
{calibration_session_path}/controller_marker_calibration_{left/right}_controller.json
```

실행:

```bash
python Tools/ArucoCalibration/project_controller_axes.py \
  {calibration_session_path} \
  --target right
```

옵션:

```text
--target left|right
```

산출물:

```text
{calibration_session_path}/controller_axes_reprojection/{left/right}_controller/
```

### 8.4 `detect_table_marker_references.py`

Trajectory session의 reference image에서 table marker가 제대로 보이는지 확인한다.

입력:

```text
ArucoTrajectoryCaptures/{session_id}/session.json
ArucoTrajectoryCaptures/{session_id}/reference_*.png
```

실행:

```bash
python Tools/ArucoCalibration/detect_table_marker_references.py \
  {trajectory_session_path}
```

산출물:

```text
{trajectory_session_path}/table_marker_references.json
{trajectory_session_path}/table_marker_reference_detections/
```

주의:

```text
확인용 스크립트다. project_table_trajectory.py는 table marker를 다시 detect한다.
```

### 8.5 `project_table_trajectory.py`

Trajectory를 table marker 기준으로 변환하고, reference image 위에 reprojection한다.

입력:

```text
ArucoTrajectoryCaptures/{session_id}/session.json
ArucoTrajectoryCaptures/{session_id}/reference_*.png
optional: controller_marker_calibration_{left/right}_controller.json
```

Calibration 없이 controller trajectory 그대로 projection:

```bash
python Tools/ArucoCalibration/project_table_trajectory.py \
  {trajectory_session_path}
```

하나의 calibration 파일 사용:

```bash
python Tools/ArucoCalibration/project_table_trajectory.py \
  {trajectory_session_path} \
  {calibration_file_path}
```

Left/right calibration 따로 사용:

```bash
python Tools/ArucoCalibration/project_table_trajectory.py \
  {trajectory_session_path} \
  --left-calibration {left_calibration_file_path} \
  --right-calibration {right_calibration_file_path}
```

산출물:

```text
{trajectory_session_path}/trajectory_in_table_marker.json
{trajectory_session_path}/table_trajectory_reprojection/
{trajectory_session_path}/table_trajectory_reprojection/calibrated_trajectory_in_table_marker.json
{trajectory_session_path}/recording_XXX/calibrated_trajectory_in_table_marker.json
```

터미널 출력:

```text
Recording rate summary:
  recording_XXX:
    controller_hz: ...
    image_fps: ...
```

중요 필드:

```text
trajectory_in_table_marker.json의 trajectories.{left/right}_controller.trajectory[*].table_controller_marker
trajectory_in_table_marker.json의 direct_trajectories.{left/right}_controller.trajectory[*].table_controller_marker
recording_XXX/calibrated_trajectory_in_table_marker.json의 trajectory[*].{left/right}_controller
```

### 8.6 `trajectory_table_common.py`

직접 실행하지 않는다.

역할:

```text
table marker detection
camera intrinsics 변환
Unity pose <-> transform matrix 변환
solvePnP
projection drawing
JSON read/write
```
