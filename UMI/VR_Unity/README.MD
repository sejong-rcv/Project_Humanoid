# Scene 목록

```text
StartScene
UMICalibration
UMICalibration2
RobotMarkerCalibration
TableCalibration
RobotPlacement
RealTrajectorySend
```

# 코드 구조

각 scene은 필요한 범위에서 다음 구조를 사용한다.

```text
{Scene}Manager.cs
{Scene}View.cs
Services/{Scene}{Feature}Service.cs
Shared/{SharedFeature}.cs
```

- `Manager`: Unity lifecycle, View event 연결, Service 호출 순서만 담당
- `View`: UI, hover 입력, marker/축 visualization 담당
- `Service`: marker detection, calibration 계산, 저장, ZMQ 등 실제 기능 담당
- `Shared`: robot profile, calibration pair, ArUco worker 등 scene 공통 기능

Manager의 핵심 로직은 `Scene Flow`, `Core Logic`, `View Wiring`, `Service Setup` 영역으로 나눠 읽는다.

# Table/Robot marker 검출 공통

- camera/detection 해상도: `1280x960`
- 검출 요청 주기: `20 Hz`
- OpenCV 검출은 worker thread에서 실행
- Save hover 중에도 실시간 marker detection 유지
- hover 완료 순간 전용 camera frame + camera pose/timestamp를 고정한 뒤 저장

# StartScene

![StartScene](startscene.png)

### 역할
- 앱 시작 메뉴
- active scene 진입점
- robot profile 선택

# Robot Profiles

로봇별 runtime 설정은 `StreamingAssets/RobotProfiles/{robot_id}.json`에 둔다.
새 로봇은 `StreamingAssets/RobotProfiles/index.json`에 id를 추가하고 같은 id의 profile JSON을 만든다.

로봇별 기본 구조:

```text
Assets/Robots/rcv_worker/
Assets/StreamingAssets/Robots/rcv_worker/rcv_worker.urdf
Assets/StreamingAssets/RobotMarkerCalibrationInputs/rcv_worker/robot_qpos.json
Assets/StreamingAssets/RobotProfiles/rcv_worker.json
```

`rcv_worker` profile은 URDF 기준 `base_link`를 robot base, `right_tcp`를 robot marker/RightEE, `arm_base_link`를 양팔 공통 arm base로 사용한다.

# UMICalibration


![alt text](UMICalibration.png)


### 역할
- controller -> UMI marker calibration 생성
- RealTrajectorySend/RobotPlacement의 controller -> TCP 변환 입력 제공
- marker detection과 controller pose를 양쪽 passthrough camera에서 함께 수집

### 사용 방법
- UMI와 controller 고정
- UMI marker를 여러 각도에서 capture
- 오른손 controller + UMI: 왼손 `Y` 버튼으로 right controller calibration 저장
- 왼손 controller + UMI: 오른손 `B` 버튼으로 left controller calibration 저장

### Preview 및 camera 설정
- 양쪽 index trigger 중 하나를 누르는 동안 왼쪽 passthrough camera raw preview + marker overlay 표시
- trigger를 누르지 않을 때 검출된 marker border/XYZ 축을 Unity world에 표시
- camera 요청 해상도: `1280x960`, 최대 `30 FPS`

### 결과물
```text
UMICalibrationCaptures/controller_marker_calibration_left_controller.json
UMICalibrationCaptures/controller_marker_calibration_right_controller.json
```

- calibration JSON의 `mean_controller_marker`: controller 기준 detected marker pose

### RealTrajectorySend 연계
- UMI Calibration 결과는 physical controller 기준으로 저장:
  - `left_controller` calibration은 physical left controller
  - `right_controller` calibration은 physical right controller
- 좌우 교차는 calibration 저장 시점이 아니라 RealTrajectorySend의 ZMQ payload 생성 시점에 적용:
  - physical LeftTCP/buttons -> JSON `right`
  - physical RightTCP/buttons -> JSON `left`

# UMICalibration2

### 역할
- 기존 `UMICalibration` scene의 Quest camera/controller UI를 복사한 tracker-marker calibration scene
- ZMQ `vive.trackers`에서 role이 정확히 `RightUMI`, `LeftUMI`인 tracker와 ArUco marker 사이의 고정 강체변환을 각각 계산
- marker 설정: `DICT_6X6_100`, ID `0`, 한 변 `0.08 m`

### 사용 방법
- RightUMI tracker와 marker를 하나의 강체로 고정하고, 강체를 여러 위치와 pitch/yaw/roll로 움직이며 `X Capture RightUMI`를 반복한 뒤 `A Solve + save RightUMI`
- LeftUMI tracker도 같은 방식으로 `Y Capture LeftUMI`를 반복한 뒤 `B Solve + save LeftUMI`
- capture 횟수 quota는 없지만 강체변환을 풀기 위해 최소 3개의 서로 다른 회전이 필요하다. 같은 자세만 반복하면 solve하지 않는다.
- HMD/camera가 움직여도 각 camera frame의 capture-time pose와 같은 시각의 tracker pose를 사용한다.
- 같은 앱 세션에서 `Calibration2`가 적용되어 있으면 진입 즉시 그 `T_Quest_SteamVrUnity`를 tracker visualization에 사용한다.
- stream/origin 변경, Quest recenter, tracking loss 또는 앱 재시작으로 정렬이 무효화되면 `Calibration2`에서 marker reapply가 다시 필요하다.
- marker↔tracker 상수 solve에는 정렬 전 raw Lighthouse pose를 유지하므로 좌표계 정렬과 장착 상수가 섞이지 않는다.

### 결과물
Quest의 `Application.persistentDataPath/UMITrackerMarkerCalibration/` 아래에 role별 JSON을 별도로 저장한다.

```text
right_umi_marker_calibration.json
left_umi_marker_calibration.json
```

- `T_Marker_Tracker`: marker 좌표에서 tracker pose를 표현하는 재사용 상수
- `T_Tracker_Marker`: 위 변환의 역변환
- marker가 Quest world에서 검출되면 `T_Quest_Tracker = T_Quest_Marker * T_Marker_Tracker`
- `T_Quest_SteamVrUnity_diagnostic`은 solve 당시의 두 world 정렬 결과이며 tracker-marker 장착 상수로 사용하지 않는다.

# RobotMarkerCalibration

![alt text](RobotMarkerCalibration.png)

### 역할
- robot marker + table marker 동시 detection
- `robot_qpos.json` + URDF 기준 `T_RobotBase_RightEE.json` 자동 생성
- table marker 기준 robot marker pose 계산
- preview/visualization 용도로만 robot base pose 추정

### 사용 방법
- 입력:

```text
RobotMarkerCalibrationInputs/{robot_id}/robot_qpos.json
Robots/{robot_id}/{robot_urdf}.urdf
```

- robot marker + table marker가 동시에 보이게 정렬
- `Save` 버튼에 controller ray 2초 hover: sample 저장
- `Remove recent` 버튼에 controller ray 2초 hover: 최근 sample 삭제

### 결과물
```text
RobotMarkerCalibrationInputs/{robot_id}/T_RobotBase_RightEE.json
RobotMarkerCalibrationCaptures/{robot_id}/{session_id}/
T_TableMarker_RobotMarker.json
session metadata: vr_robot_base samples
RobotPlacementLogs/{robot_id}/pairs/{table_session_id}/{robot_marker_session_id}/T_VR_RobotBase.json
```

- `T_RobotBase_RightEE.json`: qpos + URDF FK로 계산한 robot base 기준 RightEE pose
- `T_TableMarker_RobotMarker.json`: table marker 기준 robot marker pose
- `vr_robot_base`: 저장하지 않는 preview/metadata용 robot base 추정값
- 유효한 최신 TableCalibration session이 있으면 두 session 조합의 원본 `T_VR_RobotBase.json`을 자동 생성

# TableCalibration

### 역할
- 새 workspace의 table marker 기준 frame 설정
- 가상 robot 배치 기준 위치 확보
- data collection workspace 기준점

### 사용 방법
- table marker 고정
- 가상 robot을 배치하고 데이터를 취득할 workspace에 table marker 배치
- Quest camera로 table marker capture
- `Save` 버튼에 controller ray 2초 hover: sample 저장
- `Remove recent` 버튼에 controller ray 2초 hover: 최근 sample 삭제

### 결과물
```text
TableCalibrationCaptures/{session_id}/
T_VR_TableMarker.json
RobotPlacementLogs/{robot_id}/pairs/{table_session_id}/{robot_marker_session_id}/T_VR_RobotBase.json
```

- `T_VR_TableMarker.json`: VR/world 기준 table marker pose
- 가상 robot placement와 trajectory data collection의 workspace 기준 frame
- 유효한 최신 RobotMarkerCalibration session이 있으면 두 session 조합의 원본 `T_VR_RobotBase.json`을 자동 생성

# RobotPlacement

### 역할
- TableCalibration + RobotMarkerCalibration session 조합 기반 robot model placement
- `robot_qpos.json` joint 값 적용
- 원본 배치는 유지하고 controller 보정 결과를 별도 JSON으로 저장

### 사용 방법
- 입력:

```text
RobotMarkerCalibrationInputs/{robot_id}/T_RobotBase_RightEE.json
RobotMarkerCalibrationInputs/{robot_id}/robot_qpos.json
Robots/{robot_id}/{robot_urdf}.urdf
RobotPlacementLogs/{robot_id}/pairs/{table_session_id}/{robot_marker_session_id}/T_VR_RobotBase.json
```

- scene 진입 시 최신 TableCalibration + RobotMarkerCalibration 조합을 선택
- `T_VR_RobotBase_adjusted.json`이 있으면 adjusted pose, 없으면 원본 pose 적용
- `Y`: rotation/translation 전환
- `X`: X/Y/Z 보정 축 전환
- `A/B` hold: 선택한 방향으로 +/- 보정
- `A+B`: adjusted JSON 삭제 후 원본 pose로 reset
- 보정 중 0.25초 간격 및 버튼을 놓는 순간 adjusted JSON 저장
- recording/trajectory 기능은 없음

### 결과물

```text
RobotPlacementLogs/{robot_id}/pairs/{table_session_id}/{robot_marker_session_id}/
T_VR_RobotBase.json
T_VR_RobotBase_adjusted.json
```

- `T_VR_RobotBase.json`: calibration으로 자동 생성된 원본이며 RobotPlacement에서 수정하지 않음
- `T_VR_RobotBase_adjusted.json`: controller로 수정한 pose, 없으면 원본 사용

# RealTrajectorySend

### 역할
- 최신 calibration pair의 effective robot base 기준 robot model placement
- physical right controller를 robot/JSON `left`, physical left controller를 robot/JSON `right`로 교차하여 UMI TCP pose publish
- timestamp가 맞는 camera image + 양쪽 TCP + Head pose ZMQ publish
- 외부 receiver, lerobot, IK solver 입력 stream

### 사용 방법
- scene 진입 후 `tcp://*:5557`, 목표 `30 Hz`로 publish 시작
- camera 요청 해상도: `320x240`, 최대 `30 FPS`
- calibration pair, UMI calibration, camera 상태 확인

### Visualization
- Unity visualization은 physical controller 기준을 유지:
  - `LeftControllerRaw` / `RightControllerRaw`: 보정 전 controller pose
  - `LeftTCP` / `RightTCP`: controller -> marker calibration + marker -> TCP 보정 결과
  - `RobotLeftEE` / `RobotRightEE`: 배치된 robot의 양쪽 EE
  - 축 색상: red `+X`, green `+Y`, blue `+Z` (Unity world 표시)

### 좌표 및 전송 규칙
- ZMQ PUB endpoint: `tcp://*:5557`
- marker -> TCP 보정:
  - RightTCP: profile의 `right_tcp_to_detected_marker` inverse 후 local `Y 180°`
  - LeftTCP: RightTCP 보정 후 local `Y 180°` 추가
- ZMQ payload 생성 시에만 physical side를 교차:
  - physical RightTCP/buttons -> JSON `left`
  - physical LeftTCP/buttons -> JSON `right`

### 결과물
```text
[json]
[json, raw_image_bytes]
```

JSON fields:

```text
seq
t_capture
ee_frame
buttons
image
left
right
head
```

- `ee_frame`: 항상 `robot_base`
- `left`, `right`: 위 교차 적용 후 robot/URDF convention으로 변환한 TCP pose
- `head`: camera timestamp에 맞춘 Head pose를 robot base frame으로 변환한 값
- Unity -> robot/URDF axis mapping: `X=Unity Z`, `Y=-Unity X`, `Z=Unity Y`
- `raw_image_bytes`: `image.w/h/c/order/flip_v` 기준 복원

# Quest calibration 백업/복원

도구:

```text
Tools/BackUpCalibration/quest_artifact_sync.py
```

최신 runtime calibration 전체 백업:

```bash
python3 Tools/BackUpCalibration/quest_artifact_sync.py backup
```

가장 최신 로컬 백업 복원:

```bash
python3 Tools/BackUpCalibration/quest_artifact_sync.py restore
```

특정 백업 복원:

```bash
python3 Tools/BackUpCalibration/quest_artifact_sync.py restore \
  Tools/BackUpCalibration/backup_YYYYMMDD_HHMMSS
```

- 기본 백업 위치: `Tools/BackUpCalibration`
- backup은 앱을 종료하지 않음
- restore는 앱을 force-stop하고 기존 calibration을 `pre_restore_*`로 먼저 백업
- restore 결과는 새 최신 session ID로 삽입되어 다음 앱 실행부터 사용
