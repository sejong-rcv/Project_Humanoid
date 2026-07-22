# Scene 목록

```text
StartScene
UMICalibration
RobotMarkerCalibration
TableCalibration
RobotPlacement
RealTrajectorySend
```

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
Assets/Robots/my_yor/
Assets/StreamingAssets/Robots/my_yor/rcv_yor.urdf
Assets/StreamingAssets/RobotMarkerCalibrationInputs/my_yor/robot_qpos.json
Assets/StreamingAssets/RobotProfiles/my_yor.json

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
UMICalibrationCaptures/debug_compare/
```

- calibration JSON의 `mean_controller_marker`: controller 기준 detected marker pose
- `debug_compare/`: camera별 raw/detection 비교 packet (`m_saveDebugComparisonPacket` 활성 시)

### RealTrajectorySend 연계
- UMI Calibration 결과는 physical controller 기준으로 저장:
  - `left_controller` calibration은 physical left controller
  - `right_controller` calibration은 physical right controller
- 좌우 교차는 calibration 저장 시점이 아니라 RealTrajectorySend의 ZMQ payload 생성 시점에 적용:
  - physical LeftTCP/buttons -> JSON `right`
  - physical RightTCP/buttons -> JSON `left`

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
```

- `T_RobotBase_RightEE.json`: qpos + URDF FK로 계산한 robot base 기준 RightEE pose
- `T_TableMarker_RobotMarker.json`: table marker 기준 robot marker pose
- `vr_robot_base`: 저장하지 않는 preview/metadata용 robot base 추정값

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
```

- `T_VR_TableMarker.json`: VR/world 기준 table marker pose
- 가상 robot placement와 trajectory data collection의 workspace 기준 frame

# RobotPlacement

### 역할
- calibration 기반 robot model placement
- `robot_qpos.json` joint 값 적용

### 사용 방법
- 입력:

```text
RobotMarkerCalibrationInputs/{robot_id}/T_RobotBase_RightEE.json
RobotMarkerCalibrationInputs/{robot_id}/robot_qpos.json
TableCalibrationCaptures/**/T_VR_TableMarker.json
RobotMarkerCalibrationCaptures/{robot_id}/**/T_TableMarker_RobotMarker.json
UMICalibrationCaptures/**/controller_marker_calibration_*_controller.json
```

- scene 진입 후 robot pose 확인
- 왼쪽 hover 버튼에 ray 2초: `Adjust` / `Trajectory` mode 전환
- 오른쪽 hover 버튼에 ray 2초: recording start / stop
- recording start 후 3초 delay
- recording stop 시 마지막 3초 trim
- adjust mode: `Y` rot/trans, `X` axis, `A/B` +/- 조정

### 결과물
- Unity scene 내 robot pose
- debug/log output:

```text
RobotPlacementLogs/{robot_id}/
RobotPlacementLogs/{robot_id}/T_TableMarker_RobotBase.json
RobotPlacementTrajectories/{robot_id}/
```

# RealTrajectorySend

### 역할
- latest `T_VR_TableMarker.json` + `RobotPlacementLogs/{robot_id}/T_TableMarker_RobotBase.json` 기준 robot model placement
- physical right controller를 robot/JSON `left`, physical left controller를 robot/JSON `right`로 교차하여 UMI TCP pose publish
- camera image ZMQ publish
- 외부 receiver, lerobot, IK solver 입력 stream

### 사용 방법
- scene 진입 후 publish 시작
- table marker, robot base, UMI TCP calibration 정상 상태 확인

### Visualization
- Unity visualization은 physical controller 기준을 유지:
  - `LeftControllerRaw` / `RightControllerRaw`: 보정 전 controller pose
  - `LeftTCP` / `RightTCP`: controller -> marker calibration + marker -> TCP 보정 결과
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
```

- `ee_frame`: `robot_base` 또는 `arm_base` (`RealTrajectorySend.unity` 기본값: `robot_base`)
- `left`, `right`: 위 교차 적용 후 robot/URDF convention으로 변환한 TCP pose
- Unity -> robot/URDF axis mapping: `X=Unity Z`, `Y=-Unity X`, `Z=Unity Y`
- `raw_image_bytes`: `image.w/h/c/order/flip_v` 기준 복원
