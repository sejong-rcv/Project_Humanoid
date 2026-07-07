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

# UMICalibration


![alt text](UMICalibration.png)


### 역할
- controller pose -> UMI TCP pose 변환용

### 사용 방법
- UMI와 controller 고정
- UMI marker를 여러 각도에서 capture
- 오른손 controller + UMI: 왼손 `Y` 버튼으로 right controller calibration 저장
- 왼손 controller + UMI: 오른손 `B` 버튼으로 left controller calibration 저장

### 결과물
```text
UMICalibrationCaptures/left/controller_marker_calibration_left_controller.json
UMICalibrationCaptures/right/controller_marker_calibration_right_controller.json
```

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
RobotMarkerCalibrationInputs/robot_qpos.json
Robots/my_yor/rcv_yor.urdf
```

- robot marker + table marker가 동시에 보이게 정렬
- `Save` 버튼에 controller ray 2초 hover: sample 저장
- `Remove recent` 버튼에 controller ray 2초 hover: 최근 sample 삭제

### 결과물
```text
RobotMarkerCalibrationInputs/T_RobotBase_RightEE.json
RobotMarkerCalibrationCaptures/{session_id}/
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
BaseCalibrationCaptures/{session_id}/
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
RobotMarkerCalibrationInputs/T_RobotBase_RightEE.json
RobotMarkerCalibrationInputs/robot_qpos.json
BaseCalibrationCaptures/**/T_VR_TableMarker.json
RobotMarkerCalibrationCaptures/**/T_TableMarker_RobotMarker.json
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
RobotPlacementLogs/
RobotPlacementLogs/T_TableMarker_RobotBase.json
RobotPlacementTrajectories/
```

# RealTrajectorySend

### 역할
- latest `T_VR_TableMarker.json` + `RobotPlacementLogs/T_TableMarker_RobotBase.json` 기준 robot model placement
- left/right UMI TCP pose ZMQ publish
- camera image ZMQ publish
- 외부 receiver, lerobot, IK solver 입력 stream

### 사용 방법
- ZMQ PUB:

```text
tcp://*:5557
```

- scene 진입 후 publish 시작
- table marker, robot base, UMI TCP calibration 정상 상태 확인

### 결과물
```text
[json]
[json, raw_image_bytes]
```

JSON fields:

```text
seq
t_capture
image
left
right
```

- `left`, `right`: robot/URDF convention TCP pose
- `raw_image_bytes`: `image.w/h/c/order/flip_v` 기준 복원
