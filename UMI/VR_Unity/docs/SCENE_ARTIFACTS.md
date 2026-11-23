# 씬과 산출물 규칙

| 화면·씬 파일 이름 | 소스·도구·Quest 폴더 이름 | 역할 |
| --- | --- | --- |
| MarkerBoard Calibration | `MarkerBoardCalibration` | 80 mm 마커 보드와 WorldAnker 사이의 강체변환 계산 |
| Coordinate Calibration | `CoordinateCalibration` | 보드 보정값을 읽어 Quest–SteamVR 정렬 및 회전 보정 저장 |
| UMI Calibration Trim | `UMICalibrationTrim` | 좌우 UMI 기본 보정값에 위치·회전 trim 적용 및 저장 |
| UMI Marker Calibration | `UMIMarkerCalibration` | RightUMI·LeftUMI와 마커 사이의 강체변환을 각각 계산 |
| Data Collection | `DataCollection` | 보정된 EE 위치 시각화·ZMQ 송신 및 로봇 배치 저장 |

Unity 씬은 `Assets/PassthroughCameraApiSamples/<폴더>/<화면 이름>.unity`에 있다. 시작 메뉴도 위 순서를 따른다. 관련 코드·namespace는 같은 폴더 이름을 쓰며, VIVE 하드웨어·공통 기능 파일은 기능 이름을 유지한다.

## Quest 저장 경로

기준 경로는 `/sdcard/Android/data/com.samples.passthroughcamera/files/`이다.

```text
MarkerBoardCalibration/
  <UTC>_capture_<id>/markerboard_calibration_capture.json
  <UTC>_calibration_<id>/markerboard_calibration.json
  <UTC>_calibration_<id>/markerboard_calibration_samples.json
CoordinateCalibration/
  <UTC>_registration_<id>/coordinate_calibration_registration.json
  coordinate_calibration_rotation_trim.json
UMICalibrationTrim/
  umi_calibration_trim.json
UMIMarkerCalibration/
  umi_marker_calibration_right.json
  umi_marker_calibration_left.json
DataCollection/
  data_collection_robot_placement.json
```

`<UTC>`는 `yyyyMMdd_HHmmss_fff`, `<id>`는 임의 8자리 ID다. 보드 캡처·보드 보정·좌표 등록은 새 폴더를 만든다. 회전 trim·UMI trim·UMI 마커 보정·로봇 배치는 루트의 최신 파일을 갱신하면서 변경 전·후 값을 `<UTC>_saved_<id>/<기존 JSON 이름>`에 보존한다. 기존 루트 파일도 첫 변경 전에 보관한다. 선택 기록은 같은 씬 폴더의 `<JSON 이름에서 .json 제외>_selection.json`이다.

선택 기록이 없으면 기존 최신 파일을 사용한다. 사용자가 특정 파일을 선택하면 그 파일을 우선하며, 선택된 파일이 누락되거나 잘못됐을 때 다른 값으로 바꾸지 않는다. 기본값 선택과 Reset은 이전 버전을 보존하며 다음 실행에서도 이전 결과를 자동 복원하지 않는다. 좌표 등록과 회전 trim은 보드의 `mount_id`·tracker serial이 맞아야 읽힌다.

루트 JSON은 마지막 저장본이다. 과거 결과 선택은 selection 파일로 기록하며 루트 JSON을 덮어쓰지 않는다. 외부 Python 뷰어 등에서 같은 과거 결과를 열려면 선택된 날짜 폴더의 JSON 경로를 직접 지정한다.

## 저장 결과 목록

모든 활성 씬에서 위쪽 `Saved results...`를 열고, 종류 → 항목 → `Load selected` 순서로 적용한다. 한 페이지에 4개를 표시하며 날짜는 Quest의 현지 시간이다. `[Current]`는 선택된 저장 원본을 뜻한다. 패널에서 항목만 고르면 적용되지 않으며, 미저장 Trim 수정이 있으면 불러올 때 교체된다는 안내를 표시한다.

| 씬 | 목록 종류 | 불러온 결과의 사용 |
| --- | --- | --- |
| MarkerBoard Calibration | Board, Capture logs | Board는 미리보기 및 Coordinate 입력으로 선택. 캡처·동반 samples JSON은 진단 자료로 유지하며 이전 Quest 세션의 촬영을 재개하지 않음 |
| Coordinate Calibration | Board, Registration, Rotation trim | 보드 호환성 검사 후 원본 교체. 현재 정렬을 해제하고 원점 확인·새 마커로 재적용 필요 |
| UMI Calibration Trim | UMI trim | 좌우 저장값을 함께 읽어 현재 미리보기 갱신 |
| UMI Marker Calibration | Right UMI, Left UMI | 해당 손의 마커 강체변환과 EE 미리보기 갱신 |
| Data Collection | UMI trim, Robot placement | Trim 씬과 같은 선택을 공유. 저장 배치는 마커 상대변환, Use default는 현재 HMD 기준 지면 배치 |

목록 안에서는 트리거·핀치로 항목과 버튼을 선택한다. `A` 불러오기, `B` 닫기, `X/Y` 이전·다음 페이지, 오른쪽 스틱 위·아래 항목 선택을 제공한다. 패널을 닫은 뒤에도 메뉴에서 쓴 버튼을 모두 뗄 때까지 씬의 입력을 막는다. 버튼 해제 프레임까지 소비해 촬영·저장·배치 조정이 이어서 실행되지 않게 한다. `Latest saved`는 최신 저장 결과를 따르며 `Use default`는 보정 없는 기본값을 사용한다. 저장 후에는 새 결과를 선택한다. 최신 루트 파일을 직접 선택하는 경우에는 변경되지 않는 버전 사본을 만든다.

잘못된 JSON, 다른 손의 보정, 다른 보드의 좌표 등록·회전 trim은 이유를 표시하고 적용을 막는다. Data Collection의 좌표 정렬은 Coordinate Calibration에서 적용된 현재 앱 세션 값을 사용한다. 따라서 Data Collection에서 과거 등록 파일만 골라 좌표 정렬을 생략하는 기능은 제공하지 않는다. Robot placement에서 `Use default`를 선택하거나 Reset하면 현재 HMD의 X/Z와 수평 방향을 사용하고, pelvis 높이는 지면 기준 HOME 발 메시 높이로 고정한다. 이때 저장 배치와 패키지 overlay는 적용하지 않는다. HMD 자세는 불러오는 순간에만 읽으며 이후 따라가지 않는다. 선택 기록이 없는 기존 자동 배치는 마커 기준 오프셋과 패키지 overlay를 계속 사용한다.

## 입력·출력 연결

`Coordinate Calibration`은 `MarkerBoardCalibration`의 장착 변환을 읽고 결과를 `CoordinateCalibration`에 저장한다. 적용된 정렬은 같은 앱 세션에서 공유된다. 앱 재시작·Quest 재중심화·추적 손실·송신 stream/origin 변경 시 재적용이 필요하다.

`UMI Calibration Trim`과 `Data Collection`은 `Resources/UMICalibrationTrim/umi_calibration_trim_base.json`에 포함된 기본 보정에 저장 trim을 더한다. `umi_calibration_trim_base_original.json`은 원본 보관본이다. 기본 JSON의 수치와 스키마는 이름 변경으로 바뀌지 않는다. `UMI Marker Calibration`의 결과는 별도의 결과이며, Data Collection의 기본 입력 선택은 그대로 유지한다.

로봇 배치의 패키지 기본 보정은 `Resources/DataCollection/data_collection_robot_placement_overlay.json`에 있다. Data Collection에서 저장한 배치가 있으면 이를 우선한다. 실제 데이터 송신 형식 `igris_ee_pose_v1`, tracker 입력 `vive.trackers`, 역할 이름 `WorldAnker`·`RightUMI`·`LeftUMI`와 변환 키는 유지한다. 로컬 궤적 기록 파일을 새로 만드는 기능은 이 이름 변경에 포함되지 않는다.

Data Collection은 X/Y/Z 위치 trim과 수평 Y축 회전을 허용한다. HOME 양발 메시 경계에서 기본 높이를 계산하고, `pelvis_height_trim_meters`를 별도로 더한다. 이 선택 필드는 schema 1 배치 파일에 함께 저장되며, 없는 예전 파일은 0으로 읽는다. 저장 배치나 패키지 보정의 월드 높이·기울기를 그대로 복원하지 않으므로 마커·Goal의 높이가 달라져도 사용자 높이 trim은 유지된다. 기본값과 Reset은 trim 0을 사용한다. 기존 `T_Marker_Pelvis`에는 실제 적용된 수직 골반 자세를 마커 상대변환으로 저장한다. 따라서 마커가 기울어져 있으면 파일의 상대 회전에는 그 기울기를 상쇄하는 성분이 들어갈 수 있다. 불러오기만 할 때 기존 파일은 변경하지 않는다. 컨트롤러 조절 방법은 [로봇 배치 안내](../README.MD#data-collection-로봇-배치)를 참고한다.

## 이전 파일의 자동 이전

앱 시작 시 `SceneArtifactPaths`가 기존 `TrackerMarkerCalibration`, `UMICalibration1Trim`, `UMITrackerMarkerCalibration`, `HmdIgrisTrajectory` 데이터를 새 경로로 한 번 복사한다. 원본 JSON·수치·ID는 그대로 보존한다. 보드와 좌표 파일을 분리하고 `_mount_`는 `_calibration_`, `_fixed_`는 `_registration_`으로 바꾼다.

새 경로에 파일이 있으면 덮어쓰지 않는다. 임시 파일을 통해 복사하며, 해당 씬의 이전이 끝난 뒤 `<씬 snake_case>_legacy_import_v1.txt`를 기록한다. 중단된 작업은 다음 실행에서 재시도하고, 완료 후 삭제·초기화한 파일은 예전 폴더에서 다시 가져오지 않는다. 이후 저장은 새 이름만 사용한다. 이전 JSON의 `record_kind`와 trim의 `base_resource` 값은 호환 입력으로 계속 허용한다.

기존 백업·녹화·검증 로그와 빌드에서 제외된 씬은 역사 자료로 원래 이름을 유지한다.

## 연결·검증 도구

```bash
bash Tools/DataCollection/connect_quest_usb.sh
uv run Tools/UMICalibrationTrim/view.py --trim /path/to/umi_calibration_trim.json
```

Unity의 `Tools > MarkerBoard Calibration > Verify scenes and behavior`는 다섯 씬과 보정 파일 이전·읽기·저장 목록 흐름을 검사한다. `Build Android APK`는 활성 씬을 `Temp/DataCollection.apk`로 빌드한다. 이번 목록 기능의 자동 검증·배포 산출물은 소스와 분리된 `Builds/ArtifactPicker/<날짜>/`에 보관한다. Editor 검사는 실제 착용 상태의 마커·트래커 정확도를 입증하지 않는다.
