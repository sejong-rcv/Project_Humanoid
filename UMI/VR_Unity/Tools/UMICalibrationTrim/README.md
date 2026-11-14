# UMI calibration + trim MuJoCo viewer

저장된 VR calibration/trim으로 **IGRIS-C HOME 로봇의 EE에 붙는 VIVE tracker**를 시각화한다.
실시간 tracker 수신이나 IK 실행은 하지 않는다. 물리 적분 없이 HOME 자세를 유지하므로
중력이나 제어기 때문에 로봇 자세가 변하지 않는다.

## 실행

저장소 루트에서 실행한다. [uv](https://docs.astral.sh/uv/getting-started/installation/)가 필요하며
의존성은 스크립트의 PEP 723 설정으로 설치된다.

```bash
uv run UMI/VR_Unity/Tools/UMICalibrationTrim/view.py --trim /path/to/umi_calibration_trim.json
```

macOS에서는 MuJoCo의 managed viewer로 실행한다. Linux에서는 passive viewer로 실행된다.

`--trim`을 생략하면 이 도구 폴더의 `umi_calibration_trim.json`을 찾는다.
그 파일도 없으면 **NOT LOADED (zero trim)**을 출력하며 calibration만 표시한다.
명시적으로 지정한 파일이 없거나 잘못되면 오류로 종료한다.
`umi_calibration_trim.example.json`은 형식 참고용 **모든 값이 0인 예제**이며 실제 기기 보정값이 아니다.

실제 저장 파일은 Quest 앱의
`Application.persistentDataPath/UMICalibrationTrim/umi_calibration_trim.json`에 있다.
기기에서 내보낸 파일을 `--trim`으로 지정하거나 이 도구 폴더에 위 이름으로 복사한다.
VR 앱의 저장 파일과 이 로컬 파일은 자동 동기화되지 않는다.

로더는 앱과 동일하게 유한한 위치 trim과 각 축 ±180° 회전 trim을 허용한다. 자동 보정 결과도 같은 규칙으로 읽으며, 이전 JSON의 이름·메타데이터도 호환 입력으로 허용한다.

기타 옵션:

```bash
uv run UMI/VR_Unity/Tools/UMICalibrationTrim/view.py --help
uv run UMI/VR_Unity/Tools/UMICalibrationTrim/view.py --trim /path/to/umi_calibration_trim.json --qpos /path/to/robot_qpos.json
uv run UMI/VR_Unity/Tools/UMICalibrationTrim/view.py --trim /path/to/umi_calibration_trim.json --screenshot /tmp/umi.png
```

## 표시 및 조작

- 주황색: trim 적용 후 RightUMI mesh. 청록색: trim 적용 후 LeftUMI mesh.
- 반투명 흰색: trim 적용 전 tracker. `B` 키로 표시/숨김. zero trim이면 서로 겹친다.
- 빨강/초록/파랑: Unity에서 보이는 로컬 X/Y/Z 축. 로봇 EE와 tracker 양쪽에 14 cm 축을 표시한다.
- Linux passive viewer의 `R`: calibration과 trim 파일 재읽기. 잘못된 JSON이면 이전 표시를 유지한다.
- macOS managed viewer에서는 오른쪽 UI의 geom group 2/3으로 trim 적용 후/전 tracker를 전환한다.
- 마우스: MuJoCo 기본 회전/이동/줌. HOME qpos 변경 후에는 도구를 다시 실행한다.

## Unity와 공유하는 입력

| 입력 | VR 프로젝트 상대 경로 |
|---|---|
| Robot profile | `Assets/StreamingAssets/RobotProfiles/igris_c.json` |
| URDF | 위 profile의 `urdf_streaming_relative_path` |
| HOME qpos | 위 profile의 `qpos_streaming_relative_path` |
| Robot meshes | `Assets/Robots/igris_c/meshes/` |
| Calibration | `Assets/Resources/UMICalibrationTrim/umi_calibration_trim_base.json` |
| Tracker mesh | `Assets/PassthroughCameraApiSamples/DataCollection/Resources/ViveTracker/vr_tracker_vive_3_0.obj` |

URDF의 visual mesh, scale, origin과 HOME joint 값을 MJCF의 고정 body 구조로 옮긴다.
pelvis 높이는 Trim 씬처럼 0.86 m이며, MuJoCo 월드 방향은 URDF의 Z-up이다.
이것은 자세/보정값 확인용 환경으로, 동역학 모델이나 관절 제어 시뮬레이터는 아니다.

## 변환식

`UmiCalibrationTrimBaseLoader`와 `UmiCalibrationTrimStore.Apply`의 순서를 따른다.
원본 `T_UMITracker_EndEffector`는 SteamVR tracker 기준, URDF EE 축으로 정의되어 있다.

```text
C = Unity -> URDF : (x,y,z) -> (z,-x,y)
F = SteamVR -> Unity : (x,y,z) -> (x,y,-z)
R_unity = F @ R_calibration @ C
t_unity = F @ t_calibration
R_unity_trimmed = Ry(trim_y) @ Rx(trim_x) @ Rz(trim_z) @ R_unity
t_unity_trimmed = t_unity + translation_trim_m_xyz

R_calibration_trimmed = F @ R_unity_trimmed @ C.T
t_calibration_trimmed = F @ t_unity_trimmed
T_world_tracker = T_world_EE @ inverse(T_tracker_EE_trimmed)
```

Unity `LookRotation(z,y)`의 직교화도 적용한다. JSON에 이미 포함된 EE 축 후처리를
다시 적용하지 않는다. 왼손/오른손 역할도 서로 바꾸지 않는다.
tracker mesh는 SteamVR 원본 OBJ 좌표를 사용하고, RGB 축은 Unity 표시와 대응하도록
tracker의 Z 방향과 EE의 기저를 각각 변환한다.

기존 URDF, HOME qpos, calibration 및 trim 파일은 읽기 전용으로 사용한다.
