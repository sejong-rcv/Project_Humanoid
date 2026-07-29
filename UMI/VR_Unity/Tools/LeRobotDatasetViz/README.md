# LeRobot dataset visualization

Hugging Face의 LeRobot dataset을 이 폴더의 `data/`에 내려받고, episode를
[Rerun](https://rerun.io/)으로 시각화합니다.

이 저장소의 LeRobot 소스와 Python 3.12 기반 `lerobot_0.5.1` conda 환경을 사용합니다.

```bash
cd /Users/sungmincho-kor/Git/Unity-PassthroughCameraApiSamples

PYTHONPATH="$PWD/lerobot/src" \
  /Users/sungmincho-kor/anaconda3/envs/lerobot_0.5.1/bin/python \
  VR_Unity/Tools/LeRobotDatasetViz/visualize_dataset.py \
  rcvsungmincho/umi_test_0710_v2
```

기본 실행은 `output/rcvsungmincho_umi_test_0710_v2_episode_0_ee_axes.rrd`를 만듭니다.
GUI로 바로 열려면 `--view`를 추가합니다.

```bash
PYTHONPATH="$PWD/lerobot/src" \
  /Users/sungmincho-kor/anaconda3/envs/lerobot_0.5.1/bin/python \
  VR_Unity/Tools/LeRobotDatasetViz/visualize_dataset.py \
  rcvsungmincho/umi_test_0710_v2 --view
```

`.rrd` 파일을 나중에 열 수도 있습니다.

```bash
/Users/sungmincho-kor/anaconda3/envs/lerobot_0.5.1/bin/rerun \
  VR_Unity/Tools/LeRobotDatasetViz/output/rcvsungmincho_umi_test_0710_v2_episode_0_ee_axes.rrd
```

Rerun에는 다음 데이터가 함께 표시됩니다.

- `observation/images/head`: head camera 영상
- `robot/left_ee`, `robot/right_ee`: `observation.state` pose의 3D 좌표축
- `robot/reference_axes`: 원점에 고정된 `+X FORWARD`, `+Y LEFT`, `+Z UP` 기준축
- `state/*`, `action/*`: 양손 pose의 scalar 채널

3D 공간은 저장된 robot/URDF 좌표계인 FLU(`X=forward`, `Y=left`, `Z=up`)로
설정됩니다. 각 EE 축은 X=빨강, Y=초록, Z=파랑이며 길이는 10 cm입니다.
dataset에는 head camera의 영상만 있고 3D head pose는 없으므로 head 축은 표시할
수 없습니다.
