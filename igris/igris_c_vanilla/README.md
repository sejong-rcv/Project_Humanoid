# IGRIS-C vanilla Docker — 벤더 SDK + MuJoCo 시뮬 스택, 무수정

Robros 가 준 것 두 가지를 **손대지 않고** 컨테이너 하나에 담은 배포용 이미지다.

| 구성 | 출처 | 버전 | 이미지 안 경로 |
|---|---|---|---|
| MuJoCo 시뮬 스택 (controller `sim` · `igris_c_mujoco` · `bridge_sim` · dummy can/hand · param server) | 로봇 온보드 빌드 트리 `ws.zip` (macOS 에서 압축된 그대로) | `2.1.0post1` (`43d01c6 20260805`) | `/robros/ws` |
| 로봇 설정 (robot.yaml · 게인 · safe-set · 모션 프리셋 · URDF/MJCF xacro · 메시 · 컨트롤러 내장 ONNX) | NUC `/robros/configs` 복사본 | 2026-08-24 스냅샷 | `/robros/configs` |
| SDK (C++ 정적 라이브러리 + 예제 9종, Python wheel, ROS 2 패키지) | `github.com/robrosinc/igris_c_sdk_public` | `v2.1.0post2` | `/opt/igris_c_sdk_public` |

`build.sh` 가 원본의 SHA256 을 `vendor/SHA256SUMS` 에 남긴다. 이미지 안에서 `diff` 로 확인할 수 있게
벤더 파일은 전부 원본 그대로이고, 아래 "유일한 차이" 하나만 **파생 파일**로 추가된다.

## 유일한 차이 (벤더 파일은 안 건드림)

벤더 `configs/cyclonedds/cyclonedds.xml` 은 NUC 의 NIC 이름 `eno1` 을 고정한다. 컨테이너에는 `eno1` 이 없어
그대로 두면 DDS 참여자가 아예 안 뜬다. 그래서

- `/robros/cyclonedds_docker.xml` — NIC 자동탐지 XML (새 파일)
- `/robros/robot_docker.yaml` — 벤더 `robot.yaml` 에서 **`uri_file` 한 줄만** 위 XML 로 바꾼 사본 (Dockerfile 이 빌드 중 `diff` 로 "정확히 한 줄" 을 검증)

시뮬은 이 사본으로 기동한다. `docker exec … diff /robros/configs/robot.yaml /robros/robot_docker.yaml` 로 확인.

내용은 아니지만 **권한**도 하나 손본다: 벤더 `ws.zip` 은 macOS 에서 압축돼 모든 파일이 `-rw-r--r--` (실행 비트 소실).
그대로 풀면 `ros2 launch` 가 `executable 'shm_zero_node' not found` 로 죽는다. Dockerfile 이 `lib/` 아래 파일과
`manager`·`*.sh`·`*.py` 에 `chmod +x` 를 되돌린다 (파일 내용은 그대로).

그 밖에 이미지가 **추가**한 것 (벤더 수정 아님): 바이너리가 요구하는 시스템 라이브러리(RBDL 3.3.1 소스 빌드,
ONNX Runtime 1.20.1, fmt9, yaml-cpp0.8, glfw3 …), MuJoCo 창을 숨기는 Xvfb, `igris-bringup` 기립 스크립트(SDK 만 사용).

## 빌드 (배포자, 1회)

```bash
cd igris/igris_c_vanilla
./build.sh                    # ~/Downloads/ws.zip + ../configs + SDK git archive → vendor/ → docker build (10~20분, 네트워크 필요)
./build.sh /path/to/ws.zip    # ws.zip 위치가 다르면
```

배포는 이미지 파일로:

```bash
docker save igris-c-vanilla:2.1.0post1 | gzip > igris-c-vanilla-2.1.0post1.tar.gz   # ~1.5 GB
# 받는 쪽
docker load < igris-c-vanilla-2.1.0post1.tar.gz
```

`run.sh` 와 이 README 만 같이 주면 된다. (빌드 컨텍스트째 주려면 이 폴더 전체 — `vendor/` 포함 — 를 zip 하면 된다.)

## 실행 (연구원)

```bash
./run.sh                 # 시뮬 스택 기동 (백그라운드, MuJoCo 창은 컨테이너 안 Xvfb 에 숨김)
GUI=1 ./run.sh           # 호스트 X 디스플레이에 MuJoCo 창을 띄움
docker logs -f igris-c-sim          # 스택 로그. `Model compiled` / `bridge` / `sim` 줄이 보이면 정상
docker exec -it igris-c-sim igris-bringup      # 기립: resume → torque on → HOME → reset 반복 (z>0.7 이면 성공)
docker exec -it igris-c-sim bash               # ROS + ws + SDK 환경이 자동으로 잡힌 셸
```

`run.sh` 옵션: `IMG=`, `NAME=` 환경변수. GPU 는 nvidia 런타임이 있으면 자동으로 붙고, 없으면 mesa 소프트웨어 렌더링.

`igris-bringup` 은 SDK 클라이언트를 만들고 **1.5 s 기다린 뒤** 첫 요청을 보낸다. DDS 디스커버리가 끝나기 전에 보낸
요청은 조용히 사라진다(브리지 로그에 안 찍힘, 클라이언트는 `Request timeout`). 직접 SDK 코드를 쓸 때도 `Init()` 직후
바로 서비스 호출하지 말 것 — 실측으로 첫 `RESUME` 이 이 이유로 유실됐다.

### 왜 bringup 이 저 순서인가

1. MuJoCo 는 **일시정지로 시작** → `MUJOCO_SIM_RESUME`. 안 하면 `MotorStatus: 0 Hz`.
2. 토크 OFF 면 모드 전환이 거부됨 → `TORQUE_ON`.
3. `HOME` 프리셋 → 컨트롤러가 자세를 "붙잡음".
4. 모델이 자유부유(`mujoco.fixed: "false"`) 라 아무도 안 잡으면 넘어져 있고, 넘어진 뒤 HOME 을 줘도 못 일어난다.
   **자세를 붙잡은 상태에서 `MUJOCO_SIM_RESET`** 해야 스폰 자세로 선다. 한 번에 안 되면 반복.
5. 이후 `--low` 를 주면 `LOW_LEVEL_JOINT_CONTROL` 로 넘어간다 — 이때부터는 **당신의 `rt/lowcmd` 스트림**이 없으면 주저앉는다.

## SDK 쓰기 (컨테이너 안)

네임스페이스는 `robot.yaml` 의 `user_suffix: "001"` → **`igris_c_001`**, 도메인 **0**. `CYCLONEDDS_URI` 는 이미지에 설정돼 있다.

```bash
# Python (wheel 설치됨, py3.12). -I 필수: 온보드 ws 를 source 하면 같은 이름의 ROS 2 패키지
# `igris_c_sdk`(msg 바인딩) 가 sys.path 앞에 와서 wheel 을 가린다 (벤더 pixi.toml 도 PYTHONPATH="" 로 같은 이유를 적어둠).
python3 -I /opt/igris_c_sdk_public/python/client.py --domain-id 0 --namespace igris_c_001
# C++ 예제 (빌드됨)
/opt/igris_c_sdk_public/cyclonedds/build/cyclonedds_service 0 igris_c_001
/opt/igris_c_sdk_public/cyclonedds/build/cyclonedds_low_level_control 0 igris_c_001
# ROS 2 예제 (온보드 트리에 이미 빌드돼 있음)
ros2 run igris_c_sdk ros_lowstate_listener --ros-args -p robot_namespace:=igris_c_001
```

Python 에서 직접 (`python3 -I`):

```python
import igris_c_sdk as igc
igc.ChannelFactory.Instance().Init(0, "igris_c_001")
cl = igc.IgrisC_Client(); cl.Init()
cl.SendMujocoSimCmd(igc.MujocoSimCommandType.MUJOCO_SIM_RESUME, 5000)
cl.SetTorque(igc.TorqueType.TORQUE_ON, 5000)
cl.SendControlModeCommand(igc.ControlModeCommandType.CONTROL_MODE_CMD_MOTION_PRESET, "HOME", False, 5000)
```

`run.sh` 는 컨테이너를 **전용 브리지 네트워크(`igris-c-sim-net`)** 에 띄운다. DDS 디스커버리는 멀티캐스트라 같은 도커 브리지에
시뮬 컨테이너가 둘 있으면(둘 다 domain 0 + `igris_c_001`) 서로의 요청에 응답하고 상태가 섞인다 — 실측으로 겪었다.
호스트에서 자기 SDK 클라이언트를 붙이려면 `NET=host ./run.sh` (호스트 SDK 도 `CYCLONEDDS_URI` 를 자동탐지 XML 로).

## 의존성 근거

`objdump -p` 로 온보드 바이너리 전체의 NEEDED 를 모은 결과, 24.04 apt 에 없는 것은 **RBDL 3.3.1** (소스 빌드) 과
**ONNX Runtime ≥1.20.1** (공식 tarball) 둘뿐. `libmujoco.so.3.2.7` 은 `igris_c_mujoco` 옆에 동봉(`$ORIGIN`).
실기 전용 노드가 요구하는 `libpcanbasic.so.4`(CAN), `libdynamixel_sdk.so`(핸드) 는 **의도적으로 없다** — 시뮬 런치는 dummy 노드를 쓴다.

## 안 들어있는 것 / 알아둘 것

- **정책 노드(`igris_c_gmt_public`) · 텔레옵 · 리타게팅 은 없다.** SDK + 시뮬만이다. 기립은 컨트롤러 내장 HOME 프리셋으로 되고, 그 다음은 사용자 코드.
- `ws.zip` 의 `build/`(357 MB colcon 산출물) · `log/` · `launch_params_*` · `__MACOSX` 는 런타임에 안 쓰여 이미지에서 뺐다. `install/` 은 원본과 파일 단위 md5 동일.
- SDK Python GUI 예제(`sdk_gui_client.py`) 의 `dearpygui`, 센서 뷰어의 OpenCV 는 설치 안 했다. 필요하면 `pip3 install --break-system-packages dearpygui opencv-python`.
- RMW 는 ros:jazzy 기본(`rmw_fastrtps_cpp`) 그대로 — 벤더 `run_manager.sh` 도 RMW 를 지정하지 않는다. SDK 네이티브 경로는 RMW 와 무관(번들 CycloneDDS 정적 링크).
- `/dev/shm` 이 컨테이너에 격리되므로 같은 호스트의 실기 스택과 SHM 이름이 충돌하지 않는다.
- 코어 수가 적거나 다른 부하가 있으면 300 Hz 제어 루프가 떨어질 수 있다(`Control: … Hz` 로그). `--cap-add=SYS_NICE --ulimit rtprio=99` 는 `run.sh` 가 이미 준다.

## 파일

| 파일 | 역할 |
|---|---|
| `Dockerfile` | 위 표대로 조립. 벤더 파일 무수정, 파생 파일 1개 |
| `build.sh` | `vendor/` 스테이징(원본 zip · configs 복사 · SDK `git archive`) + `docker build` |
| `run.sh` | `docker run` 래퍼 (헤드리스/GUI, GPU 자동, ulimit) |
| `entrypoint.sh` | 환경 source → Xvfb(필요 시) → `ros2 launch igris_c_controller simulation.launch.py` |
| `bringup.py` | `igris-bringup`. 벤더 Python SDK 만으로 기립 + `rt/lowstate` 수신 확인. 이미지 자체 점검용 |
| `vendor/` | gitignore. 빌드 입력(ws.zip, configs, SDK tar, SHA256SUMS) |
