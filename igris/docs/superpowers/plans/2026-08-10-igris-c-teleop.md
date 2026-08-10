# IGRIS-C 상체 Teleop (IsaacTeleop + Quest 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Isaac Sim 안의 IGRIS-C 휴머노이드를 하체 고정 상태에서 Meta Quest 3 컨트롤러 + HMD로 상체(양팔 IK + 허리 HMD 매핑 + 핸드 open/close) teleoperation 하고, 에피소드를 HDF5로 녹화한 뒤 LeRobot v3 데이터셋으로 변환한다. (목은 소스 URDF가 fixed이므로 제어 제외 — 2026-08-10 사용자 결정)

**Architecture:** Isaac Lab 3.0의 `fixed_base_upper_body_ik_g1_env_cfg.py` 패턴을 IGRIS-C용으로 복제한다. 로봇 USD는 **기존 `extras/wrist_hand_independent/igris_c.usd`를 재사용**한다(같은 소스 URDF에서 변환된 검증본; 손목·핸드 드라이브 게인이 USD에 저작되어 있어 재변환 시 게인이 깨짐 — 2026-08-10 사용자 지적으로 재변환 태스크를 검증 태스크로 축소). 신규 확장 `igris_c_teleop`은 PinkIK 액션(양팔 14관절), HMD→허리 매퍼, isaacteleop 리타게팅 파이프라인, teleop/녹화 스크립트를 제공한다. 로봇 몸통(`base_link`)이 URDF/articulation root이며, 골반(`Link_Waist_Pitch`)을 월드에 고정 조인트로 용접해 "하체 고정 + 허리로 상체 기울임"을 구현한다.

**Tech Stack:** Isaac Sim 6.0.0-rc(내장 Python 3.12.13) + Isaac Lab 3.0(`isaaclab` 6.1.5) + `isaacteleop` 1.3.107rc1 + `isaaclab_teleop` 0.5.1 + pin-pink 3.1.0 + CloudXR(auto-webrtc) + lerobot 0.5.2(conda env `lerobot`).

## Global Constraints

- **Python 실행**: 모든 sim 코드는 Isaac Sim 내장 Python으로 실행 — `cd /home/rcv/IsaacLab && ./isaaclab.sh -p <script.py> [args]`. pytest는 `./isaaclab.sh -p -m pytest <dir>` (pytest 9.0.3 설치됨). conda 환경 사용 금지 (예외: LeRobot 변환은 conda env `lerobot`, Python 3.12, lerobot 0.5.2 editable).
- **수정 금지 경로**: `~/IsaacLab`, `~/isaacsim`, `Project_Humanoid/igris/igris_c_isaacsim_public` (읽기·복사만 허용). 신규 코드는 전부 `/home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/`에.
- **git**: 리포 루트는 `/home/rcv/workspace/Project_Humanoid` (main 브랜치, 직접 커밋 관례). 커밋 메시지는 conventional commits(`feat:`, `test:`, `docs:`).
- **원본 에셋 경로**(이하 `$SRC`로 표기): `/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab/robros_lab/assets/robots/robros/igris_c/from_urdf`. 소스 URDF는 `$SRC/urdf/igris_c_v2_wrist_hand_isaac.urdf`(XML 파스 기준 전체 55관절 = revolute 51 + fixed 4(Left/Right_Hand, 목 2); 소스에 주석 처리된 joint 템플릿이 있어 grep 카운트는 과대집계됨). 목 2관절은 `type="fixed"` 그대로 유지하며 제어에서 제외한다(2026-08-10 사용자 결정). 메시 참조는 상대경로(`../meshes/...`, `../meshes_v2/...`).
- **로봇 USD**: 기존 `$SRC/usd/extras/wrist_hand_independent/igris_c.usd`를 읽기 전용으로 참조해 재사용한다(재변환 금지 — 손목·핸드 드라이브 게인이 이 USD에 저작되어 있고 robros_lab Student Policy 환경에서 검증됨). Task 2의 URDF 사본은 pink IK의 kinematic 모델 소스로만 쓰인다.
- **관절 명명**: 허리 `Joint_Waist_{Yaw,Roll,Pitch}`, 팔 `Joint_{Shoulder_{Pitch,Roll,Yaw},Elbow_Pitch,Wrist_{Yaw,Roll,Pitch}}_{Left,Right}`, 핸드 `[lr]_{0..10}_joint_*` 22개(active 12 = 인덱스 0,1,3,5,7,9; distal 10 = 2,4,6,8,10; URDF `<mimic>` 없음 — distal도 직접 구동). EE 링크 `Link_Wrist_Pitch_{Left,Right}`, base `base_link`(= 몸통; 허리 체인은 base_link→…→`Link_Waist_Pitch`(골반)→다리로 내려감).
- **디바이스 규약**: `IsaacTeleopDevice.advance()`는 파이프라인 `TensorReorderer.output_order`가 정의한 **flat 텐서 하나**를 반환(세션 시작 전 `None`). `ValueInput`의 이름은 반드시 `"world_T_anchor"`. Quest 3 프로파일은 `CLOUDXR_JS_ENV`, 클라이언트는 헤드셋 브라우저에서 `https://nvidia.github.io/IsaacTeleop/client/release-1.3.x/`.
- **XR 성능**: teleop 실행 시 `remove_camera_configs(env_cfg)` + `env_cfg.sim.render.antialiasing_mode = "DLSS"` (카메라 녹화 시에만 `--enable_cameras`로 유지).
- **env 액션 레이아웃**(액션 매니저가 cfg 필드 순서로 연결): `upper_body_ik`(36 = 좌EE 7 + 우EE 7 + 핸드 22) ⊕ `waist`(3 = Waist Yaw,Roll,Pitch) = **39D**.
- **디바이스 텐서 레이아웃**(파이프라인 출력): `[left_ee(7), right_ee(7), grip_left(1), grip_right(1), head_pose(7)]` = **23D**. 7D 포즈는 `[x,y,z,qx,qy,qz,qw]`.

---

### Task 1: 확장 패키지 스캐폴드

**Files:**
- Create: `igris_c_teleop/setup.py`
- Create: `igris_c_teleop/igris_c_teleop/__init__.py`
- Create: `igris_c_teleop/igris_c_teleop/{assets,retargeting,ik,envs}/__init__.py`
- Create: `igris_c_teleop/tests/__init__.py`

**Interfaces:**
- Produces: pip 패키지 `igris_c_teleop` (kit python에 editable 설치), 이후 모든 태스크가 `import igris_c_teleop` 사용. `igris_c_teleop.PKG_ROOT: pathlib.Path` (패키지 디렉토리), `igris_c_teleop.ASSETS_DIR: pathlib.Path` (= PKG_ROOT / "data").

- [ ] **Step 1: 디렉토리와 setup.py 작성**

`igris_c_teleop/setup.py`:

```python
from setuptools import find_packages, setup

setup(
    name="igris_c_teleop",
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    include_package_data=True,
    package_data={"igris_c_teleop": ["data/**/*"]},
    description="IGRIS-C upper-body teleoperation with IsaacTeleop (Isaac Lab 3.0)",
)
```

`igris_c_teleop/igris_c_teleop/__init__.py`:

```python
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PKG_ROOT / "data"
```

`assets/retargeting/ik/envs/tests`의 `__init__.py`는 빈 파일.

- [ ] **Step 2: kit python에 editable 설치**

Run: `cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop && /home/rcv/isaacsim/kit/python/bin/python3 -m pip install -e .`
Expected: `Successfully installed igris_c_teleop-0.1.0`

- [ ] **Step 3: import 검증**

Run: `cd /home/rcv/IsaacLab && ./isaaclab.sh -p -c "import igris_c_teleop; print(igris_c_teleop.PKG_ROOT)"`
Expected: 패키지 경로 출력, 에러 없음

- [ ] **Step 4: Commit**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "feat: igris_c_teleop 확장 스캐폴드"
```

---

### Task 2: teleop_full URDF 생성기 (TDD)

**Files:**
- Create: `igris_c_teleop/scripts/make_teleop_full_urdf.py`
- Create: `igris_c_teleop/tests/test_make_teleop_full_urdf.py`
- Create (생성물): `igris_c_teleop/igris_c_teleop/data/urdf/igris_c_teleop_full.urdf`

**Interfaces:**
- Consumes: `$SRC/urdf/igris_c_v2_wrist_hand_isaac.urdf`
- Produces: `make_teleop_full_urdf(src: Path, dst: Path) -> None` — mesh filename을 절대경로로 재작성한 이식용 URDF 사본을 dst에 저장 (kinematic 변경 없음 — 목은 fixed 유지). 이 URDF는 Task 3(USD 변환)과 Task 5(pink IK)가 사용.

- [ ] **Step 1: 실패하는 테스트 작성**

`igris_c_teleop/tests/test_make_teleop_full_urdf.py`:

```python
import xml.etree.ElementTree as ET
from pathlib import Path

SRC = Path(
    "/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab"
    "/robros_lab/assets/robots/robros/igris_c/from_urdf/urdf/igris_c_v2_wrist_hand_isaac.urdf"
)


def _generate(tmp_path):
    from scripts.make_teleop_full_urdf import make_teleop_full_urdf

    dst = tmp_path / "igris_c_teleop_full.urdf"
    make_teleop_full_urdf(SRC, dst)
    return ET.parse(dst).getroot()


def test_neck_joints_stay_fixed(tmp_path):
    root = _generate(tmp_path)
    types = {j.get("name"): j.get("type") for j in root.findall("joint")}
    assert types["Joint_Neck_Yaw"] == "fixed"
    assert types["Joint_Neck_Pitch"] == "fixed"


def test_mesh_paths_absolute_and_exist(tmp_path):
    root = _generate(tmp_path)
    filenames = [m.get("filename") for m in root.iter("mesh")]
    assert len(filenames) > 0
    for f in filenames:
        assert f.startswith("/"), f
        assert Path(f).is_file(), f


def test_joint_census_unchanged(tmp_path):
    root = _generate(tmp_path)
    types = {j.get("name"): j.get("type") for j in root.findall("joint")}
    assert types["Left_Hand"] == "fixed"
    assert types["Right_Hand"] == "fixed"
    assert types["Joint_Waist_Yaw"] == "revolute"
    # kinematic 변경 없음: XML 파스 기준 전체 55관절, revolute 51 (fixed 4 = Left/Right_Hand + 목 2)
    # (grep 카운트 56/52는 소스의 주석 처리된 joint 템플릿을 과대집계한 값)
    assert len(types) == 55
    assert sum(1 for t in types.values() if t == "revolute") == 51
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop && /home/rcv/IsaacLab/isaaclab.sh -p -m pytest tests/test_make_teleop_full_urdf.py -v`
Expected: FAIL (`ModuleNotFoundError: scripts`)

- [ ] **Step 3: 구현**

`igris_c_teleop/scripts/make_teleop_full_urdf.py` (스크립트 디렉토리에 빈 `__init__.py`도 추가):

```python
"""igris_c_v2_wrist_hand_isaac.urdf -> 이식용 teleop_full URDF (절대 메시 경로, kinematic 변경 없음)."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def make_teleop_full_urdf(src: Path, dst: Path) -> None:
    tree = ET.parse(src)
    root = tree.getroot()
    urdf_dir = src.resolve().parent
    for mesh in root.iter("mesh"):
        f = mesh.get("filename")
        if f and not f.startswith("/"):
            mesh.set("filename", str((urdf_dir / f).resolve()))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="unicode", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    make_teleop_full_urdf(args.src, args.dst)
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop && /home/rcv/IsaacLab/isaaclab.sh -p -m pytest tests/test_make_teleop_full_urdf.py -v`
Expected: 3 passed

- [ ] **Step 5: 실제 URDF 생성**

Run:
```bash
cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop
/home/rcv/IsaacLab/isaaclab.sh -p scripts/make_teleop_full_urdf.py \
  --src "/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab/robros_lab/assets/robots/robros/igris_c/from_urdf/urdf/igris_c_v2_wrist_hand_isaac.urdf" \
  --dst igris_c_teleop/data/urdf/igris_c_teleop_full.urdf
```
Expected: 파일 생성됨

- [ ] **Step 6: Commit**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "feat: teleop_full URDF 생성기 (절대 메시 경로, 목은 fixed 유지)"
```

---

### Task 3: 기존 wrist_hand_independent USD 검증 (재변환은 fallback)

**Files:**
- Create: `igris_c_teleop/scripts/verify_usd_joints.py`
- Create (fallback 전용, Step 3 검증 실패 시에만): `igris_c_teleop/scripts/convert_teleop_full_usd.py` + `data/usd/teleop_full/` 생성물

**Interfaces:**
- Consumes: 기존 `$SRC/usd/extras/wrist_hand_independent/igris_c.usd` (읽기 전용; 재변환 금지 — Global Constraints의 "로봇 USD" 항목 참조)
- Produces: Sim 6.0 로드 + 51-DOF 검증이 끝난 로봇 USD 경로 확정 — Task 4의 `TELEOP_FULL_USD`가 이 경로를 사용. **골반 앵커는 Task 5의 env cfg에서 spawn 후 처리.** fallback(검증 실패 시): Task 2의 URDF로 재변환하되, 이 경우 손목·핸드 게인이 generic(100/1)으로 바뀌므로 Task 4 액추에이터에서 명시적 게인 지정이 필요함을 리포트에 기록.

> **기본 경로**: 재변환 없이 기존 USD를 검증한다. Step 1-2(변환)는 **Step 3 검증이 실패할 때만** 수행하는 fallback이다 — 검증이 통과하면 Step 3, 4만 수행한다.

- [ ] **(fallback) Step 1: 변환 스크립트 작성**

`igris_c_teleop/scripts/convert_teleop_full_usd.py` (참고 원형: `igris_c_isaacsim_public/scripts/tools/convert_urdf.py` — 단 mimic 조인트가 없으므로 mimic fixup 불필요):

```python
"""teleop_full URDF -> USD 변환 (Isaac Lab 3.0 UrdfConverter)."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--urdf", type=str, required=True)
parser.add_argument("--usd", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

cfg = UrdfConverterCfg(
    asset_path=args_cli.urdf,
    usd_dir=os.path.dirname(args_cli.usd),
    usd_file_name=os.path.basename(args_cli.usd),
    fix_base=False,  # root(base_link=몸통)는 자유. 골반 앵커는 env에서 fixed joint로 처리.
    merge_fixed_joints=False,  # Link_Neck_*, *_Hand 링크 구조 보존
    force_usd_conversion=True,
    joint_drive=UrdfConverterCfg.JointDriveCfg(
        gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=1.0)
    ),
)
UrdfConverter(cfg)
print(f"[OK] wrote {args_cli.usd}")
simulation_app.close()
```

- [ ] **(fallback) Step 2: 변환 실행**

Run:
```bash
cd /home/rcv/IsaacLab && ./isaaclab.sh -p \
  /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/convert_teleop_full_usd.py \
  --urdf /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/igris_c_teleop/data/urdf/igris_c_teleop_full.urdf \
  --usd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/igris_c_teleop/data/usd/teleop_full/igris_c.usd
```
Expected: `[OK] wrote ...igris_c.usd`, 크래시 없음. `UrdfConverterCfg` 필드 에러가 나면 `/home/rcv/IsaacLab/source/isaaclab/isaaclab/sim/converters/urdf_converter_cfg.py`를 열어 필드명을 맞춘다 (fix_base/merge_fixed_joints/joint_drive는 확인 완료된 필드).

- [ ] **Step 3: 관절 검증 스크립트 작성 + 기존 USD에 실행**

`igris_c_teleop/scripts/verify_usd_joints.py`:

```python
"""생성된 USD의 관절 리스트를 로드해 기대 관절 존재를 검증."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--usd", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 200))
robot = Articulation(
    ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=args_cli.usd),
        actuators={},
    )
)
sim.reset()
names = robot.joint_names
print(f"num_joints={len(names)}")
for n in names:
    print(" ", n)
expected = {"Joint_Wrist_Pitch_Left", "Joint_Wrist_Pitch_Right",
            "l_0_joint_thumb_proximal", "r_10_joint_little_distal", "Joint_Waist_Pitch"}
missing = expected - set(names)
assert not missing, f"missing joints: {missing}"
# 기대 DOF = revolute 51 (fixed joint는 articulation 관절로 안 잡힘; 목은 fixed 유지)
assert "Joint_Neck_Yaw" not in names, "neck must stay fixed (excluded by user decision)"
assert len(names) == 51, f"expected 51 joints, got {len(names)}"
print("[OK] joint verification passed")
simulation_app.close()
```

Run: `cd /home/rcv/IsaacLab && ./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/verify_usd_joints.py --usd /home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab/robros_lab/assets/robots/robros/igris_c/from_urdf/usd/extras/wrist_hand_independent/igris_c.usd`
Expected: `[OK] joint verification passed`. 51이 아니거나 로드 실패면: 실제 관절 목록을 리포트에 기록하고, 원인이 USD 자체 결함일 때만 fallback Step 1-2(재변환)를 수행한 뒤 fallback USD로 재검증.

- [ ] **Step 4: Commit**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "test: 기존 wrist_hand_independent USD 검증 (51 DOF, Sim 6.0 로드)"
```

---

### Task 4: ArticulationCfg + 스폰 안정성 검증

**Files:**
- Create: `igris_c_teleop/igris_c_teleop/assets/igris_c.py`
- Create: `igris_c_teleop/scripts/smoke_spawn.py`

**Interfaces:**
- Consumes: Task 3의 USD
- Produces: `igris_c_teleop.assets.igris_c.IGRIS_C_TELEOP_FULL_CFG: ArticulationCfg` — Task 5 scene이 사용. 골반 앵커 함수 `igris_c_teleop.assets.igris_c.anchor_pelvis(prim_path: str) -> None` (spawn된 로봇의 `Link_Waist_Pitch`를 월드에 용접).

- [ ] **Step 1: ArticulationCfg 작성**

`igris_c_teleop/igris_c_teleop/assets/igris_c.py`. 게인은 robros_lab 검증값을 ImplicitActuatorCfg로 이식(delay/slack 모델은 sim teleop에 불필요하므로 제외 — robros 리포 자체의 `IGRIS_C_SIM_CFG`도 implicit 단순화를 쓰는 전례 있음):

```python
"""IGRIS-C teleop 로봇 설정 (Isaac Lab 3.0)."""

from pathlib import Path

from igris_c_teleop import ASSETS_DIR

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# 기존 검증된 변환본 재사용 (손목·핸드 드라이브 게인이 USD에 저작됨; igris_c_isaacsim_public은 읽기 전용 참조)
IGRIS_C_SRC_ASSETS = Path(
    "/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab"
    "/robros_lab/assets/robots/robros/igris_c/from_urdf"
)
TELEOP_FULL_USD = str(IGRIS_C_SRC_ASSETS / "usd" / "extras" / "wrist_hand_independent" / "igris_c.usd")
TELEOP_FULL_URDF = str(ASSETS_DIR / "urdf" / "igris_c_teleop_full.urdf")

# 게인 출처: igris_c_isaacsim_public robros.py IGRISC_EXPLICIT_ACTUATOR (delay/slack 제외)
IGRIS_C_TELEOP_ACTUATORS = {
    "hip_knee": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Pitch.*", ".*Knee.*"],
        stiffness=118.435253, damping=15.079645,
        armature={".*Hip_Pitch.*": 0.3, ".*Knee.*": 0.18},
        effort_limit_sim=150.0, velocity_limit_sim=10.4720,
    ),
    "hip_roll": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Roll.*"],
        stiffness=122.136354, damping=10.367256, armature=0.06,
        effort_limit_sim=120.0, velocity_limit_sim=13.2994,
    ),
    "yaw_shoulder_elbow": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Yaw.*", ".*Waist_Yaw.*", ".*_Shoulder_.*", ".*_Elbow_.*"],
        stiffness=121.514570, damping=6.077864, armature=0.02,
        effort_limit_sim=60.0, velocity_limit_sim=16.0221,
    ),
    "pla": ImplicitActuatorCfg(
        joint_names_expr=[".*Ankle.*", ".*Waist_Roll.*", ".*Waist_Pitch.*"],
        stiffness={".*Waist_Roll.*": 660.634418, ".*Waist_Pitch.*": 230.579719,
                   ".*Ankle_Pitch.*": 93.373568, ".*Ankle_Roll.*": 77.634366},
        damping={".*Waist_Roll.*": 34.67, ".*Waist_Pitch.*": 12.10,
                 ".*Ankle_Pitch.*": 14.863025, ".*Ankle_Roll.*": 12.355893},
        armature={".*Waist_Roll.*": 0.114, ".*Waist_Pitch.*": 0.047,
                  ".*Ankle_Pitch.*": 0.14, ".*Ankle_Roll.*": 0.12},
        effort_limit_sim={".*Waist_Roll.*": 217.0253, ".*Waist_Pitch.*": 120.0,
                          ".*Ankle_Pitch.*": 163.1163, ".*Ankle_Roll.*": 148.7251},
        velocity_limit_sim={".*Waist_Roll.*": 8.6608, ".*Waist_Pitch.*": 15.6655,
                            ".*Ankle_Pitch.*": 18.1383, ".*Ankle_Roll.*": 19.8934},
    ),
    # 손목/핸드: USD에 저작된 드라이브 게인(100/1) 사용
    "wrist": ImplicitActuatorCfg(
        joint_names_expr=["Joint_Wrist_.*"], stiffness=None, damping=None,
    ),
    "hands": ImplicitActuatorCfg(
        joint_names_expr=["[lr]_[0-9]+_joint_.*"], stiffness=None, damping=None,
    ),
}

IGRIS_C_TELEOP_FULL_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=TELEOP_FULL_USD,
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8, solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.961),
        joint_pos={
            ".*_Hip_Pitch_.*": -0.2, ".*_Hip_Roll_.*": 0.0, ".*_Hip_Yaw_.*": 0.0,
            ".*_Knee_Pitch_.*": 0.3, ".*_Ankle_Pitch_.*": -0.1, ".*_Ankle_Roll_.*": 0.0,
            ".*_Waist_.*": 0.0,
            ".*_Shoulder_Pitch_Left": 0.13, ".*_Shoulder_Roll_Left": 0.13,
            ".*_Shoulder_Yaw_Left": 0.0, ".*_Elbow_Pitch_Left": -0.3,
            ".*_Shoulder_Pitch_Right": 0.13, ".*_Shoulder_Roll_Right": -0.13,
            ".*_Shoulder_Yaw_Right": -0.0, ".*_Elbow_Pitch_Right": -0.3,
            ".*_Wrist_Yaw_.*": 0.0, ".*_Wrist_Pitch_.*": 0.0,
            "Joint_Wrist_Roll_Left": 0.523598776, "Joint_Wrist_Roll_Right": -0.523598776,
            "[lr]_[0-9]+_joint_.*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators=IGRIS_C_TELEOP_ACTUATORS,
    soft_joint_pos_limit_factor=0.98,
)


def anchor_pelvis(robot_prim_path: str) -> None:
    """spawn된 로봇의 골반(Link_Waist_Pitch)을 현재 위치에서 월드에 용접한다.

    root(base_link=몸통)는 자유 상태로 두어 허리 관절이 상체를 기울일 수 있게 한다.
    """
    import isaacsim.core.utils.stage as stage_utils
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = stage_utils.get_current_stage()
    pelvis_path = f"{robot_prim_path}/Link_Waist_Pitch"
    pelvis = stage.GetPrimAtPath(pelvis_path)
    assert pelvis.IsValid(), f"pelvis prim not found: {pelvis_path}"
    joint = UsdPhysics.FixedJoint.Define(stage, f"{robot_prim_path}/pelvis_world_anchor")
    joint.CreateBody1Rel().SetTargets([pelvis.GetPath()])
    # body0 미지정 = 월드 고정. localPose0(월드 프레임)를 골반의 현재 월드 포즈로 설정.
    xform = UsdGeom.Xformable(pelvis).ComputeLocalToWorldTransform(0.0)
    pos = xform.ExtractTranslation()
    quat = xform.ExtractRotationQuat()
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(pos[0], pos[1], pos[2]))
    joint.CreateLocalRot0Attr().Set(
        Gf.Quatf(quat.GetReal(), *(float(v) for v in quat.GetImaginary()))
    )
```

주의: `Link_Waist_Pitch`의 로봇 내부 prim 경로는 변환기 출력 구조에 따라 `{robot_prim_path}/Link_Waist_Pitch`가 아닐 수 있다(중간 스코프 존재 가능). Step 2 실행 시 assert가 실패하면 `stage_utils`로 트리를 출력해 실제 경로를 찾아 수정한다.

- [ ] **Step 2: 스폰 스모크 테스트 작성 + 실행**

`igris_c_teleop/scripts/smoke_spawn.py`:

```python
"""teleop_full 로봇 스폰 + 골반 앵커 + 500스텝 안정성 검증 (M1 전반부)."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

from igris_c_teleop.assets.igris_c import IGRIS_C_TELEOP_FULL_CFG, anchor_pelvis

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 200))
cfg = IGRIS_C_TELEOP_FULL_CFG.replace(prim_path="/World/Robot")
robot = Articulation(cfg)
anchor_pelvis("/World/Robot")
sim.reset()

root_pos0 = robot.data.root_pos_w.clone()
for i in range(500):
    robot.set_joint_position_target(robot.data.default_joint_pos)
    robot.write_data_to_sim()
    sim.step()
    robot.update(sim.get_physics_dt())

drift = torch.norm(robot.data.root_pos_w - root_pos0).item()
jerr = torch.abs(robot.data.joint_pos - robot.data.default_joint_pos).max().item()
print(f"root drift={drift:.4f} m, max joint err={jerr:.4f} rad")
assert not torch.isnan(robot.data.joint_pos).any(), "NaN in joint state"
assert drift < 0.05, f"root drifted {drift} m"
assert jerr < 0.15, f"joint error {jerr} rad"
print("[OK] spawn stability passed")
simulation_app.close()
```

Run: `cd /home/rcv/IsaacLab && ./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/smoke_spawn.py`
Expected: `[OK] spawn stability passed`

- [ ] **Step 3: 허리 구동 방향 검증 추가 + 실행**

`smoke_spawn.py` 끝(assert 통과 후)에 추가 — 허리 pitch를 +0.3 rad 명령했을 때 **몸통이 기울고 골반은 고정**인지 확인:

```python
targets = robot.data.default_joint_pos.clone()
waist_pitch_idx = robot.joint_names.index("Joint_Waist_Pitch")
targets[:, waist_pitch_idx] = 0.3
for _ in range(400):
    robot.set_joint_position_target(targets)
    robot.write_data_to_sim()
    sim.step()
    robot.update(sim.get_physics_dt())

pelvis_idx = robot.body_names.index("Link_Waist_Pitch")
pelvis_drift = torch.norm(robot.data.body_pos_w[:, pelvis_idx] - root_pos0).item()  # 참고 출력용
root_moved = torch.norm(robot.data.root_pos_w - root_pos0).item()
print(f"after waist bend: root(torso) moved {root_moved:.4f} m, pelvis drift ref {pelvis_drift:.4f}")
assert root_moved > 0.01, "torso did not lean — pelvis anchor direction wrong"
print("[OK] waist bend leans torso")
```

Run: 동일 명령. Expected: `[OK] waist bend leans torso`. 실패(몸통이 안 움직이고 다리가 움직임) 시 fallback: 변환을 `root_link_name="Link_Waist_Pitch"` + `fix_base=True`로 재실행하고 anchor_pelvis 호출 제거 — 이 경우 Task 5의 pink base frame 일치 여부를 반드시 재검증.

- [ ] **Step 4: Commit**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "feat: IGRIS-C teleop_full ArticulationCfg + 골반 앵커 + 스폰 검증"
```

---

### Task 5: Pink IK 설정 + Env 설정 + gym 등록

**Files:**
- Create: `igris_c_teleop/igris_c_teleop/ik/pink_cfg.py`
- Create: `igris_c_teleop/igris_c_teleop/envs/teleop_env_cfg.py`
- Modify: `igris_c_teleop/igris_c_teleop/envs/__init__.py`
- Create: `igris_c_teleop/scripts/smoke_env.py`

**Interfaces:**
- Consumes: Task 4의 `IGRIS_C_TELEOP_FULL_CFG`, `anchor_pelvis`, `TELEOP_FULL_URDF`
- Produces: gym id `"Igris-Teleop-UpperBody-Abs-v0"`; `IGRIS_UPPER_BODY_IK_ACTION_CFG` (36D 액션: L-EE 7 + R-EE 7 + 핸드 22); `IgrisCTeleopEnvCfg` (액션 39D = 36 + waist 3). `WAIST_JOINT_NAMES = ["Joint_Waist_Yaw", "Joint_Waist_Roll", "Joint_Waist_Pitch"]`, `HAND_JOINT_NAMES` (22개 순서 고정 리스트) — Task 6/9가 동일 순서 사용.

- [ ] **Step 1: pink IK cfg 작성**

`igris_c_teleop/igris_c_teleop/ik/pink_cfg.py` (구조 원형: `~/IsaacLab/.../locomanipulation/pick_place/configs/pink_controller_cfg.py`):

```python
"""IGRIS-C 상체 pink IK 설정. IK 체인 = 양팔 14관절 (허리·다리는 sim 상태로 잠금, 목은 fixed)."""

from isaaclab.controllers.pink_ik import LocalFrameTaskCfg, NullSpacePostureTaskCfg, PinkIKControllerCfg
from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg

# 핸드 22관절 액션 순서 (active 12 -> distal 10). Task 6 TriggerHandMapper와 동일 순서.
HAND_JOINT_NAMES = [
    "l_0_joint_thumb_proximal", "l_1_joint_thumb_middle", "l_3_joint_index_middle",
    "l_5_joint_middle_middle", "l_7_joint_ring_middle", "l_9_joint_little_middle",
    "r_0_joint_thumb_proximal", "r_1_joint_thumb_middle", "r_3_joint_index_middle",
    "r_5_joint_middle_middle", "r_7_joint_ring_middle", "r_9_joint_little_middle",
    "l_2_joint_thumb_distal", "l_4_joint_index_distal", "l_6_joint_middle_distal",
    "l_8_joint_ring_distal", "l_10_joint_little_distal",
    "r_2_joint_thumb_distal", "r_4_joint_index_distal", "r_6_joint_middle_distal",
    "r_8_joint_ring_distal", "r_10_joint_little_distal",
]

WAIST_JOINT_NAMES = [
    "Joint_Waist_Yaw", "Joint_Waist_Roll", "Joint_Waist_Pitch",
]

IGRIS_UPPER_BODY_IK_CONTROLLER_CFG = PinkIKControllerCfg(
    articulation_name="robot",
    base_link_name="base_link",
    num_hand_joints=22,
    show_ik_warnings=True,
    fail_on_joint_limit_violation=False,
    variable_input_tasks=[
        LocalFrameTaskCfg(
            frame="Link_Wrist_Pitch_Left",
            base_link_frame_name="base_link",
            position_cost=8.0, orientation_cost=4.0, lm_damping=75, gain=0.075,
        ),
        LocalFrameTaskCfg(
            frame="Link_Wrist_Pitch_Right",
            base_link_frame_name="base_link",
            position_cost=8.0, orientation_cost=4.0, lm_damping=75, gain=0.075,
        ),
        NullSpacePostureTaskCfg(
            cost=0.05, lm_damping=75,
            controlled_frames=["Link_Wrist_Pitch_Left", "Link_Wrist_Pitch_Right"],
            controlled_joints=[
                "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Yaw_Left",
                "Joint_Shoulder_Pitch_Right", "Joint_Shoulder_Roll_Right", "Joint_Shoulder_Yaw_Right",
            ],
            gain=0.075,
        ),
    ],
    fixed_input_tasks=[],
)

IGRIS_UPPER_BODY_IK_ACTION_CFG = PinkInverseKinematicsActionCfg(
    pink_controlled_joint_names=[
        "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Yaw_Left",
        "Joint_Elbow_Pitch_Left",
        "Joint_Wrist_Yaw_Left", "Joint_Wrist_Roll_Left", "Joint_Wrist_Pitch_Left",
        "Joint_Shoulder_Pitch_Right", "Joint_Shoulder_Roll_Right", "Joint_Shoulder_Yaw_Right",
        "Joint_Elbow_Pitch_Right",
        "Joint_Wrist_Yaw_Right", "Joint_Wrist_Roll_Right", "Joint_Wrist_Pitch_Right",
    ],
    hand_joint_names=HAND_JOINT_NAMES,
    target_eef_link_names={
        "left_wrist": "Link_Wrist_Pitch_Left",
        "right_wrist": "Link_Wrist_Pitch_Right",
    },
    asset_name="robot",
    controller=IGRIS_UPPER_BODY_IK_CONTROLLER_CFG,
)
```

주의: `PinkIKControllerCfg`/`PinkInverseKinematicsActionCfg`의 필드는 G1 cfg에서 확인된 것만 사용했다. import 에러 시 `/home/rcv/IsaacLab/source/isaaclab/isaaclab/controllers/pink_ik/pink_ik_cfg.py`와 `pink_actions_cfg.py`에서 실제 필드명을 확인해 맞춘다. `urdf_path`는 env `__post_init__`에서 주입(Step 2).

- [ ] **Step 2: env cfg + 등록 작성**

`igris_c_teleop/igris_c_teleop/envs/teleop_env_cfg.py` (구조 원형: `fixed_base_upper_body_ik_g1_env_cfg.py`; 자유 조작이므로 물체·태스크 없음):

```python
"""IGRIS-C 상체 teleop 환경 (자유 조작)."""

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils.configclass import configclass

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg

from igris_c_teleop.assets.igris_c import (
    IGRIS_C_TELEOP_FULL_CFG,
    TELEOP_FULL_URDF,
    anchor_pelvis,
    filter_wrist_self_collisions,
)
from igris_c_teleop.ik.pink_cfg import IGRIS_UPPER_BODY_IK_ACTION_CFG, WAIST_JOINT_NAMES


def _anchor_pelvis_event(env, env_ids):
    robot_prim = env.scene["robot"].cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
    anchor_pelvis(robot_prim)
    # Task 4에서 확인: Link_Wrist_Yaw/Pitch 콜라이더 겹침(~15.6mm)이 Wrist_Roll을 0.39rad 재밍 — 필터 필수
    filter_wrist_self_collisions(robot_prim)


@configclass
class IgrisCTeleopSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = IGRIS_C_TELEOP_FULL_CFG
    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


@configclass
class ActionsCfg:
    # 필드 순서 = 액션 텐서 순서: [pink 36 | waist 3] = 39D
    upper_body_ik = IGRIS_UPPER_BODY_IK_ACTION_CFG
    waist = JointPositionActionCfg(
        asset_name="robot",
        joint_names=WAIST_JOINT_NAMES,
        preserve_order=True,
        use_default_offset=False,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        actions = ObsTerm(func=base_mdp.last_action)
        joint_pos = ObsTerm(func=base_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=base_mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        root_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("robot")})
        root_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)


@configclass
class EventCfg:
    anchor_pelvis = EventTerm(func=_anchor_pelvis_event, mode="startup")


@configclass
class IgrisCTeleopEnvCfg(ManagerBasedRLEnvCfg):
    scene: IgrisCTeleopSceneCfg = IgrisCTeleopSceneCfg(num_envs=1, env_spacing=2.5)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    commands = None
    rewards = None
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 600.0
        self.sim.dt = 1 / 200
        self.sim.render_interval = 2
        self.actions.upper_body_ik.controller.urdf_path = TELEOP_FULL_URDF
```

`igris_c_teleop/igris_c_teleop/envs/__init__.py`:

```python
import gymnasium as gym

gym.register(
    id="Igris-Teleop-UpperBody-Abs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.teleop_env_cfg:IgrisCTeleopEnvCfg"},
)
```

주의 (검증 포인트 2개): ① startup 이벤트 시그니처/타이밍이 Lab 3.0에서 다르면 `~/IsaacLab` 내 `mode="startup"` 사용례를 grep해 맞춘다. ② `PinkIKControllerCfg`에 `urdf_path` 외 `mesh_path` 류 필수 필드가 있으면 G1의 `__post_init__` 주입부(`fixed_base_upper_body_ik_g1_env_cfg.py:383-387`)를 다시 보고 맞춘다.

- [ ] **Step 3: env 스모크 테스트 (홀드 + 허리 겸용) 작성 + 실행**

`igris_c_teleop/scripts/smoke_env.py`:

```python
"""env 로드 + 현재 EE 포즈 홀드 + 허리 명령 시 IK 보상 검증 (M1 후반부)."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import igris_c_teleop.envs  # noqa: F401  (gym 등록)
from isaaclab.envs import ManagerBasedRLEnv

env = gym.make("Igris-Teleop-UpperBody-Abs-v0").unwrapped
assert isinstance(env, ManagerBasedRLEnv)
env.reset()

robot = env.scene["robot"]
lidx = robot.body_names.index("Link_Wrist_Pitch_Left")
ridx = robot.body_names.index("Link_Wrist_Pitch_Right")


def ee_pose_action():
    """현재 EE 월드 포즈를 [pos, quat xyzw] 7D로 (액션 규약에 맞춰) 추출."""
    poses = []
    for idx in (lidx, ridx):
        p = robot.data.body_pos_w[0, idx]
        q_wxyz = robot.data.body_quat_w[0, idx]
        q_xyzw = torch.tensor([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], device=p.device)
        poses.append(torch.cat([p, q_xyzw]))
    return torch.cat(poses)


hold = ee_pose_action()
hand = torch.zeros(22, device=env.device)
waist = torch.zeros(3, device=env.device)
action = torch.cat([hold, hand, waist]).unsqueeze(0)
assert action.shape[1] == env.action_manager.total_action_dim, (
    f"action dim mismatch: {action.shape[1]} vs {env.action_manager.total_action_dim}"
)

l0 = robot.data.body_pos_w[0, lidx].clone()
for _ in range(200):
    env.step(action)
hold_err = torch.norm(robot.data.body_pos_w[0, lidx] - l0).item()
print(f"hold EE drift: {hold_err:.4f} m")
assert hold_err < 0.05, "EE drifted while holding"

# 허리 pitch 0.25 rad 명령, EE 타겟은 동일(월드) — IK가 팔로 보상해야 함
waist2 = torch.tensor([0.0, 0.0, 0.25], device=env.device)
action2 = torch.cat([hold, hand, waist2]).unsqueeze(0)
for _ in range(400):
    env.step(action2)
comp_err = torch.norm(robot.data.body_pos_w[0, lidx] - l0).item()
waist_idx = robot.joint_names.index("Joint_Waist_Pitch")
waist_actual = robot.data.joint_pos[0, waist_idx].item()
print(f"waist={waist_actual:.3f} rad, EE error under waist bend: {comp_err:.4f} m")
assert waist_actual > 0.15, "waist did not track command"
assert comp_err < 0.08, "IK did not compensate waist motion — base frame sync suspect"
print("[OK] env smoke passed (M1)")
env.close()
simulation_app.close()
```

Run: `cd /home/rcv/IsaacLab && ./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/smoke_env.py`
Expected: `[OK] env smoke passed (M1)`. `comp_err` assert 실패 시 `pink_task_space_actions.py`의 `_get_base_link_frame_transform`이 어느 프레임을 쓰는지 확인(root vs base_link 이름 조회)하고, 필요하면 EE 타겟을 그 프레임 기준으로 변환해 공급하도록 Task 9의 teleop 루프에 반영.

- [ ] **Step 4: Commit**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "feat: pink IK 설정 + teleop env + gym 등록 + M1 스모크"
```

---

### Task 6: HMD·트리거 매퍼 (TDD, 순수 Python)

**Files:**
- Create: `igris_c_teleop/igris_c_teleop/retargeting/mappers.py`
- Create: `igris_c_teleop/tests/test_mappers.py`

**Interfaces:**
- Consumes: 없음 (numpy만)
- Produces:
  - `HeadWaistMapper(waist_limits, waist_gains=(1.0, 0.4, 0.6), deadband_rad=0.035, rate_limit_rad_s=2.0, ema_alpha=0.3)` — `.calibrate(head_quat_xyzw)`, `.update(head_quat_xyzw, dt) -> np.ndarray shape (3,)` = `[waist_yaw, waist_roll, waist_pitch]`
  - `TriggerHandMapper(close_fractions, rate_limit=3.0)` — `.update(grip_left, grip_right, upper_limits_22, dt) -> np.ndarray shape (22,)` (HAND_JOINT_NAMES 순서; grip은 GripperRetargeter 출력 ±1)
- Task 9의 teleop 루프가 사용.

- [ ] **Step 1: 실패하는 테스트 작성**

`igris_c_teleop/tests/test_mappers.py`:

```python
import numpy as np
import pytest

from igris_c_teleop.retargeting.mappers import HeadWaistMapper, TriggerHandMapper

WAIST_LIMITS = np.array([[-1.0, 1.0], [-0.3, 0.3], [-0.3, 0.6]])
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def quat_yaw(angle):
    return np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])


def make_mapper(**kw):
    m = HeadWaistMapper(waist_limits=WAIST_LIMITS, **kw)
    m.calibrate(IDENTITY)
    return m


def test_identity_gives_zeros():
    m = make_mapper()
    out = m.update(IDENTITY, dt=0.02)
    assert out.shape == (3,)
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-9)


def test_deadband_suppresses_small_motion():
    m = make_mapper(deadband_rad=0.05)
    out = m.update(quat_yaw(0.03), dt=0.02)
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-9)


def test_yaw_gain_applied():
    m = make_mapper(deadband_rad=0.0, ema_alpha=1.0, rate_limit_rad_s=100.0)
    out = m.update(quat_yaw(0.5), dt=0.02)
    assert out[0] == pytest.approx(0.5 * 1.0, abs=1e-6)  # waist_yaw = gain*rel_yaw
    assert abs(out[1]) < 1e-9 and abs(out[2]) < 1e-9


def test_rate_limit_bounds_step():
    m = make_mapper(deadband_rad=0.0, ema_alpha=1.0, rate_limit_rad_s=1.0)
    out = m.update(quat_yaw(1.0), dt=0.02)
    assert abs(out[0]) <= 1.0 * 0.02 + 1e-9


def test_waist_clamped_to_limits():
    m = make_mapper(deadband_rad=0.0, ema_alpha=1.0, rate_limit_rad_s=1000.0)
    for _ in range(200):
        out = m.update(quat_yaw(3.0), dt=0.05)
    assert out[0] <= WAIST_LIMITS[0, 1] + 1e-9


def test_hand_mapper_open_close():
    hm = TriggerHandMapper(close_fractions=np.full(22, 0.8), rate_limit=1000.0)
    upper = np.full(22, 1.5)
    closed = hm.update(-1.0, -1.0, upper, dt=1.0)   # -1 = close
    np.testing.assert_allclose(closed, 0.8 * 1.5, atol=1e-6)
    opened = hm.update(1.0, 1.0, upper, dt=1.0)     # +1 = open
    np.testing.assert_allclose(opened, 0.0, atol=1e-6)


def test_hand_mapper_rate_limited():
    hm = TriggerHandMapper(close_fractions=np.full(22, 0.8), rate_limit=1.0)
    upper = np.full(22, 1.5)
    step = hm.update(-1.0, -1.0, upper, dt=0.02)
    assert np.all(step <= 1.0 * 0.02 + 1e-9)


def test_hand_mapper_sides_independent():
    hm = TriggerHandMapper(close_fractions=np.full(22, 0.8), rate_limit=1000.0)
    upper = np.full(22, 1.0)
    out = hm.update(-1.0, 1.0, upper, dt=1.0)   # 왼손만 close
    assert np.all(out[:6] > 0.7) and np.all(out[12:17] > 0.7)   # 왼손 active+distal
    assert np.all(out[6:12] < 1e-6) and np.all(out[17:22] < 1e-6)  # 오른손
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop && /home/rcv/IsaacLab/isaaclab.sh -p -m pytest tests/test_mappers.py -v`
Expected: FAIL (`ImportError: mappers`)

- [ ] **Step 3: 구현**

`igris_c_teleop/igris_c_teleop/retargeting/mappers.py`:

```python
"""HMD/트리거 → 관절 타겟 매퍼 (sim 비의존, numpy 전용)."""

import numpy as np


def _quat_to_euler_zyx(q_xyzw: np.ndarray) -> tuple[float, float, float]:
    """xyzw 쿼터니언 -> (yaw, pitch, roll), ZYX intrinsic."""
    x, y, z, w = q_xyzw
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    sp = np.clip(2 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sp)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return yaw, pitch, roll


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def _quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


class HeadWaistMapper:
    """HMD 상대 회전 -> [waist_yaw, waist_roll, waist_pitch]. (목은 fixed — 제어 제외)

    waist = gain * deadband(상대회전). 전 채널 EMA + rate limit + 클램프.
    """

    def __init__(self, waist_limits, waist_gains=(1.0, 0.4, 0.6),
                 deadband_rad=0.035, rate_limit_rad_s=2.0, ema_alpha=0.3):
        self.waist_limits = np.asarray(waist_limits, dtype=np.float64)  # (3,2) yaw/roll/pitch
        self.waist_gains = np.asarray(waist_gains, dtype=np.float64)
        self.deadband = deadband_rad
        self.rate_limit = rate_limit_rad_s
        self.alpha = ema_alpha
        self._q0_inv = None
        self._filt = np.zeros(3)   # EMA 상태 (yaw, pitch, roll)
        self._out = np.zeros(3)    # rate-limit 상태

    def calibrate(self, head_quat_xyzw) -> None:
        self._q0_inv = _quat_conj(np.asarray(head_quat_xyzw, dtype=np.float64))
        self._filt = np.zeros(3)
        self._out = np.zeros(3)

    def _deadband(self, v):
        return 0.0 if abs(v) < self.deadband else v - np.sign(v) * self.deadband

    def update(self, head_quat_xyzw, dt: float) -> np.ndarray:
        assert self._q0_inv is not None, "calibrate() first"
        q_rel = _quat_mul(self._q0_inv, np.asarray(head_quat_xyzw, dtype=np.float64))
        yaw, pitch, roll = _quat_to_euler_zyx(q_rel)
        raw = np.array([self._deadband(yaw), self._deadband(pitch), self._deadband(roll)])
        self._filt = self.alpha * raw + (1 - self.alpha) * self._filt
        f_yaw, f_pitch, f_roll = self._filt

        target = np.array([f_yaw, f_roll, f_pitch]) * self.waist_gains   # (yaw, roll, pitch) 순
        target = np.clip(target, self.waist_limits[:, 0], self.waist_limits[:, 1])

        max_step = self.rate_limit * dt
        self._out = self._out + np.clip(target - self._out, -max_step, max_step)
        return self._out.copy()


class TriggerHandMapper:
    """그리퍼 커맨드(±1; -1=close) -> 핸드 22관절 타겟 (HAND_JOINT_NAMES 순서).

    타겟 = close_fraction * 관절 상한 (close 시), 0 (open 시). rate limit 적용.
    레이아웃: [왼손 active 6, 오른손 active 6, 왼손 distal 5, 오른손 distal 5].
    """

    LEFT_SLICES = (slice(0, 6), slice(12, 17))
    RIGHT_SLICES = (slice(6, 12), slice(17, 22))

    def __init__(self, close_fractions, rate_limit=3.0):
        self.close_fractions = np.asarray(close_fractions, dtype=np.float64)
        self.rate_limit = rate_limit
        self._out = np.zeros(22)

    def update(self, grip_left: float, grip_right: float, upper_limits_22, dt: float) -> np.ndarray:
        upper = np.asarray(upper_limits_22, dtype=np.float64)
        target = np.zeros(22)
        for grip, slices in ((grip_left, self.LEFT_SLICES), (grip_right, self.RIGHT_SLICES)):
            if grip < 0.0:  # close
                for s in slices:
                    target[s] = self.close_fractions[s] * upper[s]
        max_step = self.rate_limit * dt
        self._out = self._out + np.clip(target - self._out, -max_step, max_step)
        return self._out.copy()
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop && /home/rcv/IsaacLab/isaaclab.sh -p -m pytest tests/test_mappers.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "feat: HMD 허리·목 매퍼 + 트리거 핸드 매퍼 (TDD)"
```

---

### Task 7: M1 완결 — 스크립트 타겟 추종 검증

**Files:**
- Create: `igris_c_teleop/scripts/scripted_targets_test.py`

**Interfaces:**
- Consumes: Task 5 env, Task 6 매퍼
- Produces: 자동화된 M1 게이트 (팔 EE 원궤적 추종 + HMD 시뮬레이션 입력으로 허리·목 구동)

- [ ] **Step 1: 스크립트 작성**

`igris_c_teleop/scripts/scripted_targets_test.py` — `smoke_env.py`와 동일한 부트스트랩(AppLauncher headless + gym.make) 후:

```python
import numpy as np
import torch

from igris_c_teleop.ik.pink_cfg import WAIST_JOINT_NAMES
from igris_c_teleop.retargeting.mappers import HeadWaistMapper

# ... (env 생성, robot/lidx/ridx/ee_pose_action()은 smoke_env.py와 동일 코드 재사용) ...

hold = ee_pose_action()
hand = torch.zeros(22, device=env.device)
dt = env.step_dt   # = sim.dt * decimation = 0.02 s

# 1) EE 원궤적: 반경 6cm, ω=0.4 rad/s, 좌우 동시
# (2026-08-10 사용자 결정: pink gain 0.075는 의도적 저대역 anti-jump 세팅이라 추종 지연이 크므로
#  궤적을 완화해 무점프·안정성·오차 게이트를 검증하고, 실측 지연은 기록만 — 게인 튜닝은 M3 체감 후)
errs = []
for i in range(750):
    t = i * dt
    offset = torch.tensor([0.06 * np.cos(0.4 * t) - 0.06, 0.0, 0.06 * np.sin(0.4 * t)],
                          device=env.device)
    tgt = hold.clone()
    tgt[0:3] += offset
    tgt[7:10] += offset
    action = torch.cat([tgt, hand, torch.zeros(3, device=env.device)]).unsqueeze(0)
    env.step(action)
    errs.append(torch.norm(robot.data.body_pos_w[0, lidx] - tgt[0:3]).item())
tail_err = float(np.mean(errs[250:]))
print(f"mean tracking error (steady state): {tail_err:.4f} m")
assert tail_err < 0.05, "EE tracking too poor"

# 2) 가상 HMD 요잉 스윕 -> 허리+목 추종
limits = robot.data.joint_pos_limits[0]  # (num_joints, 2)
widx = [robot.joint_names.index(n) for n in WAIST_JOINT_NAMES]
mapper = HeadWaistMapper(waist_limits=limits[widx].cpu().numpy())
mapper.calibrate(np.array([0.0, 0.0, 0.0, 1.0]))
for i in range(500):
    t = i * dt
    yaw = 0.4 * np.sin(0.5 * t)
    hmd = np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])
    wn = torch.tensor(mapper.update(hmd, dt), dtype=torch.float32, device=env.device)
    action = torch.cat([hold, hand, wn]).unsqueeze(0)
    env.step(action)
waist_yaw = robot.data.joint_pos[0, widx[0]].item()
print(f"final waist yaw: {waist_yaw:.3f} rad")
assert abs(waist_yaw) > 0.05, "waist did not follow simulated HMD"
print("[OK] scripted targets test passed (M1 complete)")
```

주의: `robot.data.joint_pos_limits` 속성명이 다르면(`joint_limits` 등) `~/IsaacLab/source/isaaclab/isaaclab/assets/articulation/articulation_data.py`에서 확인.

- [ ] **Step 2: 실행 + 통과 확인**

Run: `cd /home/rcv/IsaacLab && ./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/scripted_targets_test.py`
Expected: `[OK] scripted targets test passed (M1 complete)`

- [ ] **Step 3: Commit**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "test: M1 스크립트 타겟 추종 검증 (EE 원궤적 + 가상 HMD 허리 스윕)"
```

---

### Task 8: IsaacTeleop 리타게팅 파이프라인

**Files:**
- Create: `igris_c_teleop/igris_c_teleop/retargeting/pipeline.py`
- Create: `igris_c_teleop/tests/test_pipeline_build.py`
- Modify: `igris_c_teleop/igris_c_teleop/envs/teleop_env_cfg.py` (isaac_teleop cfg 주입)

**Interfaces:**
- Consumes: isaacteleop 리타게터들 (`Se3AbsRetargeter`, `GripperRetargeter`, `TensorReorderer`, `ControllersSource`, `HeadSource`, `OutputCombiner`, `ValueInput`)
- Produces: `build_igris_pipeline() -> OutputCombiner` — 출력 `"action"` = **23D** `[left_ee(7), right_ee(7), grip_left(1), grip_right(1), head_pose(7)]`; `HeadPassthroughRetargeter`. env cfg에 `self.xr`, `self.isaac_teleop` 추가.

- [ ] **Step 1: 커스텀 head 패스스루 리타게터 인터페이스 확인**

Run:
```bash
grep -n "def \|@abstractmethod" /home/rcv/isaacsim/kit/python/lib/python3.12/site-packages/isaacteleop/retargeting_engine/interface/*.py | head -40
sed -n '1,120p' /home/rcv/isaacsim/kit/python/lib/python3.12/site-packages/isaacteleop/retargeters/gripper_retargeter.py
```
Expected: `BaseRetargeter`의 추상 메서드(입출력 선언 + compute류)와 최소 구현 예시 확보. 아래 Step 2의 코드를 실제 시그니처에 맞춰 조정.

- [ ] **Step 2: 파이프라인 구현**

`igris_c_teleop/igris_c_teleop/retargeting/pipeline.py` (원형: `fixed_base_upper_body_ik_g1_env_cfg.py`의 `_build_g1_upper_body_pipeline`; import는 전부 함수 내부에서 — kit 앱 시작 전 import 방지):

```python
"""Quest 3 컨트롤러+HMD -> 23D 디바이스 텐서 파이프라인."""


def build_igris_pipeline():
    from isaacteleop.retargeters import (
        GripperRetargeter,
        GripperRetargeterConfig,
        Se3AbsRetargeter,
        Se3RetargeterConfig,
        TensorReorderer,
    )
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource, HeadSource
    from isaacteleop.retargeting_engine.interface import OutputCombiner, ValueInput
    from isaacteleop.retargeting_engine.tensor_types import TransformMatrix

    from igris_c_teleop.retargeting.head_passthrough import HeadPassthroughRetargeter

    controllers = ControllersSource(name="controllers")
    head = HeadSource(name="head")
    transform_input = ValueInput("world_T_anchor", TransformMatrix())
    tc = controllers.transformed(transform_input.output(ValueInput.VALUE))
    th = head.transformed(transform_input.output(ValueInput.VALUE))

    # 회전 오프셋 초기값은 G1 것을 차용 — M3에서 IGRIS 손목 프레임에 맞게 튜닝
    left_se3 = Se3AbsRetargeter(
        Se3RetargeterConfig(
            input_device=ControllersSource.LEFT, zero_out_xy_rotation=False,
            use_wrist_rotation=False, use_wrist_position=False,
            target_offset_roll=45.0, target_offset_pitch=180.0, target_offset_yaw=-90.0,
        ),
        name="left_ee_pose",
    ).connect({ControllersSource.LEFT: tc.output(ControllersSource.LEFT)})
    right_se3 = Se3AbsRetargeter(
        Se3RetargeterConfig(
            input_device=ControllersSource.RIGHT, zero_out_xy_rotation=False,
            use_wrist_rotation=False, use_wrist_position=False,
            target_offset_roll=-135.0, target_offset_pitch=0.0, target_offset_yaw=90.0,
        ),
        name="right_ee_pose",
    ).connect({ControllersSource.RIGHT: tc.output(ControllersSource.RIGHT)})

    grip_l = GripperRetargeter(
        GripperRetargeterConfig(hand_side="left"), name="grip_left"
    ).connect({"controller_left": tc.output(ControllersSource.LEFT)})
    grip_r = GripperRetargeter(
        GripperRetargeterConfig(hand_side="right"), name="grip_right"
    ).connect({"controller_right": tc.output(ControllersSource.RIGHT)})

    head_pt = HeadPassthroughRetargeter(name="head_passthrough").connect(
        {"head": th.output("head")}
    )

    ee = ["pos_x", "pos_y", "pos_z", "quat_x", "quat_y", "quat_z", "quat_w"]
    reorderer = TensorReorderer(
        input_config={
            "left_ee_pose": [f"l_{e}" for e in ee],
            "right_ee_pose": [f"r_{e}" for e in ee],
            "grip_left": ["grip_l"],
            "grip_right": ["grip_r"],
            "head_pose": [f"h_{e}" for e in ee],
        },
        output_order=(
            [f"l_{e}" for e in ee] + [f"r_{e}" for e in ee]
            + ["grip_l", "grip_r"] + [f"h_{e}" for e in ee]
        ),
        name="action_reorderer",
        input_types={
            "left_ee_pose": "array", "right_ee_pose": "array",
            "grip_left": "scalar", "grip_right": "scalar",
            "head_pose": "array",
        },
    )
    connected = reorderer.connect({
        "left_ee_pose": left_se3.output("ee_pose"),
        "right_ee_pose": right_se3.output("ee_pose"),
        "grip_left": grip_l.output("gripper_command"),
        "grip_right": grip_r.output("gripper_command"),
        "head_pose": head_pt.output("head_pose"),
    })
    return OutputCombiner({"action": connected.output("output")})
```

`igris_c_teleop/igris_c_teleop/retargeting/head_passthrough.py` — Step 1에서 확인한 실제 인터페이스에 맞춰 작성. 로직 사양(고정): 입력 `{"head": OptionalType(HeadPose())}` → `head_position(3)` + `head_orientation(4, xyzw)`를 이어붙인 7D `NDArrayType` 출력 키 `"head_pose"`; head가 invalid/None이면 직전 유효값 유지(초기값 `[0,0,0, 0,0,0,1]`). `gripper_retargeter.py`의 optional 입력 처리 패턴을 그대로 따른다.

- [ ] **Step 3: env cfg에 teleop 주입**

`teleop_env_cfg.py`의 `IgrisCTeleopEnvCfg.__post_init__` 끝에 추가 (import는 파일 상단에 `from isaaclab_teleop import IsaacTeleopCfg, XrCfg`):

```python
        self.xr = XrCfg(anchor_pos=(0.0, 0.0, -0.30), anchor_rot=(0.0, 0.0, 0.0, 1.0))
        self.isaac_teleop = IsaacTeleopCfg(
            pipeline_builder=build_igris_pipeline,
            sim_device=self.sim.device,
            xr_cfg=self.xr,
        )
```

- [ ] **Step 4: 파이프라인 빌드 테스트 작성 + 실행**

`igris_c_teleop/tests/test_pipeline_build.py`:

```python
def test_pipeline_builds():
    from igris_c_teleop.retargeting.pipeline import build_igris_pipeline

    pipeline = build_igris_pipeline()
    assert pipeline is not None
```

Run: `cd /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop && /home/rcv/IsaacLab/isaaclab.sh -p -m pytest tests/test_pipeline_build.py -v`
Expected: 1 passed. (isaacteleop import가 kit 없이 실패하면 이 테스트는 `./isaaclab.sh -p` 스크립트 모드로 옮기고 사유를 README에 기록.)

- [ ] **Step 5: Commit**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "feat: Quest 컨트롤러+HMD 리타게팅 파이프라인 (23D 디바이스 텐서)"
```

---

### Task 9: teleop 실행 스크립트 (M2·M3 수동 게이트)

**Files:**
- Create: `igris_c_teleop/scripts/teleop.py`
- Create: `igris_c_teleop/README.md` (런북)

**Interfaces:**
- Consumes: Task 5 env(gym id), Task 6 매퍼, Task 8 파이프라인(env cfg 경유), `isaaclab_teleop.create_isaac_teleop_device`, `poll_control_events`, `CLOUDXR_JS_ENV`
- Produces: `teleop.py --task Igris-Teleop-UpperBody-Abs-v0 [--print_stream]` — M2(--print_stream: 디바이스 텐서 출력만), M3(전체 teleop)

- [ ] **Step 1: teleop 스크립트 작성**

`igris_c_teleop/scripts/teleop.py` (원형: `~/IsaacLab/scripts/environments/teleoperation/teleop_se3_agent.py` — 디바이스 생성·콜백·context manager·메인루프 구조를 그대로 따르되, 23D 디바이스 텐서를 41D env 액션으로 조립하는 부분이 우리 코드):

```python
"""IGRIS-C 상체 teleop (Quest 3). --print_stream: M2 검증용 스트림 출력 전용."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Igris-Teleop-UpperBody-Abs-v0")
parser.add_argument("--print_stream", action="store_true", help="env 스텝 없이 디바이스 텐서만 출력 (M2)")
parser.add_argument("--cloudxr_env", type=str, default="cloudxrjs")
parser.add_argument("--auto_launch_cloudxr", action=argparse.BooleanOptionalAction, default=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import igris_c_teleop.envs  # noqa: F401
from igris_c_teleop.ik.pink_cfg import WAIST_JOINT_NAMES
from igris_c_teleop.retargeting.mappers import HeadWaistMapper, TriggerHandMapper

from isaaclab_teleop import CLOUDXR_JS_ENV, create_isaac_teleop_device, poll_control_events, remove_camera_configs

from isaaclab_tasks.utils import parse_env_cfg

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
env_cfg = remove_camera_configs(env_cfg)
env_cfg.sim.render.antialiasing_mode = "DLSS"
env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
env.reset()
robot = env.scene["robot"]

widx = [robot.joint_names.index(n) for n in WAIST_JOINT_NAMES]
limits = robot.data.joint_pos_limits[0]
head_mapper = HeadWaistMapper(waist_limits=limits[widx].cpu().numpy())
hand_idx = env.action_manager.get_term("upper_body_ik")._hand_joint_ids  # 실제 속성명은 소스 확인
hand_upper = limits[hand_idx, 1].cpu().numpy()
hand_mapper = TriggerHandMapper(close_fractions=np.full(22, 0.8))

teleoperation_active = False
should_reset = False


def start():  # noqa
    global teleoperation_active
    teleoperation_active = True


def stop():  # noqa
    global teleoperation_active
    teleoperation_active = False


def reset_cb():  # noqa
    global should_reset
    should_reset = True


device = create_isaac_teleop_device(
    env_cfg.isaac_teleop,
    sim_device=args_cli.device,
    callbacks={"START": start, "STOP": stop, "RESET": reset_cb, "R": reset_cb},
    cloudxr_env_file=CLOUDXR_JS_ENV if args_cli.cloudxr_env == "cloudxrjs" else args_cli.cloudxr_env,
    auto_launch_cloudxr=args_cli.auto_launch_cloudxr,
)

calibrated = False
dt = env.step_dt

with device:
    while simulation_app.is_running():
        with torch.inference_mode():
            stream = device.advance()
            ctrl = poll_control_events(device)
            if ctrl.is_active is not None:
                teleoperation_active = ctrl.is_active
            if ctrl.should_reset:
                should_reset = True

            if stream is None:
                env.sim.render()
                continue

            if args_cli.print_stream:
                s = stream.cpu().numpy()
                print(f"L={s[0:3]} R={s[7:10]} grips=({s[14]:+.0f},{s[15]:+.0f}) head={s[16:19]}")
                env.sim.render()
                continue

            head_quat = stream[19:23].cpu().numpy()
            if not calibrated:
                head_mapper.calibrate(head_quat)
                calibrated = True

            wn = head_mapper.update(head_quat, dt)
            hand = hand_mapper.update(float(stream[14]), float(stream[15]), hand_upper, dt)

            if teleoperation_active:
                action = torch.cat([
                    stream[0:14],
                    torch.tensor(hand, dtype=torch.float32, device=env.device),
                    torch.tensor(wn, dtype=torch.float32, device=env.device),
                ]).unsqueeze(0)
                env.step(action)
            else:
                env.sim.render()

            if should_reset:
                env.reset()
                device.reset()
                calibrated = False
                should_reset = False

env.close()
simulation_app.close()
```

주의: `_hand_joint_ids` 속성명은 `pink_task_space_actions.py`의 `_initialize_joint_info`에서 실제 이름을 확인해 수정. 클러치(START/STOP) 시 재-engage 점프는 Se3Abs 절대 모드 특성상 매퍼가 아닌 EE에 나타난다 — M3에서 점프가 크면 `stream[0:14]`에 Task 6과 동일한 rate limiter를 씌우는 후속 커밋을 한다.

- [ ] **Step 2: 런북 README 작성**

`igris_c_teleop/README.md` — 다음 내용 포함: ① 설치(pip -e, kit python 경로), ② M1 자동 테스트 3종 실행 커맨드, ③ Quest 3 연결 절차(동일 WiFi 확인 → `cd ~/IsaacLab && ./isaaclab.sh -p .../teleop.py --print_stream` 실행 → CloudXR 런타임 자동 기동 대기 → 헤드셋 브라우저에서 `https://nvidia.github.io/IsaacTeleop/client/release-1.3.x/` 접속 → CONNECT), ④ M2 판정 기준(양손 위치·grip·head 값이 실제 움직임에 따라 변하면 통과), ⑤ M3 실행(`--print_stream` 제거; 클라이언트 UI에서 teleop START), ⑥ M3 판정 기준(팔 추종/허리 HMD 추종/트리거 개폐/10분 무크래시), ⑦ 트러블슈팅(방화벽 포트, `ISAACLAB_CXR_SKIP_AUTOLAUNCH=1` + `python -m isaacteleop.cloudxr` 수동 기동, 앵커 조정 `XrCfg.anchor_pos`).

- [ ] **Step 3: 문법·초기화 검증 (헤드셋 불필요)**

Run: `cd /home/rcv/IsaacLab && timeout 120 ./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/teleop.py --print_stream --no-auto_launch_cloudxr --headless` — 세션 미시작 상태로 `stream is None` 루프를 도는지 확인 (에러 없이 timeout으로 종료되면 통과).
Expected: import/초기화 에러 없음

- [ ] **Step 4: Commit + 수동 게이트 안내**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "feat: Quest 3 teleop 실행 스크립트 + 런북 (M2/M3 수동 게이트)"
```

**⚠ 수동 게이트**: M2(--print_stream 스트림 확인)와 M3(통합 자유 조작, 10분 세션)는 Quest 3 착용자가 필요하다. 구현자는 여기서 사용자에게 검증을 요청하고, M3 피드백(EE 회전 오프셋, 허리 게인, 앵커 위치)을 받아 상수를 튜닝하는 커밋을 추가한다.

---

### Task 10: 녹화 + LeRobot 변환 (M4)

**Files:**
- Create: `igris_c_teleop/scripts/record.py`
- Create: `igris_c_teleop/scripts/convert_to_lerobot.py`
- Modify: `igris_c_teleop/README.md` (녹화·변환 절차 추가)

**Interfaces:**
- Consumes: Task 9의 teleop 루프 구조, `isaaclab.envs.mdp.recorders.recorders_cfg.ActionStateRecorderManagerCfg`, `isaaclab.managers.DatasetExportMode`, conda env `lerobot`(lerobot 0.5.2)
- Produces: `record.py` → `datasets/igris_teleop.hdf5` (에피소드별 obs/actions), `convert_to_lerobot.py` → LeRobot v3 데이터셋 디렉토리

- [ ] **Step 1: 녹화 스크립트 작성**

`igris_c_teleop/scripts/record.py` = Task 9 `teleop.py` 사본에 다음 변경(자유 조작 = success 개념 없음 → 전 에피소드 export; RESET이 에피소드 경계):

```python
# argparse에 추가:
parser.add_argument("--dataset_file", type=str, default="./datasets/igris_teleop.hdf5")
parser.add_argument("--step_hz", type=int, default=30)

# env 생성 전, env_cfg 설정에 추가 (원형: ~/IsaacLab/scripts/tools/record_demos.py:286-289):
import os
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode

env_cfg.recorders = ActionStateRecorderManagerCfg()
env_cfg.recorders.dataset_export_dir_path = os.path.dirname(os.path.abspath(args_cli.dataset_file))
env_cfg.recorders.dataset_filename = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
env_cfg.observations.policy.concatenate_terms = False
env_cfg.env_name = args_cli.task

# 메인루프의 reset 처리를 에피소드 export로 교체:
            if should_reset:
                env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
                env.recorder_manager.export_episodes([0])
                n = env.recorder_manager.exported_successful_episode_count \
                    + env.recorder_manager.exported_failed_episode_count
                print(f"[record] episode exported (total {n})")
                env.reset()
                device.reset()
                calibrated = False
                should_reset = False
```

레이트 제한: record_demos.py의 `RateLimiter`(step_hz) 클래스를 그대로 복사해 메인루프에 적용한다.

- [ ] **Step 2: 녹화 스모크 (헤드셋 불필요)**

teleop 디바이스 없이 recorder 배선만 검증 — `record.py`에 `--synthetic` 플래그 추가. 디바이스 생성·메인루프 대신 다음 분기 실행 (`ee_pose_action()`은 smoke_env.py와 동일 코드):

```python
if args_cli.synthetic:
    hold = ee_pose_action()
    hand = torch.zeros(22, device=env.device)
    wn = torch.zeros(3, device=env.device)
    for _ep in range(2):
        for i in range(400):
            t = i * env.step_dt
            tgt = hold.clone()
            tgt[2] += 0.05 * np.sin(0.8 * t)
            tgt[9] += 0.05 * np.sin(0.8 * t)
            env.step(torch.cat([tgt, hand, wn]).unsqueeze(0))
        env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
        env.recorder_manager.export_episodes([0])
        env.reset()
    env.close()
    simulation_app.close()
    raise SystemExit(0)
```

Run: `cd /home/rcv/IsaacLab && ./isaaclab.sh -p /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/record.py --synthetic --headless --dataset_file /tmp/claude-test/igris_test.hdf5`
Expected: HDF5 파일 생성, `h5py`로 열어 `data/demo_0`, `data/demo_1` 그룹과 `obs/`, `actions` 데이터셋 존재:
`./isaaclab.sh -p -c "import h5py; f=h5py.File('/tmp/claude-test/igris_test.hdf5'); f.visit(print)"`

- [ ] **Step 3: LeRobot 변환 스크립트 작성**

`igris_c_teleop/scripts/convert_to_lerobot.py` (**conda env `lerobot`에서 실행** — sim 비의존, h5py + lerobot만):

```python
"""Isaac Lab HDF5 -> LeRobot v3 데이터셋. conda env `lerobot`(py3.12)에서 실행."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

parser = argparse.ArgumentParser()
parser.add_argument("--hdf5", type=Path, required=True)
parser.add_argument("--repo_id", type=str, default="local/igris_c_teleop_v0")
parser.add_argument("--root", type=Path, required=True, help="출력 데이터셋 루트 디렉토리")
parser.add_argument("--fps", type=int, default=15)
parser.add_argument("--subsample", type=int, default=2, help="녹화 30Hz -> 15Hz")
args = parser.parse_args()

with h5py.File(args.hdf5, "r") as f:
    demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
    first = f[f"data/{demos[0]}"]
    joint_pos_key = "obs/joint_pos"
    state_dim = first[joint_pos_key].shape[1]
    action_dim = first["actions"].shape[1]

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=args.root,
        features={
            "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": None},
            "action": {"dtype": "float32", "shape": (action_dim,), "names": None},
        },
        use_videos=False,
    )
    for demo in demos:
        g = f[f"data/{demo}"]
        joint_pos = np.asarray(g[joint_pos_key], dtype=np.float32)[:: args.subsample]
        actions = np.asarray(g["actions"], dtype=np.float32)[:: args.subsample]
        n = min(len(joint_pos), len(actions))
        for i in range(n):
            dataset.add_frame(
                {"observation.state": joint_pos[i], "action": actions[i], "task": "igris_free_manipulation"}
            )
        dataset.save_episode()

print(f"[OK] wrote LeRobot dataset to {args.root} ({len(demos)} episodes)")
```

주의: HDF5 내부 키 구조(`data/demo_N/obs/joint_pos`, `data/demo_N/actions`)는 Step 2의 `visit(print)` 출력으로 확인해 맞춘다. lerobot 0.5.2 API(`LeRobotDataset.create`의 인자, `add_frame`의 `task` 인자)가 다르면 `/home/rcv/workspace/Project_Humanoid/lerobot/src/lerobot/datasets/lerobot_dataset.py`에서 시그니처를 확인한다 (기존 UMI rollout recorder 변환기도 같은 API를 사용했으므로 그 코드가 2차 참고자료).

- [ ] **Step 4: 변환 + 로드 검증**

Run:
```bash
source /home/rcv/miniconda3/etc/profile.d/conda.sh && conda activate lerobot
python /home/rcv/workspace/Project_Humanoid/igris/igris_c_teleop/scripts/convert_to_lerobot.py \
  --hdf5 /tmp/claude-test/igris_test.hdf5 --root /tmp/claude-test/lerobot_out
python - <<'EOF'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/igris_c_teleop_v0", root="/tmp/claude-test/lerobot_out")
print("episodes:", ds.num_episodes, "frames:", ds.num_frames, "fps:", ds.fps)
assert ds.num_episodes == 2 and ds.fps == 15
print("[OK] LeRobot dataset loads")
EOF
```
Expected: `[OK] LeRobot dataset loads`

- [ ] **Step 5: README에 M4 절차 추가 + Commit**

README에 실기록 워크플로 추가: teleop으로 자유 조작 에피소드 3개 녹화(RESET 버튼 = 에피소드 경계) → 변환 → 로드 검증 = **M4 게이트**.

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_c_teleop
git commit -m "feat: 에피소드 녹화(EXPORT_ALL) + LeRobot v3 변환 파이프라인 (M4)"
```

**⚠ 수동 게이트**: 실데이터 M4(Quest로 3 에피소드 녹화 → 변환)는 M3 통과 후 사용자와 함께 수행.

---

## 스펙 대비 범위 노트

- **head 카메라 RGB 관측**(스펙 §4B): XR teleop 세션은 성능상 카메라를 제거하므로(`remove_camera_configs`) v1 데이터셋은 state/action만 포함한다. RGB가 필요해지면 후속 사이클에서 ①`--enable_cameras`로 카메라 유지(4090 성능 실측) 또는 ②기록된 액션 리플레이 + 오프라인 렌더 중 택일한다. 스펙의 "카메라 RGB(데이터셋용)" 항목은 이 계획에서 의도적으로 연기됨.
- **CloudXR 끊김 처리**(스펙 §5): `advance() -> None`/`is_active` 전이 처리로 커버(teleop.py 메인루프). 별도 타임아웃 로직은 v1에서 추가하지 않는다.
- **에피소드 성공/폐기 마킹**(스펙 §5): 자유 조작 단계라 성공 개념이 없어 v1은 RESET = 에피소드 경계 + 전량 export(`EXPORT_ALL`)만 구현한다. 성공/폐기 구분 버튼은 UMI 유사 태스크 도입 시(후속 사이클) `set_success_to_episodes`로 추가한다.
- **EE 타겟 rate limit**(스펙 §5): v1 기본 구현은 허리·핸드 rate limit + pink `lm_damping`(급점프 감쇠)이다. EE 타겟 자체의 rate limit/low-pass는 M3 실사용 피드백에서 점프가 관찰되면 Task 9 주의사항대로 튜닝 커밋으로 추가한다.
- **목 제어 제외**(스펙 §2.3·§4C 수정): 소스 URDF의 목 2관절이 `fixed`이므로 2026-08-10 사용자 결정으로 목은 이번 구현에서 제외한다 — HMD는 허리 3DOF만 구동하고, 목 잔여회전 매핑은 없다. 같은 결정에서 핸드 close 자세 = 관절 상한의 80% 확정, CloudXR은 기존 팀 세팅과 무관하게 `~/.cloudxr` 신규 구성으로 확정.
