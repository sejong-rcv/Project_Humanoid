# igris_ik cuRobo 백엔드 구현 계획

> **2026-09-03 배포 메모**: 이 계획의 Task 6(`igris_pyroki` → `igris_ik` 폴더 rename)은 배포 브랜치 `feat/igris-curobo` 에서 되돌렸다. 원본 `igris/igris_pyroki` 는 그대로 두고, cuRobo 백엔드 패키지는 **`igris/igris_curobo`**(파이썬 패키지 이름은 `igris_ik`)에 둔다. 아래 본문의 `igris/igris_ik` 경로는 `igris/igris_curobo` 로 읽는다.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `igris_pyroki`(PyRoki/JAX) 상체 IK 패키지를 cuRoboV2(torch/CUDA) 백엔드의 `igris_ik`로 교체하고, 리뷰에서 지적된 결함(실패 시 정지, torso 6D 타깃, 머리 roll, waist 폭주, 스무딩 부재, 빈약한 충돌 모델)을 함께 해소한다.

**Architecture:** cuRobo `RobotBuilder`로 몸체 32링크 구 모델 + 손 수동 구를 담은 로봇 YAML을 생성해 패키지에 커밋한다. 런타임은 그 YAML을 dict로 읽어 경로·lock_joints·null-space 가중치를 패치하고, 관절 한계·속도는 패치한 URDF 사본으로 넘겨 `IKSolver` 두 개(글로벌 32시드, 로컬 1시드 워ム스타트)를 만든다. 공개 API는 `UpperBodyIK` 하나로 통합하며 항상 최선의 해를 반환한다. 옛 pyroki 모듈은 새 백엔드가 자리 잡은 뒤 제거하고 마지막에 패키지를 개명한다.

**Tech Stack:** Python 3.11, cuRobo 0.8.0+13 (`~/workspace/curobo`, HEAD 8726021, 로컬 패치 2건), torch 2.11+cu128, numpy, pyyaml, yourdfpy, trimesh, pytest. GPU RTX 4090 필수.

**Spec:** `igris/docs/superpowers/specs/2026-09-02-igris-ik-curobo-backend-design.md`

## Global Constraints

- 작업 리포: `/home/rcv/workspace/Project_Humanoid`, 패키지 디렉토리: `igris/igris_pyroki` (Task 6에서 `igris/igris_curobo`로 개명). 아래 경로는 개명 전 기준이며 Task 6 이후 문서의 `igris_pyroki`는 `igris_ik`로 읽는다.
- 실행 환경: 항상 `cd ~/workspace/curobo && source .venv/bin/activate` 후 작업. 패키지 설치는 `pip install -e /home/rcv/workspace/Project_Humanoid/igris/igris_pyroki --no-deps` (Task 5까지 pyproject에 pyroki가 남아 있으므로 `--no-deps` 필수). Task 6 이후엔 `igris/igris_curobo`.
- `~/workspace/curobo` 리포는 **수정 금지** (읽기만). 로컬 패치 2건(`parser_urdf.py` mesh scale, `build_robot_model.py --batch-size`)이 있는 상태를 전제한다.
- 테스트: `python -m pytest <file> -v`. CUDA 없으면 `pytest.importorskip("torch")` 후 `torch.cuda.is_available()`로 skip. 옛 pyroki 솔버 테스트(`test_solver.py`, `test_upper_body_solver.py`, `test_realtime_upper_body_solver.py`, `test_delta_solver.py`)는 이 venv에 jax가 없어 Task 5에서 삭제되기 전까지 실패한다. 각 Task는 명시된 테스트 파일만 실행한다.
- cuRobo API 사용처는 반드시 소스에서 시그니처를 확인한다. 참고 파일: `curobo/_src/motion/motion_retargeter.py`(2단 IK 참조 구현), `curobo/_src/solver/solver_ik_cfg.py`(`IKSolverCfg.create`), `curobo/_src/types/tool_pose.py`(`GoalToolPose.from_poses`), `curobo/_src/types/pose.py`(`Pose`), `curobo/_src/cost/tool_pose_criteria.py`(`ToolPoseCriteria`), `curobo/_src/robot/kinematics/kinematics.py`(`get_link_poses`), `curobo/_src/robot/loader/kinematics_loader_cfg.py`(YAML 필드), `curobo/_src/robot/builder/builder_robot.py`(`RobotBuilder`), `curobo/_src/solver/solver_base_result.py`(결과 필드).
- 한글 링크명(`l_hand_본체1_5` 등)이 YAML에 들어간다. 파일 입출력은 `encoding="utf-8"`.
- 커밋 메시지 끝에 다음 두 줄을 붙인다:
  ```
  Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01DGEdiBUMWxxPhkj4mRmRSc
  ```
- 무관한 파일·포맷팅 수정 금지. 각 Task는 자기 파일만 건드린다.
- 성능 목표: 로컬 solve p95 < 11 ms (RTX 4090, 자기충돌 on).

---

## 파일 구조

```
igris/igris_pyroki/                        (Task 6에서 igris/igris_ik 로 개명)
  tools/build_curobo_model.py              [T1 신규] RobotBuilder 로 YAML 생성 (오프라인, 1회)
  src/igris_pyroki/
    data/curobo/igris_c_rcv_hand_pelvis.yml [T1 산출물, 커밋]
    ik_config.py                           [T2 신규] IKConfig frozen dataclass
    model.py                               [T2 신규] YAML/URDF 패치 + RobotModel(FK, 관절명, 한계)
    joint_map.py                           [T3 수정] ActiveJointMap 추가 (SDK 31 ↔ cuRobo 활성 관절)
    geometry.py                            [T3 수정] UpperBodyTargets 추가
    result.py                              [T3 수정] IKDiagnostics, IKResult(새 정의) 추가
    ik.py                                  [T4 신규] UpperBodyIK (글로벌/로컬 2단, 항상 해 반환)
    gmr.py, realtime/*, gui/*, sim/*, cli.py, __init__.py, workspace.py
                                           [T5 수정] 새 솔버·타입으로 전환, 옛 모듈 삭제
    solver.py, upper_body.py               [T5 삭제]
  tests/test_curobo_model_yaml.py          [T1]
  tests/test_model.py, tests/test_ik_config.py [T2]
  tests/test_active_joint_map.py, tests/test_targets_result.py [T3]
  tests/test_ik_solver.py                  [T4]
  README.md, pyproject.toml                [T5, T6, T7]
```

---

### Task 1: cuRobo 로봇 모델 YAML 생성 스크립트와 산출물

**Files:**
- Create: `igris/igris_pyroki/tools/build_curobo_model.py`
- Create: `igris/igris_pyroki/src/igris_pyroki/data/curobo/igris_c_rcv_hand_pelvis.yml` (스크립트 산출물)
- Modify: `igris/igris_pyroki/pyproject.toml` (package-data 에 `data/**/*.yml` 추가)
- Test: `igris/igris_pyroki/tests/test_curobo_model_yaml.py`

**Interfaces:**
- Consumes: 패키지 내장 URDF `src/igris_pyroki/data/igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf`, `igris_pyroki.assets.load_default_pose()`(31축 SDK 기본자세, URDF 관절명 매핑은 `igris_pyroki.constants.URDF_JOINT_NAMES`), cuRobo `RobotBuilder`.
- Produces: YAML `kinematics:` 딕셔너리. 필수 키: `urdf_path`(문자열, 런타임에 덮어씀), `asset_root_path`(런타임에 덮어씀), `base_link: base_link`, `tool_frames: [l_hand_root, r_hand_root, head, torso]`, `collision_link_names`(몸체 32링크 + `l_hand_root`, `r_hand_root`), `collision_spheres`(링크별 `{center:[x,y,z], radius:r}` 목록), `self_collision_ignore`, `self_collision_buffer`(링크별 0.005), `lock_joints`(다리 12 만; 손가락 관절은 툴 프레임이 `*_hand_root` 에서 끝나 cuRobo 가 체인에서 잘라내므로 넣으면 로더 KeyError), `cspace`(빌더가 만든 값 유지). 총 구 수 ≤ 250.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# igris/igris_pyroki/tests/test_curobo_model_yaml.py
from __future__ import annotations

import unittest
from importlib.resources import files

import yaml

BODY_COLLISION_LINKS = {
    "pelvis", "waist_follower", "waist_frame", "torso",
    "l_hip_frame", "l_hip_bracket", "l_upper_leg", "l_lower_leg", "l_ankle_frame", "l_foot_original",
    "r_hip_frame", "r_hip_bracket", "r_upper_leg", "r_lower_leg", "r_ankle_frame", "r_foot_original",
    "l_shoulder_frame", "l_shoulder_bracket", "l_upper_arm", "l_elbow_bracket", "l_forearm",
    "l_wrist_rod", "l_wrist_connector",
    "r_shoulder_frame", "r_shoulder_bracket", "r_upper_arm", "r_elbow_bracket", "r_forearm",
    "r_wrist_rod", "r_wrist_connector",
    "neck", "head",
}
LEG_JOINTS = [
    "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee_pitch", "l_ankle_pitch", "l_ankle_roll",
    "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee_pitch", "r_ankle_pitch", "r_ankle_roll",
]


def _load():
    path = files("igris_pyroki") / "data" / "curobo" / "igris_c_rcv_hand_pelvis.yml"
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["kinematics"]


class CuroboModelYamlTest(unittest.TestCase):
    def test_tool_frames_and_base(self) -> None:
        k = _load()
        self.assertEqual(k["base_link"], "base_link")
        self.assertEqual(k["tool_frames"], ["l_hand_root", "r_hand_root", "head", "torso"])

    def test_collision_links_cover_body_and_hands(self) -> None:
        k = _load()
        links = set(k["collision_link_names"])
        self.assertTrue(BODY_COLLISION_LINKS <= links, BODY_COLLISION_LINKS - links)
        self.assertIn("l_hand_root", links)
        self.assertIn("r_hand_root", links)
        spheres = k["collision_spheres"]
        for name in BODY_COLLISION_LINKS | {"l_hand_root", "r_hand_root"}:
            self.assertGreater(len(spheres[name]), 0, name)
        for name in ("l_hand_root", "r_hand_root"):
            self.assertLessEqual(len(spheres[name]), 8)
            self.assertTrue(all(s["radius"] <= 0.035 for s in spheres[name]))

    def test_sphere_budget(self) -> None:
        k = _load()
        total = sum(len(v) for v in k["collision_spheres"].values())
        self.assertLessEqual(total, 250, total)

    def test_lock_joints_legs_only(self) -> None:
        k = _load()
        lock = k["lock_joints"]
        self.assertEqual(set(lock), set(LEG_JOINTS))
        self.assertAlmostEqual(lock["l_knee_pitch"], 0.641452, places=5)

    def test_self_collision_ignore_present(self) -> None:
        k = _load()
        self.assertGreater(len(k["self_collision_ignore"]), 10)
        self.assertEqual(k["self_collision_buffer"]["torso"], 0.005)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 테스트가 실패하는지 확인**

Run: `cd ~/workspace/curobo && source .venv/bin/activate && pip install -e /home/rcv/workspace/Project_Humanoid/igris/igris_pyroki --no-deps -q && cd /home/rcv/workspace/Project_Humanoid/igris/igris_pyroki && python -m pytest tests/test_curobo_model_yaml.py -v`
Expected: FAIL (FileNotFoundError, YAML 없음)

- [ ] **Step 3: 생성 스크립트 작성**

`RobotBuilder` 시그니처는 `~/workspace/curobo/curobo/_src/robot/builder/builder_robot.py`에서 확인한다(`__init__(urdf_path, asset_path, tool_frames, device_cfg)`, `fit_collision_spheres(sphere_density, use_collision_mesh, ...)`, `compute_collision_matrix(prune_collisions, num_samples, batch_size)`, `build() -> KinematicsLoaderCfg`, `save(...)`). `save`가 만드는 YAML 구조를 그대로 쓰되, 손 구·lock_joints·buffer 는 dict 를 후처리해 직접 `yaml.safe_dump` 한다.

```python
# igris/igris_pyroki/tools/build_curobo_model.py
"""Build the cuRobo robot YAML for the IGRIS-C RCV-hand pelvis URDF.

Run inside the cuRobo venv (GPU required):
    python tools/build_curobo_model.py --output src/igris_pyroki/data/curobo/igris_c_rcv_hand_pelvis.yml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from igris_pyroki.assets import load_default_pose
from igris_pyroki.constants import URDF_JOINT_NAMES

PACKAGE_DATA = Path(__file__).resolve().parents[1] / "src" / "igris_pyroki" / "data"
URDF = PACKAGE_DATA / "igris_c_description" / "urdf" / "igris_c_rcv_hand_pelvis.urdf"
TOOL_FRAMES = ["l_hand_root", "r_hand_root", "head", "torso"]
LEG_JOINTS = [name for name in URDF_JOINT_NAMES if name.split("_", 1)[1].startswith(("hip", "knee", "ankle"))]
HAND_SPHERE_COUNT = 6
HAND_SPHERE_MAX_RADIUS = 0.035
SELF_COLLISION_BUFFER = 0.005


def hand_spheres(side: str) -> list[dict]:
    """Spheres for one RCV hand from the union bbox of its part meshes in the hand_root frame."""
    import trimesh
    import yourdfpy

    root = f"{side}_hand_root"
    urdf = yourdfpy.URDF.load(
        str(URDF),
        build_scene_graph=True,
        load_meshes=True,
        load_collision_meshes=False,
        filename_handler=lambda fname: str(PACKAGE_DATA / fname.removeprefix("package://igris_c_description/")),
    )
    points = []
    for link in urdf.robot.links:
        if not link.name.startswith(f"{side}_hand_") or link.name == root:
            continue
        T = urdf.get_transform(link.name, root)  # link -> hand_root
        for visual in link.visuals:
            if visual.geometry.mesh is None:
                continue
            mesh_path = PACKAGE_DATA / visual.geometry.mesh.filename.removeprefix("package://igris_c_description/")
            mesh = trimesh.load(str(mesh_path), force="mesh")
            scale = visual.geometry.mesh.scale
            vertices = mesh.vertices * (np.asarray(scale) if scale is not None else 1.0)
            origin = visual.origin if visual.origin is not None else np.eye(4)
            homo = np.c_[vertices, np.ones(len(vertices))]
            points.append((T @ origin @ homo.T).T[:, :3])
    pts = np.concatenate(points)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    extent = hi - lo
    axis = int(np.argmax(extent))
    radius = float(min(HAND_SPHERE_MAX_RADIUS, 0.5 * np.sort(extent)[1]))
    centers = []
    for t in np.linspace(0.0, 1.0, HAND_SPHERE_COUNT):
        c = (lo + hi) / 2.0
        c[axis] = lo[axis] + radius + t * (extent[axis] - 2.0 * radius)
        centers.append(c)
    return [{"center": [float(v) for v in c], "radius": radius} for c in centers]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sphere-density", type=float, default=1.0)
    parser.add_argument("--num-collision-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2000)
    args = parser.parse_args()

    from curobo.robot_builder import RobotBuilder

    builder = RobotBuilder(str(URDF), asset_path=str(PACKAGE_DATA), tool_frames=TOOL_FRAMES)
    builder.fit_collision_spheres(sphere_density=args.sphere_density, use_collision_mesh=True)
    builder.compute_collision_matrix(
        prune_collisions=True, num_samples=args.num_collision_samples, batch_size=args.batch_size
    )
    tmp = args.output.with_suffix(".builder.yml")
    builder.save(str(tmp))
    with tmp.open("r", encoding="utf-8") as stream:
        doc = yaml.safe_load(stream)
    tmp.unlink()

    k = doc["kinematics"]
    for side in ("l", "r"):
        root = f"{side}_hand_root"
        k["collision_spheres"][root] = hand_spheres(side)
        if root not in k["collision_link_names"]:
            k["collision_link_names"].append(root)
    k["self_collision_buffer"] = {name: SELF_COLLISION_BUFFER for name in k["collision_link_names"]}
    default = load_default_pose().to_dict()
    # legs only: finger joints lie beyond the *_hand_root tool frames, cuRobo prunes them
    k["lock_joints"] = {name: float(default[name]) for name in LEG_JOINTS}
    k["tool_frames"] = TOOL_FRAMES
    k["urdf_path"] = "igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf"
    k["asset_root_path"] = "."
    # forearm/wrist and hand_root are adjacent: never collide by construction
    ignore = k.setdefault("self_collision_ignore", {})
    for side in ("l", "r"):
        for a, b in ((f"{side}_wrist_connector", f"{side}_hand_root"), (f"{side}_wrist_rod", f"{side}_hand_root"),
                     (f"{side}_forearm", f"{side}_hand_root")):
            ignore.setdefault(a, [])
            if b not in ignore[a]:
                ignore[a].append(b)

    total = sum(len(v) for v in k["collision_spheres"].values())
    print(json.dumps({"links": len(k["collision_link_names"]), "spheres": total}, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(doc, stream, allow_unicode=True, sort_keys=False)


if __name__ == "__main__":
    main()
```

주의:
- `builder.save()`의 실제 시그니처와 산출 YAML 최상위 키(`kinematics`)를 확인해 맞춘다.
- `yourdfpy.URDF.get_transform(frame_from, frame_to)`의 인자 순서를 확인한다(문서: `get_transform(frame_to, frame_from)` 형태일 수 있음). hand_root 기준 좌표가 나와야 하며, 결과 bbox 의 최장축 길이가 0.10~0.25 m 범위여야 정상이다(손 길이).
- `fit_collision_spheres`가 `<collision>`이 없는 링크(hand_root, 손 부품)를 건너뛰는지 확인한다. 손 부품(`l_hand_*`)에 구가 생기면 `k["collision_spheres"]`에서 제거하고 `collision_link_names`에서도 뺀다.
- 총 구 수가 250을 넘으면 `--sphere-density 0.7` 등으로 줄여 재실행한다.

- [ ] **Step 4: 스크립트 실행해 YAML 생성**

Run: `cd ~/workspace/curobo && source .venv/bin/activate && cd /home/rcv/workspace/Project_Humanoid/igris/igris_pyroki && python tools/build_curobo_model.py --output src/igris_pyroki/data/curobo/igris_c_rcv_hand_pelvis.yml`
Expected: 구 피팅 진행 바 후 `{"links": 34, "spheres": N}` (N ≤ 250). 수 분 소요.

- [ ] **Step 5: pyproject package-data 에 yml 추가**

`igris/igris_pyroki/pyproject.toml`의 `[tool.setuptools.package-data]` 목록에 `"data/**/*.yml"`을 추가한다.

- [ ] **Step 6: 테스트 통과 확인**

Run: `python -m pytest tests/test_curobo_model_yaml.py -v`
Expected: 5 passed

- [ ] **Step 7: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_pyroki/tools/build_curobo_model.py igris/igris_pyroki/src/igris_pyroki/data/curobo/igris_c_rcv_hand_pelvis.yml igris/igris_pyroki/tests/test_curobo_model_yaml.py igris/igris_pyroki/pyproject.toml
git commit -m "feat(igris_ik): cuRobo 로봇 모델 YAML 생성 스크립트와 산출물 (몸체 32링크 자동 구 + 손 수동 구)"
```

---

### Task 2: IKConfig 와 런타임 로봇 모델 로더 (FK 교차검증)

**Files:**
- Create: `igris/igris_pyroki/src/igris_pyroki/ik_config.py`
- Create: `igris/igris_pyroki/src/igris_pyroki/model.py`
- Test: `igris/igris_pyroki/tests/test_ik_config.py`, `igris/igris_pyroki/tests/test_model.py`

**Interfaces:**
- Consumes: Task 1 YAML, `igris_pyroki.assets.load_default_pose()`, `igris_pyroki.constants.URDF_JOINT_NAMES`, cuRobo `IKSolverCfg`, `IKSolver`, `Kinematics.get_link_poses`.
- Produces:
  - `IKConfig` (frozen dataclass) 필드: `waist_mode: Literal["ik","fixed"]="ik"`, `waist_limits_deg: Mapping[str, tuple[float,float]]` 기본 `{"waist_yaw": (-45,45), "waist_pitch": (-20,10), "waist_roll": (-8,8)}`, `null_space_weight: Mapping[str,float]` 기본 `{"waist_yaw":0.1,"waist_pitch":1.0,"waist_roll":1.0,"arm":0.15,"neck":0.05}`, `rest_weight: float=5.0`, `hand_axes_weight: tuple[float,...]=(1,1,1,1,1,1)`, `head_axes_weight=(0,0,0,0,1,1)`, `torso_yaw_weight: float=0.0`, `max_hand_position_error_m=0.008`, `max_hand_orientation_error_rad=0.08`, `max_head_orientation_error_rad=0.087`, `control_dt_s=1/90`, `velocity_limit_rad_s: Mapping[str,float]` 기본 `{"arm":4.0,"waist":1.5,"neck":3.0}`, `global_num_seeds=32`, `local_num_iters: int|None=None`, `recovery_after_frames=5`, `self_collision_check=True`, `self_collision_buffer_m=0.005`, `scene_model: str|dict|None=None`, `device="cuda:0"`. `__post_init__`에서 한계 lower<upper, 가중치 ≥0, dt>0 검증(ValueError).
  - `write_patched_urdf(config: IKConfig, out_path: Path) -> Path`: 원본 URDF 를 읽어 waist 3관절 `<limit lower upper>`(deg→rad)와 waist/팔/목 관절 `<limit velocity>`를 config 값으로 바꿔 저장.
  - `build_robot_dict(config: IKConfig, urdf_path: Path) -> dict`: YAML 로드 후 `urdf_path`(절대경로), `asset_root_path`(패키지 `data` 디렉토리 절대경로), `self_collision_buffer`, `lock_joints`(fixed 모드면 waist 3축을 기본자세 값으로 추가), `cspace.null_space_weight`(활성 관절 순서대로 config 매핑) 를 채운 dict 반환.
  - `class RobotModel`: `__init__(config: IKConfig)`; 속성 `config`, `robot_dict`, `active_joint_names: tuple[str,...]`(cuRobo 활성 관절 순서), `locked_joint_values: dict[str,float]`, `tool_frames`; 메서드 `forward(q_active: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]`(링크명 → (position(3,), wxyz(4,))), `joint_limits() -> tuple[np.ndarray, np.ndarray]`(활성 관절 순서 lower/upper), `make_ik_solver(*, num_seeds, optimizer_configs, optimization_dt, override_optimizer_num_iters, velocity_regularization_weight, use_lm_seed, exit_early) -> IKSolver`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# igris/igris_pyroki/tests/test_ik_config.py
from __future__ import annotations

import math
import unittest

from igris_pyroki.ik_config import IKConfig


class IKConfigTest(unittest.TestCase):
    def test_defaults(self) -> None:
        cfg = IKConfig()
        self.assertEqual(cfg.waist_mode, "ik")
        self.assertEqual(cfg.waist_limits_deg["waist_pitch"], (-20.0, 10.0))
        self.assertEqual(cfg.head_axes_weight, (0.0, 0.0, 0.0, 0.0, 1.0, 1.0))
        self.assertAlmostEqual(cfg.control_dt_s, 1.0 / 90.0)

    def test_invalid_limits_rejected(self) -> None:
        with self.assertRaises(ValueError):
            IKConfig(waist_limits_deg={"waist_yaw": (10.0, -10.0), "waist_pitch": (-20.0, 10.0), "waist_roll": (-8.0, 8.0)})
        with self.assertRaises(ValueError):
            IKConfig(control_dt_s=0.0)
        with self.assertRaises(ValueError):
            IKConfig(waist_mode="free")


if __name__ == "__main__":
    unittest.main()
```

```python
# igris/igris_pyroki/tests/test_model.py
from __future__ import annotations

import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from igris_pyroki.assets import load_default_pose
from igris_pyroki.ik_config import IKConfig
from igris_pyroki.model import RobotModel, build_robot_dict, write_patched_urdf

# validated in the PyRoki era (tests/test_solver.py); cuRobo FK must agree
LEFT_HAND_DEFAULT = np.array([-0.01957256905734539, 0.23334521055221558, -0.17067229747772217])
RIGHT_HAND_DEFAULT = np.array([-0.005710345692932606, -0.23402786254882812, -0.17060139775276184])
LEFT_HAND_WXYZ = np.array([0.07597768714358809, -0.6992075132736404, 0.7105586213205414, -0.021040202115343354])


class PatchedUrdfTest(unittest.TestCase):
    def test_waist_limits_and_velocities_written(self) -> None:
        cfg = IKConfig()
        with tempfile.TemporaryDirectory() as tmp:
            path = write_patched_urdf(cfg, Path(tmp) / "patched.urdf")
            root = ET.parse(path).getroot()
            joints = {j.get("name"): j.find("limit") for j in root.findall("joint") if j.find("limit") is not None}
            self.assertAlmostEqual(float(joints["waist_pitch"].get("lower")), math.radians(-20.0), places=6)
            self.assertAlmostEqual(float(joints["waist_pitch"].get("upper")), math.radians(10.0), places=6)
            self.assertAlmostEqual(float(joints["waist_yaw"].get("upper")), math.radians(45.0), places=6)
            self.assertAlmostEqual(float(joints["l_elbow_pitch"].get("velocity")), 4.0)
            self.assertAlmostEqual(float(joints["waist_roll"].get("velocity")), 1.5)
            self.assertAlmostEqual(float(joints["neck_yaw"].get("velocity")), 3.0)
            # untouched
            self.assertAlmostEqual(float(joints["l_elbow_pitch"].get("lower")), -2.0943951, places=5)


class RobotDictTest(unittest.TestCase):
    def test_paths_and_locks(self) -> None:
        cfg = IKConfig()
        with tempfile.TemporaryDirectory() as tmp:
            urdf = write_patched_urdf(cfg, Path(tmp) / "p.urdf")
            d = build_robot_dict(cfg, urdf)["kinematics"]
            self.assertEqual(d["urdf_path"], str(urdf.resolve()))
            self.assertTrue(Path(d["asset_root_path"], "igris_c_description", "package.xml").exists())
            self.assertNotIn("waist_yaw", d["lock_joints"])
            self.assertEqual(len(d["lock_joints"]), 12)   # legs only; finger joints are pruned by cuRobo (tool frames end at hand_root)
            fixed = build_robot_dict(IKConfig(waist_mode="fixed"), urdf)["kinematics"]
            self.assertEqual(len(fixed["lock_joints"]), 15)
            self.assertAlmostEqual(fixed["lock_joints"]["waist_pitch"], -0.010685, places=6)


class RobotModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = RobotModel(IKConfig())

    def test_active_joints_are_upper_body_19(self) -> None:
        names = set(self.model.active_joint_names)
        self.assertEqual(len(names), 19)
        self.assertIn("waist_yaw", names)
        self.assertIn("neck_pitch", names)
        self.assertNotIn("l_knee_pitch", names)
        self.assertNotIn("l_hand_dof_joint_dip", names)

    def test_fk_matches_pyroki_reference(self) -> None:
        default = load_default_pose().to_dict()
        q = np.array([default[name] for name in self.model.active_joint_names])
        poses = self.model.forward(q)
        np.testing.assert_allclose(poses["l_hand_root"][0], LEFT_HAND_DEFAULT, atol=1e-4)
        np.testing.assert_allclose(poses["r_hand_root"][0], RIGHT_HAND_DEFAULT, atol=1e-4)
        wxyz = poses["l_hand_root"][1]
        self.assertGreater(abs(float(np.dot(wxyz, LEFT_HAND_WXYZ))), 0.9999)
        self.assertIn("head", poses)
        self.assertIn("torso", poses)

    def test_joint_limits_reflect_config(self) -> None:
        lower, upper = self.model.joint_limits()
        i = self.model.active_joint_names.index("waist_pitch")
        self.assertAlmostEqual(float(lower[i]), math.radians(-20.0), places=5)
        self.assertAlmostEqual(float(upper[i]), math.radians(10.0), places=5)

    def test_fixed_waist_model_has_16_active_joints(self) -> None:
        model = RobotModel(IKConfig(waist_mode="fixed"))
        self.assertEqual(len(model.active_joint_names), 16)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `python -m pytest tests/test_ik_config.py tests/test_model.py -v`
Expected: FAIL (ModuleNotFoundError: igris_pyroki.ik_config)

- [ ] **Step 3: ik_config.py 작성**

```python
# igris/igris_pyroki/src/igris_pyroki/ik_config.py
"""Immutable solver configuration for the cuRobo upper-body IK."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Literal, Mapping

WAIST_JOINTS = ("waist_yaw", "waist_roll", "waist_pitch")


def _frozen(mapping: Mapping) -> Mapping:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class IKConfig:
    waist_mode: Literal["ik", "fixed"] = "ik"
    waist_limits_deg: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: _frozen({"waist_yaw": (-45.0, 45.0), "waist_pitch": (-20.0, 10.0), "waist_roll": (-8.0, 8.0)})
    )
    null_space_weight: Mapping[str, float] = field(
        default_factory=lambda: _frozen({"waist_yaw": 0.1, "waist_pitch": 1.0, "waist_roll": 1.0, "arm": 0.15, "neck": 0.05})
    )
    rest_weight: float = 5.0   # Task 4 tuning: 10.0 biases hands past the 8 mm threshold, 3.0 allows IK-branch jumps
    hand_axes_weight: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    head_axes_weight: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
    torso_yaw_weight: float = 0.0
    max_hand_position_error_m: float = 0.008
    max_hand_orientation_error_rad: float = 0.08
    max_head_orientation_error_rad: float = 0.087
    control_dt_s: float = 1.0 / 90.0
    velocity_limit_rad_s: Mapping[str, float] = field(default_factory=lambda: _frozen({"arm": 4.0, "waist": 1.5, "neck": 3.0}))
    global_num_seeds: int = 32
    local_num_iters: int | None = None
    recovery_after_frames: int = 5
    self_collision_check: bool = True
    self_collision_buffer_m: float = 0.005
    scene_model: str | dict | None = None
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        if self.waist_mode not in ("ik", "fixed"):
            raise ValueError("waist_mode must be 'ik' or 'fixed'")
        object.__setattr__(self, "waist_limits_deg", _frozen(self.waist_limits_deg))
        object.__setattr__(self, "null_space_weight", _frozen(self.null_space_weight))
        object.__setattr__(self, "velocity_limit_rad_s", _frozen(self.velocity_limit_rad_s))
        if set(self.waist_limits_deg) != set(WAIST_JOINTS):
            raise ValueError(f"waist_limits_deg must have keys {WAIST_JOINTS}")
        for name, (lower, upper) in self.waist_limits_deg.items():
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f"waist limit for {name} must satisfy lower < upper")
        for key in ("waist_yaw", "waist_pitch", "waist_roll", "arm", "neck"):
            if key not in self.null_space_weight or self.null_space_weight[key] < 0.0:
                raise ValueError(f"null_space_weight[{key}] must be >= 0")
        for key in ("arm", "waist", "neck"):
            if key not in self.velocity_limit_rad_s or self.velocity_limit_rad_s[key] <= 0.0:
                raise ValueError(f"velocity_limit_rad_s[{key}] must be > 0")
        for name in ("hand_axes_weight", "head_axes_weight"):
            weights = getattr(self, name)
            if len(weights) != 6 or any(w < 0.0 for w in weights):
                raise ValueError(f"{name} must be 6 non-negative values")
        if not (math.isfinite(self.control_dt_s) and self.control_dt_s > 0.0):
            raise ValueError("control_dt_s must be > 0")
        if self.global_num_seeds < 1 or self.recovery_after_frames < 0:
            raise ValueError("global_num_seeds >= 1 and recovery_after_frames >= 0 required")
        if self.rest_weight < 0.0 or self.torso_yaw_weight < 0.0 or self.self_collision_buffer_m < 0.0:
            raise ValueError("weights and buffers must be >= 0")
```

- [ ] **Step 4: model.py 작성**

cuRobo 호출부는 `motion_retargeter.py`의 `_build_global_ik_solver`/`_build_local_ik_solver`를 참조 구현으로 삼는다. `IKSolverCfg.create(robot=dict, ...)`가 dict 를 받는지(`Union[str, Dict, RobotCfg]`) 확인했다. `Kinematics.get_link_poses(joint_position[batch, dof], query_link_names)`는 `tool_frames` 에 포함된 링크만 조회 가능하다.

```python
# igris/igris_pyroki/src/igris_pyroki/model.py
"""cuRobo robot model for IGRIS-C: YAML/URDF patching, kinematics, solver factory."""
from __future__ import annotations

from importlib.resources import files
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from igris_pyroki.assets import load_default_pose
from igris_pyroki.ik_config import WAIST_JOINTS, IKConfig

ARM_JOINT_PREFIXES = ("l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist")
NECK_JOINTS = ("neck_yaw", "neck_pitch")
TOOL_FRAMES = ("l_hand_root", "r_hand_root", "head", "torso")


def data_root() -> Path:
    return Path(str(files("igris_pyroki") / "data"))


def source_urdf() -> Path:
    return data_root() / "igris_c_description" / "urdf" / "igris_c_rcv_hand_pelvis.urdf"


def model_yaml() -> Path:
    return data_root() / "curobo" / "igris_c_rcv_hand_pelvis.yml"


def _joint_group(name: str) -> str | None:
    if name in WAIST_JOINTS:
        return "waist"
    if name.startswith(ARM_JOINT_PREFIXES):
        return "arm"
    if name in NECK_JOINTS:
        return "neck"
    return None


def write_patched_urdf(config: IKConfig, out_path: Path) -> Path:
    """Copy the packaged URDF with waist limits and upper-body velocity limits from config."""
    tree = ET.parse(source_urdf())
    for joint in tree.getroot().findall("joint"):
        name = joint.get("name")
        limit = joint.find("limit")
        if limit is None:
            continue
        if name in config.waist_limits_deg:
            lower, upper = config.waist_limits_deg[name]
            limit.set("lower", repr(math.radians(lower)))
            limit.set("upper", repr(math.radians(upper)))
        group = _joint_group(name)
        if group is not None:
            limit.set("velocity", repr(float(config.velocity_limit_rad_s[group])))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def build_robot_dict(config: IKConfig, urdf_path: Path) -> dict:
    with model_yaml().open("r", encoding="utf-8") as stream:
        doc = yaml.safe_load(stream)
    k = doc["kinematics"]
    k["urdf_path"] = str(Path(urdf_path).resolve())
    k["asset_root_path"] = str(data_root())
    k["tool_frames"] = list(TOOL_FRAMES)
    k["self_collision_buffer"] = {name: float(config.self_collision_buffer_m) for name in k["collision_link_names"]}
    lock = dict(k.get("lock_joints") or {})
    if config.waist_mode == "fixed":
        default = load_default_pose().to_dict()
        for name in WAIST_JOINTS:
            lock[name] = float(default[name])
    k["lock_joints"] = lock
    return doc


def _null_space_weights(config: IKConfig, active_joint_names: list[str]) -> list[float]:
    weights = []
    for name in active_joint_names:
        if name in WAIST_JOINTS:
            weights.append(float(config.null_space_weight[name]))
        else:
            weights.append(float(config.null_space_weight[_joint_group(name)]))
    return weights


class RobotModel:
    """Owns the patched URDF, the cuRobo robot dict, and a kinematics instance for FK."""

    def __init__(self, config: IKConfig) -> None:
        from curobo.types import DeviceCfg
        from curobo.inverse_kinematics import IKSolver, IKSolverCfg

        self.config = config
        self._tmpdir = tempfile.TemporaryDirectory(prefix="igris_ik_")
        self.urdf_path = write_patched_urdf(config, Path(self._tmpdir.name) / "igris_c_rcv_hand_pelvis_ik.urdf")
        self.robot_dict = build_robot_dict(config, self.urdf_path)
        self.device_cfg = DeviceCfg(device=config.device)
        # A throwaway solver gives us kinematics + the active joint order; keep its kinematics for FK.
        # load_collision_spheres must stay True: with it off cuRobo drops the leg links (no tool
        # frame below them) and the leg lock_joints raise KeyError (Task 1 finding).
        probe = IKSolver(
            IKSolverCfg.create(
                robot=self.robot_dict,
                num_seeds=1,
                self_collision_check=False,
                load_collision_spheres=True,
                device_cfg=self.device_cfg,
            )
        )
        self.active_joint_names: tuple[str, ...] = tuple(probe.joint_names)
        self._kinematics = probe.kinematics
        self.tool_frames = tuple(self._kinematics.tool_frames)
        self.locked_joint_values = dict(self.robot_dict["kinematics"]["lock_joints"])
        # per-joint null-space (rest) weights in active order, consumed by make_ik_solver
        self.robot_dict["kinematics"].setdefault("cspace", {})["null_space_weight"] = _null_space_weights(
            config, list(self.active_joint_names)
        )
        limits = self._kinematics.get_joint_limits()
        self._lower = limits.position[0].detach().cpu().numpy().astype(np.float64).copy()
        self._upper = limits.position[1].detach().cpu().numpy().astype(np.float64).copy()

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._lower.copy(), self._upper.copy()

    def forward(self, q_active: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        import torch

        q = torch.as_tensor(np.asarray(q_active, dtype=np.float32).reshape(1, -1), device=self.device_cfg.device)
        pose = self._kinematics.get_link_poses(q, list(self.tool_frames))
        position = pose.position[0].detach().cpu().numpy().astype(np.float64)
        quaternion = pose.quaternion[0].detach().cpu().numpy().astype(np.float64)
        return {name: (position[i].copy(), quaternion[i].copy()) for i, name in enumerate(self.tool_frames)}

    def make_ik_solver(self, *, num_seeds: int, optimizer_configs: list, optimization_dt: float | None,
                       override_optimizer_num_iters: dict, velocity_regularization_weight: float | None,
                       use_lm_seed: bool, exit_early: bool):
        from curobo.inverse_kinematics import IKSolver, IKSolverCfg

        cfg = IKSolverCfg.create(
            robot=self.robot_dict,
            optimizer_configs=optimizer_configs,
            num_seeds=num_seeds,
            self_collision_check=self.config.self_collision_check,
            scene_model=self.config.scene_model,
            optimization_dt=optimization_dt,
            override_optimizer_num_iters=override_optimizer_num_iters,
            device_cfg=self.device_cfg,
            load_collision_spheres=True,  # never False: leg links would be pruned and leg lock_joints fail
            velocity_regularization_weight=velocity_regularization_weight,
            success_requires_convergence=False,
        )
        # These are IKSolverCfg fields read via solver.config; setting them on the solver
        # instance is a silent no-op (Task 2 review finding). Set them on cfg first.
        cfg.use_lm_seed = use_lm_seed
        cfg.exit_early = exit_early
        return IKSolver(cfg)
```

확인 사항(구현 중 소스에서 검증):
- `DeviceCfg` import 경로(`curobo.types.DeviceCfg` 로 노출됨을 확인함. 그 경로를 우선 사용).
- `load_collision_spheres` 는 항상 True 로 둔다(Task 1 에서 확인: False 면 다리 링크가 체인에서 제거되어 `lock_joints` 의 다리 관절이 KeyError). `self_collision_check=False` 는 허용된다.
- `kinematics.get_joint_limits()` 반환 `JointLimits.position` shape `(2, dof)` 여부. 다르면 맞춘다.
- `IKSolver.joint_names`가 활성(잠금 제외) 관절만 주는지. `lock_joints` 로 잠근 관절이 제외되어 19개가 나와야 한다.
- `null_space_weight`는 `cspace` 딕셔너리 항목 이름을 `curobo/_src/robot/types/cspace_params.py`(또는 유사 파일)에서 확인한다. 이름이 다르면 그 이름을 쓴다. 활성 관절 수와 길이가 같아야 하므로 probe 이후에 채운다.

- [ ] **Step 5: 테스트 통과 확인**

Run: `python -m pytest tests/test_ik_config.py tests/test_model.py -v`
Expected: 8 passed. FK 교차검증(`test_fk_matches_pyroki_reference`)이 1e-4 안에 들어야 한다. 실패하면 asset_root_path/mesh scale 문제가 아니라 관절 순서·기본자세 매핑 문제이므로 `active_joint_names` 로 q 를 만드는지 확인한다.

- [ ] **Step 6: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_pyroki/src/igris_pyroki/ik_config.py igris/igris_pyroki/src/igris_pyroki/model.py igris/igris_pyroki/tests/test_ik_config.py igris/igris_pyroki/tests/test_model.py
git commit -m "feat(igris_ik): IKConfig 와 cuRobo RobotModel (URDF 한계 패치, FK 교차검증)"
```

---

### Task 3: 활성 관절 맵, UpperBodyTargets, IKResult 타입

**Files:**
- Modify: `igris/igris_pyroki/src/igris_pyroki/joint_map.py` (클래스 추가, 기존 `IgrisJointMap` 유지)
- Modify: `igris/igris_pyroki/src/igris_pyroki/geometry.py` (`UpperBodyTargets` 추가)
- Modify: `igris/igris_pyroki/src/igris_pyroki/result.py` (`IKDiagnostics`, `SolveResult` 추가; 옛 클래스는 Task 5에서 삭제)
- Test: `igris/igris_pyroki/tests/test_active_joint_map.py`, `igris/igris_pyroki/tests/test_targets_result.py`

**Interfaces:**
- Produces:
  - `ActiveJointMap.from_names(active_names: Sequence[str]) -> ActiveJointMap`; 속성 `active_names: tuple[str,...]`, `sdk_indices: np.ndarray`(활성 관절 각각의 SDK 31축 인덱스); 메서드 `sdk_to_active(q_sdk) -> np.ndarray`, `active_to_sdk(q_active, base_sdk) -> np.ndarray`(base 복사본에 활성 관절만 덮어씀). 활성 이름이 `URDF_JOINT_NAMES`에 없으면 ValueError.
  - `UpperBodyTargets(left: Pose, right: Pose, head: Pose, torso_yaw: float | None = None)` frozen dataclass. `torso_yaw`는 finite float 또는 None.
  - `IKDiagnostics(solve_time_s, left_position_error_m, right_position_error_m, left_orientation_error_rad, right_orientation_error_rad, head_orientation_error_rad, used_global: bool)` frozen, 음수/NaN 거부.
  - `SolveResult(configuration: RobotConfiguration, success: bool, collision_free: bool, reasons: tuple[str,...], diagnostics: IKDiagnostics)`, 속성 `q_sdk`, `left_arm_q`, `right_arm_q`. (Task 5에서 옛 `IKResult`를 삭제하고 이 클래스를 `IKResult`로 공개 export 한다.)

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# igris/igris_pyroki/tests/test_active_joint_map.py
from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.joint_map import ActiveJointMap


class ActiveJointMapTest(unittest.TestCase):
    def test_round_trip_subset(self) -> None:
        m = ActiveJointMap.from_names(["neck_pitch", "waist_yaw", "l_elbow_pitch"])
        q_sdk = np.arange(31, dtype=np.float64)
        active = m.sdk_to_active(q_sdk)
        np.testing.assert_array_equal(active, [30.0, 0.0, 18.0])
        out = m.active_to_sdk(np.array([-1.0, -2.0, -3.0]), q_sdk)
        self.assertEqual(out[30], -1.0)
        self.assertEqual(out[0], -2.0)
        self.assertEqual(out[18], -3.0)
        self.assertEqual(out[1], 1.0)  # untouched
        self.assertIsNot(out, q_sdk)

    def test_unknown_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ActiveJointMap.from_names(["waist_yaw", "not_a_joint"])
        with self.assertRaises(ValueError):
            ActiveJointMap.from_names(["waist_yaw", "waist_yaw"])


if __name__ == "__main__":
    unittest.main()
```

```python
# igris/igris_pyroki/tests/test_targets_result.py
from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose, UpperBodyTargets
from igris_pyroki.result import IKDiagnostics, SolveResult


def _pose() -> Pose:
    return Pose([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0])


class TargetsTest(unittest.TestCase):
    def test_targets_validate(self) -> None:
        t = UpperBodyTargets(_pose(), _pose(), _pose())
        self.assertIsNone(t.torso_yaw)
        self.assertEqual(UpperBodyTargets(_pose(), _pose(), _pose(), torso_yaw=0.5).torso_yaw, 0.5)
        with self.assertRaises(ValueError):
            UpperBodyTargets(_pose(), _pose(), "head")
        with self.assertRaises(ValueError):
            UpperBodyTargets(_pose(), _pose(), _pose(), torso_yaw=math.nan)


class ResultTest(unittest.TestCase):
    def test_diagnostics_and_result(self) -> None:
        d = IKDiagnostics(0.01, 0.001, 0.002, 0.01, 0.02, 0.03, used_global=True)
        self.assertAlmostEqual(d.max_hand_position_error_m, 0.002)
        r = SolveResult(RobotConfiguration(np.zeros(31)), True, True, (), d)
        self.assertEqual(r.q_sdk.shape, (31,))
        self.assertEqual(r.left_arm_q.shape, (7,))
        with self.assertRaises(ValueError):
            IKDiagnostics(-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, used_global=False)
        with self.assertRaises(ValueError):
            SolveResult(RobotConfiguration(np.zeros(31)), True, True, ("",), d)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest tests/test_active_joint_map.py tests/test_targets_result.py -v`
Expected: FAIL (ImportError)

- [ ] **Step 3: joint_map.py 에 ActiveJointMap 추가**

기존 `IgrisJointMap` 아래에 추가:

```python
@dataclass(frozen=True)
class ActiveJointMap:
    """SDK 31-axis <-> an arbitrary subset of URDF joints (cuRobo active joints)."""

    active_names: tuple[str, ...]
    sdk_indices: np.ndarray

    @classmethod
    def from_names(cls, active_names: Sequence[str]) -> "ActiveJointMap":
        names = tuple(str(name) for name in active_names)
        if len(names) != len(set(names)):
            raise ValueError("active joint names contain duplicates")
        unknown = [name for name in names if name not in URDF_JOINT_NAMES]
        if unknown:
            raise ValueError(f"unknown joints: {unknown}")
        indices = np.asarray([URDF_JOINT_NAMES.index(name) for name in names], dtype=np.int32)
        indices.setflags(write=False)
        return cls(names, indices)

    def sdk_to_active(self, q_sdk: Sequence[float]) -> np.ndarray:
        return _finite_vector(q_sdk, 31, "SDK configuration")[self.sdk_indices].copy()

    def active_to_sdk(self, q_active: Sequence[float], base_sdk: Sequence[float]) -> np.ndarray:
        result = _finite_vector(base_sdk, 31, "base SDK configuration").copy()
        result[self.sdk_indices] = _finite_vector(q_active, len(self.active_names), "active configuration")
        return result
```

- [ ] **Step 4: geometry.py 에 UpperBodyTargets 추가**

```python
@dataclass(frozen=True)
class UpperBodyTargets:
    """Hand poses (6D), head pose (only yaw/pitch used), optional torso yaw hint. Pelvis frame."""

    left: Pose
    right: Pose
    head: Pose
    torso_yaw: float | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(value, Pose) for value in (self.left, self.right, self.head)):
            raise ValueError("left, right, and head must be Pose values")
        if self.torso_yaw is not None:
            value = float(self.torso_yaw)
            if not math.isfinite(value):
                raise ValueError("torso_yaw must be finite")
            object.__setattr__(self, "torso_yaw", value)
```

(`import math` 추가.)

- [ ] **Step 5: result.py 에 IKDiagnostics, SolveResult 추가**

```python
@dataclass(frozen=True)
class IKDiagnostics:
    solve_time_s: float
    left_position_error_m: float
    right_position_error_m: float
    left_orientation_error_rad: float
    right_orientation_error_rad: float
    head_orientation_error_rad: float
    used_global: bool

    def __post_init__(self) -> None:
        values = (
            self.solve_time_s, self.left_position_error_m, self.right_position_error_m,
            self.left_orientation_error_rad, self.right_orientation_error_rad, self.head_orientation_error_rad,
        )
        if not all(math.isfinite(float(v)) and float(v) >= 0.0 for v in values):
            raise ValueError("diagnostics must be finite and non-negative")
        if type(self.used_global) is not bool:
            raise ValueError("used_global must be bool")

    @property
    def max_hand_position_error_m(self) -> float:
        return max(self.left_position_error_m, self.right_position_error_m)

    @property
    def max_hand_orientation_error_rad(self) -> float:
        return max(self.left_orientation_error_rad, self.right_orientation_error_rad)


@dataclass(frozen=True)
class SolveResult:
    configuration: RobotConfiguration
    success: bool
    collision_free: bool
    reasons: tuple[str, ...]
    diagnostics: IKDiagnostics

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if type(self.success) is not bool or type(self.collision_free) is not bool:
            raise ValueError("success and collision_free must be bool")
        reasons = tuple(str(reason) for reason in self.reasons)
        if any(not reason for reason in reasons):
            raise ValueError("reasons must be non-empty strings")
        object.__setattr__(self, "reasons", reasons)
        if not isinstance(self.diagnostics, IKDiagnostics):
            raise ValueError("diagnostics must be IKDiagnostics")

    @property
    def q_sdk(self) -> np.ndarray:
        return self.configuration.q_sdk

    @property
    def left_arm_q(self) -> np.ndarray:
        return self.configuration.left_arm_q

    @property
    def right_arm_q(self) -> np.ndarray:
        return self.configuration.right_arm_q
```

- [ ] **Step 6: 통과 확인 후 커밋**

Run: `python -m pytest tests/test_active_joint_map.py tests/test_targets_result.py tests/test_joint_map.py tests/test_geometry.py -v`
Expected: 전부 passed

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_pyroki/src/igris_pyroki/joint_map.py igris/igris_pyroki/src/igris_pyroki/geometry.py igris/igris_pyroki/src/igris_pyroki/result.py igris/igris_pyroki/tests/test_active_joint_map.py igris/igris_pyroki/tests/test_targets_result.py
git commit -m "feat(igris_ik): ActiveJointMap, UpperBodyTargets, IKDiagnostics/SolveResult 타입"
```

---

### Task 4: UpperBodyIK 솔버 (글로벌/로컬 2단, 항상 해 반환)

**Files:**
- Create: `igris/igris_pyroki/src/igris_pyroki/ik.py`
- Test: `igris/igris_pyroki/tests/test_ik_solver.py`

**Interfaces:**
- Consumes: `RobotModel`(Task 2), `ActiveJointMap`, `UpperBodyTargets`, `IKDiagnostics`, `SolveResult`(Task 3), cuRobo `GoalToolPose.from_poses`, `Pose`, `ToolPoseCriteria`, `JointState.from_position`, `IKSolver.solve_pose`.
- Produces: `class UpperBodyIK`: `__init__(config: IKConfig = IKConfig())`; `default_configuration() -> RobotConfiguration`(static); `forward(q_sdk) -> UpperBodyTargets`; `warmup(q_sdk)`; `reset(q_sdk=None)`; `solve(q_sdk, targets: UpperBodyTargets) -> SolveResult`; 속성 `model`, `config`, `joint_map`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# igris/igris_pyroki/tests/test_ik_solver.py
from __future__ import annotations

import math
import unittest

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from igris_pyroki.geometry import Pose, UpperBodyTargets
from igris_pyroki.ik import UpperBodyIK
from igris_pyroki.ik_config import IKConfig

WAIST = [0, 1, 2]          # yaw, roll, pitch (SDK order)
LEGS = list(range(3, 15))
ARMS = list(range(15, 29))
NECK = [29, 30]


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _rot_z(pose: Pose, deg: float) -> Pose:
    half = math.radians(deg) / 2.0
    q = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    p = pose.position
    return Pose([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]], _quat_mul(q, pose.wxyz))


def _roll_x(pose: Pose, deg: float) -> Pose:
    half = math.radians(deg) / 2.0
    q = np.array([math.cos(half), math.sin(half), 0.0, 0.0])
    return Pose(pose.position, _quat_mul(pose.wxyz, q))


class UpperBodyIKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = UpperBodyIK(IKConfig())
        cls.q0 = cls.ik.default_configuration()
        cls.ik.warmup(cls.q0)
        # natural teleop pose: hands raised in front
        q = cls.q0.q_sdk.copy()
        q[[15, 22]] = -0.8
        q[[18, 25]] = -1.3
        cls.q_front = q

    def setUp(self) -> None:
        self.ik.reset(self.q0)

    def test_reconstructs_perturbed_reference(self) -> None:
        q_ref = self.q_front.copy()
        q_ref[WAIST] += [0.15, -0.05, -0.10]
        q_ref[NECK] += [0.4, -0.2]
        targets = self.ik.forward(q_ref)
        result = self.ik.solve(self.q0, targets)
        self.assertTrue(result.success, result.reasons)
        self.assertLess(result.diagnostics.max_hand_position_error_m, 0.005)
        self.assertLess(result.diagnostics.max_hand_orientation_error_rad, math.radians(3.0))
        self.assertLess(result.diagnostics.head_orientation_error_rad, math.radians(3.0))
        self.assertTrue(result.diagnostics.used_global)

    def test_torso_turn_goes_to_waist_and_look_aside_goes_to_neck(self) -> None:
        base = self.ik.forward(self.q_front)
        turned = UpperBodyTargets(_rot_z(base.left, 40.0), _rot_z(base.right, 40.0), _rot_z(base.head, 40.0))
        r = self.ik.solve(self.q_front, turned)
        self.assertGreaterEqual(abs(r.q_sdk[0] - self.q_front[0]), math.radians(30.0))
        self.assertLessEqual(abs(r.q_sdk[29] - self.q_front[29]), math.radians(10.0))
        self.ik.reset(self.q_front)
        look = UpperBodyTargets(base.left, base.right, _rot_z(base.head, 40.0))
        r = self.ik.solve(self.q_front, look)
        self.assertGreaterEqual(abs(r.q_sdk[29] - self.q_front[29]), math.radians(30.0))
        self.assertLessEqual(abs(r.q_sdk[0] - self.q_front[0]), math.radians(5.0))

    def test_head_roll_does_not_move_waist(self) -> None:
        base = self.ik.forward(self.q_front)
        r = self.ik.solve(self.q_front, UpperBodyTargets(base.left, base.right, _roll_x(base.head, 20.0)))
        self.assertLess(abs(r.q_sdk[1] - self.q_front[1]), math.radians(3.0))
        self.assertLess(r.diagnostics.max_hand_position_error_m, 0.005)

    def test_unreachable_target_still_moves_toward_it(self) -> None:
        # Local solves are velocity-limited (about v_max * dt = 4.0 / 90 = 0.044 rad per step),
        # so drive 20 consecutive frames toward an unreachable target and check the arm keeps
        # moving toward it instead of freezing on the last successful solution.
        base = self.ik.forward(self.q_front)
        first = self.ik.solve(self.q_front, base)
        far = UpperBodyTargets(base.left.translated([0.40, 0.0, 0.0]), base.right, base.head)
        start_err = float(np.linalg.norm(base.left.position - far.left.position))
        prev = first.q_sdk
        errors = []
        for _ in range(20):
            r = self.ik.solve(prev, far)
            self.assertFalse(r.success)
            self.assertIn("hand_position_residual", r.reasons)
            errors.append(r.diagnostics.left_position_error_m)
            prev = r.q_sdk
        moved = np.abs(prev[ARMS] - first.q_sdk[ARMS]).max()
        self.assertGreater(moved, 0.2, moved)
        self.assertLess(errors[-1], start_err - 0.05)
        self.assertLessEqual(errors[-1], errors[0])

    def test_continuity_on_circle(self) -> None:
        base = self.ik.forward(self.q_front)
        center = base.left.position + np.array([0.05, 0.0, 0.0])
        prev = self.ik.solve(self.q_front, base).q_sdk
        worst = 0.0
        for k in range(1, 61):
            a = 2.0 * math.pi * k / 60.0
            p = center + [0.0, 0.10 * math.cos(a) - 0.10, 0.10 * math.sin(a)]
            r = self.ik.solve(prev, UpperBodyTargets(Pose(p, base.left.wxyz), base.right, base.head))
            worst = max(worst, float(np.abs(r.q_sdk[ARMS] - prev[ARMS]).max()))
            prev = r.q_sdk
        self.assertLessEqual(worst, 0.15, worst)

    def test_self_collision_target_flagged(self) -> None:
        base = self.ik.forward(self.q_front)
        # push the left hand into the torso centre
        inside = UpperBodyTargets(Pose([0.0, 0.05, 0.25], base.left.wxyz), base.right, base.head)
        r = self.ik.solve(self.q_front, inside)
        self.assertFalse(r.success)
        self.assertTrue((not r.collision_free) or "hand_position_residual" in r.reasons)

    def test_legs_and_fingers_pass_through(self) -> None:
        q = self.q_front.copy()
        q[LEGS] += np.linspace(-0.01, 0.01, 12)
        r = self.ik.solve(q, self.ik.forward(q))
        np.testing.assert_array_equal(r.q_sdk[LEGS], q[LEGS])

    def test_local_solve_is_fast(self) -> None:
        base = self.ik.forward(self.q_front)
        self.ik.solve(self.q_front, base)
        times = []
        for k in range(30):
            t = UpperBodyTargets(base.left.translated([0.0, 0.0, 0.002 * k]), base.right, base.head)
            r = self.ik.solve(self.q_front, t)
            times.append(r.diagnostics.solve_time_s)
            self.assertFalse(r.diagnostics.used_global)
        p95 = float(np.percentile(times, 95))
        self.assertLess(p95, 0.011, f"p95={p95*1000:.1f} ms")


class FixedWaistTest(unittest.TestCase):
    def test_waist_untouched(self) -> None:
        ik = UpperBodyIK(IKConfig(waist_mode="fixed"))
        q0 = ik.default_configuration()
        ik.warmup(q0)
        q = q0.q_sdk.copy()
        q[[15, 22]] = -0.8
        targets = ik.forward(q)
        r = ik.solve(q, UpperBodyTargets(targets.left.translated([0.05, 0.0, 0.05]), targets.right, targets.head))
        np.testing.assert_array_equal(r.q_sdk[WAIST], q[WAIST])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest tests/test_ik_solver.py -v`
Expected: FAIL (ModuleNotFoundError: igris_pyroki.ik)

- [ ] **Step 3: ik.py 작성**

참조 구현 `motion_retargeter.py`(`_solve_global_ik`, `_solve_local_ik`, `_build_*_ik_solver`)를 따른다. 로컬 옵티마이저 설정은 cuRobo 소스의 `content/configs/task/ik/lbfgs_retarget_ik.yml`을 읽어 `cspace_target_weight`만 `config.rest_weight`로 바꾼 dict 를 넘긴다.

```python
# igris/igris_pyroki/src/igris_pyroki/ik.py
"""cuRobo-backed upper-body IK for IGRIS-C: hands (6D) + head (yaw/pitch), waist + arms + neck."""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import yaml

from igris_pyroki.assets import load_default_pose
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose, UpperBodyTargets
from igris_pyroki.ik_config import IKConfig
from igris_pyroki.joint_map import ActiveJointMap
from igris_pyroki.model import RobotModel
from igris_pyroki.result import IKDiagnostics, SolveResult


def _configuration(value: RobotConfiguration | Sequence[float]) -> RobotConfiguration:
    return value if isinstance(value, RobotConfiguration) else RobotConfiguration.from_sdk(value)


def _orientation_error(actual: np.ndarray, target: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(actual, target)), -1.0, 1.0))
    return 2.0 * math.acos(dot)


def _yaw_pitch_error(actual_wxyz: np.ndarray, target_wxyz: np.ndarray) -> float:
    """Angle between the forward (+x) axes of the two head frames: ignores roll about x."""
    def forward(q):
        w, x, y, z = q
        return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    a, b = forward(actual_wxyz), forward(target_wxyz)
    return float(math.acos(float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def _local_optimizer_config(rest_weight: float) -> dict:
    import curobo

    path = Path(curobo.__file__).resolve().parent / "content" / "configs" / "task" / "ik" / "lbfgs_retarget_ik.yml"
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    cfg["rollout"]["cost_cfg"]["cspace_cfg"]["cspace_target_weight"] = float(rest_weight)
    return cfg


class UpperBodyIK:
    """Solve waist (3), arms (14), neck (2) from two hand poses and a head orientation.

    Always returns the best joint configuration found; ``success`` only reports whether
    residual thresholds and self-collision constraints were met.
    """

    def __init__(self, config: IKConfig = IKConfig()) -> None:
        from curobo.types import ToolPoseCriteria

        self.config = config
        self.model = RobotModel(config)
        self.joint_map = ActiveJointMap.from_names(self.model.active_joint_names)
        criteria = {
            "l_hand_root": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.hand_axes_weight)),
            "r_hand_root": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.hand_axes_weight)),
            "head": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.head_axes_weight)),
            "torso": ToolPoseCriteria(terminal_pose_axes_weight_factor=[0.0, 0.0, 0.0, 0.0, 0.0, float(config.torso_yaw_weight)]),
        }
        self._global = self.model.make_ik_solver(
            num_seeds=config.global_num_seeds,
            optimizer_configs=["ik/particle_ik.yml", "ik/lbfgs_ik.yml"],
            optimization_dt=None,
            override_optimizer_num_iters={"particle": None, "lbfgs": None},
            velocity_regularization_weight=None,
            use_lm_seed=True,
            exit_early=True,
        )
        self._local = self.model.make_ik_solver(
            num_seeds=1,
            optimizer_configs=[_local_optimizer_config(config.rest_weight)],
            optimization_dt=config.control_dt_s,
            override_optimizer_num_iters={"lbfgs": config.local_num_iters},
            velocity_regularization_weight=None,
            use_lm_seed=False,
            exit_early=False,
        )
        self._global.update_tool_pose_criteria(criteria)
        self._local.update_tool_pose_criteria(criteria)
        self._joint_names = list(self._global.joint_names)
        self._prev_solution = None      # torch (1, dof)
        self._prev_velocity = None      # torch (1, dof) or None
        self._local_failures = 0
        self._tool_order = ["l_hand_root", "r_hand_root", "head", "torso"]

    @staticmethod
    def default_configuration() -> RobotConfiguration:
        return load_default_pose()

    def reset(self, q_sdk: RobotConfiguration | Sequence[float] | None = None) -> None:
        """Forget the warm start; the next solve runs the global (multi-seed) solver."""
        del q_sdk  # the global solve does not use a seed; kept for API symmetry
        self._prev_solution = None
        self._prev_velocity = None
        self._local_failures = 0

    def forward(self, q_sdk: RobotConfiguration | Sequence[float]) -> UpperBodyTargets:
        q_active = self.joint_map.sdk_to_active(_configuration(q_sdk).q_sdk)
        poses = self.model.forward(q_active)
        return UpperBodyTargets(
            left=Pose(*poses["l_hand_root"]), right=Pose(*poses["r_hand_root"]), head=Pose(*poses["head"])
        )

    def warmup(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        configuration = _configuration(q_sdk)
        targets = self.forward(configuration)
        self.reset()
        self.solve(configuration, targets)   # global
        self.solve(configuration, targets)   # local
        self.reset()

    def _goal(self, targets: UpperBodyTargets, q_seed_active: np.ndarray):
        import torch
        from curobo.types import GoalToolPose, Pose as CuPose

        device = self.model.device_cfg.device
        def cu(pose: Pose) -> CuPose:
            return CuPose(
                position=torch.as_tensor(pose.position, dtype=torch.float32, device=device).view(1, 3),
                quaternion=torch.as_tensor(pose.wxyz, dtype=torch.float32, device=device).view(1, 4),
            )
        torso_now = self.model.forward(q_seed_active)["torso"]
        if targets.torso_yaw is not None:
            half = targets.torso_yaw / 2.0
            torso_pose = Pose(torso_now[0], [math.cos(half), 0.0, 0.0, math.sin(half)])
        else:
            torso_pose = Pose(*torso_now)
        return GoalToolPose.from_poses(
            {"l_hand_root": cu(targets.left), "r_hand_root": cu(targets.right), "head": cu(targets.head), "torso": cu(torso_pose)},
            ordered_tool_frames=self._tool_order,
        )

    def solve(self, q_sdk: RobotConfiguration | Sequence[float], targets: UpperBodyTargets) -> SolveResult:
        import torch
        from curobo.types import JointState

        if not isinstance(targets, UpperBodyTargets):
            raise ValueError("targets must be an UpperBodyTargets value")
        started = time.perf_counter()
        configuration = _configuration(q_sdk)
        q_seed_active = self.joint_map.sdk_to_active(configuration.q_sdk)
        goal = self._goal(targets, q_seed_active)

        use_global = self._prev_solution is None or (
            self.config.recovery_after_frames > 0 and self._local_failures >= self.config.recovery_after_frames
        )
        if use_global:
            result = self._global.solve_pose(goal_tool_poses=goal, return_seeds=1)
            self._local_failures = 0
        else:
            seed = self._prev_solution.view(1, 1, -1)
            current = JointState.from_position(self._prev_solution.clone(), joint_names=self._joint_names)
            if self._prev_velocity is not None:
                current.velocity = self._prev_velocity.clone()
            result = self._local.solve_pose(goal_tool_poses=goal, seed_config=seed, current_state=current, return_seeds=1)

        dof = len(self._joint_names)
        solution = result.js_solution.position.view(1, dof)
        self._prev_solution = solution.clone()
        velocity = result.js_solution.velocity
        self._prev_velocity = velocity.view(1, dof).clone() if velocity is not None else None
        collision_free = bool(result.success.view(-1)[0].item())

        lower, upper = self.model.joint_limits()
        q_active = np.clip(solution[0].detach().cpu().numpy().astype(np.float64), lower, upper)
        q_out = self.joint_map.active_to_sdk(q_active, configuration.q_sdk)

        poses = self.model.forward(q_active)
        left_p = float(np.linalg.norm(poses["l_hand_root"][0] - targets.left.position))
        right_p = float(np.linalg.norm(poses["r_hand_root"][0] - targets.right.position))
        left_o = _orientation_error(poses["l_hand_root"][1], targets.left.wxyz)
        right_o = _orientation_error(poses["r_hand_root"][1], targets.right.wxyz)
        head_o = _yaw_pitch_error(poses["head"][1], targets.head.wxyz)

        reasons: list[str] = []
        if max(left_p, right_p) > self.config.max_hand_position_error_m:
            reasons.append("hand_position_residual")
        if max(left_o, right_o) > self.config.max_hand_orientation_error_rad:
            reasons.append("hand_orientation_residual")
        if head_o > self.config.max_head_orientation_error_rad:
            reasons.append("head_orientation_residual")
        if not collision_free:
            reasons.append("self_collision")
        self._local_failures = 0 if not reasons or use_global else self._local_failures + 1

        diagnostics = IKDiagnostics(
            solve_time_s=time.perf_counter() - started,
            left_position_error_m=left_p, right_position_error_m=right_p,
            left_orientation_error_rad=left_o, right_orientation_error_rad=right_o,
            head_orientation_error_rad=head_o, used_global=use_global,
        )
        return SolveResult(
            configuration=RobotConfiguration.from_sdk(q_out), success=not reasons,
            collision_free=collision_free, reasons=tuple(reasons), diagnostics=diagnostics,
        )
```

구현 중 확인·조정 사항:
- Task 2 에서 확인된 사실: cuRobo 의 IK 파사드는 `curobo.inverse_kinematics.InverseKinematics`/`InverseKinematicsCfg` 이며 `RobotModel.make_ik_solver` 가 이를 감싼다(ik.py 는 cuRobo 솔버 클래스를 직접 import 하지 않는다). null-space 가중치는 `RobotModel`(`build_robot_dict`)이 YAML cspace 에 이미 넣으므로 ik.py 에서 다시 다루지 않는다. lbfgs `num_iters` 는 **20의 배수**여야 한다: `config.local_num_iters` 가 None 이 아니고 20의 배수가 아니면 `UpperBodyIK.__init__` 에서 `ValueError` 를 낸다. `RobotModel.make_ik_solver` 의 실제 키워드 인자 목록은 `src/igris_pyroki/model.py` 에서 확인해 맞춘다.
- `ToolPoseCriteria` 생성자 인자명(`terminal_pose_axes_weight_factor`)과 축 순서(x,y,z,roll,pitch,yaw)를 `tool_pose_criteria.py` 주석에서 확인했다. `track_position_and_orientation(xyz, rpy)` 정적 메서드가 더 명확하면 그것을 써도 된다.
- `result.success`가 `success_requires_convergence=False`일 때 "feasible(자기충돌·한계 만족)"만 뜻하는지 `solver_ik.py` 480~490행에서 재확인한다. 아니라면 `result.metrics`에서 자기충돌 값을 읽어 `collision_free`를 만든다.
- `js_solution.position` shape 이 `(batch, seeds, dof)` 또는 `(batch, dof)` 인지 확인해 `view(1, dof)` 를 맞춘다.
- 머리 축 가중치가 목표 프레임 기준으로 적용되는지(roll = 목표 x축 회전 성분) 확인한다. 테스트 `test_head_roll_does_not_move_waist`가 실패하면 head 타깃 quaternion 에서 roll 을 미리 제거하는 전처리(목표 x축을 유지한 채 roll 성분 소거)를 `_goal`에 추가한다.
- 로컬 솔버는 `optimization_dt`(=`control_dt_s`)와 URDF 속도 한계로 한 스텝 이동량이 약 `v_max * dt`(팔 4.0/90 ≈ 0.044 rad)로 제한된다. 이것이 스무딩의 실체이므로 테스트에서 한 번의 로컬 solve 로 큰 이동을 기대하면 안 된다. 로컬 해가 타깃을 못 따라가면(잔차 큼) `velocity_limit_rad_s` 기본값을 올리기보다 `control_dt_s` 가 실제 호출 주기와 맞는지 먼저 본다. 속도 제한이 soft 규제인지 hard 제약인지 `solver_ik.py`/`lbfgs_retarget_ik.yml`(`squared_l2_regularization_weight`)에서 확인하고 README 에 적는다.
- `test_local_solve_is_fast` 미달 시 `local_num_iters` 를 None(cuRobo 기본 200) → 100 → 60 → 40 순으로 줄여 잔차·연속성 테스트와 함께 만족하는 값을 `IKConfig` 기본값으로 둔다.
- `RobotModel.__init__` 의 probe 용 `IKSolver` 생성이 느리면(수 초) `curobo/_src/robot/loader/kinematics_loader.py` 의 로더로 `Kinematics` 만 직접 만들어도 된다. 활성 관절 순서는 `kinematics.joint_names` 로 동일하게 얻는다.

- [ ] **Step 4: 테스트 통과 확인**

Run: `python -m pytest tests/test_ik_solver.py -v`
Expected: 9 passed (첫 solve 의 CUDA graph 컴파일로 setUpClass 가 수십 초 걸릴 수 있음)

- [ ] **Step 5: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_pyroki/src/igris_pyroki/ik.py igris/igris_pyroki/tests/test_ik_solver.py
git commit -m "feat(igris_ik): cuRobo UpperBodyIK (글로벌/로컬 2단, 손 6D + 머리 yaw/pitch, 항상 해 반환)"
```

---

### Task 5: 주변 모듈 전환, pyroki 모듈 제거, 의존성·README 갱신

**Files:**
- Modify: `src/igris_pyroki/__init__.py`, `gmr.py`, `realtime/types.py`, `realtime/source.py`, `realtime/session.py`, `realtime/benchmark.py`, `realtime/metrics.py`, `gui/gmr_replay.py`, `gui/viser_app.py`, `gui/realtime_benchmark.py`, `sim/gmr_replay.py`, `sim/video.py`, `cli.py`, `workspace.py`, `pyproject.toml`, `README.md`, `examples/*.py`
- Delete: `src/igris_pyroki/solver.py`, `src/igris_pyroki/upper_body.py`, `tests/test_solver.py`, `tests/test_upper_body_solver.py`, `tests/test_realtime_upper_body_solver.py`, `tests/test_delta_solver.py`, `tests/test_upper_body_types.py`, `examples/solve_delta.py`
- Modify: `geometry.py`(HandPoses, UpperBodyPoses, PoseDelta 삭제), `result.py`(옛 `SolverDiagnostics`, `IKResult`, `UpperBodyDiagnostics`, `UpperBodyIKResult` 삭제 후 `IKResult = SolveResult` 별칭 export), `joint_map.py`(`IgrisJointMap` 및 `pyroki_to_sdk` 삭제 가능 여부 확인: `assets.validate_urdf` 등에서 쓰지 않으면 삭제), `tests/test_joint_map.py`(삭제분 반영), `tests/test_public_api.py`, `tests/test_gui_contract.py`, `tests/test_realtime_*.py`, `tests/test_gmr_*.py`, `tests/test_workspace.py`
- Test: 위 테스트 파일 전체

**Interfaces:**
- Consumes: `UpperBodyIK`, `UpperBodyTargets`, `SolveResult`, `IKDiagnostics`, `IKConfig`.
- Produces: 공개 API `igris_pyroki.__all__ = ["IKConfig", "IKDiagnostics", "IKResult", "Pose", "RobotConfiguration", "UpperBodyIK", "UpperBodyTargets", "FixedWaistWorkspace", "GmrTrajectory", "GmrUpperBodyReplay"]` (지연 import 유지). `realtime.types.TrackerSample.targets: UpperBodyTargets`. `GmrUpperBodyReplay.targets(frame) -> UpperBodyTargets`.

- [ ] **Step 1: 옛 솔버 의존 지점 목록화**

Run: `grep -rn "BimanualIK\|RealtimeUpperBodyIK\|UpperBodyPoses\|HandPoses\|PoseDelta\|UpperBodyIKResult\|SolverDiagnostics\|UpperBodyDiagnostics\|\.torso\b\|torso=" src examples tests --include=*.py`
Expected: 파일별 사용처 목록. 이 목록을 모두 처리한다.

- [ ] **Step 2: 타입 정리**

- `geometry.py`: `HandPoses`, `UpperBodyPoses`, `PoseDelta`, `_quaternion_multiply` 삭제. `Pose`, `UpperBodyTargets` 유지.
- `result.py`: 옛 4개 클래스 삭제, 파일 끝에 `IKResult = SolveResult` 추가.
- `__init__.py`: `__all__`과 `__getattr__`를 위 Produces 대로 재작성. `UpperBodyIK`, `IKConfig`는 `igris_pyroki.ik`/`igris_pyroki.ik_config`에서 지연 import.
- `workspace.py`: `igris_default()`의 `max_radius_m`를 좌우 모두 `0.52`로 수정(어깨→hand_root 직선 거리 합 0.514 m). `tests/test_workspace.py`의 기대값도 갱신.

- [ ] **Step 3: gmr.py 전환**

```python
# 변경 요지 (gmr.py)
from igris_pyroki.geometry import UpperBodyTargets
from igris_pyroki.ik import UpperBodyIK
from igris_pyroki.result import SolveResult

class GmrUpperBodyReplay:
    def __init__(self, ik: UpperBodyIK, trajectory: GmrTrajectory) -> None: ...   # isinstance 검사 UpperBodyIK
    def reset(self) -> None:
        self._last_configuration = self.ik.default_configuration()
        self.ik.reset()
    def targets(self, frame: int) -> UpperBodyTargets:
        return self.ik.forward(self.trajectory.configuration(frame))
    def solve_frame(self, frame: int) -> SolveResult:
        result = self.ik.solve(self.seed(frame), self.targets(frame))
        self._last_configuration = result.configuration     # 항상 갱신 (실패해도 최선의 해)
        return result
```

- [ ] **Step 4: realtime/* 전환**

- `realtime/types.py`: `targets: UpperBodyTargets` (`UpperBodyPoses` 대체), docstring 갱신.
- `realtime/source.py`: `_ForwardKinematics.forward -> UpperBodyTargets`; 보간 함수에서 `torso` 대신 `head`를 보간(`_interpolate_pose(left.head, right.head, alpha)`), `torso_yaw`는 None 유지.
- `realtime/session.py`: `_RealtimeSolver.solve -> SolveResult`; `on_result`는 성공 여부와 무관하게 호출하도록 바꾸고, `record_published()`도 항상 호출(실패해도 명령은 나간다). `on_processed`는 유지.
- `realtime/metrics.py`: `UpperBodyIKResult` 타입 힌트 → `SolveResult`; residual 필드에 `torso_*` 가 있으면 `head_orientation_error_rad`로 교체.
- `realtime/benchmark.py`, `gui/realtime_benchmark.py`, `cli.py`: `--solver realtime|quality` 옵션 제거(단일 솔버). `RealtimeUpperBodyIK`/`UpperBodyIK` 생성부를 `UpperBodyIK(IKConfig())`로. torso 오버레이/프레임 표시는 head 로 교체.

- [ ] **Step 5: gui/*, sim/*, examples 전환**

- `gui/viser_app.py`: `BimanualIK` → `UpperBodyIK`; transform control 2개(양손)에 head 컨트롤 1개 추가(초기값 FK head). `ik.solve(q, UpperBodyTargets(left, right, head))`. 워크스페이스 표시는 유지.
- `gui/gmr_replay.py`, `sim/gmr_replay.py`, `sim/video.py`: `UpperBodyPoses`→`UpperBodyTargets`, `.torso`→`.head`, 결과 타입명 교체. 성공/실패 표시는 `result.success`/`reasons` 그대로.
- `examples/solve_absolute.py`: `UpperBodyIK` + `UpperBodyTargets` 로 재작성(손 왼쪽 +2 cm). `examples/solve_delta.py` 삭제. `examples/viser_bimanual.py`, `replay_gmr_*.py`는 import 만 갱신.
- `solver.py`, `upper_body.py` 삭제.

- [ ] **Step 6: pyproject·README**

`pyproject.toml`:
```toml
dependencies = [
  "numpy>=2.0",
  "pyyaml>=6",
  "yourdfpy>=0.0.60",
]
# cuRobo (torch/CUDA) is installed from source in the shared venv; see README.
[project.optional-dependencies]
sim = ["mujoco>=3,<4"]
viz = ["viser>=1.0", "trimesh"]
dev = ["build>=1.2", "pytest>=8"]
```
README.md 를 새 API 기준으로 전면 갱신: 설치(cuRobo venv, `pip install -e . --no-deps` 이유), `UpperBodyIK`/`IKConfig`/`UpperBodyTargets` 사용 예, 실패 의미(항상 해 반환), waist 정책(모드·한계), 머리 처리(yaw/pitch), 모델 재생성 명령(`tools/build_curobo_model.py`), 제외 범위(환경 장애물은 `scene_model` 훅, MPC, 캘리브레이션, 병렬링크 가동역), cuRobo 고정 커밋과 로컬 패치 2건 설명.

- [ ] **Step 7: 테스트 갱신 및 전체 실행**

- `tests/test_public_api.py`: 새 `__all__` 검증으로 재작성.
- `tests/test_realtime_*.py`, `tests/test_gmr_*.py`, `tests/test_gui_contract.py`: 타입·필드명 교체(`torso`→`head`, 결과 클래스). mujoco 가 없는 환경이면 `pytest.importorskip("mujoco")`.
- 삭제 대상 테스트 제거.

Run: `python -m pytest tests -v`
Expected: 전부 passed 또는 skipped(mujoco 미설치분). 실패 0.

- [ ] **Step 8: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add -A igris/igris_pyroki
git commit -m "refactor(igris_ik): 주변 모듈을 cuRobo UpperBodyIK 로 전환, pyroki 솔버·타입 제거, 의존성·README 갱신"
```

---

### Task 6: 패키지 개명 igris_pyroki → igris_ik

**Files:**
- Move: `igris/igris_pyroki/` → `igris/igris_curobo/`, `src/igris_pyroki/` → `src/igris_ik/`
- Modify: 모든 `igris_pyroki` 참조(`src`, `tests`, `examples`, `tools`, `pyproject.toml`, `README.md`, `LICENSES/*`, `data/ASSET_PROVENANCE.md`)
- Modify: 루트 `.gitignore`의 `/igris/igris_pyroki/...` 4줄 → `/igris/igris_curobo/...`

- [ ] **Step 1: git mv 와 참조 치환**

```bash
cd /home/rcv/workspace/Project_Humanoid
git mv igris/igris_pyroki igris/igris_ik
git mv igris/igris_curobo/src/igris_pyroki igris/igris_curobo/src/igris_ik
grep -rl "igris_pyroki\|igris-pyroki" igris/igris_ik .gitignore --include=* | grep -v "\.git/" | xargs sed -i 's/igris_pyroki/igris_ik/g; s/igris-pyroki/igris-ik/g'
grep -rn "pyroki" igris/igris_ik --include=*.py --include=*.toml --include=*.md | grep -v "PyRoki 시절\|pyroki-final" || true
```
마지막 grep 에 남는 항목은 README 의 역사 설명(허용)인지 확인하고 코드에 남은 것은 제거한다.

- [ ] **Step 2: 재설치 및 전체 테스트**

Run: `cd ~/workspace/curobo && source .venv/bin/activate && pip uninstall -y igris-pyroki igris-ik; pip install -e /home/rcv/workspace/Project_Humanoid/igris/igris_ik --no-deps -q && cd /home/rcv/workspace/Project_Humanoid/igris/igris_ik && python -m pytest tests -v`
Expected: Task 5 와 동일하게 전부 passed/skipped. CLI 엔트리 확인: `igris-gmr-viser --help` 가 동작.

- [ ] **Step 3: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add -A igris/igris_ik .gitignore
git commit -m "refactor(igris_ik): 패키지 igris_pyroki → igris_ik 개명"
```

---

### Task 7: 90 Hz 벤치마크와 튜닝 기록

**Files:**
- Modify: `igris/igris_curobo/README.md` (측정 결과 절), 필요 시 `src/igris_ik/ik_config.py` 기본값(`local_num_iters`)
- Test: `tests/test_ik_solver.py::UpperBodyIKTest::test_local_solve_is_fast` (재실행)

- [ ] **Step 1: GMR pkl 로 벤치마크 실행**

입력 pkl 은 `find /home/rcv -name "igris_teleop_*.pkl" 2>/dev/null | head -1` 로 찾는다(없으면 `igris/retargeting` 산출물 중 31-dof `dof_pos` 를 가진 pkl). 

Run: `igris-vr-realtime-benchmark <pkl> --tracker-hz 90 --ik-deadline-ms 16.67 --json-output /home/rcv/.claude/jobs/c644ff6f/tmp/igris_ik_bench_90hz.json`
Expected: JSON 에 solve p50/p95/p99/max, deadline miss, failure 수, 최대 잔차.

- [ ] **Step 2: 목표 미달 시 튜닝**

p95 ≥ 11 ms 이면 `IKConfig.local_num_iters` 기본값을 None(cuRobo 기본 200) → 100 → 60 → 40 순으로(20의 배수만 허용) 낮추며 `tests/test_ik_solver.py` 전체(잔차·연속성 포함)가 통과하는 가장 큰 값을 채택한다. 그래도 미달이면 `tools/build_curobo_model.py --sphere-density 0.7` 로 구를 줄여 YAML 재생성(Task 1 절차) 후 재측정.

- [ ] **Step 3: README 에 기록**

README "측정 결과" 절에 GPU, cuRobo 커밋, 구 수, 반복 수, p50/p95/p99/max ms, 실패 수, 최대 잔차를 표로 기록한다.

- [ ] **Step 4: 커밋**

```bash
cd /home/rcv/workspace/Project_Humanoid
git add igris/igris_curobo/README.md igris/igris_curobo/src/igris_ik/ik_config.py
git commit -m "docs(igris_ik): 90 Hz 벤치마크 결과와 로컬 반복 수 기본값"
```
