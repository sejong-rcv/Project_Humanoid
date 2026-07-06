#!/usr/bin/env python3
"""Visualize ZMQ/replay target EE poses and IK-result MuJoCo robot motion."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
RCV_YOR_ROOT = SCRIPT_PATH.parents[4]
if str(RCV_YOR_ROOT) not in sys.path:
    sys.path.insert(0, str(RCV_YOR_ROOT))

from rcv_yor.piper_teleop.config import ARMS  # noqa: E402
from rcv_yor.piper_teleop.scripts.smcho.pinocchio_ik_solver import (  # noqa: E402
    BimanualPiperIKSolver as PinocchioBimanualPiperIKSolver,
    IKSolverConfig as PinocchioIKSolverConfig,
    _quat_to_rot,
)
from rcv_yor.piper_teleop.scripts.smcho.target_source import (  # noqa: E402
    load_replay_records,
    select_realtime_replay_record,
)
from rcv_yor.piper_teleop.scripts.smcho.diagnostics import (  # noqa: E402
    LOG_OUTPUT_DIR,
    rot_to_rpy,
    singularity_metrics_for_sample,
)


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
DEFAULT_RECEIVE_TIMEOUT_MS = 5000
DEFAULT_URDF_PATH = Path(__file__).resolve().parents[4] / "assets" / "rcv_yor" / "rcv_yor_no_gripper.urdf"
DEFAULT_IK_BACKEND = "pinocchio"
DEFAULT_EE_FRAME = "robot_base"
DEFAULT_QUAT_ORDER = "xyzw"
DEFAULT_IK_HZ = 30.0
WORLD_AXIS_LENGTH = 0.25
WORLD_AXIS_WIDTH = 0.01
EE_AXIS_LENGTH = 0.12
EE_AXIS_WIDTH = 0.008
YOR_EE_AXIS_LENGTH = 0.09
YOR_EE_AXIS_WIDTH = 0.006
TRAJECTORY_WIDTH = 0.004
TARGET_TRAJECTORY_WIDTH = 0.003
FLOOR_HALF_EXTENT = 1.6
FLOOR_THICKNESS = 0.01
GRID_STEP = 0.2
GRID_WIDTH = 0.0015
GRID_Z = 0.003
METRICS_SVG_WIDTH = 520
METRICS_SVG_HEIGHT = 140
METRICS_SVG_MAX_POINTS = 700


def parse_args() -> argparse.Namespace:
    """CLI argument를 읽는다."""
    parser = argparse.ArgumentParser(
        description=(
            "RealTrajectorySend ZMQ/replay target EE를 IK로 풀고, "
            "결과 joint를 MuJoCo robot에 적용해 target/IK EE를 같이 표시한다."
        )
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--web-port", type=int, default=8080, help="mjviser/Viser web server port")
    parser.add_argument("--viewer", choices=("web", "native"), default="web", help="viewer backend")
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_RECEIVE_TIMEOUT_MS)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_PATH)
    parser.add_argument(
        "--ik-backend",
        choices=("pinocchio", "pyroki"),
        default=DEFAULT_IK_BACKEND,
        help="IK/FK backend",
    )
    parser.add_argument("--marker-radius", type=float, default=0.04)
    parser.add_argument("--print-every", type=int, default=30)
    parser.add_argument(
        "--replay-trajectory",
        type=Path,
        default=None,
        help="record한 NPY trajectory를 ZMQ 대신 replay할 path",
    )
    parser.add_argument(
        "--replay-rate",
        type=float,
        default=1.0,
        help="replay 시간 배속. 1.0이면 record timing 그대로, 0이면 가능한 빠르게 처리",
    )
    parser.add_argument("--trail-length", type=int, default=150, help="viewer에 남길 trajectory point 개수")
    parser.add_argument("--ik-hz", type=float, default=DEFAULT_IK_HZ, help="viewer에서 IK/target을 처리할 최대 Hz")
    return parser.parse_args()


def pose_from_meta(meta: dict, side: str) -> tuple[np.ndarray, np.ndarray | None] | None:
    """meta에서 side의 pos/quat를 꺼낸다."""
    pose = meta.get(side)
    if not isinstance(pose, dict):
        return None
    pos = pose.get("pos")
    if pos is None or len(pos) != 3:
        return None
    quat = pose.get("quat")
    quat_arr = None if quat is None or len(quat) != 4 else np.asarray(quat, dtype=float)
    return np.asarray(pos, dtype=float), quat_arr


def rot_from_rpy(rpy: np.ndarray) -> np.ndarray:
    """URDF rpy를 rotation matrix로 바꾼다."""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rot_x = np.asarray([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    rot_y = np.asarray([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    rot_z = np.asarray([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rot_z @ rot_y @ rot_x


def rot_from_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    """xyzw quaternion을 rotation matrix로 바꾼다."""
    q = np.asarray(quat, dtype=float)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("quat norm is too small")
    x, y, z, w = q / norm
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def quat_wxyz_from_rot(rot: np.ndarray) -> np.ndarray:
    """rotation matrix를 Viser가 쓰는 wxyz quaternion으로 바꾼다."""
    rot = np.asarray(rot, dtype=float).reshape(3, 3)
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    else:
        diagonal = np.diag(rot)
        axis = int(np.argmax(diagonal))
        if axis == 0:
            s = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
            w = (rot[2, 1] - rot[1, 2]) / s
            x = 0.25 * s
            y = (rot[0, 1] + rot[1, 0]) / s
            z = (rot[0, 2] + rot[2, 0]) / s
        elif axis == 1:
            s = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
            w = (rot[0, 2] - rot[2, 0]) / s
            x = (rot[0, 1] + rot[1, 0]) / s
            y = 0.25 * s
            z = (rot[1, 2] + rot[2, 1]) / s
        else:
            s = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
            w = (rot[1, 0] - rot[0, 1]) / s
            x = (rot[0, 2] + rot[2, 0]) / s
            y = (rot[1, 2] + rot[2, 1]) / s
            z = 0.25 * s
    quat = np.asarray([w, x, y, z], dtype=float)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float)
    return quat / norm


def pose_to_root_6d(pos: np.ndarray, quat: np.ndarray, quat_order: str) -> np.ndarray:
    """root/robot_base 기준 [pos, quat]을 IK solver의 [pos, rpy] pose로 바꾼다."""
    rot = _quat_to_rot(quat, quat_order)
    rpy = rot_to_rpy(rot)
    return np.concatenate((np.asarray(pos, dtype=float), np.asarray(rpy, dtype=float)))


def ee_frame_from_meta(meta: dict) -> str:
    """ZMQ pose frame을 읽는다. 없으면 robot_base 기준으로 취급한다."""
    ee_frame = meta.get("ee_frame", DEFAULT_EE_FRAME)
    if ee_frame in (None, ""):
        return DEFAULT_EE_FRAME
    return str(ee_frame)


def joint_origin(urdf_path: Path, joint_name: str) -> tuple[np.ndarray, np.ndarray]:
    """URDF joint origin의 xyz/rpy를 읽는다."""
    root = ET.parse(urdf_path).getroot()
    for joint in root.findall("joint"):
        if joint.get("name") != joint_name:
            continue
        origin = joint.find("origin")
        xyz = "0 0 0" if origin is None else origin.get("xyz", "0 0 0")
        rpy = "0 0 0" if origin is None else origin.get("rpy", "0 0 0")
        return np.fromstring(xyz, sep=" ", dtype=float), rot_from_rpy(np.fromstring(rpy, sep=" ", dtype=float))
    raise RuntimeError(f"URDF joint {joint_name!r} not found in {urdf_path}")


@dataclass(frozen=True)
class MujocoFrameRef:
    """MuJoCo body에 붙은 fixed child frame reference."""

    body_id: int
    body_name: str
    frame_name: str
    body_to_frame_pos: np.ndarray
    body_to_frame_rot: np.ndarray


def _parse_urdf_fixed_children(urdf_path: Path) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """URDF fixed joint graph를 parent link 기준으로 만든다."""
    root = ET.parse(urdf_path).getroot()
    children: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for joint in root.findall("joint"):
        if joint.get("type") != "fixed":
            continue
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None:
            continue
        parent_link = parent.get("link")
        child_link = child.get("link")
        if parent_link is None or child_link is None:
            continue
        origin = joint.find("origin")
        xyz = "0 0 0" if origin is None else origin.get("xyz", "0 0 0")
        rpy = "0 0 0" if origin is None else origin.get("rpy", "0 0 0")
        children.setdefault(parent_link, []).append(
            (
                child_link,
                np.fromstring(xyz, sep=" ", dtype=float),
                rot_from_rpy(np.fromstring(rpy, sep=" ", dtype=float)),
            )
        )
    return children


def fixed_link_transform(urdf_path: Path, parent_link: str, child_link: str) -> tuple[np.ndarray, np.ndarray]:
    """URDF fixed joint chain으로 parent_link -> child_link transform을 찾는다."""
    if parent_link == child_link:
        return np.zeros(3, dtype=float), np.eye(3, dtype=float)

    children = _parse_urdf_fixed_children(urdf_path)
    stack: list[tuple[str, np.ndarray, np.ndarray]] = [(parent_link, np.zeros(3, dtype=float), np.eye(3, dtype=float))]
    visited: set[str] = set()
    while stack:
        link, parent_to_link_pos, parent_to_link_rot = stack.pop()
        if link == child_link:
            return parent_to_link_pos, parent_to_link_rot
        if link in visited:
            continue
        visited.add(link)
        for next_link, link_to_next_pos, link_to_next_rot in children.get(link, []):
            next_pos = parent_to_link_pos + parent_to_link_rot @ link_to_next_pos
            next_rot = parent_to_link_rot @ link_to_next_rot
            stack.append((next_link, next_pos, next_rot))

    raise RuntimeError(f"URDF fixed chain {parent_link!r} -> {child_link!r} not found in {urdf_path}")


def frame_ref(model, mujoco, urdf_path: Path, frame_name: str, fallback_body_name: str | None = None) -> MujocoFrameRef:
    """MuJoCo가 fixed child body를 merge한 경우 fallback body 기준 frame으로 복원한다."""
    found = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, frame_name)
    if found >= 0:
        return MujocoFrameRef(
            body_id=found,
            body_name=frame_name,
            frame_name=frame_name,
            body_to_frame_pos=np.zeros(3, dtype=float),
            body_to_frame_rot=np.eye(3, dtype=float),
        )
    if fallback_body_name is None:
        raise RuntimeError(f"MuJoCo body/frame {frame_name!r} not found")

    fallback = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fallback_body_name)
    if fallback < 0:
        raise RuntimeError(f"MuJoCo body/frame {frame_name!r} and fallback {fallback_body_name!r} not found")

    body_to_frame_pos, body_to_frame_rot = fixed_link_transform(urdf_path, fallback_body_name, frame_name)
    print(
        f"MuJoCo merged fixed frame {frame_name!r}; using {fallback_body_name!r} "
        f"+ offset {np.round(body_to_frame_pos, 4).tolist()}",
        flush=True,
    )
    return MujocoFrameRef(
        body_id=fallback,
        body_name=fallback_body_name,
        frame_name=frame_name,
        body_to_frame_pos=body_to_frame_pos,
        body_to_frame_rot=body_to_frame_rot,
    )


def base_frame(model, mujoco, urdf_path: Path, base_body_name: str, child_body_name: str, joint_name: str):
    """MuJoCo에서 fixed base body가 합쳐진 경우 child body로 base frame을 복원한다."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
    if body_id >= 0:
        return body_id, None, None

    child_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, child_body_name)
    if child_body_id < 0:
        raise RuntimeError(f"MuJoCo body {base_body_name!r} and fallback {child_body_name!r} not found")
    base_to_child_pos, base_to_child_rot = joint_origin(urdf_path, joint_name)
    return child_body_id, base_to_child_pos, base_to_child_rot


def world_pos_from_base(data, frame, pos_base: np.ndarray) -> np.ndarray:
    """base body 기준 position을 MuJoCo world 기준 position으로 바꾼다."""
    body_id, base_to_body_pos, base_to_body_rot = frame
    base_pos = np.asarray(data.xpos[body_id], dtype=float)
    base_rot = np.asarray(data.xmat[body_id], dtype=float).reshape(3, 3)
    if base_to_body_pos is not None and base_to_body_rot is not None:
        base_rot = base_rot @ base_to_body_rot.T
        base_pos = base_pos - base_rot @ base_to_body_pos
    return base_pos + base_rot @ pos_base


def world_pose_from_base(data, frame, pos_base: np.ndarray, rot_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """base body 기준 pose를 MuJoCo world 기준 pose로 바꾼다."""
    body_id, base_to_body_pos, base_to_body_rot = frame
    base_pos = np.asarray(data.xpos[body_id], dtype=float)
    base_rot = np.asarray(data.xmat[body_id], dtype=float).reshape(3, 3)
    if base_to_body_pos is not None and base_to_body_rot is not None:
        base_rot = base_rot @ base_to_body_rot.T
        base_pos = base_pos - base_rot @ base_to_body_pos
    return base_pos + base_rot @ np.asarray(pos_base, dtype=float), base_rot @ np.asarray(rot_base, dtype=float)


def body_world_pose(data, body_id_value: int) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo body의 world position/rotation을 반환한다."""
    return (
        np.asarray(data.xpos[body_id_value], dtype=float),
        np.asarray(data.xmat[body_id_value], dtype=float).reshape(3, 3),
    )


def frame_world_pose(data, frame: MujocoFrameRef) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo body pose와 fixed offset으로 원하는 frame의 world pose를 반환한다."""
    body_pos, body_rot = body_world_pose(data, frame.body_id)
    frame_pos = body_pos + body_rot @ frame.body_to_frame_pos
    frame_rot = body_rot @ frame.body_to_frame_rot
    return frame_pos, frame_rot


def make_ik_solver(backend: str, urdf_path: Path):
    """선택한 backend의 bimanual IK solver를 만든다."""
    if backend == "pinocchio":
        ik_config = PinocchioIKSolverConfig(
            max_iters=40,
            max_step=0.12,
            seed_weight=0.01,
            damping=0.03,
        )
        return PinocchioBimanualPiperIKSolver(
            urdf_path=urdf_path,
            left_config=ik_config,
            right_config=ik_config,
        )
    if backend == "pyroki":
        from rcv_yor.piper_teleop.scripts.smcho.pyroki_ik_solver import (
            BimanualPiperIKSolver as PyrokiBimanualPiperIKSolver,
            jax_runtime_summary,
        )

        solver = PyrokiBimanualPiperIKSolver(urdf_path=urdf_path)
        print(f"PyRoki JAX runtime: {jax_runtime_summary()}")
        return solver
    raise ValueError(f"unsupported IK backend: {backend!r}")


def solve_pose_frame(
    solver,
    meta: dict,
    current_left_q: np.ndarray,
    current_right_q: np.ndarray,
    quat_order: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """ZMQ/replay pose frame 하나를 IK joint target으로 바꾼다."""
    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    if left is None or right is None or left[1] is None or right[1] is None:
        raise ValueError("meta must contain left/right pos and quat")

    ee_frame = ee_frame_from_meta(meta)
    if ee_frame == "arm_base":
        result = solver.solve_base_poses(
            left[0],
            left[1],
            right[0],
            right[1],
            current_left_q=current_left_q,
            current_right_q=current_right_q,
            quat_order=quat_order,
        )
        return result["left_q"], result["right_q"], result

    if ee_frame == "robot_base":
        left_pose = pose_to_root_6d(left[0], left[1], quat_order)
        right_pose = pose_to_root_6d(right[0], right[1], quat_order)
        if hasattr(solver, "solve_world_poses"):
            result = solver.solve_world_poses(
                left_pose,
                right_pose,
                current_left_q=current_left_q,
                current_right_q=current_right_q,
            )
            return result["left_q"], result["right_q"], result
        left_q, left_info = solver.left.solve_realtime(left_pose, current_q=current_left_q)
        right_q, right_info = solver.right.solve_realtime(right_pose, current_q=current_right_q)
        left_info["target_pose_world"] = left_pose
        right_info["target_pose_world"] = right_pose
        return left_q, right_q, {"left_info": left_info, "right_info": right_info}

    raise ValueError(f"unsupported ee_frame: {ee_frame!r}")


def target_world_poses_from_meta(
    meta: dict,
    data,
    left_base_frame,
    right_base_frame,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None]:
    """meta의 target EE pose를 MuJoCo world 기준 pose로 변환한다."""
    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    ee_frame = ee_frame_from_meta(meta)

    def convert(pose, frame):
        if pose is None or pose[1] is None:
            return None
        pos, quat = pose
        rot = rot_from_quat_xyzw(quat)
        if ee_frame == "arm_base":
            return world_pose_from_base(data, frame, pos, rot)
        if ee_frame == "robot_base":
            return np.asarray(pos, dtype=float), rot
        return None

    return convert(left, left_base_frame), convert(right, right_base_frame)


def replay_target_trails(
    replay_records: list[dict[str, object]],
    data,
    left_base_frame,
    right_base_frame,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Precompute full left/right target EE trajectory lines for replay visualization."""
    left_points: list[np.ndarray] = []
    right_points: list[np.ndarray] = []
    for record in replay_records:
        meta = record.get("meta")
        if not isinstance(meta, dict):
            continue
        left_target, right_target = target_world_poses_from_meta(meta, data, left_base_frame, right_base_frame)
        if left_target is not None:
            left_points.append(np.asarray(left_target[0], dtype=float).copy())
        if right_target is not None:
            right_points.append(np.asarray(right_target[0], dtype=float).copy())
    return left_points, right_points


def set_arm_qpos(model, data, mujoco, side: str, q: np.ndarray) -> None:
    """MuJoCo model의 side arm hinge qpos에 6D joint target을 적용한다."""
    q = np.asarray(q, dtype=float)
    if q.shape != (6,):
        raise ValueError(f"{side} q must be shape (6,), got {q.shape}")
    for idx, value in enumerate(q, start=1):
        joint_name = f"{side}_joint{idx}"
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise RuntimeError(f"MuJoCo joint {joint_name!r} not found")
        qpos_adr = int(model.jnt_qposadr[joint_id])
        data.qpos[qpos_adr] = float(value)


def apply_bimanual_qpos(model, data, mujoco, left_q: np.ndarray, right_q: np.ndarray) -> None:
    """left/right IK joint target을 MuJoCo qpos에 넣고 FK를 갱신한다."""
    set_arm_qpos(model, data, mujoco, "left", left_q)
    set_arm_qpos(model, data, mujoco, "right", right_q)
    mujoco.mj_forward(model, data)


def add_sphere(scene, mujoco, pos: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
    """viewer scene에 sphere marker를 추가한다."""
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.asarray([radius, 0.0, 0.0], dtype=float),
        np.asarray(pos, dtype=float),
        np.eye(3, dtype=float).reshape(-1),
        np.asarray(rgba, dtype=float),
    )
    scene.ngeom += 1


def add_arrow(scene, mujoco, start: np.ndarray, end: np.ndarray, width: float, rgba: tuple[float, float, float, float]) -> None:
    """viewer scene에 arrow marker를 추가한다."""
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3, dtype=float),
        np.zeros(3, dtype=float),
        np.eye(3, dtype=float).reshape(-1),
        np.asarray(rgba, dtype=float),
    )
    mujoco.mjv_connector(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_ARROW,
        width,
        np.asarray(start, dtype=float),
        np.asarray(end, dtype=float),
    )
    scene.geoms[scene.ngeom].rgba[:] = np.asarray(rgba, dtype=float)
    scene.ngeom += 1


def add_segment(scene, mujoco, start: np.ndarray, end: np.ndarray, width: float, rgba: tuple[float, float, float, float]) -> None:
    """viewer scene에 trajectory segment를 capsule로 추가한다."""
    if scene.ngeom >= scene.maxgeom:
        return
    if float(np.linalg.norm(np.asarray(end, dtype=float) - np.asarray(start, dtype=float))) < 1e-8:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=float),
        np.zeros(3, dtype=float),
        np.eye(3, dtype=float).reshape(-1),
        np.asarray(rgba, dtype=float),
    )
    mujoco.mjv_connector(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        width,
        np.asarray(start, dtype=float),
        np.asarray(end, dtype=float),
    )
    scene.geoms[scene.ngeom].rgba[:] = np.asarray(rgba, dtype=float)
    scene.ngeom += 1


def add_box(scene, mujoco, pos: np.ndarray, half_size: np.ndarray, rgba: tuple[float, float, float, float]) -> None:
    """viewer scene에 box geom을 추가한다."""
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_BOX,
        np.asarray(half_size, dtype=float),
        np.asarray(pos, dtype=float),
        np.eye(3, dtype=float).reshape(-1),
        np.asarray(rgba, dtype=float),
    )
    scene.ngeom += 1


def add_floor_grid(scene, mujoco) -> None:
    """검은 배경에서 거리감을 볼 수 있도록 밝은 floor와 grid를 그린다."""
    add_box(
        scene,
        mujoco,
        np.asarray([0.0, 0.0, -FLOOR_THICKNESS], dtype=float),
        np.asarray([FLOOR_HALF_EXTENT, FLOOR_HALF_EXTENT, FLOOR_THICKNESS], dtype=float),
        (0.78, 0.80, 0.82, 0.35),
    )
    grid_values = np.arange(-FLOOR_HALF_EXTENT, FLOOR_HALF_EXTENT + 1e-9, GRID_STEP)
    for value in grid_values:
        alpha = 0.55 if abs(float(value)) < 1e-9 else 0.28
        add_segment(
            scene,
            mujoco,
            np.asarray([value, -FLOOR_HALF_EXTENT, GRID_Z], dtype=float),
            np.asarray([value, FLOOR_HALF_EXTENT, GRID_Z], dtype=float),
            GRID_WIDTH,
            (0.12, 0.14, 0.16, alpha),
        )
        add_segment(
            scene,
            mujoco,
            np.asarray([-FLOOR_HALF_EXTENT, value, GRID_Z], dtype=float),
            np.asarray([FLOOR_HALF_EXTENT, value, GRID_Z], dtype=float),
            GRID_WIDTH,
            (0.12, 0.14, 0.16, alpha),
        )


def add_trajectory(
    scene,
    mujoco,
    points: list[np.ndarray],
    width: float,
    rgba: tuple[float, float, float, float],
) -> None:
    """최근 trajectory point들을 선으로 연결해 표시한다."""
    if len(points) < 2:
        return
    for start, end in zip(points[:-1], points[1:]):
        add_segment(scene, mujoco, start, end, width, rgba)


def add_world_axes(scene, mujoco, radius: float) -> None:
    """MuJoCo world 원점과 XYZ 축을 표시한다."""
    origin = np.zeros(3, dtype=float)
    add_sphere(scene, mujoco, origin, radius, (1.0, 1.0, 1.0, 1.0))
    add_arrow(scene, mujoco, origin, np.asarray([WORLD_AXIS_LENGTH, 0.0, 0.0]), WORLD_AXIS_WIDTH, (1.0, 0.0, 0.0, 1.0))
    add_arrow(scene, mujoco, origin, np.asarray([0.0, WORLD_AXIS_LENGTH, 0.0]), WORLD_AXIS_WIDTH, (0.0, 0.8, 0.0, 1.0))
    add_arrow(scene, mujoco, origin, np.asarray([0.0, 0.0, WORLD_AXIS_LENGTH]), WORLD_AXIS_WIDTH, (0.0, 0.2, 1.0, 1.0))


def add_pose_axes(
    scene,
    mujoco,
    pos: np.ndarray,
    rot: np.ndarray,
    length: float,
    width: float,
    alpha: float,
) -> None:
    """pose의 XYZ 좌표축을 RGB arrow로 표시한다."""
    pos = np.asarray(pos, dtype=float)
    rot = np.asarray(rot, dtype=float).reshape(3, 3)
    add_arrow(scene, mujoco, pos, pos + rot[:, 0] * length, width, (1.0, 0.0, 0.0, alpha))
    add_arrow(scene, mujoco, pos, pos + rot[:, 1] * length, width, (0.0, 0.8, 0.0, alpha))
    add_arrow(scene, mujoco, pos, pos + rot[:, 2] * length, width, (0.0, 0.2, 1.0, alpha))


def draw_markers(
    scene,
    mujoco,
    data,
    origin_radius: float,
    left_origin_world: np.ndarray,
    right_origin_world: np.ndarray,
    left_ee_frame: MujocoFrameRef,
    right_ee_frame: MujocoFrameRef,
    left_target_pos: np.ndarray | None,
    left_target_rot: np.ndarray | None,
    right_target_pos: np.ndarray | None,
    right_target_rot: np.ndarray | None,
    left_target_trail: list[np.ndarray],
    right_target_trail: list[np.ndarray],
    left_ik_trail: list[np.ndarray],
    right_ik_trail: list[np.ndarray],
    target_radius: float,
) -> None:
    """고정 기준 marker와 latest target marker를 그린다."""
    scene.ngeom = 0
    add_floor_grid(scene, mujoco)
    add_world_axes(scene, mujoco, origin_radius)
    add_sphere(scene, mujoco, left_origin_world, origin_radius, (0.0, 0.45, 0.0, 1.0))
    add_sphere(scene, mujoco, right_origin_world, origin_radius, (0.0, 0.12, 0.65, 1.0))
    add_trajectory(scene, mujoco, left_target_trail, TARGET_TRAJECTORY_WIDTH, (0.1, 1.0, 0.1, 0.35))
    add_trajectory(scene, mujoco, right_target_trail, TARGET_TRAJECTORY_WIDTH, (0.1, 0.35, 1.0, 0.35))
    add_trajectory(scene, mujoco, left_ik_trail, TRAJECTORY_WIDTH, (1.0, 0.55, 0.0, 0.65))
    add_trajectory(scene, mujoco, right_ik_trail, TRAJECTORY_WIDTH, (0.75, 0.1, 1.0, 0.65))
    left_ee_pos, left_ee_rot = frame_world_pose(data, left_ee_frame)
    right_ee_pos, right_ee_rot = frame_world_pose(data, right_ee_frame)
    add_sphere(scene, mujoco, left_ee_pos, target_radius * 0.65, (1.0, 0.55, 0.0, 1.0))
    add_sphere(scene, mujoco, right_ee_pos, target_radius * 0.65, (0.75, 0.1, 1.0, 1.0))
    add_pose_axes(scene, mujoco, left_ee_pos, left_ee_rot, YOR_EE_AXIS_LENGTH, YOR_EE_AXIS_WIDTH, 0.7)
    add_pose_axes(scene, mujoco, right_ee_pos, right_ee_rot, YOR_EE_AXIS_LENGTH, YOR_EE_AXIS_WIDTH, 0.7)
    if left_target_pos is not None:
        add_sphere(scene, mujoco, left_target_pos, target_radius, (0.1, 1.0, 0.1, 1.0))
        if left_target_rot is not None:
            add_pose_axes(scene, mujoco, left_target_pos, left_target_rot, EE_AXIS_LENGTH, EE_AXIS_WIDTH, 1.0)
    if right_target_pos is not None:
        add_sphere(scene, mujoco, right_target_pos, target_radius, (0.1, 0.35, 1.0, 1.0))
        if right_target_rot is not None:
            add_pose_axes(scene, mujoco, right_target_pos, right_target_rot, EE_AXIS_LENGTH, EE_AXIS_WIDTH, 1.0)


def line_segment_points(points: list[np.ndarray]) -> np.ndarray:
    """Viser add_line_segments용 (N, 2, 3) array를 만든다."""
    if len(points) < 2:
        return np.zeros((0, 2, 3), dtype=float)
    return np.asarray([[start, end] for start, end in zip(points[:-1], points[1:])], dtype=float)


def validate_args(args: argparse.Namespace) -> int:
    """공통 CLI argument를 검증한다."""
    if args.timeout_ms <= 0:
        print("--timeout-ms must be > 0", file=sys.stderr)
        return 2
    if args.web_port <= 0:
        print("--web-port must be > 0", file=sys.stderr)
        return 2
    if args.marker_radius <= 0:
        print("--marker-radius must be > 0", file=sys.stderr)
        return 2
    if args.print_every <= 0:
        print("--print-every must be > 0", file=sys.stderr)
        return 2
    if args.replay_rate < 0:
        print("--replay-rate must be >= 0", file=sys.stderr)
        return 2
    if args.trail_length < 2:
        print("--trail-length must be >= 2", file=sys.stderr)
        return 2
    if args.ik_hz <= 0:
        print("--ik-hz must be > 0", file=sys.stderr)
        return 2
    if args.replay_trajectory is not None and not args.replay_trajectory.exists():
        print(f"--replay-trajectory not found: {args.replay_trajectory}", file=sys.stderr)
        return 2
    return 0


def _finite_or_none(value: float | None) -> float | None:
    """JSON에 안전하게 넣을 finite float만 반환한다."""
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


@dataclass
class ViewerMetricSample:
    """One viewer metric row, keyed by source/replay frame."""

    frame: int
    received: int
    seq: object
    ik_time_ms: float | None
    left_pos_error_mm: float
    right_pos_error_mm: float
    left_pose_sigma_min: float | None
    right_pose_sigma_min: float | None
    left_pos_sigma_min: float | None
    right_pos_sigma_min: float | None
    source: str

    @property
    def max_pos_error_mm(self) -> float:
        return max(self.left_pos_error_mm, self.right_pos_error_mm)

    @property
    def min_pose_sigma_min(self) -> float | None:
        values = [self.left_pose_sigma_min, self.right_pose_sigma_min]
        finite = [value for value in values if value is not None and np.isfinite(value)]
        if not finite:
            return None
        return float(min(finite))

    def as_json_dict(self) -> dict[str, object]:
        return {
            "frame": self.frame,
            "received": self.received,
            "seq": self.seq,
            "source": self.source,
            "ik_time_ms": _finite_or_none(self.ik_time_ms),
            "left_pos_error_mm": self.left_pos_error_mm,
            "right_pos_error_mm": self.right_pos_error_mm,
            "max_pos_error_mm": self.max_pos_error_mm,
            "left_pose_sigma_min": _finite_or_none(self.left_pose_sigma_min),
            "right_pose_sigma_min": _finite_or_none(self.right_pose_sigma_min),
            "min_pose_sigma_min": _finite_or_none(self.min_pose_sigma_min),
            "left_pos_sigma_min": _finite_or_none(self.left_pos_sigma_min),
            "right_pos_sigma_min": _finite_or_none(self.right_pos_sigma_min),
        }


class ViewerMetricsRecorder:
    """Collect viewer tracking/singularity metrics and stream them to JSONL."""

    def __init__(self, solver, source_label: str) -> None:
        self.solver = solver
        self.source_label = source_label
        LOG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = LOG_OUTPUT_DIR / f"teleop_mujoco_metrics_{stamp}.jsonl"
        self._file = self.path.open("w", encoding="utf-8")
        self.samples_by_frame: dict[int, ViewerMetricSample] = {}
        print(f"Viewer metrics log: {self.path}", flush=True)

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def record(
        self,
        *,
        frame: int,
        received: int,
        meta: dict,
        left_target_pos: np.ndarray,
        right_target_pos: np.ndarray,
        left_ik_pos: np.ndarray,
        right_ik_pos: np.ndarray,
        left_q: np.ndarray,
        right_q: np.ndarray,
        ik_time_ms: float | None,
    ) -> ViewerMetricSample:
        singularity: dict[str, dict[str, float]] = {}
        try:
            singularity = singularity_metrics_for_sample(self.solver, left_q, right_q)
        except Exception as exc:
            print(f"[{received}] singularity metric skipped: {exc}", file=sys.stderr)

        left_s = singularity.get("left", {})
        right_s = singularity.get("right", {})
        sample = ViewerMetricSample(
            frame=int(frame),
            received=int(received),
            seq=meta.get("seq"),
            source=self.source_label,
            ik_time_ms=_finite_or_none(ik_time_ms),
            left_pos_error_mm=float(np.linalg.norm(np.asarray(left_ik_pos) - np.asarray(left_target_pos)) * 1000.0),
            right_pos_error_mm=float(np.linalg.norm(np.asarray(right_ik_pos) - np.asarray(right_target_pos)) * 1000.0),
            left_pose_sigma_min=_finite_or_none(left_s.get("pose_sigma_min")),
            right_pose_sigma_min=_finite_or_none(right_s.get("pose_sigma_min")),
            left_pos_sigma_min=_finite_or_none(left_s.get("pos_sigma_min")),
            right_pos_sigma_min=_finite_or_none(right_s.get("pos_sigma_min")),
        )
        self.samples_by_frame[sample.frame] = sample
        self._file.write(json.dumps(sample.as_json_dict(), ensure_ascii=False) + "\n")
        self._file.flush()
        return sample

    def sorted_samples(self) -> list[ViewerMetricSample]:
        return [self.samples_by_frame[key] for key in sorted(self.samples_by_frame)]


def _decimated_points(x: np.ndarray, y: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep an SVG chart small while preserving the whole frame range."""
    if x.size <= max_points:
        return x, y
    idx = np.linspace(0, x.size - 1, max_points).round().astype(int)
    return x[idx], y[idx]


def _svg_polyline(frames: np.ndarray, values: np.ndarray, color: str, x_min: float, x_max: float, y_min: float, y_max: float) -> str:
    """Build one SVG polyline for finite data."""
    finite = np.isfinite(frames) & np.isfinite(values)
    if not np.any(finite):
        return ""
    x, y = _decimated_points(frames[finite], values[finite], METRICS_SVG_MAX_POINTS)
    width = METRICS_SVG_WIDTH - 58
    height = METRICS_SVG_HEIGHT - 38
    left = 42.0
    top = 10.0
    x_span = max(float(x_max - x_min), 1e-9)
    y_span = max(float(y_max - y_min), 1e-9)
    px = left + (x - x_min) / x_span * width
    py = top + (1.0 - (y - y_min) / y_span) * height
    points = " ".join(f"{float(a):.1f},{float(b):.1f}" for a, b in zip(px, py))
    return f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2' />"


def _metric_svg(
    samples: list[ViewerMetricSample],
    current_frame: int | None,
    title: str,
    series: tuple[tuple[str, str, list[float | None]], ...],
    unit: str,
) -> str:
    """Render a compact SVG chart for the Viser HTML panel."""
    if not samples:
        return f"<div style='margin-top:8px'><b>{title}</b><br/>waiting for samples</div>"
    frames = np.asarray([sample.frame for sample in samples], dtype=float)
    x_min = float(np.min(frames))
    x_max = float(np.max(frames))
    all_values: list[float] = []
    for _, _, values in series:
        all_values.extend(float(value) for value in values if value is not None and np.isfinite(value))
    if not all_values:
        return f"<div style='margin-top:8px'><b>{title}</b><br/>no finite values</div>"
    y_min = min(0.0, float(np.min(all_values)))
    y_max = float(np.max(all_values))
    if abs(y_max - y_min) < 1e-9:
        y_max = y_min + 1.0

    chart = [
        f"<div style='margin-top:8px'><b>{title}</b>",
        f"<svg width='{METRICS_SVG_WIDTH}' height='{METRICS_SVG_HEIGHT}' viewBox='0 0 {METRICS_SVG_WIDTH} {METRICS_SVG_HEIGHT}'>",
        "<rect x='0' y='0' width='100%' height='100%' fill='#fff' stroke='#ddd'/>",
        "<line x1='42' y1='112' x2='504' y2='112' stroke='#888' stroke-width='1'/>",
        "<line x1='42' y1='10' x2='42' y2='112' stroke='#888' stroke-width='1'/>",
        f"<text x='44' y='128' font-size='10' fill='#555'>frame {int(x_min)} - {int(x_max)}</text>",
        f"<text x='44' y='22' font-size='10' fill='#555'>{y_max:.3g}{unit}</text>",
        f"<text x='44' y='108' font-size='10' fill='#555'>{y_min:.3g}{unit}</text>",
    ]
    for _label, color, values in series:
        chart.append(_svg_polyline(frames, np.asarray(values, dtype=float), color, x_min, x_max, y_min, y_max))

    if current_frame is not None and x_min <= current_frame <= x_max:
        width = METRICS_SVG_WIDTH - 58
        current_x = 42.0 + (float(current_frame) - x_min) / max(x_max - x_min, 1e-9) * width
        chart.append(f"<line x1='{current_x:.1f}' y1='10' x2='{current_x:.1f}' y2='112' stroke='#222' stroke-width='1.5' stroke-dasharray='4 3'/>")
    chart.append("</svg><div style='font-size:11px;color:#555'>")
    chart.extend(f"<span style='color:{color};margin-right:12px'>{label}</span>" for label, color, _values in series)
    chart.append("</div></div>")
    return "".join(chart)


def metrics_html(samples: list[ViewerMetricSample], current_frame: int | None, latest: ViewerMetricSample | None) -> str:
    """Build the Viser metrics panel HTML."""
    if latest is None:
        summary = "waiting for metrics"
    else:
        sigma = latest.min_pose_sigma_min
        summary = (
            f"frame={latest.frame} seq={latest.seq} "
            f"err(L/R/max)=({latest.left_pos_error_mm:.1f}/"
            f"{latest.right_pos_error_mm:.1f}/{latest.max_pos_error_mm:.1f})mm "
            f"min_sigma={'n/a' if sigma is None else f'{sigma:.5f}'}"
        )
    error_svg = _metric_svg(
        samples,
        current_frame,
        "Target EE vs IK-result FK EE position error",
        (
            ("left err", "#10b981", [sample.left_pos_error_mm for sample in samples]),
            ("right err", "#2563eb", [sample.right_pos_error_mm for sample in samples]),
            ("max err", "#111827", [sample.max_pos_error_mm for sample in samples]),
        ),
        "mm",
    )
    singularity_svg = _metric_svg(
        samples,
        current_frame,
        "EE pose Jacobian min singular value",
        (
            ("left sigma", "#10b981", [sample.left_pose_sigma_min for sample in samples]),
            ("right sigma", "#2563eb", [sample.right_pose_sigma_min for sample in samples]),
            ("min sigma", "#f97316", [sample.min_pose_sigma_min for sample in samples]),
        ),
        "",
    )
    return (
        "<div style='font-family:system-ui, sans-serif; line-height:1.35'>"
        f"<b>metrics</b>: {summary}<br/>"
        f"{error_svg}{singularity_svg}"
        "</div>"
    )


class WebPoseViewer:
    """mjviser/Viser web viewer용 ZMQ/replay IK controller."""

    def __init__(self, args: argparse.Namespace, mujoco, viser, server, model, data) -> None:
        self.args = args
        self.mujoco = mujoco
        self.viser = viser
        self.server = server
        self.model = model
        self.data = data
        self.solver = make_ik_solver(args.ik_backend, args.urdf)
        self.left_seed = np.asarray(ARMS["left"].home, dtype=float)
        self.right_seed = np.asarray(ARMS["right"].home, dtype=float)
        apply_bimanual_qpos(model, data, mujoco, self.left_seed, self.right_seed)

        self.left_base_frame = base_frame(model, mujoco, args.urdf, "left_base_link", "left_link1", "left_joint1")
        self.right_base_frame = base_frame(model, mujoco, args.urdf, "right_base_link", "right_link1", "right_joint1")
        self.left_ee_frame = frame_ref(model, mujoco, args.urdf, "left_tcp", "left_link6")
        self.right_ee_frame = frame_ref(model, mujoco, args.urdf, "right_tcp", "right_link6")
        self.left_origin_world = world_pos_from_base(data, self.left_base_frame, np.zeros(3))
        self.right_origin_world = world_pos_from_base(data, self.right_base_frame, np.zeros(3))

        self.socket = None
        self.zmq = None
        self.replay_records = None
        if args.replay_trajectory is None:
            import zmq

            self.zmq = zmq
            endpoint = f"tcp://{args.host}:{args.port}"
            context = zmq.Context.instance()
            self.socket = context.socket(zmq.SUB)
            self.socket.setsockopt(zmq.RCVHWM, 1)
            self.socket.setsockopt(zmq.RCVTIMEO, 1)
            self.socket.setsockopt_string(zmq.SUBSCRIBE, "")
            self.socket.connect(endpoint)
            print(f"Connected SUB to {endpoint}", flush=True)
        else:
            self.replay_records = load_replay_records(args.replay_trajectory)
            print(f"Replaying {len(self.replay_records)} frames from {args.replay_trajectory}", flush=True)

        self.received = 0
        self.replay_index = 0
        self.replay_started_at = time.monotonic()
        self.replay_done = False
        self.left_target_pos = None
        self.left_target_rot = None
        self.right_target_pos = None
        self.right_target_rot = None
        self.left_target_trail: list[np.ndarray] = []
        self.right_target_trail: list[np.ndarray] = []
        self.left_ik_trail: list[np.ndarray] = []
        self.right_ik_trail: list[np.ndarray] = []
        self._last_info: dict | None = None
        self._last_ik_ms: float | None = None
        self._teleop_frame = None
        self._process_period_s = 1.0 / float(args.ik_hz)
        self._last_process_at = 0.0
        self.current_frame: int | None = None
        self.replay_playing = True
        self._updating_frame_slider = False
        self._replay_play_checkbox = None
        self._frame_slider = None
        self._latest_metric: ViewerMetricSample | None = None
        source_label = "zmq" if self.replay_records is None else f"replay:{args.replay_trajectory}"
        self.metrics = ViewerMetricsRecorder(self.solver, source_label)

        if self.replay_records is not None:
            self.left_target_trail, self.right_target_trail = replay_target_trails(
                self.replay_records,
                data,
                self.left_base_frame,
                self.right_base_frame,
            )

        self._overlay_handles: list[object] = []
        self._setup_static_web_scene()
        self._setup_status_gui()

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close(0)
        self.metrics.close()

    def _setup_static_web_scene(self) -> None:
        scene = self.server.scene
        self._teleop_frame = scene.add_frame("/teleop", show_axes=False)
        scene.add_grid(
            "/teleop/floor",
            width=2.8,
            height=2.8,
            cell_size=0.2,
            section_size=1.0,
            plane="xy",
            plane_color=(230, 235, 240),
            plane_opacity=0.25,
            cell_color=(120, 130, 140),
            section_color=(80, 90, 100),
        )
        scene.add_frame("/teleop/world", axes_length=0.25, axes_radius=0.01, origin_radius=0.015)
        scene.add_icosphere(
            "/teleop/left_base",
            radius=self.args.marker_radius * 0.5,
            color=(0, 115, 0),
            position=self.left_origin_world,
        )
        scene.add_icosphere(
            "/teleop/right_base",
            radius=self.args.marker_radius * 0.5,
            color=(0, 31, 166),
            position=self.right_origin_world,
        )

    def _setup_status_gui(self) -> None:
        with self.server.gui.add_folder("Teleop IK"):
            self._status = self.server.gui.add_html("")
            self._clear_btn = self.server.gui.add_button("Clear IK Trail")
            self._metrics_panel = self.server.gui.add_html("")

            @self._clear_btn.on_click
            def _(_) -> None:
                self.left_ik_trail.clear()
                self.right_ik_trail.clear()
                if self.replay_records is None:
                    self.left_target_trail.clear()
                    self.right_target_trail.clear()

        if self.replay_records is not None:
            with self.server.gui.add_folder("Replay Frame"):
                self._replay_play_checkbox = self.server.gui.add_checkbox("Play", initial_value=True)
                self._frame_slider = self.server.gui.add_slider(
                    "Frame",
                    min=0,
                    max=max(len(self.replay_records) - 1, 0),
                    step=1,
                    initial_value=0,
                )
                self._prev_btn = self.server.gui.add_button("Prev Frame")
                self._next_btn = self.server.gui.add_button("Next Frame")

                @self._replay_play_checkbox.on_update
                def _(_) -> None:
                    self.replay_playing = bool(self._replay_play_checkbox.value)
                    if self.replay_playing:
                        self.replay_done = False
                        self._reset_replay_clock()

                @self._frame_slider.on_update
                def _(_) -> None:
                    if self._updating_frame_slider:
                        return
                    self._pause_replay()
                    self._seek_replay_frame(int(self._frame_slider.value))

                @self._prev_btn.on_click
                def _(_) -> None:
                    self._pause_replay()
                    base = 0 if self.current_frame is None else self.current_frame
                    self._seek_replay_frame(base - 1)

                @self._next_btn.on_click
                def _(_) -> None:
                    self._pause_replay()
                    base = -1 if self.current_frame is None else self.current_frame
                    self._seek_replay_frame(base + 1)

    def _trim_live_trails(self) -> None:
        trails = (self.left_ik_trail, self.right_ik_trail)
        if self.replay_records is None:
            trails = (self.left_target_trail, self.right_target_trail, self.left_ik_trail, self.right_ik_trail)
        for trail in trails:
            if len(trail) > self.args.trail_length:
                del trail[: len(trail) - self.args.trail_length]

    def _pause_replay(self) -> None:
        self.replay_playing = False
        if self._replay_play_checkbox is not None:
            self._replay_play_checkbox.value = False

    def _reset_replay_clock(self) -> None:
        if self.replay_records is None:
            return
        anchor_index = min(max(self.replay_index, 0), len(self.replay_records) - 1)
        replay_t = float(self.replay_records[anchor_index].get("t", 0.0))
        replay_rate = max(float(self.args.replay_rate), 1e-9)
        self.replay_started_at = time.monotonic() - replay_t / replay_rate

    def _sync_frame_slider(self) -> None:
        if self._frame_slider is None or self.current_frame is None:
            return
        self._updating_frame_slider = True
        try:
            self._frame_slider.value = int(self.current_frame)
        finally:
            self._updating_frame_slider = False

    def _seek_replay_frame(self, frame_index: int) -> None:
        if self.replay_records is None or not self.replay_records:
            return
        frame_index = int(np.clip(frame_index, 0, len(self.replay_records) - 1))
        record = self.replay_records[frame_index]
        meta = record.get("meta")
        if not isinstance(meta, dict):
            return
        self.replay_index = frame_index + 1
        self.replay_done = False
        self._apply_meta(meta, frame_index=frame_index)
        self._sync_frame_slider()

    def _next_meta(self) -> tuple[dict, int] | None:
        if self.replay_records is None:
            try:
                parts = self.socket.recv_multipart(flags=self.zmq.NOBLOCK)
            except self.zmq.Again:
                return None
            while True:
                try:
                    parts = self.socket.recv_multipart(flags=self.zmq.NOBLOCK)
                except self.zmq.Again:
                    break
            if not parts:
                return None
            try:
                return json.loads(parts[0].decode("utf-8")), self.received + 1
            except json.JSONDecodeError as exc:
                print(f"[{self.received + 1}] invalid JSON: {exc}; json_bytes={parts[0][:120]!r}", file=sys.stderr)
                return None

        if not self.replay_playing:
            return None
        if self.replay_done:
            return None
        if self.replay_index >= len(self.replay_records):
            self.replay_done = True
            print(f"[replay] completed {len(self.replay_records)} frames; keeping web viewer open")
            return None
        replay_record, self.replay_index, replay_dropped = select_realtime_replay_record(
            self.replay_records,
            self.replay_index,
            self.replay_started_at,
            self.args.replay_rate,
        )
        if replay_dropped:
            print(f"[replay] dropped {replay_dropped} stale frames to keep realtime")
        meta = replay_record.get("meta")
        if not isinstance(meta, dict):
            return None
        return meta, self.replay_index - 1

    def _apply_meta(self, meta: dict, *, frame_index: int) -> None:
        self.received += 1
        self.current_frame = int(frame_index)
        target_world = target_world_poses_from_meta(meta, self.data, self.left_base_frame, self.right_base_frame)
        if target_world[0] is None or target_world[1] is None:
            if self.received == 1 or self.received % self.args.print_every == 0:
                print(f"[{self.received}] waiting for left/right target pos+quat; ee_frame={ee_frame_from_meta(meta)!r}")
            return

        self.left_target_pos, self.left_target_rot = target_world[0]
        self.right_target_pos, self.right_target_rot = target_world[1]
        try:
            ik_started_at = time.perf_counter()
            left_q, right_q, info = solve_pose_frame(
                self.solver,
                meta,
                self.left_seed,
                self.right_seed,
                DEFAULT_QUAT_ORDER,
            )
            self._last_ik_ms = (time.perf_counter() - ik_started_at) * 1000.0
            self._last_info = info
        except (ValueError, RuntimeError) as exc:
            print(f"[{self.received}] IK skipped: {exc}", file=sys.stderr)
            return

        self.left_seed = np.asarray(left_q, dtype=float)
        self.right_seed = np.asarray(right_q, dtype=float)
        apply_bimanual_qpos(self.model, self.data, self.mujoco, self.left_seed, self.right_seed)
        left_ik_pos, _left_ik_rot = frame_world_pose(self.data, self.left_ee_frame)
        right_ik_pos, _right_ik_rot = frame_world_pose(self.data, self.right_ee_frame)

        if self.replay_records is None:
            self.left_target_trail.append(np.asarray(self.left_target_pos, dtype=float).copy())
            self.right_target_trail.append(np.asarray(self.right_target_pos, dtype=float).copy())
        self.left_ik_trail.append(np.asarray(left_ik_pos, dtype=float).copy())
        self.right_ik_trail.append(np.asarray(right_ik_pos, dtype=float).copy())
        self._trim_live_trails()
        self._latest_metric = self.metrics.record(
            frame=frame_index,
            received=self.received,
            meta=meta,
            left_target_pos=self.left_target_pos,
            right_target_pos=self.right_target_pos,
            left_ik_pos=left_ik_pos,
            right_ik_pos=right_ik_pos,
            left_q=self.left_seed,
            right_q=self.right_seed,
            ik_time_ms=self._last_ik_ms,
        )
        self._sync_frame_slider()

        if self.received == 1 or self.received % self.args.print_every == 0:
            left_err = float(np.linalg.norm(left_ik_pos - self.left_target_pos))
            right_err = float(np.linalg.norm(right_ik_pos - self.right_target_pos))
            left_info = self._last_info.get("left_info", {})
            right_info = self._last_info.get("right_info", {})
            print(
                f"[{self.received}] seq={meta.get('seq')} ee_frame={ee_frame_from_meta(meta)} "
                f"ik_time={self._last_ik_ms:.2f}ms "
                f"err_mm(L/R)=({left_err * 1000.0:.1f}, {right_err * 1000.0:.1f}) "
                f"success(L/R)=({left_info.get('success')}, {right_info.get('success')})"
            )

    def step(self, model, data) -> None:
        now = time.monotonic()
        if now - self._last_process_at < self._process_period_s:
            return
        self._last_process_at = now

        next_frame = self._next_meta()
        if next_frame is None:
            return
        meta, frame_index = next_frame
        self._apply_meta(meta, frame_index=frame_index)

    def render(self, scene) -> None:
        scene.update_from_mjdata(self.data)
        if self._teleop_frame is not None:
            self._teleop_frame.position = np.asarray(getattr(scene, "_scene_offset", np.zeros(3)), dtype=float)
        self._update_web_overlay()

    def _remove_overlay_handles(self) -> None:
        for handle in self._overlay_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._overlay_handles.clear()

    def _add_line(self, name: str, points: list[np.ndarray], color: tuple[int, int, int], width: float) -> None:
        segments = line_segment_points(points)
        if segments.size == 0:
            return
        self._overlay_handles.append(
            self.server.scene.add_line_segments(name, segments, color, line_width=width)
        )

    def _add_target(self, name: str, pos: np.ndarray | None, rot: np.ndarray | None, color: tuple[int, int, int]) -> None:
        if pos is None:
            return
        self._overlay_handles.append(
            self.server.scene.add_icosphere(
                f"{name}_sphere",
                radius=self.args.marker_radius,
                color=color,
                position=pos,
                opacity=0.9,
            )
        )
        if rot is not None:
            self._overlay_handles.append(
                self.server.scene.add_frame(
                    f"{name}_frame",
                    axes_length=EE_AXIS_LENGTH,
                    axes_radius=EE_AXIS_WIDTH,
                    origin_radius=None,
                    position=pos,
                    wxyz=quat_wxyz_from_rot(rot),
                )
            )

    def _update_status(self) -> None:
        left_err = right_err = None
        if self.left_target_pos is not None and self.left_ik_trail:
            left_err = float(np.linalg.norm(self.left_ik_trail[-1] - self.left_target_pos)) * 1000.0
        if self.right_target_pos is not None and self.right_ik_trail:
            right_err = float(np.linalg.norm(self.right_ik_trail[-1] - self.right_target_pos)) * 1000.0
        self._status.content = (
            f"<div style='line-height:1.35'>"
            f"<b>frames</b>: {self.received}<br/>"
            f"<b>current frame</b>: {'n/a' if self.current_frame is None else self.current_frame}<br/>"
            f"<b>IK</b>: {'n/a' if self._last_ik_ms is None else f'{self._last_ik_ms:.2f} ms'}<br/>"
            f"<b>err L/R</b>: "
            f"{'n/a' if left_err is None else f'{left_err:.1f} mm'} / "
            f"{'n/a' if right_err is None else f'{right_err:.1f} mm'}"
            f"</div>"
        )
        self._metrics_panel.content = metrics_html(
            self.metrics.sorted_samples(),
            self.current_frame,
            self._latest_metric,
        )

    def _update_web_overlay(self) -> None:
        self._remove_overlay_handles()
        self._add_line("/teleop/target_left_line", self.left_target_trail, (26, 255, 26), 2.0)
        self._add_line("/teleop/target_right_line", self.right_target_trail, (26, 90, 255), 2.0)
        self._add_line("/teleop/ik_left_line", self.left_ik_trail, (255, 140, 0), 3.0)
        self._add_line("/teleop/ik_right_line", self.right_ik_trail, (191, 26, 255), 3.0)
        self._add_target("/teleop/left_target", self.left_target_pos, self.left_target_rot, (26, 255, 26))
        self._add_target("/teleop/right_target", self.right_target_pos, self.right_target_rot, (26, 90, 255))
        self._update_status()


def run_web_viewer(args: argparse.Namespace) -> int:
    """공식 mjviser/Viser 기반 web viewer를 실행한다."""
    try:
        import mujoco
        import viser
        from mjviser import Viewer
    except ImportError as exc:
        print(f"web viewer import failed: {exc}", file=sys.stderr)
        return 1

    model = mujoco.MjModel.from_xml_path(str(args.urdf))
    data = mujoco.MjData(model)
    server = viser.ViserServer(port=args.web_port)
    controller = WebPoseViewer(args, mujoco, viser, server, model, data)

    print(f"Loaded URDF: {args.urdf}", flush=True)
    print(f"IK backend: {args.ik_backend}", flush=True)
    print(f"Open browser URL printed by Viser above. Web port={args.web_port}", flush=True)
    print("Target EE: left=green, right=blue. IK/MuJoCo EE trajectory: left=orange, right=purple.", flush=True)
    try:
        Viewer(
            model,
            data,
            step_fn=controller.step,
            render_fn=controller.render,
            server=server,
        ).run()
    finally:
        controller.close()
    return 0


def run_native_viewer(args: argparse.Namespace) -> int:
    """ZMQ/replay pose를 IK로 풀고 native MuJoCo viewer에 적용/표시한다."""

    zmq = None
    replay_records = None
    if args.replay_trajectory is None:
        try:
            import zmq
        except ImportError:
            print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
            return 1
    else:
        replay_records = load_replay_records(args.replay_trajectory)

    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("mujoco is not installed. Install it with: python -m pip install mujoco", file=sys.stderr)
        return 1

    model = mujoco.MjModel.from_xml_path(str(args.urdf))
    data = mujoco.MjData(model)
    solver = make_ik_solver(args.ik_backend, args.urdf)
    left_seed = np.asarray(ARMS["left"].home, dtype=float)
    right_seed = np.asarray(ARMS["right"].home, dtype=float)
    apply_bimanual_qpos(model, data, mujoco, left_seed, right_seed)
    left_base_frame = base_frame(model, mujoco, args.urdf, "left_base_link", "left_link1", "left_joint1")
    right_base_frame = base_frame(model, mujoco, args.urdf, "right_base_link", "right_link1", "right_joint1")
    left_ee_frame = frame_ref(model, mujoco, args.urdf, "left_tcp", "left_link6")
    right_ee_frame = frame_ref(model, mujoco, args.urdf, "right_tcp", "right_link6")
    left_origin_world = world_pos_from_base(data, left_base_frame, np.zeros(3))
    right_origin_world = world_pos_from_base(data, right_base_frame, np.zeros(3))
    origin_radius = args.marker_radius * 0.5
    static_target_line = replay_records is not None

    socket = None
    if replay_records is None:
        endpoint = f"tcp://{args.host}:{args.port}"
        context = zmq.Context.instance()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.RCVHWM, 1)
        socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.connect(endpoint)
    else:
        endpoint = f"replay:{args.replay_trajectory}"

    print(f"Loaded URDF: {args.urdf}")
    print(f"IK backend: {args.ik_backend}")
    if replay_records is None:
        print(f"Connected SUB to {endpoint}")
    else:
        print(f"Replaying {len(replay_records)} frames from {args.replay_trajectory}")
    print("Target EE: left=green, right=blue. IK/MuJoCo EE: left=orange, right=purple.")
    print("Trajectory line: target=green/blue, IK EE=orange/purple.")
    print("Origin: world=white, left base=dark green, right base=dark blue.")
    print("World axes: +X=red, +Y=green, +Z=blue.")
    print("Target pose is converted to MuJoCo world using meta ee_frame before drawing.")
    if static_target_line:
        print("Replay target trajectory line: precomputed with all replay points.")
    else:
        print("Live target trajectory line: accumulated from received frames.")
    print(f"Initial IK seed from config.py home: left={np.round(left_seed, 4).tolist()} right={np.round(right_seed, 4).tolist()}")

    received = 0
    replay_index = 0
    replay_started_at = time.monotonic()
    replay_done = False
    left_target_pos = None
    left_target_rot = None
    right_target_pos = None
    right_target_rot = None
    process_period_s = 1.0 / float(args.ik_hz)
    last_process_at = 0.0
    if replay_records is not None:
        left_target_trail, right_target_trail = replay_target_trails(
            replay_records,
            data,
            left_base_frame,
            right_base_frame,
        )
    else:
        left_target_trail = []
        right_target_trail = []
    left_ik_trail: list[np.ndarray] = []
    right_ik_trail: list[np.ndarray] = []

    def trim_trails() -> None:
        live_trails = (left_ik_trail, right_ik_trail) if static_target_line else (
            left_target_trail,
            right_target_trail,
            left_ik_trail,
            right_ik_trail,
        )
        for trail in live_trails:
            if len(trail) > args.trail_length:
                del trail[: len(trail) - args.trail_length]

    def draw_current(viewer) -> None:
        with viewer.lock():
            draw_markers(
                viewer.user_scn,
                mujoco,
                data,
                origin_radius,
                left_origin_world,
                right_origin_world,
                left_ee_frame,
                right_ee_frame,
                left_target_pos,
                left_target_rot,
                right_target_pos,
                right_target_rot,
                left_target_trail,
                right_target_trail,
                left_ik_trail,
                right_ik_trail,
                args.marker_radius,
            )
        viewer.sync()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            if replay_records is not None:
                now_monotonic = time.monotonic()
                if now_monotonic - last_process_at < process_period_s:
                    draw_current(viewer)
                    time.sleep(0.001)
                    continue
                last_process_at = now_monotonic

            if replay_records is None:
                try:
                    parts = socket.recv_multipart()
                except zmq.Again:
                    draw_current(viewer)
                    continue
                while True:
                    try:
                        parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                if not parts:
                    continue
                try:
                    meta = json.loads(parts[0].decode("utf-8"))
                except json.JSONDecodeError as exc:
                    print(f"[{received + 1}] invalid JSON: {exc}; json_bytes={parts[0][:120]!r}", file=sys.stderr)
                    continue
            else:
                if replay_done:
                    draw_current(viewer)
                    time.sleep(0.01)
                    continue
                if replay_index >= len(replay_records):
                    replay_done = True
                    print(f"[replay] completed {len(replay_records)} frames; keeping viewer open")
                    continue
                replay_record, replay_index, replay_dropped = select_realtime_replay_record(
                    replay_records,
                    replay_index,
                    replay_started_at,
                    args.replay_rate,
                )
                if replay_dropped:
                    print(f"[replay] dropped {replay_dropped} stale frames to keep realtime")
                meta = replay_record["meta"]

            received += 1
            now = time.time()
            target_world = target_world_poses_from_meta(meta, data, left_base_frame, right_base_frame)
            if target_world[0] is None or target_world[1] is None:
                if received == 1 or received % args.print_every == 0:
                    print(f"[{received}] waiting for left/right target pos+quat; ee_frame={ee_frame_from_meta(meta)!r}")
                continue
            left_target_pos, left_target_rot = target_world[0]
            right_target_pos, right_target_rot = target_world[1]

            try:
                ik_started_at = time.perf_counter()
                left_q, right_q, info = solve_pose_frame(
                    solver,
                    meta,
                    left_seed,
                    right_seed,
                    DEFAULT_QUAT_ORDER,
                )
                ik_elapsed_ms = (time.perf_counter() - ik_started_at) * 1000.0
            except (ValueError, RuntimeError) as exc:
                print(f"[{received}] IK skipped: {exc}", file=sys.stderr)
                draw_current(viewer)
                continue

            left_seed = np.asarray(left_q, dtype=float)
            right_seed = np.asarray(right_q, dtype=float)
            apply_bimanual_qpos(model, data, mujoco, left_seed, right_seed)
            left_ik_pos, _left_ik_rot = frame_world_pose(data, left_ee_frame)
            right_ik_pos, _right_ik_rot = frame_world_pose(data, right_ee_frame)

            if not static_target_line:
                left_target_trail.append(np.asarray(left_target_pos, dtype=float).copy())
                right_target_trail.append(np.asarray(right_target_pos, dtype=float).copy())
            left_ik_trail.append(np.asarray(left_ik_pos, dtype=float).copy())
            right_ik_trail.append(np.asarray(right_ik_pos, dtype=float).copy())
            trim_trails()
            draw_current(viewer)

            if received == 1 or received % args.print_every == 0:
                left_err = float(np.linalg.norm(left_ik_pos - left_target_pos))
                right_err = float(np.linalg.norm(right_ik_pos - right_target_pos))
                left_info = info.get("left_info", {})
                right_info = info.get("right_info", {})
                print(
                    f"[{received}] seq={meta.get('seq')} ee_frame={ee_frame_from_meta(meta)} host_time={now:.6f} "
                    f"ik_time={ik_elapsed_ms:.2f}ms "
                    f"err_mm(L/R)=({left_err * 1000.0:.1f}, {right_err * 1000.0:.1f}) "
                    f"success(L/R)=({left_info.get('success')}, {right_info.get('success')}) "
                    f"left_target={None if left_target_pos is None else np.round(left_target_pos, 4).tolist()} "
                    f"right_target={None if right_target_pos is None else np.round(right_target_pos, 4).tolist()}"
                )

    if socket is not None:
        socket.close(0)
    return 0


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    arg_error = validate_args(args)
    if arg_error:
        return arg_error
    if args.viewer == "web":
        return run_web_viewer(args)
    return run_native_viewer(args)


if __name__ == "__main__":
    raise SystemExit(main())
