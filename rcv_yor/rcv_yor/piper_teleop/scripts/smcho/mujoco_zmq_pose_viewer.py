#!/usr/bin/env python3
"""MuJoCo에서 YOR URDF와 ZMQ left/right target position을 같이 본다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
DEFAULT_RECEIVE_TIMEOUT_MS = 5000
DEFAULT_URDF_PATH = Path(__file__).resolve().parents[4] / "assets" / "rcv_yor" / "rcv_yor_no_gripper.urdf"
WORLD_AXIS_LENGTH = 0.25
WORLD_AXIS_WIDTH = 0.01
EE_AXIS_LENGTH = 0.12
EE_AXIS_WIDTH = 0.008
YOR_EE_AXIS_LENGTH = 0.09
YOR_EE_AXIS_WIDTH = 0.006


def parse_args() -> argparse.Namespace:
    """CLI argument를 읽는다."""
    parser = argparse.ArgumentParser(
        description=(
            "RealTrajectorySend ZMQ의 left/right pos를 각 arm base 기준 좌표로 보고, "
            "MuJoCo에 띄운 URDF root/world 위치에 marker로 표시한다."
        )
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_RECEIVE_TIMEOUT_MS)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_PATH)
    parser.add_argument("--marker-radius", type=float, default=0.04)
    parser.add_argument("--print-every", type=int, default=30)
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


def body_id(model, mujoco, body_name: str, fallback_body_name: str | None = None) -> int:
    """MuJoCo body id를 찾고, fixed body가 합쳐졌으면 fallback body를 쓴다."""
    found = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if found >= 0:
        return found
    if fallback_body_name is None:
        raise RuntimeError(f"MuJoCo body {body_name!r} not found")
    fallback = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fallback_body_name)
    if fallback < 0:
        raise RuntimeError(f"MuJoCo body {body_name!r} and fallback {fallback_body_name!r} not found")
    return fallback


def world_pos_from_base(data, frame, pos_base: np.ndarray) -> np.ndarray:
    """base body 기준 position을 MuJoCo world 기준 position으로 바꾼다."""
    body_id, base_to_body_pos, base_to_body_rot = frame
    base_pos = np.asarray(data.xpos[body_id], dtype=float)
    base_rot = np.asarray(data.xmat[body_id], dtype=float).reshape(3, 3)
    if base_to_body_pos is not None and base_to_body_rot is not None:
        base_rot = base_rot @ base_to_body_rot.T
        base_pos = base_pos - base_rot @ base_to_body_pos
    return base_pos + base_rot @ pos_base


def body_world_pose(data, body_id_value: int) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo body의 world position/rotation을 반환한다."""
    return (
        np.asarray(data.xpos[body_id_value], dtype=float),
        np.asarray(data.xmat[body_id_value], dtype=float).reshape(3, 3),
    )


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
    left_ee_body_id: int,
    right_ee_body_id: int,
    left_target_pos: np.ndarray | None,
    left_target_rot: np.ndarray | None,
    right_target_pos: np.ndarray | None,
    right_target_rot: np.ndarray | None,
    target_radius: float,
) -> None:
    """고정 기준 marker와 latest target marker를 그린다."""
    scene.ngeom = 0
    add_world_axes(scene, mujoco, origin_radius)
    add_sphere(scene, mujoco, left_origin_world, origin_radius, (0.0, 0.45, 0.0, 1.0))
    add_sphere(scene, mujoco, right_origin_world, origin_radius, (0.0, 0.12, 0.65, 1.0))
    left_ee_pos, left_ee_rot = body_world_pose(data, left_ee_body_id)
    right_ee_pos, right_ee_rot = body_world_pose(data, right_ee_body_id)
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


def main() -> int:
    """ZMQ pose를 받아 MuJoCo viewer에 marker로 표시한다."""
    args = parse_args()
    if args.timeout_ms <= 0:
        print("--timeout-ms must be > 0", file=sys.stderr)
        return 2
    if args.marker_radius <= 0:
        print("--marker-radius must be > 0", file=sys.stderr)
        return 2
    if args.print_every <= 0:
        print("--print-every must be > 0", file=sys.stderr)
        return 2

    try:
        import zmq
    except ImportError:
        print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
        return 1
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("mujoco is not installed. Install it with: python -m pip install mujoco", file=sys.stderr)
        return 1

    model = mujoco.MjModel.from_xml_path(str(args.urdf))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    left_base_frame = base_frame(model, mujoco, args.urdf, "left_base_link", "left_link1", "left_joint1")
    right_base_frame = base_frame(model, mujoco, args.urdf, "right_base_link", "right_link1", "right_joint1")
    left_ee_body_id = body_id(model, mujoco, "left_tcp", "left_link6")
    right_ee_body_id = body_id(model, mujoco, "right_tcp", "right_link6")
    left_origin_world = world_pos_from_base(data, left_base_frame, np.zeros(3))
    right_origin_world = world_pos_from_base(data, right_base_frame, np.zeros(3))
    origin_radius = args.marker_radius * 0.5

    endpoint = f"tcp://{args.host}:{args.port}"
    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 4)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect(endpoint)

    print(f"Loaded URDF: {args.urdf}")
    print(f"Connected SUB to {endpoint}")
    print("Target EE: left=green, right=blue. YOR EE: left=orange, right=purple.")
    print("Origin: world=white, left base=dark green, right base=dark blue.")
    print("World axes: +X=red, +Y=green, +Z=blue.")
    print("Incoming target EE pos/quat is displayed directly in MuJoCo world frame.")

    received = 0
    left_target_pos = None
    left_target_rot = None
    right_target_pos = None
    right_target_rot = None
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            try:
                parts = socket.recv_multipart()
            except zmq.Again:
                with viewer.lock():
                    draw_markers(
                        viewer.user_scn,
                        mujoco,
                        data,
                        origin_radius,
                        left_origin_world,
                        right_origin_world,
                        left_ee_body_id,
                        right_ee_body_id,
                        left_target_pos,
                        left_target_rot,
                        right_target_pos,
                        right_target_rot,
                        args.marker_radius,
                    )
                viewer.sync()
                continue

            received += 1
            now = time.time()
            if not parts:
                continue
            try:
                meta = json.loads(parts[0].decode("utf-8"))
            except json.JSONDecodeError as exc:
                print(f"[{received}] invalid JSON: {exc}; json_bytes={parts[0][:120]!r}", file=sys.stderr)
                continue

            left = pose_from_meta(meta, "left")
            right = pose_from_meta(meta, "right")
            if left is not None:
                left_target_pos = left[0]
                left_target_rot = None if left[1] is None else rot_from_quat_xyzw(left[1])
            if right is not None:
                right_target_pos = right[0]
                right_target_rot = None if right[1] is None else rot_from_quat_xyzw(right[1])

            with viewer.lock():
                draw_markers(
                    viewer.user_scn,
                    mujoco,
                    data,
                    origin_radius,
                    left_origin_world,
                    right_origin_world,
                    left_ee_body_id,
                    right_ee_body_id,
                    left_target_pos,
                    left_target_rot,
                    right_target_pos,
                    right_target_rot,
                    args.marker_radius,
                )
            viewer.sync()

            if received == 1 or received % args.print_every == 0:
                print(
                    f"[{received}] seq={meta.get('seq')} host_time={now:.6f} "
                    f"left_target={None if left_target_pos is None else np.round(left_target_pos, 4).tolist()} "
                    f"right_target={None if right_target_pos is None else np.round(right_target_pos, 4).tolist()}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
