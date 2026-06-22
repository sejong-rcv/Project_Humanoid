#!/usr/bin/env python3
"""MuJoCo에서 YOR URDF와 ZMQ left/right target position을 같이 본다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
DEFAULT_RECEIVE_TIMEOUT_MS = 5000
DEFAULT_URDF_PATH = Path(__file__).resolve().parents[4] / "assets" / "rcv_yor" / "rcv_yor_no_gripper.urdf"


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


def world_pos_from_base(model, data, mujoco, base_body_name: str, pos_base: np.ndarray) -> np.ndarray:
    """base body 기준 position을 MuJoCo world 기준 position으로 바꾼다."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
    if body_id < 0:
        raise RuntimeError(f"MuJoCo body {base_body_name!r} not found")
    base_pos = np.asarray(data.xpos[body_id], dtype=float)
    base_rot = np.asarray(data.xmat[body_id], dtype=float).reshape(3, 3)
    return base_pos + base_rot @ pos_base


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

    endpoint = f"tcp://{args.host}:{args.port}"
    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 4)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect(endpoint)

    print(f"Loaded URDF: {args.urdf}")
    print(f"Connected SUB to {endpoint}")
    print("Marker: left=green, right=blue. Incoming pos is interpreted in each arm base frame.")

    received = 0
    left_world = None
    right_world = None
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            try:
                parts = socket.recv_multipart()
            except zmq.Again:
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    if left_world is not None:
                        add_sphere(viewer.user_scn, mujoco, left_world, args.marker_radius, (0.1, 1.0, 0.1, 1.0))
                    if right_world is not None:
                        add_sphere(viewer.user_scn, mujoco, right_world, args.marker_radius, (0.1, 0.35, 1.0, 1.0))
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
                left_world = world_pos_from_base(model, data, mujoco, "left_base_link", left[0])
            if right is not None:
                right_world = world_pos_from_base(model, data, mujoco, "right_base_link", right[0])

            with viewer.lock():
                viewer.user_scn.ngeom = 0
                if left_world is not None:
                    add_sphere(viewer.user_scn, mujoco, left_world, args.marker_radius, (0.1, 1.0, 0.1, 1.0))
                if right_world is not None:
                    add_sphere(viewer.user_scn, mujoco, right_world, args.marker_radius, (0.1, 0.35, 1.0, 1.0))
            viewer.sync()

            if received == 1 or received % args.print_every == 0:
                print(
                    f"[{received}] seq={meta.get('seq')} host_time={now:.6f} "
                    f"left_world={None if left_world is None else np.round(left_world, 4).tolist()} "
                    f"right_world={None if right_world is None else np.round(right_world, 4).tolist()}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
