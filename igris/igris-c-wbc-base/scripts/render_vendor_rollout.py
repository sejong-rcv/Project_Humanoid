#!/usr/bin/env python3
"""Render recorded vendor qpos using the exact binary MuJoCo model; emit raw RGB."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slow_policy_runtime import PhysicsLog

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--physics", type=Path, required=True)
parser.add_argument("--summary", type=Path, required=True)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=640)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--follow", action="store_true", help="Keep the recorded robot in view without changing its trajectory")
args = parser.parse_args()
summary = json.loads(args.summary.read_text())
log = PhysicsLog(args.physics)
count = (args.physics.stat().st_size-12)//(8*log.width)
rows = np.memmap(args.physics, dtype=np.float64, mode="r", offset=12, shape=(count,log.width))
start = summary["start_wall"]
end = start+summary["observed_duration_s"]
mask = (rows[:,0] >= start) & (rows[:,0] <= end)
trajectory = np.asarray(rows[mask])
if len(trajectory) < 2:
    raise RuntimeError("No recorded physics in the policy interval")
model = mujoco.MjModel.from_binary_path(str(args.physics)+".mjb")
model.vis.global_.offwidth, model.vis.global_.offheight = args.width, args.height
data = mujoco.MjData(model)
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.distance, camera.azimuth, camera.elevation = 2.9, 135, -18
camera.lookat[:] = [trajectory[0,2], trajectory[0,3], .85]
options = mujoco.MjvOption()
options.geomgroup[2] = 0
with mujoco.Renderer(model, height=args.height, width=args.width) as renderer:
    for timestamp in np.arange(start, end, 1/args.fps):
        i = min(np.searchsorted(trajectory[:,0], timestamp), len(trajectory)-1)
        row = trajectory[i]
        data.qpos[:] = row[2:2+log.nq]
        data.qvel[:] = row[2+log.nq:2+log.nq+log.nv]
        mujoco.mj_forward(model,data)
        if args.follow:
            camera.lookat[:2] = data.qpos[:2]
        renderer.update_scene(data,camera=camera,scene_option=options)
        sys.stdout.buffer.write(renderer.render().tobytes())
