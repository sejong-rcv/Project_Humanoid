"""Render prevalidated named joint trajectories using MuJoCo forward kinematics only."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.trajectories.read_text())
    output = args.trajectories.parent
    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    data = mujoco.MjData(model)
    addresses = [
        model.joint(n.replace("left_", "l_").replace("right_", "r_")).qposadr[0]
        for n in payload["joint_names"]
    ]
    assert len(set(addresses)) == 31
    data.qpos[addresses] = payload["initial"]
    mujoco.mj_forward(model, data)
    free = model.joint("root_free_joint").qposadr[0]
    foot_geoms = [
        g
        for g in range(model.ngeom)
        if model.body(model.geom_bodyid[g]).name in ("l_foot_original", "r_foot_original")
        and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    ]
    minima = []
    for g in foot_geoms:
        mid = model.geom_dataid[g]
        first, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        vertices = model.mesh_vert[first : first + count]
        minima.append((vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])[:, 2].min())
    assert minima
    data.qpos[free + 2] -= min(minima)
    mujoco.mj_forward(model, data)
    wrists = {side: model.jnt_bodyid[model.joint(side + "_wrist_pitch").id] for side in ("l", "r")}
    initial_heights = {side: float(data.xpos[body, 2]) for side, body in wrists.items()}
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 600
    model.vis.headlight.active = 1
    model.vis.headlight.ambient[:] = 0.6
    model.vis.headlight.diffuse[:] = 0.7
    for g in range(model.ngeom):
        if model.geom_group[g] == 1:
            model.geom_rgba[g] = [0.70, 0.78, 0.85, 1.0]
    option = mujoco.MjvOption()
    option.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    renderer = mujoco.Renderer(model, height=600, width=640)
    cameras = []
    for azimuth in (180, 135):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, 0.95]
        camera.azimuth, camera.elevation, camera.distance = azimuth, -12, 2.75
        cameras.append(camera)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    titles = {
        "home": f"HOME | shoulder pitch raised {payload['shoulder_lift_deg']:g} deg",
        "pre_pick": "PRE PICK | waist yaw +0.844 rad",
        "post_grasp": "POST GRASP | original Viser arm pose",
        "place": "PLACE TURN | waist yaw -1.266 rad",
        "post_grasp_place": "POST GRASP -> PLACE | arms first, then waist yaw -1.266 rad",
        "return_home": "RETURN | arms Home, then waist yaw 0",
    }
    stills, heights = [], {}
    try:
        for number, step in enumerate(payload["steps"], 1):
            path = output / (step["id"] + ".mp4")
            encoder = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    "1280x680",
                    "-framerate",
                    str(payload["fps"]),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "22",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(path),
                ],
                stdin=subprocess.PIPE,
            )
            try:
                for index, q in enumerate(step["frames"]):
                    data.qpos[addresses] = q
                    mujoco.mj_forward(model, data)
                    np.testing.assert_array_equal(data.qpos[addresses], q)
                    canvas = Image.new("RGB", (1280, 680), "#101d29")
                    for i, camera in enumerate(cameras):
                        renderer.update_scene(data, camera=camera, scene_option=option)
                        pixels = renderer.render()
                        assert pixels.std() > 10
                        canvas.paste(Image.fromarray(pixels), (640 * i, 40))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((18, 8), f"{number}. {titles[step['id']]}", font=font, fill="white")
                    draw.text(
                        (18, 645),
                        f"Kinematic preview | yaw {q[0]:+.3f} rad | segment {step['segments'][index]} | no hardware / no box contact",
                        font=font,
                        fill="#b6cbdc",
                    )
                    encoder.stdin.write(np.asarray(canvas).tobytes())
                canvas.save(output / (step["id"] + ".png"))
                stills.append(canvas.copy())
            finally:
                encoder.stdin.close()
                assert encoder.wait(timeout=30) == 0
            heights[step["id"]] = {side: float(data.xpos[body, 2]) for side, body in wrists.items()}
            if step["id"] == "home":
                assert all(heights["home"][side] > initial_heights[side] for side in wrists)
            print(f"Rendered {step['id']}: {len(step['frames'])} frames", flush=True)
    finally:
        renderer.close()
    sheet = Image.new("RGB", (1280, 680 * len(stills)), "#101d29")
    for i, still in enumerate(stills):
        sheet.paste(still, (0, 680 * i))
    sheet.save(output / "all_steps.png")
    evidence = {
        "profile_sha256": payload["profile_sha256"],
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "mujoco_version": mujoco.__version__,
        "joint_count": 31,
        "frames": sum(len(s["frames"]) for s in payload["steps"]),
        "physics_steps": 0,
        "hardware_executed": False,
        "dds_writes": 0,
        "initial_wrist_height_m": initial_heights,
        "wrist_height_m": heights,
    }
    (output / "render_verification.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
