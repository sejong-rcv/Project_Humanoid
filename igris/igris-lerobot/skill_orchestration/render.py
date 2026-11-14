#!/usr/bin/env python3
"""CPU-only kinematic IGRIS video from recorded or policy-commanded 17D joints.

Run with xvfb-run and project_python.sh hl-ik. No controller, SDK or mj_step.
NPZ: q_command[N,17], optional q_reference[N,17], skill[N], time[N].
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

os.environ["MUJOCO_GL"] = "glfw"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "mesa"
os.environ["LP_NUM_THREADS"] = "4"

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from OpenGL import GL

PROJECT = Path(__file__).resolve().parents[3]
JOINT_NAMES = ["waist_yaw", "waist_roll", "waist_pitch"] + [
    f"{side}_{joint}" for side in ("l", "r")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_yaw", "wrist_roll", "wrist_pitch")
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_model(output: Path, project_root: Path = PROJECT) -> tuple[Path, dict]:
    serial = project_root / "igris/sim_local/viz_serial_base.xml"
    hands = project_root / "igris/sim_local/igris_c_v2_rcv_hand.xml"
    meshes = project_root / "igris/igris_c_vanilla/vendor/configs/description/meshes/igris_c_v2"
    tree = ET.parse(serial)
    root = tree.getroot()
    hand_root = ET.parse(hands).getroot()
    root.find("compiler").set("meshdir", str(meshes))
    removed_elements = []
    for tag in ("actuator", "sensor"):
        element = root.find(tag)
        if element is not None:
            root.remove(element)
            removed_elements.append(tag)
    asset = root.find("asset")
    existing = {m.get("name") for m in asset.findall("mesh")}
    for mesh in hand_root.find("asset").findall("mesh"):
        if mesh.get("name") not in existing:
            asset.append(copy.deepcopy(mesh))
    for side in ("l", "r"):
        destination = next(b for b in root.iter("body") if b.get("name") == f"{side}_wrist_connector")
        hand = next(b for b in hand_root.iter("body") if b.get("name") == f"{side}_hand_rcv")
        destination.append(copy.deepcopy(hand))
    mesh_evidence = {}
    for mesh in asset.findall("mesh"):
        filename = mesh.get("file")
        if filename.startswith("/igris/"):
            path = project_root / filename.lstrip("/")
            mesh.set("file", str(path))
        else:
            path = Path(filename) if Path(filename).is_absolute() else meshes / filename
        if not path.is_file():
            raise FileNotFoundError(f"Original robot mesh missing: {path}")
        mesh_evidence[str(path)] = digest(path)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_options = visual.find("global")
    if global_options is None:
        global_options = ET.SubElement(visual, "global")
    global_options.set("offwidth", "1920")
    global_options.set("offheight", "1080")
    path = output / "igris_serial_rcv_kinematic.xml"
    tree.write(path)
    return path, {
        "project_root": str(project_root),
        "serial_source": str(serial), "serial_sha256": digest(serial),
        "hands_source": str(hands), "hands_sha256": digest(hands),
        "mesh_sha256": mesh_evidence,
        "derived_model": str(path), "derived_sha256": digest(path),
        "removed_nonkinematic_elements": removed_elements,
        "scope": "Original IGRIS serial visualization model plus original RCV hand meshes; no physics stepping or box-contact simulation",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--azimuth", type=float, default=135)
    parser.add_argument("--scope-label", default="RECORDED OBSERVATIONS | NO CLOSED-LOOP OBJECT VERIFICATION")
    parser.add_argument("--reference-label", default="Recorded joints")
    parser.add_argument("--validation-label", default="KINEMATIC VISUALIZATION | No dynamics, balance, or contact validation")
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if args.width < 320 or args.height < 240 or args.width % 2 or args.height % 2:
        parser.error("--width and --height must be even, at least 320 by 240")
    if not np.isfinite(args.azimuth):
        parser.error("--azimuth must be finite")
    start = time.monotonic()
    with np.load(args.trajectory, allow_pickle=False) as archive:
        commands = archive["q_command"].astype(float)
        reference = archive["q_reference"].astype(float) if "q_reference" in archive else None
        labels = archive["skill"].astype(str) if "skill" in archive else np.full(len(commands), "joint trajectory")
        timestamps = archive["time"].astype(float) if "time" in archive else np.arange(len(commands)) / args.fps
    if commands.ndim != 2 or commands.shape[1] != 17 or not len(commands) or not np.isfinite(commands).all():
        raise ValueError("q_command must be nonempty, finite [N,17]")
    if reference is not None and (reference.shape != commands.shape or not np.isfinite(reference).all()):
        raise ValueError("q_reference must match q_command and be finite")
    if labels.shape != (len(commands),) or timestamps.shape != (len(commands),):
        raise ValueError("time and skill must be one-dimensional with one item per frame")
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("time must be finite and strictly increasing")
    if len(timestamps) > 1 and not np.allclose(np.diff(timestamps), 1 / args.fps, rtol=1e-3, atol=1e-4):
        raise ValueError("time intervals must match --fps; resample irregular trajectories before rendering")
    args.output.mkdir(parents=True, exist_ok=False)
    model_path, provenance = prepare_model(args.output, args.project_root.resolve())
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.vis.quality.offsamples = 0
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    baseline = data.qpos.copy()
    addresses = []
    for name in JOINT_NAMES:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Missing hinge joint {name}")
        addresses.append(int(model.jnt_qposadr[joint]))
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, 1.05]
    camera.distance = 2.7
    camera.azimuth = args.azimuth
    camera.elevation = -16
    options = mujoco.MjvOption()
    options.geomgroup[2] = 0
    panels = 2 if reference is not None else 1
    panel_width = args.width // panels
    render_height = args.height - 114
    model.vis.global_.offwidth = panel_width
    model.vis.global_.offheight = render_height
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 19)
    small = ImageFont.truetype(font_path, 15)
    video_path = args.output / "skill_motion.mp4"
    encoder = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}", "-r", str(args.fps / args.stride), "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(video_path),
    ], stdin=subprocess.PIPE)
    maximum_tracking_error = 0.0
    output_frames = 0
    with mujoco.Renderer(model, height=render_height, width=panel_width) as renderer:
        gl_renderer = GL.glGetString(GL.GL_RENDERER).decode()
        if not any(name in gl_renderer.lower() for name in ("llvmpipe", "softpipe", "swrast")):
            raise RuntimeError(f"CPU renderer required, got {gl_renderer}")
        print("CPU renderer:", gl_renderer, flush=True)
        for index in range(0, len(commands), args.stride):
            canvas = Image.new("RGB", (args.width, args.height), (15, 22, 32))
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 10), f"IGRIS skill orchestration  |  {labels[index]}  |  t={timestamps[index]:.2f}s", font=font, fill="white")
            poses = [reference[index], commands[index]] if reference is not None else [commands[index]]
            for panel, pose in enumerate(poses):
                data.qpos[:] = baseline
                data.qpos[addresses] = pose
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                maximum_tracking_error = max(maximum_tracking_error, float(np.max(np.abs(data.qpos[addresses] - pose))))
                renderer.update_scene(data, camera=camera, scene_option=options)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                canvas.paste(Image.fromarray(renderer.render()), (panel * panel_width, 65))
                title = args.reference_label if reference is not None and panel == 0 else "Skill joint commands"
                draw.text((panel * panel_width + 18, 39), title, font=small, fill=(135, 215, 255))
            draw.text((18, args.height - 45), args.validation_label, font=small, fill=(255, 205, 110))
            draw.text((18, args.height - 24), args.scope_label, font=small, fill=(215, 220, 230))
            if output_frames == 0:
                canvas.save(args.output / "preview.png")
            encoder.stdin.write(np.asarray(canvas).tobytes())
            output_frames += 1
            if output_frames % 100 == 0:
                print(f"Rendered {output_frames} frames", flush=True)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg encoding failed")
    result = {
        "status": "passed", "renderer": gl_renderer, "mujoco_version": mujoco.__version__,
        "joint_names": JOINT_NAMES, "joint_qpos_addresses": addresses,
        "frames": output_frames, "fps": args.fps / args.stride,
        "width": args.width, "height": args.height, "source_fps": args.fps, "stride": args.stride,
        "source_frames": len(commands), "source_time_start": float(timestamps[0]),
        "source_time_end": float(timestamps[-1]), "reference_panel_present": reference is not None,
        "duration_seconds": output_frames / (args.fps / args.stride),
        "maximum_qpos_assignment_error_rad": maximum_tracking_error,
        "recorded_base_pose_available": False, "base_pose": "Fixed at original model's initial pelvis pose for visualization",
        "mj_step_calls": 0, "hardware_commands": 0, "dynamic_task_success_evaluated": False,
        "scope_label": args.scope_label, "input": str(args.trajectory), "input_sha256": digest(args.trajectory),
        "reference_label": args.reference_label, "validation_label": args.validation_label,
        "video": str(video_path), "video_sha256": digest(video_path),
        "elapsed_seconds": time.monotonic() - start, "provenance": provenance,
    }
    (args.output / "render_receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "renderer", "frames", "duration_seconds", "video", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
