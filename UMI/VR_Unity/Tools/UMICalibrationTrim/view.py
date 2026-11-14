#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=3.2,<4", "numpy>=1.26", "scipy>=1.12", "pydantic>=2,<3", "typer>=0.12", "pillow>=10"]
# ///
# How to run:
# Install uv: https://docs.astral.sh/uv/getting-started/installation/
# uv run UMI/VR_Unity/Tools/UMICalibrationTrim/view.py --trim /path/to/umi_calibration_trim.json
# macOS automatically restarts under MuJoCo's mjpython launcher.

from __future__ import annotations

import queue
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Annotated, Final, Literal

import mujoco
import mujoco.viewer
import typer
from PIL import Image
from pydantic import ValidationError

from calibration import RESOURCE, HomePose, InputError, RobotProfile, load_hands
from scene import RobotSource, build_scene, place_trackers

VR_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_CALIBRATION: Final = VR_ROOT / "Assets/Resources" / (RESOURCE + ".json")
LOCAL_TRIM: Final = Path(__file__).resolve().with_name("umi_calibration_trim.json")


def viewer_kind(platform: str) -> Literal["managed", "passive"]:
    return "managed" if platform == "darwin" else "passive"


def main(
    trim: Annotated[Path | None, typer.Option(help="Saved Unity UMI UMI Calibration Trim trim JSON.")] = None,
    calibration: Annotated[Path, typer.Option(help="Packaged Unity calibration JSON.")] = DEFAULT_CALIBRATION,
    qpos: Annotated[Path | None, typer.Option(help="HOME qpos JSON; defaults to Unity igris_c profile.")] = None,
    screenshot: Annotated[Path | None, typer.Option(help="Render one PNG and exit.")] = None,
) -> None:
    """Inspect IGRIS-C HOME, EE axes and calibrated VIVE tracker mounts in MuJoCo."""
    trim_path = trim if trim is not None else (LOCAL_TRIM if LOCAL_TRIM.is_file() else None)
    streaming = VR_ROOT / "Assets/StreamingAssets"
    try:
        profile = RobotProfile.model_validate_json(
            (streaming / "RobotProfiles/igris_c.json").read_text(encoding="utf-8")
        )
        home_path = qpos if qpos is not None else streaming / profile.qpos_streaming_relative_path
        home = HomePose.model_validate_json(home_path.read_text(encoding="utf-8"))
        source = RobotSource(streaming / profile.urdf_streaming_relative_path,
                             VR_ROOT / "Assets/Robots/igris_c", home)
        hands = load_hands(calibration, trim_path)
        tracker_mesh = VR_ROOT / (
            "Assets/PassthroughCameraApiSamples/DataCollection/Resources/"
            "ViveTracker/vr_tracker_vive_3_0.obj"
        )
        model = build_scene(source, tracker_mesh)
        data = mujoco.MjData(model)
        place_trackers(model, data, hands)
    except (OSError, ValueError, ET.ParseError) as error:
        typer.echo(f"Cannot load UMI scene: {error}", err=True)
        raise typer.Exit(1) from error

    typer.echo(f"URDF: {source.urdf}\nHOME: {home_path}\nCalibration: {calibration}")
    typer.echo(f"Trim: {trim_path}" if trim_path else "Trim: NOT LOADED (zero trim). Use --trim for Quest's saved values.")
    for hand in hands:
        typer.echo(f"{hand.role}: {hand.serial} -> {hand.ee_link}")
    typer.echo("Orange = RightUMI; cyan = LeftUMI; translucent white = before trim.")
    typer.echo("RGB axes match Unity local XYZ.")
    typer.echo("Static HOME visualization; no physics stepping, IK, ZMQ or robot commands.")

    if screenshot is not None:
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = [0., 0., 1.]
        camera.distance = 2.6
        camera.azimuth = 140.
        camera.elevation = -15.
        renderer = mujoco.Renderer(model, height=900, width=1200)
        option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(option)
        if trim_path is None:
            option.geomgroup[3] = 0
        renderer.update_scene(data, camera, option)
        Image.fromarray(renderer.render()).save(screenshot)
        renderer.close()
        typer.echo(f"Screenshot: {screenshot}")
        return

    if viewer_kind(sys.platform) == "managed":
        typer.echo("macOS managed viewer: close the window to exit; geom groups 2/3 control trimmed/base trackers.")
        mujoco.viewer.launch(model, data)
        return

    typer.echo("R: reload calibration/trim. B: toggle before-trim overlay.")
    keys: queue.SimpleQueue[int] = queue.SimpleQueue()
    with mujoco.viewer.launch_passive(model, data, key_callback=keys.put) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0., 0., 1.]
            viewer.cam.distance = 2.6
            viewer.cam.azimuth = 140.
            viewer.cam.elevation = -15.
            viewer.opt.label = mujoco.mjtLabel.mjLABEL_SITE
            viewer.opt.geomgroup[3] = 1
        while viewer.is_running():
            with viewer.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except queue.Empty:
                        break
                    if key == ord("B"):
                        viewer.opt.geomgroup[3] = 1 - viewer.opt.geomgroup[3]
                    if key == ord("R"):
                        try:
                            reloaded = load_hands(calibration, trim_path)
                            place_trackers(model, data, reloaded)
                        except (OSError, ValidationError, InputError) as error:
                            typer.echo(f"Reload failed; retaining previous poses: {error}", err=True)
                        else:
                            typer.echo(f"Reloaded calibration + trim: {trim_path or 'zero trim'}")
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    typer.run(main)
