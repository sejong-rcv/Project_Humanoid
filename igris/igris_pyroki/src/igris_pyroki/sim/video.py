"""Headless H.264 recording for fixed-pelvis GMR upper-body validation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import subprocess
from typing import Any

import cv2
import mujoco
import numpy as np

from igris_pyroki.gmr import GmrTrajectory, GmrUpperBodyReplay
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import UPPER_BODY_SDK_INDICES
from igris_pyroki.geometry import Pose
from igris_pyroki.result import UpperBodyIKResult
from igris_pyroki.sim.gmr_replay import FixedPelvisGmrSimulator
from igris_pyroki.sim.mujoco_model import PELVIS_WORLD_Z, load_fixed_hand_model
from igris_pyroki.upper_body import UpperBodyIK


def foot_locked_configuration(
    simulation: RobotConfiguration,
    upper_body_ik: RobotConfiguration,
) -> RobotConfiguration:
    """Use measured SIM legs/neck and IK waist/arms for visual comparison."""
    if not isinstance(simulation, RobotConfiguration):
        raise ValueError("simulation must be a RobotConfiguration")
    if not isinstance(upper_body_ik, RobotConfiguration):
        raise ValueError("upper_body_ik must be a RobotConfiguration")
    values = simulation.q_sdk.copy()
    values[UPPER_BODY_SDK_INDICES] = upper_body_ik.q_sdk[UPPER_BODY_SDK_INDICES]
    return RobotConfiguration.from_sdk(values)


def gmr_kinematic_configurations(
    reference: RobotConfiguration,
    upper_body_ik: RobotConfiguration,
) -> tuple[RobotConfiguration, RobotConfiguration]:
    """Return raw GMR and GMR-lower-body plus reconstructed upper-body poses."""
    if not isinstance(reference, RobotConfiguration):
        raise ValueError("reference must be a RobotConfiguration")
    if not isinstance(upper_body_ik, RobotConfiguration):
        raise ValueError("upper_body_ik must be a RobotConfiguration")
    reconstructed = reference.q_sdk.copy()
    reconstructed[UPPER_BODY_SDK_INDICES] = upper_body_ik.q_sdk[
        UPPER_BODY_SDK_INDICES
    ]
    return reference, RobotConfiguration.from_sdk(reconstructed)


def gmr_reference_camera(root_pose: Pose) -> mujoco.MjvCamera:
    """Create a camera fixed in azimuth and distance relative to GMR root."""
    if not isinstance(root_pose, Pose):
        raise ValueError("root_pose must be a Pose")
    w, x, y, z = root_pose.wxyz
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = root_pose.position + np.asarray([0.0, 0.0, -0.07])
    camera.distance = 2.65
    camera.azimuth = 135.0 + float(np.rad2deg(yaw))
    camera.elevation = -7.0
    return camera


def record_gmr_mujoco_video(
    trajectory: GmrTrajectory,
    output_path: str | Path,
    *,
    ik: UpperBodyIK | None = None,
    results: Sequence[UpperBodyIKResult] | None = None,
    progress: Callable[[int, int], None] | None = None,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Render the complete trajectory as an annotated fixed-pelvis MP4."""
    if not isinstance(trajectory, GmrTrajectory):
        raise ValueError("trajectory must be a GmrTrajectory")
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("video width and height must be positive even values")
    solver = UpperBodyIK() if ik is None else ik
    if not isinstance(solver, UpperBodyIK):
        raise ValueError("ik must be an UpperBodyIK")
    solved = (
        GmrUpperBodyReplay(solver, trajectory).solve_all(progress)
        if results is None
        else tuple(results)
    )
    if len(solved) != trajectory.frame_count:
        raise ValueError("results length must match trajectory frame count")
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    simulation = FixedPelvisGmrSimulator(solver, trajectory, results=solved)
    _style_model(simulation.model)
    simulation.model.vis.global_.offwidth = max(int(simulation.model.vis.global_.offwidth), width)
    simulation.model.vis.global_.offheight = max(int(simulation.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(simulation.model, height=height, width=width)
    camera = _camera()
    encoder = subprocess.Popen(
        _encoder_command(output, trajectory.fps, width, height), stdin=subprocess.PIPE
    )
    if encoder.stdin is None:
        renderer.close()
        raise RuntimeError("ffmpeg did not create a video input pipe")
    try:
        for frame_index, result in enumerate(solved):
            simulation.track_frame(frame_index)
            renderer.update_scene(simulation.data, camera)
            targets = solver.forward(trajectory.configuration(frame_index))
            _add_pose_frame(renderer.scene, targets.torso, 0.10, 5.0)
            _add_pose_frame(renderer.scene, targets.left, 0.085, 5.0)
            _add_pose_frame(renderer.scene, targets.right, 0.085, 5.0)
            frame = renderer.render().copy()
            tracking_error = float(
                np.max(np.abs(simulation.measured_configuration().q_sdk - result.q_sdk))
            )
            _draw_overlay(frame, frame_index, trajectory, result, tracking_error)
            encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
            if progress is not None:
                progress(trajectory.frame_count + frame_index + 1, 2 * trajectory.frame_count)
    finally:
        renderer.close()
        encoder.stdin.close()
    return_code = encoder.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}")
    return output


def record_gmr_foot_locked_comparison_video(
    trajectory: GmrTrajectory,
    output_path: str | Path,
    *,
    ik: UpperBodyIK | None = None,
    results: Sequence[UpperBodyIKResult] | None = None,
    progress: Callable[[int, int], None] | None = None,
    width: int = 1920,
    height: int = 720,
) -> Path:
    """Render SIM and IK side-by-side with IK legs locked to measured SIM legs."""
    if not isinstance(trajectory, GmrTrajectory):
        raise ValueError("trajectory must be a GmrTrajectory")
    if width <= 0 or height <= 0 or width % 4 or height % 2:
        raise ValueError("comparison width must be divisible by 4 and height must be even")
    solver = UpperBodyIK() if ik is None else ik
    if not isinstance(solver, UpperBodyIK):
        raise ValueError("ik must be an UpperBodyIK")
    solved = (
        GmrUpperBodyReplay(solver, trajectory).solve_all(progress)
        if results is None
        else tuple(results)
    )
    if len(solved) != trajectory.frame_count:
        raise ValueError("results length must match trajectory frame count")
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    simulation = FixedPelvisGmrSimulator(solver, trajectory, results=solved)
    _style_model(simulation.model)
    panel_width = width // 2
    simulation.model.vis.global_.offwidth = max(
        int(simulation.model.vis.global_.offwidth), panel_width
    )
    simulation.model.vis.global_.offheight = max(
        int(simulation.model.vis.global_.offheight), height
    )
    sim_renderer = mujoco.Renderer(simulation.model, height=height, width=panel_width)
    ik_renderer = mujoco.Renderer(simulation.model, height=height, width=panel_width)
    ik_data = mujoco.MjData(simulation.model)
    camera = _comparison_camera()
    qpos_addresses = np.asarray(simulation.bundle.qpos_addresses)
    foot_ids = tuple(
        mujoco.mj_name2id(simulation.model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("l_foot_original", "r_foot_original")
    )
    encoder = subprocess.Popen(
        _encoder_command(output, trajectory.fps, width, height), stdin=subprocess.PIPE
    )
    if encoder.stdin is None:
        sim_renderer.close()
        ik_renderer.close()
        raise RuntimeError("ffmpeg did not create a video input pipe")
    try:
        for frame_index, result in enumerate(solved):
            simulation.track_frame(frame_index)
            # mj_step integrates qpos after its last kinematics pass. Refresh the
            # measured scene so both panels compare the exact same joint sample.
            mujoco.mj_forward(simulation.model, simulation.data)
            measured = simulation.measured_configuration()
            foot_locked = foot_locked_configuration(measured, result.configuration)
            ik_data.qpos[qpos_addresses] = foot_locked.q_sdk
            ik_data.qvel[:] = 0.0
            mujoco.mj_forward(simulation.model, ik_data)
            foot_errors = tuple(
                float(np.linalg.norm(simulation.data.xpos[body_id] - ik_data.xpos[body_id]))
                for body_id in foot_ids
            )

            sim_renderer.update_scene(simulation.data, camera)
            _add_foot_markers(sim_renderer.scene, simulation.data, foot_ids)
            sim_frame = sim_renderer.render().copy()

            ik_renderer.update_scene(ik_data, camera)
            _add_foot_markers(ik_renderer.scene, ik_data, foot_ids)
            targets = solver.forward(trajectory.configuration(frame_index))
            _add_pose_frame(ik_renderer.scene, targets.torso, 0.10, 5.0)
            _add_pose_frame(ik_renderer.scene, targets.left, 0.085, 5.0)
            _add_pose_frame(ik_renderer.scene, targets.right, 0.085, 5.0)
            ik_frame = ik_renderer.render().copy()

            combined = np.concatenate((sim_frame, ik_frame), axis=1)
            tracking_error = float(np.max(np.abs(measured.q_sdk - result.q_sdk)))
            _draw_comparison_overlay(
                combined,
                panel_width,
                frame_index,
                trajectory,
                result,
                foot_errors,
                tracking_error,
            )
            encoder.stdin.write(np.ascontiguousarray(combined).tobytes())
            if progress is not None:
                progress(trajectory.frame_count + frame_index + 1, 2 * trajectory.frame_count)
    finally:
        sim_renderer.close()
        ik_renderer.close()
        encoder.stdin.close()
    return_code = encoder.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}")
    return output


def record_gmr_reference_vs_ik_video(
    trajectory: GmrTrajectory,
    output_path: str | Path,
    *,
    ik: UpperBodyIK | None = None,
    results: Sequence[UpperBodyIKResult] | None = None,
    progress: Callable[[int, int], None] | None = None,
    width: int = 1920,
    height: int = 720,
) -> Path:
    """Render raw GMR and reconstructed three-pose IK using FK only."""
    if not isinstance(trajectory, GmrTrajectory):
        raise ValueError("trajectory must be a GmrTrajectory")
    if width <= 0 or height <= 0 or width % 4 or height % 2:
        raise ValueError("comparison width must be divisible by 4 and height must be even")
    solver = UpperBodyIK() if ik is None else ik
    if not isinstance(solver, UpperBodyIK):
        raise ValueError("ik must be an UpperBodyIK")
    solved = (
        GmrUpperBodyReplay(solver, trajectory).solve_all(progress)
        if results is None
        else tuple(results)
    )
    if len(solved) != trajectory.frame_count:
        raise ValueError("results length must match trajectory frame count")

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    bundle = load_fixed_hand_model()
    model = bundle.model
    _style_model(model)
    panel_width = width // 2
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), panel_width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
    reference_renderer = mujoco.Renderer(model, height=height, width=panel_width)
    ik_renderer = mujoco.Renderer(model, height=height, width=panel_width)
    reference_data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)
    qpos_addresses = np.asarray(bundle.qpos_addresses)
    root_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "base_link"
    )
    foot_ids = tuple(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("l_foot_original", "r_foot_original")
    )
    encoder = subprocess.Popen(
        _encoder_command(output, trajectory.fps, width, height), stdin=subprocess.PIPE
    )
    if encoder.stdin is None:
        reference_renderer.close()
        ik_renderer.close()
        raise RuntimeError("ffmpeg did not create a video input pipe")
    try:
        for frame_index, result in enumerate(solved):
            root_pose = trajectory.root_pose(frame_index)
            reference, reconstructed = gmr_kinematic_configurations(
                trajectory.configuration(frame_index), result.configuration
            )
            model.body_pos[root_body_id] = root_pose.position
            model.body_quat[root_body_id] = root_pose.wxyz
            reference_data.qpos[qpos_addresses] = reference.q_sdk
            ik_data.qpos[qpos_addresses] = reconstructed.q_sdk
            mujoco.mj_forward(model, reference_data)
            mujoco.mj_forward(model, ik_data)
            camera = gmr_reference_camera(root_pose)

            reference_renderer.update_scene(reference_data, camera)
            _add_foot_markers(reference_renderer.scene, reference_data, foot_ids)
            reference_frame = reference_renderer.render().copy()

            ik_renderer.update_scene(ik_data, camera)
            _add_foot_markers(ik_renderer.scene, ik_data, foot_ids)
            targets = solver.forward(reference)
            _add_pose_frame(
                ik_renderer.scene, _world_pose(root_pose, targets.torso), 0.10, 5.0,
                pelvis_offset=False,
            )
            _add_pose_frame(
                ik_renderer.scene, _world_pose(root_pose, targets.left), 0.085, 5.0,
                pelvis_offset=False,
            )
            _add_pose_frame(
                ik_renderer.scene, _world_pose(root_pose, targets.right), 0.085, 5.0,
                pelvis_offset=False,
            )
            ik_frame = ik_renderer.render().copy()

            foot_errors = tuple(
                float(np.linalg.norm(reference_data.xpos[body_id] - ik_data.xpos[body_id]))
                for body_id in foot_ids
            )
            upper_delta = float(
                np.max(
                    np.abs(
                        reference.q_sdk[UPPER_BODY_SDK_INDICES]
                        - reconstructed.q_sdk[UPPER_BODY_SDK_INDICES]
                    )
                )
            )
            combined = np.concatenate((reference_frame, ik_frame), axis=1)
            _draw_gmr_reference_comparison_overlay(
                combined,
                panel_width,
                frame_index,
                trajectory,
                result,
                foot_errors,
                upper_delta,
            )
            encoder.stdin.write(np.ascontiguousarray(combined).tobytes())
            if progress is not None:
                progress(trajectory.frame_count + frame_index + 1, 2 * trajectory.frame_count)
    finally:
        reference_renderer.close()
        ik_renderer.close()
        encoder.stdin.close()
    return_code = encoder.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}")
    return output


def _encoder_command(path: Path, fps: float, width: int, height: int) -> list[str]:
    return [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}", "-r", f"{fps:g}",
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]


def _camera() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.05, 0.0, 0.88]
    camera.distance = 2.15
    camera.azimuth = 135.0
    camera.elevation = -7.0
    return camera


def _comparison_camera() -> mujoco.MjvCamera:
    camera = _camera()
    camera.lookat[:] = [0.05, 0.0, 0.82]
    camera.distance = 2.65
    return camera


def _style_model(model: mujoco.MjModel) -> None:
    """Apply high-contrast colors and lighting to the recording-only model."""
    model.vis.headlight.ambient[:] = [0.55, 0.55, 0.55]
    model.vis.headlight.diffuse[:] = [0.85, 0.85, 0.85]
    model.vis.headlight.specular[:] = [0.18, 0.18, 0.18]
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if geom_name == "floor":
            model.geom_rgba[geom_id] = [0.32, 0.34, 0.37, 1.0]
            continue
        model.geom_matid[geom_id] = -1
        if body_name.startswith("l_"):
            color = [0.20, 0.62, 0.86, 1.0]
        elif body_name.startswith("r_"):
            color = [0.94, 0.48, 0.18, 1.0]
        else:
            color = [0.68, 0.72, 0.77, 1.0]
        model.geom_rgba[geom_id] = color


def _world_pose(root: Pose, local: Pose) -> Pose:
    rotation_flat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation_flat, root.wxyz)
    world_quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_mulQuat(world_quaternion, root.wxyz, local.wxyz)
    return Pose(
        root.position + rotation_flat.reshape(3, 3) @ local.position,
        world_quaternion,
    )


def _add_pose_frame(
    scene: Any,
    pose: Pose,
    length: float,
    width: float,
    *,
    pelvis_offset: bool = True,
) -> None:
    rotation_flat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation_flat, pose.wxyz)
    rotation = rotation_flat.reshape(3, 3)
    origin = pose.position.copy()
    if pelvis_offset:
        origin += np.asarray([0.0, 0.0, PELVIS_WORLD_Z])
    colors = (
        np.asarray([0.95, 0.08, 0.08, 1.0], dtype=np.float32),
        np.asarray([0.08, 0.95, 0.08, 1.0], dtype=np.float32),
        np.asarray([0.08, 0.08, 0.95, 1.0], dtype=np.float32),
    )
    for axis in range(3):
        if scene.ngeom >= scene.maxgeom:
            return
        geometry = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geometry, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
            np.eye(3).reshape(9), colors[axis],
        )
        mujoco.mjv_connector(
            geometry, mujoco.mjtGeom.mjGEOM_LINE, width,
            origin, origin + length * rotation[:, axis],
        )
        scene.ngeom += 1


def _add_foot_markers(scene: Any, data: mujoco.MjData, foot_ids: tuple[int, int]) -> None:
    colors = (
        np.asarray([0.15, 1.0, 0.25, 0.95], dtype=np.float32),
        np.asarray([1.0, 0.15, 0.85, 0.95], dtype=np.float32),
    )
    for body_id, color in zip(foot_ids, colors, strict=True):
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.asarray([0.018, 0.018, 0.018]),
            data.xpos[body_id],
            np.eye(3).reshape(9),
            color,
        )
        scene.ngeom += 1


def _draw_overlay(
    frame: np.ndarray,
    frame_index: int,
    trajectory: GmrTrajectory,
    result: UpperBodyIKResult,
    tracking_error: float,
) -> None:
    panel = frame[18:184, 18:590]
    cv2.addWeighted(panel, 0.25, np.zeros_like(panel), 0.75, 0.0, panel)
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (245, 245, 245)
    muted = (190, 205, 215)
    status = "SOLVED" if result.success else "IK_BLOCKED"
    status_color = (60, 190, 80) if result.success else (60, 70, 235)
    diagnostics = result.diagnostics
    cv2.putText(frame, "IGRIS-C | GMR 3-POSE UPPER-BODY IK", (34, 48), font, 0.67, white, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"frame {frame_index + 1:04d}/{trajectory.frame_count}   t={frame_index / trajectory.fps:5.2f}s",
        (34, 77), font, 0.53, muted, 1, cv2.LINE_AA,
    )
    cv2.rectangle(frame, (34, 91), (180, 122), status_color, -1)
    cv2.putText(frame, status, (48, 114), font, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"torso residual: {diagnostics.torso_position_error_m * 1000.0:6.3f} mm / {diagnostics.torso_orientation_error_rad:7.5f} rad",
        (34, 145), font, 0.48, white, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"hand max: {diagnostics.max_hand_position_error_m * 1000.0:6.3f} mm   tracking max: {tracking_error:6.4f} rad",
        (34, 169), font, 0.48, white, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "fixed pelvis | GMR legs+neck | IK waist+arms | RGB axes: 3-pose targets",
        (max(24, frame.shape[1] - 640), frame.shape[0] - 24),
        font, 0.46, (205, 210, 215), 1, cv2.LINE_AA,
    )


def _draw_comparison_overlay(
    frame: np.ndarray,
    panel_width: int,
    frame_index: int,
    trajectory: GmrTrajectory,
    result: UpperBodyIKResult,
    foot_errors: tuple[float, float],
    tracking_error: float,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (245, 245, 245)
    muted = (195, 205, 215)
    for x0 in (0, panel_width):
        panel = frame[16:104, x0 + 16 : min(x0 + panel_width - 16, frame.shape[1])]
        cv2.addWeighted(panel, 0.24, np.zeros_like(panel), 0.76, 0.0, panel)
    cv2.putText(frame, "MuJoCo SIM | measured q", (32, 49), font, 0.70, white, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "UpperBody IK | legs+neck locked to SIM",
        (panel_width + 32, 49), font, 0.70, white, 2, cv2.LINE_AA,
    )
    timestamp = f"frame {frame_index + 1:04d}/{trajectory.frame_count}   t={frame_index / trajectory.fps:5.2f}s"
    cv2.putText(frame, timestamp, (32, 78), font, 0.52, muted, 1, cv2.LINE_AA)
    cv2.putText(frame, timestamp, (panel_width + 32, 78), font, 0.52, muted, 1, cv2.LINE_AA)
    diagnostics = result.diagnostics
    footer = frame[frame.shape[0] - 70 : frame.shape[0], :]
    cv2.addWeighted(footer, 0.24, np.zeros_like(footer), 0.76, 0.0, footer)
    cv2.putText(
        frame,
        f"FOOT LOCK L/R: {foot_errors[0] * 1000.0:.3f} / {foot_errors[1] * 1000.0:.3f} mm",
        (32, frame.shape[0] - 39), font, 0.58, (100, 255, 140), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"SIM tracking max: {tracking_error:.4f} rad",
        (32, frame.shape[0] - 15), font, 0.48, white, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"IK hand max: {diagnostics.max_hand_position_error_m * 1000.0:.3f} mm | torso: {diagnostics.torso_position_error_m * 1000.0:.3f} mm",
        (panel_width + 32, frame.shape[0] - 39), font, 0.52, white, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "green/magenta spheres: identical left/right foot anchors | RGB axes: IK targets",
        (panel_width + 32, frame.shape[0] - 15), font, 0.44, muted, 1, cv2.LINE_AA,
    )


def _draw_gmr_reference_comparison_overlay(
    frame: np.ndarray,
    panel_width: int,
    frame_index: int,
    trajectory: GmrTrajectory,
    result: UpperBodyIKResult,
    foot_errors: tuple[float, float],
    upper_delta: float,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (245, 245, 245)
    muted = (195, 205, 215)
    for x0 in (0, panel_width):
        panel = frame[16:104, x0 + 16 : min(x0 + panel_width - 16, frame.shape[1])]
        cv2.addWeighted(panel, 0.24, np.zeros_like(panel), 0.76, 0.0, panel)
    cv2.putText(frame, "Original GMR | raw PKL q", (32, 49), font, 0.70, white, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "3-Pose IK | GMR legs+neck",
        (panel_width + 32, 49), font, 0.70, white, 2, cv2.LINE_AA,
    )
    timestamp = (
        f"frame {frame_index + 1:04d}/{trajectory.frame_count}   "
        f"t={frame_index / trajectory.fps:5.2f}s"
    )
    cv2.putText(frame, timestamp, (32, 78), font, 0.52, muted, 1, cv2.LINE_AA)
    cv2.putText(frame, timestamp, (panel_width + 32, 78), font, 0.52, muted, 1, cv2.LINE_AA)
    diagnostics = result.diagnostics
    footer = frame[frame.shape[0] - 70 : frame.shape[0], :]
    cv2.addWeighted(footer, 0.24, np.zeros_like(footer), 0.76, 0.0, footer)
    cv2.putText(
        frame,
        f"FOOT MATCH L/R: {foot_errors[0] * 1000.0:.3f} / {foot_errors[1] * 1000.0:.3f} mm",
        (32, frame.shape[0] - 39), font, 0.58, (100, 255, 140), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "raw root_pos/root_rot/dof_pos | FK only, no PD",
        (32, frame.shape[0] - 15), font, 0.46, muted, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"IK hand max: {diagnostics.max_hand_position_error_m * 1000.0:.3f} mm | torso: {diagnostics.torso_position_error_m * 1000.0:.3f} mm",
        (panel_width + 32, frame.shape[0] - 39), font, 0.52, white, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"max waist+arm delta: {upper_delta:.4f} rad | RGB axes: extracted 3-pose targets",
        (panel_width + 32, frame.shape[0] - 15), font, 0.44, muted, 1, cv2.LINE_AA,
    )
