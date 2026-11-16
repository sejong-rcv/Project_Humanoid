"""Guarded Viser interface for fixed-waist real-robot bimanual IK."""

from __future__ import annotations

from typing import Any
import math
import time

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_pyroki.geometry import Pose
from igris_pyroki.gui._viser_compat import (
    resolve_viser_port,
    viser_urdf_with_rgba,
)
from igris_pyroki.result import IKResult
from igris_pyroki.robot import (
    BimanualMotionController,
    ControlState,
    MotionState,
    ProfileSpec,
    TrajectoryLimits,
)
from igris_pyroki.solver import BimanualIK, load_pyroki_urdf
from igris_pyroki.workspace import FixedWaistWorkspace


class RealRobotViewer:
    """Display measured/commanded robots and guarded real-robot controls."""

    control_labels = (
        "Capture",
        "Activate",
        "Freeze",
        "Plan",
        "Execute",
        "Return to capture",
        "Release control",
        "Reset targets",
        "Reset fault",
        "Close",
    )

    def __init__(
        self,
        ik: BimanualIK,
        session: Any,
        *,
        motion: BimanualMotionController | Any | None = None,
        port: int = 8080,
        arm_acceleration_limit_rad_s2: float = 0.50,
        plan_position_residual_m: float = 0.005,
        plan_orientation_residual_rad: float = 0.05,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, BimanualIK):
            raise ValueError("ik must be a BimanualIK")
        self.ik = ik
        self.session = session
        self.motion = motion
        self.arm_acceleration_limit_rad_s2 = float(arm_acceleration_limit_rad_s2)
        self.plan_position_residual_m = float(plan_position_residual_m)
        self.plan_orientation_residual_rad = float(plan_orientation_residual_rad)
        self.workspace = FixedWaistWorkspace.igris_default()
        self.port = resolve_viser_port(port)
        self.url = f"http://localhost:{self.port}"
        self.close_requested = False
        self._closed = False
        self._preview_result: IKResult | None = None
        self._preview_started_s: float | None = None

        self.server = viser.ViserServer(port=self.port)
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.root = self.server.scene.add_frame(
            "/igris", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        visual_urdf = load_pyroki_urdf(load_meshes=True)
        self.actual = ViserUrdf(
            self.server, visual_urdf, root_node_name="/igris/measured"
        )
        self.imu_frame = self.server.scene.add_frame(
            "/igris/measured/visual/pelvis/waist_follower/waist_frame/torso/imu",
            position=(0.050, 0.0, 0.047),
            wxyz=(0.7071068, 0.0, 0.7071068, 0.0),
            axes_length=0.12,
            axes_radius=0.006,
            show_axes=True,
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/commanded",
            rgba=(80, 190, 255, 0.42),
        )
        self.preview = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/preview",
            rgba=(255, 175, 45, 0.35),
        )

        initial = self._current_configuration()
        q_pyroki = self.ik.to_pyroki(initial)
        self.actual.update_cfg(q_pyroki)
        self.ghost.update_cfg(q_pyroki)
        self.preview.update_cfg(q_pyroki)
        hands = self.ik.forward(initial)
        self.left = self.server.scene.add_transform_controls(
            "/igris/target_left", scale=0.12
        )
        self.right = self.server.scene.add_transform_controls(
            "/igris/target_right", scale=0.12
        )
        self.left.position, self.left.wxyz = hands.left.position, hands.left.wxyz
        self.right.position, self.right.wxyz = hands.right.position, hands.right.wxyz
        self._add_workspace_visuals()

        self.session_state = self.server.gui.add_text(
            "Session", "MONITOR", disabled=True
        )
        self.visuals = self.server.gui.add_text(
            "Robots",
            "Measured (LowState): solid | Commanded (LowCmd): blue ghost",
            disabled=True,
        )
        self.blockers = self.server.gui.add_text(
            "Activation blockers", "none", disabled=True
        )
        self.ik_status = self.server.gui.add_text("IK", "ready", disabled=True)
        self.diagnostics = self.server.gui.add_text(
            "Diagnostics", "not solved", disabled=True
        )
        self.stream = self.server.gui.add_text(
            "DDS stream", "publish=0 | misses=0", disabled=True
        )
        self.motion_status = self.server.gui.add_text(
            "Motion", "HOLD", disabled=True
        )
        self.plan_diagnostics = self.server.gui.add_text(
            "Plan diagnostics", "not planned", disabled=True
        )
        self.executor_diagnostics = self.server.gui.add_text(
            "Executor diagnostics", "not running", disabled=True
        )
        self.profile = self.server.gui.add_dropdown(
            "Profile",
            (
                "symmetric_forward",
                "symmetric_up",
                "outward_inward",
                "opposed_forward",
                "symmetric_roll",
                "symmetric_pitch",
                "symmetric_yaw",
                "opposed_roll",
                "opposed_pitch",
                "opposed_yaw",
                "mirror_circle",
                "phase_opposed_circle",
                "figure_eight",
                "lissajous_6dof",
            ),
            initial_value="symmetric_forward",
        )
        self.translation_amplitude_mm = self.server.gui.add_number(
            "Translation amplitude (mm)", 20.0, min=2.0, max=100.0, step=1.0
        )
        self.orientation_amplitude_deg = self.server.gui.add_number(
            "Orientation amplitude (deg)", 5.0, min=5.0, max=30.0, step=5.0
        )
        self.duration_s = self.server.gui.add_number(
            "Nominal duration (s)", 4.0, min=0.5, max=60.0, step=0.5
        )
        self.cycles = self.server.gui.add_number(
            "Cycles", 1, min=1, max=100, step=1
        )
        self.velocity_stage = self.server.gui.add_dropdown(
            "Joint velocity stage (rad/s)", ("0.10", "0.20", "0.30"), initial_value="0.10"
        )
        self.capture = self.server.gui.add_button("Capture", disabled=True)
        self.activate = self.server.gui.add_button("Activate", disabled=True)
        self.plan_button = self.server.gui.add_button("Plan", disabled=motion is None)
        self.preview_play = self.server.gui.add_button(
            "Preview play", disabled=True
        )
        self.execute_button = self.server.gui.add_button("Execute", disabled=True)
        self.freeze = self.server.gui.add_button("Freeze", disabled=True)
        self.return_button = self.server.gui.add_button(
            "Return to capture", disabled=True
        )
        self.release_button = self.server.gui.add_button(
            "Release control", disabled=True
        )
        self.reset_targets = self.server.gui.add_button("Reset targets")
        self.reset_fault = self.server.gui.add_button("Reset fault", disabled=True)
        self.close_button = self.server.gui.add_button("Close")

        @self.left.on_update
        def _left_update(_event) -> None:
            self._solve_from_event()

        @self.right.on_update
        def _right_update(_event) -> None:
            self._solve_from_event()

        @self.capture.on_click
        def _capture(_event) -> None:
            self._action("capture", self.session.capture)

        @self.activate.on_click
        def _activate(_event) -> None:
            self._action("activate", self.session.activate)

        @self.freeze.on_click
        def _freeze(_event) -> None:
            action = self.session.freeze_arms if self.motion is None else self.motion.freeze
            self._action("freeze", action)

        @self.plan_button.on_click
        def _plan(_event) -> None:
            if self.motion is None:
                return
            try:
                spec, limits = self._selected_profile()
                self.motion.set_spec(spec, limits)
                self.motion.start_plan()
                self.tick()
            except Exception as exc:
                self.diagnostics.value = f"reasons=plan_failed | {exc}"

        @self.preview_play.on_click
        def _preview_play(_event) -> None:
            self._preview_started_s = time.monotonic()

        @self.execute_button.on_click
        def _execute(_event) -> None:
            if self.motion is not None:
                self._action("execute", self.motion.execute)

        @self.return_button.on_click
        def _return(_event) -> None:
            if self.motion is not None:
                self._action("return", self.motion.return_to_capture)

        @self.release_button.on_click
        def _release(_event) -> None:
            if self.motion is not None:
                self._action("release", self.motion.release_control)

        for control in (
            self.profile,
            self.translation_amplitude_mm,
            self.orientation_amplitude_deg,
            self.duration_s,
            self.cycles,
            self.velocity_stage,
        ):
            control.on_update(self._invalidate_motion_settings)

        @self.reset_targets.on_click
        def _reset_targets(_event) -> None:
            self.reset_target_controls()

        @self.reset_fault.on_click
        def _reset_fault(_event) -> None:
            self._action("reset_fault", self.session.reset_fault)

        @self.close_button.on_click
        def _close(_event) -> None:
            self.close_requested = True

        self.tick()

    def _current_configuration(self) -> RobotConfiguration:
        frame = self.session.latest_command_frame()
        if frame is not None:
            return RobotConfiguration.from_sdk(frame.q)
        state = self.session.latest_lowstate()
        if state is not None:
            return RobotConfiguration.from_sdk(state.q_joint)
        return self.ik.default_configuration()

    def _add_workspace_visuals(self) -> None:
        colors = {"left": (60, 170, 255), "right": (255, 150, 60)}
        for side, config in self.workspace.sides.items():
            root = f"/igris/workspace/{side}"
            color = colors[side]
            self.server.scene.add_icosphere(
                f"{root}/max_reach",
                radius=config.max_radius_m,
                position=config.shoulder_xyz_m,
                color=color,
                wireframe=True,
                opacity=0.18,
            )
            self.server.scene.add_icosphere(
                f"{root}/min_reach",
                radius=config.min_radius_m,
                position=config.shoulder_xyz_m,
                color=color,
                wireframe=True,
                opacity=0.25,
            )
            self.server.scene.add_box(
                f"{root}/bounds",
                dimensions=config.upper_xyz_m - config.lower_xyz_m,
                position=(config.upper_xyz_m + config.lower_xyz_m) / 2.0,
                color=color,
                wireframe=True,
                opacity=0.12,
            )

    def _solve_from_event(self) -> None:
        try:
            self.solve_once()
        except Exception as exc:
            self.ik_status.value = "IK_ERROR"
            self.diagnostics.value = f"reasons=internal_error | {exc}"

    def solve_once(self) -> IKResult | None:
        left = Pose(self.left.position, self.left.wxyz)
        right = Pose(self.right.position, self.right.wxyz)
        workspace = self.workspace.check(left, right)
        if not workspace.accepted:
            self.ik_status.value = "WORKSPACE_BLOCKED"
            self.diagnostics.value = "reasons=" + ",".join(workspace.reasons)
            return None
        result = self.ik.solve(self._current_configuration(), left, right)
        diagnostics = result.diagnostics
        self.ik_status.value = "SOLVED" if result.success else "IK_BLOCKED"
        self.diagnostics.value = (
            "reasons=" + (",".join(result.reasons) if result.reasons else "none")
            + f" | position={diagnostics.max_position_error_m:.4f} m"
            + f" | orientation={diagnostics.max_orientation_error_rad:.4f} rad"
            + f" | solve={diagnostics.solve_time_s * 1000.0:.1f} ms"
        )
        if result.success:
            self._preview_result = result
            self.preview.update_cfg(self.ik.to_pyroki(result.configuration))
        return result

    def _selected_profile(self) -> tuple[ProfileSpec, TrajectoryLimits]:
        name = str(self.profile.value)
        translation = float(self.translation_amplitude_mm.value) / 1000.0
        orientation = math.radians(float(self.orientation_amplitude_deg.value))
        duration = float(self.duration_s.value)
        cycles = int(self.cycles.value)
        common = {"duration_s": duration, "cycles": cycles}
        if name == "symmetric_forward":
            spec = ProfileSpec.symmetric_translation(axis="x", amplitude_m=translation, **common)
        elif name == "symmetric_up":
            spec = ProfileSpec.symmetric_translation(axis="z", amplitude_m=translation, **common)
        elif name == "outward_inward":
            spec = ProfileSpec.outward_inward(amplitude_m=translation, **common)
        elif name == "opposed_forward":
            spec = ProfileSpec.opposed_translation(axis="x", amplitude_m=translation, **common)
        elif name.startswith("symmetric_"):
            spec = ProfileSpec.symmetric_orientation(
                axis=name.removeprefix("symmetric_"), amplitude_rad=orientation, **common
            )
        elif name.startswith("opposed_"):
            spec = ProfileSpec.opposed_orientation(
                axis=name.removeprefix("opposed_"), amplitude_rad=orientation, **common
            )
        elif name == "mirror_circle":
            spec = ProfileSpec.mirror_circle(radius_m=translation / 2.0, **common)
        elif name == "phase_opposed_circle":
            spec = ProfileSpec.phase_opposed_circle(radius_m=translation / 2.0, **common)
        elif name == "figure_eight":
            spec = ProfileSpec.figure_eight(
                amplitude_m=(translation, translation * 0.6),
                orientation_amplitude_rad=orientation,
                **common,
            )
        else:
            spec = ProfileSpec.lissajous_6dof(
                position_amplitude_m=(translation, translation * 0.6, translation * 0.8),
                rpy_amplitude_rad=(orientation, orientation * 0.67, orientation * 0.33),
                **common,
            )
        return spec, TrajectoryLimits(
            max_joint_velocity_rad_s=float(self.velocity_stage.value),
            max_joint_acceleration_rad_s2=self.arm_acceleration_limit_rad_s2,
            max_position_residual_m=self.plan_position_residual_m,
            max_orientation_residual_rad=self.plan_orientation_residual_rad,
        )

    def _invalidate_motion_settings(self, _event=None) -> None:
        if self.motion is None:
            return
        try:
            spec, limits = self._selected_profile()
            self.motion.set_spec(spec, limits)
            self._preview_started_s = None
        except RuntimeError as exc:
            self.diagnostics.value = f"reasons=settings_locked | {exc}"
        except Exception as exc:
            self.diagnostics.value = f"reasons=invalid_profile | {exc}"

    def reset_target_controls(self) -> None:
        current = self.ik.forward(self._current_configuration())
        self.left.position, self.left.wxyz = current.left.position, current.left.wxyz
        self.right.position, self.right.wxyz = current.right.position, current.right.wxyz
        self.solve_once()

    def _update_root_orientation(self, imu_rpy: np.ndarray | None) -> None:
        if imu_rpy is None:
            return
        roll, pitch, yaw = (float(value) for value in imu_rpy)
        half_roll = roll / 2.0
        half_pitch = pitch / 2.0
        half_yaw = yaw / 2.0
        cr, sr = math.cos(half_roll), math.sin(half_roll)
        cp, sp = math.cos(half_pitch), math.sin(half_pitch)
        cy, sy = math.cos(half_yaw), math.sin(half_yaw)
        self.root.wxyz = (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )

    def tick(self) -> None:
        self.session.poll()
        if self.motion is not None:
            self.motion.poll()
        status = self.session.status()
        state = self.session.latest_lowstate()
        if state is not None:
            self._update_root_orientation(state.imu_rpy)
            self.actual.update_cfg(
                self.ik.to_pyroki(RobotConfiguration.from_sdk(state.q_joint))
            )
        frame = self.session.latest_command_frame()
        if frame is not None:
            self.ghost.update_cfg(
                self.ik.to_pyroki(RobotConfiguration.from_sdk(frame.q))
            )

        motion_status = None if self.motion is None else self.motion.status()
        if motion_status is not None:
            self.motion_status.value = (
                f"{motion_status.state.value} | progress={motion_status.progress * 100.0:.1f}%"
            )
            if motion_status.planned_duration_s is not None:
                self.plan_diagnostics.value = (
                    f"duration={motion_status.planned_duration_s:.2f} s"
                    f" | position={motion_status.max_position_residual_m * 1000.0:.1f} mm"
                    f" | orientation={motion_status.max_orientation_residual_rad:.3f} rad"
                    f" | q_vel={motion_status.max_joint_velocity_rad_s:.3f} rad/s"
                    f" | q_acc={motion_status.max_joint_acceleration_rad_s2:.3f} rad/s²"
                )
            if motion_status.executor is not None:
                executor = motion_status.executor
                rate = "--" if executor.effective_update_rate_hz is None else f"{executor.effective_update_rate_hz:.1f}"
                self.executor_diagnostics.value = (
                    f"update={rate} Hz | skipped={executor.skipped_samples}"
                    f" | selected late={executor.max_lateness_s * 1000.0:.1f} ms"
                    f" | original late={executor.max_original_lateness_s * 1000.0:.1f} ms"
                    f" | submit={executor.max_submit_duration_s * 1000.0:.1f} ms"
                )
            plan = self.motion.planned_trajectory()
            if plan is not None and self._preview_started_s is not None:
                elapsed = time.monotonic() - self._preview_started_s
                index = min(int(elapsed * plan.command.rate_hz), plan.command.full_q.shape[0] - 1)
                self.preview.update_cfg(
                    self.ik.to_pyroki(RobotConfiguration.from_sdk(plan.command.full_q[index]))
                )
                if index == plan.command.full_q.shape[0] - 1:
                    self._preview_started_s = None

        self.session_state.value = status.state.value
        self.blockers.value = ",".join(status.blockers) if status.blockers else "none"
        lowcmd_age = "--" if status.lowcmd_age_s is None else f"{status.lowcmd_age_s * 1000.0:.1f}"
        lowstate_age = "--" if status.lowstate_age_s is None else f"{status.lowstate_age_s * 1000.0:.1f}"
        tracking = ""
        if state is not None and frame is not None:
            fixed_error = float(
                np.max(np.abs(state.q_joint[FIXED_SDK_INDICES] - frame.q[FIXED_SDK_INDICES]))
            )
            arm_error = float(
                np.max(np.abs(state.q_joint[ARM_SDK_INDICES] - frame.q[ARM_SDK_INDICES]))
            )
            tracking = (
                f" | fixed q error={fixed_error:.4f} rad"
                f" | arm q error={arm_error:.4f} rad"
            )
        self.stream.value = (
            f"actual={'--' if status.publish_rate_hz is None else f'{status.publish_rate_hz:.1f}'} Hz"
            f" | publish={status.publish_count} | misses={status.deadline_miss_count}"
            f" | recent misses={status.recent_deadline_miss_count}"
            f" | LowCmd age={lowcmd_age} ms | LowState age={lowstate_age} ms"
            f"{tracking}"
        )
        self.capture.disabled = not (
            status.state is ControlState.MONITOR
            and "lowcmd_missing" not in status.blockers
            and "lowstate_missing" not in status.blockers
        )
        self.activate.disabled = not (
            status.state is ControlState.READY
            and self.session.enable_lowcmd
            and "lowcmd_disabled" not in status.blockers
        )
        if motion_status is None:
            self.freeze.disabled = status.state is not ControlState.ACTIVE
        else:
            self.plan_button.disabled = motion_status.state in (
                MotionState.PLANNING, MotionState.EXECUTING, MotionState.RETURNING
            )
            self.preview_play.disabled = motion_status.state is not MotionState.PREVIEW_READY
            self.execute_button.disabled = not (
                status.state is ControlState.ACTIVE
                and motion_status.state is MotionState.PREVIEW_READY
                and status.recent_deadline_miss_count == 0
            )
            self.freeze.disabled = motion_status.state not in (
                MotionState.EXECUTING, MotionState.RETURNING
            )
            self.return_button.disabled = not (
                status.state is ControlState.ACTIVE
                and motion_status.state in (
                    MotionState.ABORTED, MotionState.COMPLETE, MotionState.PREVIEW_READY
                )
            )
            self.release_button.disabled = not (
                status.state is ControlState.ACTIVE
                and motion_status.state is MotionState.COMPLETE
                and motion_status.return_completed
                and status.recent_deadline_miss_count == 0
            )
        self.reset_fault.disabled = status.state is not ControlState.FAULT_LOCKED

    def _action(self, label: str, action) -> None:
        try:
            action()
            self.tick()
        except Exception as exc:
            self.diagnostics.value = f"reasons={label}_failed | {exc}"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.motion is not None:
                self.motion.close()
            self.session.close()
        finally:
            self.server.stop()
