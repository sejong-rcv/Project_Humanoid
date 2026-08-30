"""Guarded Viser interface for fixed-waist real-robot bimanual IK."""

from __future__ import annotations

from typing import Any

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_pyroki.geometry import Pose
from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
from igris_pyroki.gui.gmr_replay import _port
from igris_pyroki.result import IKResult
from igris_pyroki.robot import ControlState
from igris_pyroki.solver import BimanualIK, load_pyroki_urdf
from igris_pyroki.workspace import FixedWaistWorkspace


class RealRobotViewer:
    """Display measured/commanded robots and guarded real-robot controls."""

    control_labels = (
        "Capture",
        "Activate",
        "Freeze arms",
        "Reset targets",
        "Reset fault",
        "Close",
    )

    def __init__(
        self,
        ik: BimanualIK,
        session: Any,
        *,
        port: int = 8080,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, BimanualIK):
            raise ValueError("ik must be a BimanualIK")
        self.ik = ik
        self.session = session
        self.workspace = FixedWaistWorkspace.igris_default()
        self.port = _port(port)
        self.url = f"http://localhost:{self.port}"
        self.close_requested = False
        self._closed = False
        self._preview_result: IKResult | None = None

        self.server = viser.ViserServer(port=self.port)
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.server.scene.add_frame(
            "/igris", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        visual_urdf = load_pyroki_urdf(load_meshes=True)
        self.actual = ViserUrdf(
            self.server, visual_urdf, root_node_name="/igris/measured"
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/commanded",
            rgba=(80, 190, 255, 0.42),
        )

        initial = self._current_configuration()
        q_pyroki = self.ik.to_pyroki(initial)
        self.actual.update_cfg(q_pyroki)
        self.ghost.update_cfg(q_pyroki)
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
        self.capture = self.server.gui.add_button("Capture", disabled=True)
        self.activate = self.server.gui.add_button("Activate", disabled=True)
        self.freeze = self.server.gui.add_button("Freeze arms", disabled=True)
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
            self._action("freeze", self.session.freeze_arms)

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
            self.ghost.update_cfg(self.ik.to_pyroki(result.configuration))
            self.session.submit_ik(result)
        return result

    def reset_target_controls(self) -> None:
        current = self.ik.forward(self._current_configuration())
        self.left.position, self.left.wxyz = current.left.position, current.left.wxyz
        self.right.position, self.right.wxyz = current.right.position, current.right.wxyz
        self.solve_once()

    def tick(self) -> None:
        self.session.poll()
        status = self.session.status()
        state = self.session.latest_lowstate()
        if state is not None:
            self.actual.update_cfg(
                self.ik.to_pyroki(RobotConfiguration.from_sdk(state.q_joint))
            )
        frame = self.session.latest_command_frame()
        if frame is not None and (
            status.state is ControlState.ACTIVE or self._preview_result is None
        ):
            self.ghost.update_cfg(
                self.ik.to_pyroki(RobotConfiguration.from_sdk(frame.q))
            )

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
            f"publish={status.publish_count} | misses={status.deadline_miss_count}"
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
        self.freeze.disabled = status.state is not ControlState.ACTIVE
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
            self.session.close()
        finally:
            self.server.stop()
