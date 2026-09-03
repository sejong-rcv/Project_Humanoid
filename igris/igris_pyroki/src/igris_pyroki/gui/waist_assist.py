"""DDS-free Viser UI for waist-assisted bimanual IK."""

from __future__ import annotations

import math
import socket
import time
from typing import Sequence

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
from igris_pyroki.result import WaistAssistIKResult
from igris_pyroki.solver import load_pyroki_urdf
from igris_pyroki.waist_assist import WaistAssistedBimanualIK


class WaistAssistedIKViewer:
    """Visualize dual wrist targets and an arm-first waist-assisted ghost."""

    def __init__(
        self,
        ik: WaistAssistedBimanualIK,
        q_sdk: RobotConfiguration | Sequence[float],
        *,
        port: int = 8080,
        palm_ramp_s: float = 0.50,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, WaistAssistedBimanualIK):
            raise ValueError("ik must be a WaistAssistedBimanualIK")
        if not math.isfinite(float(palm_ramp_s)) or palm_ramp_s <= 0.0:
            raise ValueError("palm_ramp_s must be finite and positive")
        self.ik = ik
        self.configuration = (
            q_sdk
            if isinstance(q_sdk, RobotConfiguration)
            else RobotConfiguration.from_sdk(q_sdk)
        )
        resolved_port = int(port)
        if resolved_port == 0:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                resolved_port = int(probe.getsockname()[1])
        if not 1 <= resolved_port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        self.port = resolved_port
        self.url = f"http://localhost:{self.port}"
        self.server = viser.ViserServer(port=self.port)
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.server.scene.add_frame(
            "/igris", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        visual_urdf = load_pyroki_urdf(load_meshes=True)
        self.actual = ViserUrdf(
            self.server, visual_urdf, root_node_name="/igris/nominal"
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/waist_assisted_ghost",
            rgba=(80, 190, 255, 0.35),
        )
        q_pyroki = self.ik.to_pyroki(self.configuration)
        self.actual.update_cfg(q_pyroki)
        self.ghost.update_cfg(q_pyroki)

        hands = self.ik.forward(self.configuration)
        self.left = self.server.scene.add_transform_controls(
            "/igris/target_left", scale=0.12
        )
        self.right = self.server.scene.add_transform_controls(
            "/igris/target_right", scale=0.12
        )
        self.left.position, self.left.wxyz = hands.left.position, hands.left.wxyz
        self.right.position, self.right.wxyz = hands.right.position, hands.right.wxyz
        self._add_workspace_visuals()

        self.palm_facing = self.server.gui.add_checkbox(
            "Palm-facing", initial_value=True
        )
        self.palm_max_weight = self.server.gui.add_slider(
            "Palm-facing weight",
            min=0.0,
            max=1.0,
            step=0.05,
            initial_value=1.0,
        )
        self.palm_facing_weight = 1.0
        self._palm_goal_weight = 1.0
        self._palm_ramp_s = float(palm_ramp_s)
        self._last_tick_s = time.monotonic()
        self.status = self.server.gui.add_text("IK", "ready", disabled=True)
        self.diagnostics = self.server.gui.add_text(
            "Diagnostics", "not solved", disabled=True
        )
        reset = self.server.gui.add_button("Reset targets")

        @self.left.on_update
        def _left_update(_event) -> None:
            self.solve_once()

        @self.right.on_update
        def _right_update(_event) -> None:
            self.solve_once()

        @self.palm_facing.on_update
        def _palm_toggle(_event) -> None:
            self.set_palm_facing(bool(self.palm_facing.value))

        @self.palm_max_weight.on_update
        def _palm_weight(_event) -> None:
            if self.palm_facing.value:
                self._palm_goal_weight = float(self.palm_max_weight.value)

        @reset.on_click
        def _reset(_event) -> None:
            current = self.ik.forward(self.configuration)
            self.left.position, self.left.wxyz = current.left.position, current.left.wxyz
            self.right.position, self.right.wxyz = current.right.position, current.right.wxyz
            self.ik.reset(self.configuration)
            self.solve_once()

        # Palm-facing is the normal bimanual mode. Solve once during startup so
        # the first rendered ghost already satisfies the relation.
        self.solve_once()

    def set_palm_facing(self, enabled: bool) -> None:
        """Set the ramp goal without bypassing the solver's soft constraint."""

        if type(enabled) is not bool:
            raise ValueError("enabled must be bool")
        self._palm_goal_weight = (
            float(self.palm_max_weight.value) if enabled else 0.0
        )
        self._last_tick_s = time.monotonic()

    def tick(self, *, dt_s: float | None = None) -> bool:
        """Advance the palm-facing ramp and resolve only when weight changes."""

        if dt_s is None:
            now = time.monotonic()
            elapsed = now - self._last_tick_s
            self._last_tick_s = now
        else:
            elapsed = float(dt_s)
            if not math.isfinite(elapsed) or elapsed < 0.0:
                raise ValueError("dt_s must be finite and non-negative")
            self._last_tick_s = time.monotonic()
        difference = self._palm_goal_weight - self.palm_facing_weight
        if abs(difference) < 1e-12 or elapsed == 0.0:
            return False
        step = elapsed / self._palm_ramp_s
        self.palm_facing_weight += math.copysign(min(abs(difference), step), difference)
        self.solve_once()
        return True

    def _add_workspace_visuals(self) -> None:
        colors = {"left": (60, 170, 255), "right": (255, 150, 60)}
        for side, config in self.ik.workspace.sides.items():
            self.server.scene.add_icosphere(
                f"/igris/workspace/{side}/max_reach",
                radius=config.max_radius_m,
                position=config.shoulder_xyz_m,
                color=colors[side],
                wireframe=True,
                opacity=0.14,
            )

    def solve_once(self) -> WaistAssistIKResult:
        targets = HandPoses(
            left=Pose(self.left.position, self.left.wxyz),
            right=Pose(self.right.position, self.right.wxyz),
        )
        workspace = self.ik.workspace.check(targets.left, targets.right)
        result = self.ik.solve(
            self.configuration,
            targets,
            palm_facing_weight=self.palm_facing_weight,
        )
        self.status.value = "SOLVED" if result.success else "IK_BLOCKED"
        reasons = result.reasons
        workspace_status = (
            "inside"
            if workspace.accepted
            else "advisory:" + ",".join(workspace.reasons)
        )
        diagnostics = result.diagnostics
        self.diagnostics.value = (
            "reasons=" + (",".join(reasons) if reasons else "none")
            + f" | fixed-waist workspace={workspace_status}"
            + f" | reach={diagnostics.max_reach_ratio:.3f}"
            + f" | pitch assist={diagnostics.pitch_assistance:.3f}"
            + f" | waist yaw={diagnostics.waist_yaw_rad:.4f} rad"
            + f" | waist pitch={diagnostics.waist_pitch_rad:.4f} rad"
            + f" | palm weight={diagnostics.palm_facing_weight:.3f}"
            + f" | palm normal angle={diagnostics.palm_angle_error_rad:.4f} rad"
            + f" | finger alignment={diagnostics.finger_alignment_error_rad:.4f} rad"
            + f" | hand separation={diagnostics.hand_separation_m:.4f} m"
            + f" | position={diagnostics.max_position_error_m:.4f} m"
            + f" | orientation={diagnostics.max_orientation_error_rad:.4f} rad"
            + f" | solve={diagnostics.solve_time_s * 1000.0:.1f} ms"
        )
        if result.success:
            self.ghost.update_cfg(self.ik.to_pyroki(result.configuration))
        return result

    def close(self) -> None:
        self.server.stop()
