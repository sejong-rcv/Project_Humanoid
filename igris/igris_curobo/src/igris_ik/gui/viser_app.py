"""Interactive, DDS-free Viser target and IK ghost viewer."""

from __future__ import annotations

import socket
from typing import Sequence

from igris_ik.assets import load_visual_urdf, urdf_configuration
from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.gui._viser_compat import viser_urdf_with_rgba
from igris_ik.ik import UpperBodyIK
from igris_ik.result import SolveResult
from igris_ik.workspace import FixedWaistWorkspace


class BimanualIKViewer:
    """Visualize independent hand and head targets and the resulting IK ghost."""

    def __init__(
        self,
        ik: UpperBodyIK,
        q_sdk: RobotConfiguration | Sequence[float],
        *,
        port: int = 8080,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, UpperBodyIK):
            raise ValueError("ik must be an UpperBodyIK")
        self.ik = ik
        self.configuration = (
            q_sdk
            if isinstance(q_sdk, RobotConfiguration)
            else RobotConfiguration.from_sdk(q_sdk)
        )
        self.workspace = FixedWaistWorkspace.igris_default()
        resolved_port = int(port)
        if resolved_port == 0:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                resolved_port = int(probe.getsockname()[1])
        if not 1 <= resolved_port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        self.server = viser.ViserServer(port=resolved_port)
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.server.scene.add_frame(
            "/igris", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        self.urdf = load_visual_urdf(load_meshes=True)
        self.actual = ViserUrdf(
            self.server, self.urdf, root_node_name="/igris/actual"
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/igris/ghost",
            rgba=(80, 190, 255, 0.35),
        )
        q_urdf = urdf_configuration(self.urdf, self.configuration)
        self.actual.update_cfg(q_urdf)
        self.ghost.update_cfg(q_urdf)

        targets = self.ik.forward(self.configuration)
        self.left = self.server.scene.add_transform_controls(
            "/igris/target_left", scale=0.12
        )
        self.right = self.server.scene.add_transform_controls(
            "/igris/target_right", scale=0.12
        )
        self.head = self.server.scene.add_transform_controls(
            "/igris/target_head", scale=0.12
        )
        self._apply_targets(targets)
        self._add_workspace_visuals()
        if self.ik.config.neck_mode == "fixed":
            self.server.gui.add_text(
                "Head target", "neck locked: this turns the waist", disabled=True
            )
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

        @self.head.on_update
        def _head_update(_event) -> None:
            self.solve_once()

        @reset.on_click
        def _reset(_event) -> None:
            self._apply_targets(self.ik.forward(self.configuration))
            self.solve_once()

    def _apply_targets(self, targets: UpperBodyTargets) -> None:
        for control, pose in (
            (self.left, targets.left),
            (self.right, targets.right),
            (self.head, targets.head),
        ):
            control.position, control.wxyz = pose.position, pose.wxyz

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

    def solve_once(self) -> SolveResult:
        left = Pose(self.left.position, self.left.wxyz)
        right = Pose(self.right.position, self.right.wxyz)
        head = Pose(self.head.position, self.head.wxyz)
        workspace = self.workspace.check(left, right)
        if not workspace.accepted:
            self.status.value = "WORKSPACE_BLOCKED"
            self.diagnostics.value = "reasons=" + ",".join(workspace.reasons)
            current = self.ik.forward(self.configuration)
            return self.ik.solve(self.configuration, current)
        result = self.ik.solve(
            self.configuration, UpperBodyTargets(left, right, head)
        )
        self.status.value = "SOLVED" if result.success else "IK_BLOCKED"
        self.diagnostics.value = (
            "reasons=" + (",".join(result.reasons) if result.reasons else "none")
            + f" | position={result.diagnostics.max_hand_position_error_m:.4f} m"
            + f" | orientation={result.diagnostics.max_hand_orientation_error_rad:.4f} rad"
            + f" | head={result.diagnostics.head_orientation_error_rad:.4f} rad"
            + f" | solve={result.diagnostics.solve_time_s * 1000.0:.1f} ms"
        )
        # solve() always returns its best configuration, so the ghost tracks every solve.
        self.ghost.update_cfg(urdf_configuration(self.urdf, result.configuration))
        return result

    def close(self) -> None:
        self.server.stop()
