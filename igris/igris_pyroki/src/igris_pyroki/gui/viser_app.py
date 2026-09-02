"""Interactive, DDS-free Viser target and IK ghost viewer."""

from __future__ import annotations

import socket
from typing import Sequence

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose
from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
from igris_pyroki.result import IKResult
from igris_pyroki.solver import BimanualIK, load_pyroki_urdf
from igris_pyroki.workspace import FixedWaistWorkspace


class BimanualIKViewer:
    """Visualize independent hand targets and the resulting IK ghost."""

    def __init__(
        self,
        ik: BimanualIK,
        q_sdk: RobotConfiguration | Sequence[float],
        *,
        port: int = 8080,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, BimanualIK):
            raise ValueError("ik must be a BimanualIK")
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
        visual_urdf = load_pyroki_urdf(load_meshes=True)
        self.actual = ViserUrdf(
            self.server, visual_urdf, root_node_name="/igris/actual"
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/ghost",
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

        @reset.on_click
        def _reset(_event) -> None:
            current = self.ik.forward(self.configuration)
            self.left.position, self.left.wxyz = current.left.position, current.left.wxyz
            self.right.position, self.right.wxyz = current.right.position, current.right.wxyz
            self.solve_once()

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

    def solve_once(self) -> IKResult:
        left = Pose(self.left.position, self.left.wxyz)
        right = Pose(self.right.position, self.right.wxyz)
        workspace = self.workspace.check(left, right)
        if not workspace.accepted:
            self.status.value = "WORKSPACE_BLOCKED"
            self.diagnostics.value = "reasons=" + ",".join(workspace.reasons)
            current = self.ik.forward(self.configuration)
            return self.ik.solve(self.configuration, current.left, current.right)
        result = self.ik.solve(self.configuration, left, right)
        self.status.value = "SOLVED" if result.success else "IK_BLOCKED"
        self.diagnostics.value = (
            "reasons=" + (",".join(result.reasons) if result.reasons else "none")
            + f" | position={result.diagnostics.max_position_error_m:.4f} m"
            + f" | orientation={result.diagnostics.max_orientation_error_rad:.4f} rad"
            + f" | solve={result.diagnostics.solve_time_s * 1000.0:.1f} ms"
        )
        if result.success:
            self.ghost.update_cfg(self.ik.to_pyroki(result.configuration))
        return result

    def close(self) -> None:
        self.server.stop()
