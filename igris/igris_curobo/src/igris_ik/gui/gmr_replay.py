"""Viser playback of GMR reference and three-pose IK reconstruction."""

from __future__ import annotations

import socket
from collections.abc import Sequence

from igris_ik.assets import load_visual_urdf, urdf_configuration
from igris_ik.gmr import GmrTrajectory, GmrUpperBodyReplay
from igris_ik.gui._viser_compat import viser_urdf_with_rgba
from igris_ik.ik import UpperBodyIK
from igris_ik.result import SolveResult


def _port(value: int) -> int:
    port = int(value)
    if port == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    return port


class GmrReplayViewer:
    """Show GMR reference and reconstructed upper-body IK output at the recorded root."""

    def __init__(
        self,
        ik: UpperBodyIK,
        trajectory: GmrTrajectory,
        *,
        port: int = 8080,
        results: Sequence[SolveResult] | None = None,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, UpperBodyIK):
            raise ValueError("ik must be an UpperBodyIK")
        if not isinstance(trajectory, GmrTrajectory):
            raise ValueError("trajectory must be a GmrTrajectory")
        self.ik = ik
        self.trajectory = trajectory
        self.replay = GmrUpperBodyReplay(ik, trajectory)
        self.results = None if results is None else tuple(results)
        if self.results is not None and len(self.results) != trajectory.frame_count:
            raise ValueError("results length must match trajectory frame count")
        self.server = viser.ViserServer(port=_port(port))
        self.server.scene.add_grid("/world/ground", width=4.0, height=4.0)
        root = trajectory.root_pose(0)
        self.root = self.server.scene.add_frame(
            "/world/igris",
            position=root.position,
            wxyz=root.wxyz,
            show_axes=False,
        )
        self.urdf = load_visual_urdf(load_meshes=True)
        self.reference = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/world/igris/gmr_reference",
            rgba=(210, 210, 210, 0.32),
        )
        self.reconstructed = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/world/igris/ik_reconstructed",
            rgba=(60, 170, 255, 0.72),
        )
        self.target_frames = {
            name: self.server.scene.add_frame(
                f"/world/igris/targets/{name}", axes_length=0.08, axes_radius=0.004
            )
            for name in ("head", "left", "right")
        }
        self.playing = self.server.gui.add_checkbox("Play", initial_value=False)
        self.frame = self.server.gui.add_slider(
            "Frame",
            min=0,
            max=trajectory.frame_count - 1,
            step=1,
            initial_value=0,
        )
        self.speed = self.server.gui.add_slider(
            "Speed", min=0.1, max=2.0, step=0.1, initial_value=1.0
        )
        self.status = self.server.gui.add_text("IK", "ready", disabled=True)
        self.diagnostics = self.server.gui.add_text(
            "Diagnostics", "not solved", disabled=True
        )
        self._shown_frame = -1

        @self.frame.on_update
        def _frame_update(_event) -> None:
            self.show_frame(int(self.frame.value))

        self.show_frame(0)

    def show_frame(self, frame: int) -> SolveResult:
        index = self.trajectory._index(frame)
        if index < self._shown_frame:
            self.replay.reset()
        reference = self.trajectory.configuration(index)
        targets = self.replay.targets(index)
        result = (
            self.replay.solve_frame(index)
            if self.results is None
            else self.results[index]
        )
        root = self.trajectory.root_pose(index)
        self.root.position = root.position
        self.root.wxyz = root.wxyz
        self.reference.update_cfg(urdf_configuration(self.urdf, reference))
        self.reconstructed.update_cfg(
            urdf_configuration(self.urdf, result.configuration)
        )
        for name, pose in (
            ("head", targets.head),
            ("left", targets.left),
            ("right", targets.right),
        ):
            self.target_frames[name].position = pose.position
            self.target_frames[name].wxyz = pose.wxyz
        self.status.value = "SOLVED" if result.success else "IK_BLOCKED"
        diagnostics = result.diagnostics
        self.diagnostics.value = (
            "reasons=" + (",".join(result.reasons) if result.reasons else "none")
            + f" | head={diagnostics.head_orientation_error_rad:.4f} rad"
            + f" | hands={diagnostics.max_hand_position_error_m:.4f} m"
            + f" | solve={diagnostics.solve_time_s * 1000.0:.1f} ms"
        )
        self._shown_frame = index
        if int(self.frame.value) != index:
            self.frame.value = index
        return result

    def advance(self) -> SolveResult:
        next_frame = (self._shown_frame + 1) % self.trajectory.frame_count
        if next_frame == 0:
            self.replay.reset()
        return self.show_frame(next_frame)

    def close(self) -> None:
        self.server.stop()
