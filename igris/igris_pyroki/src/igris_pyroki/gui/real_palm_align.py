"""Read-only LowState/IMU palm-orientation preview in Viser."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import WRIST_SDK_INDICES
from igris_pyroki.gui._viser_compat import resolve_viser_port, viser_urdf_with_rgba
from igris_pyroki.palm_alignment import ground_parallel_palm_targets
from igris_pyroki.palm_contact import PalmContactModel
from igris_pyroki.solver import load_pyroki_urdf
from igris_pyroki.wrist_orientation import WristOrientationIK


_ELBOW_SDK_INDICES = (18, 25)
_ELBOW_PREVIEW_RAD = -math.pi / 3.0

_FRAME_COLORS = {
    "wrist_seed_left": (20, 70, 180),
    "wrist_seed_right": (90, 200, 255),
    "current_left": (0, 120, 70),
    "current_right": (90, 240, 180),
    "target_left": (150, 0, 190),
    "target_right": (255, 120, 220),
    "solved_left": (220, 80, 0),
    "solved_right": (255, 190, 80),
}


class RealPalmAlignmentViewer:
    """Show measured palms and ground-parallel wrist IK without commands."""

    def __init__(
        self,
        ik: WristOrientationIK,
        contact: PalmContactModel,
        monitor: Any,
        *,
        port: int = 8080,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, WristOrientationIK):
            raise ValueError("ik must be a WristOrientationIK")
        if not isinstance(contact, PalmContactModel):
            raise ValueError("contact must be a PalmContactModel")
        if not hasattr(monitor, "latest_lowstate") or not hasattr(monitor, "close"):
            raise ValueError("monitor must provide latest_lowstate and close")
        self.ik = ik
        self.contact = contact
        self.monitor = monitor
        self.close_requested = False
        self._closed = False
        self.last_result = None
        self.port = resolve_viser_port(port)
        self.url = f"http://localhost:{self.port}"

        self.server = viser.ViserServer(port=self.port)
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.root = self.server.scene.add_frame(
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
            root_node_name="/igris/wrist_only_ik",
            rgba=(255, 175, 45, 0.35),
        )
        q0 = self.ik.default_configuration()
        q_pyroki = self.ik.to_pyroki(q0)
        self.actual.update_cfg(q_pyroki)
        self.ghost.update_cfg(q_pyroki)

        self.wrist_seed_left = self._add_role_frame("wrist_seed_left")
        self.wrist_seed_right = self._add_role_frame("wrist_seed_right")
        self.current_left = self._add_role_frame("current_left")
        self.current_right = self._add_role_frame("current_right")
        self.target_left = self._add_role_frame("target_left")
        self.target_right = self._add_role_frame("target_right")
        self.solved_left = self._add_role_frame("solved_left")
        self.solved_right = self._add_role_frame("solved_right")
        self.mode = self.server.gui.add_text(
            "Mode", "read-only | no LowCmd publisher", disabled=True
        )
        self.frame_legend = self.server.gui.add_text(
            "Frames",
            (
                "Wrist seed: blue | Current contact: green | "
                "Target contact: magenta | Solved contact: orange | "
                "left=dark, right=light"
            ),
            disabled=True,
        )
        self.imu_status = self.server.gui.add_text(
            "IMU", "waiting for LowState", disabled=True
        )
        self.diagnostics = self.server.gui.add_text(
            "IK", "waiting for LowState", disabled=True
        )
        self.close_button = self.server.gui.add_button("Close")

        @self.close_button.on_click
        def _close(_event) -> None:
            self.close_requested = True

    @staticmethod
    def _set_frame(handle: Any, pose) -> None:
        handle.position = pose.position
        handle.wxyz = pose.wxyz

    def _add_role_frame(self, role: str) -> Any:
        return self.server.scene.add_frame(
            f"/igris/frames/{role}",
            axes_length=0.075,
            axes_radius=0.0035,
            origin_radius=0.008,
            origin_color=_FRAME_COLORS[role],
            show_axes=True,
        )

    def tick(self) -> None:
        state = self.monitor.latest_lowstate()
        if state is None:
            self.imu_status.value = "waiting for LowState"
            self.diagnostics.value = "reasons=lowstate_unavailable"
            return
        measured = RobotConfiguration.from_sdk(state.q_joint)
        self.actual.update_cfg(self.ik.to_pyroki(measured))
        if state.imu_wxyz is None:
            self.imu_status.value = "unavailable"
            self.diagnostics.value = "reasons=imu_unavailable"
            return

        self.root.wxyz = state.imu_wxyz
        preview_q = measured.q_sdk.copy()
        preview_q[list(_ELBOW_SDK_INDICES)] = _ELBOW_PREVIEW_RAD
        preview = RobotConfiguration.from_sdk(preview_q)
        wrists = self.ik.forward(preview)
        self._set_frame(self.wrist_seed_left, wrists.left)
        self._set_frame(self.wrist_seed_right, wrists.right)
        palms = self.contact.palms_from_wrists(wrists)
        try:
            targets = ground_parallel_palm_targets(
                palms, pelvis_wxyz=state.imu_wxyz
            )
        except ValueError as exc:
            self.imu_status.value = "valid"
            self.diagnostics.value = f"reasons=alignment_invalid | {exc}"
            return
        self._set_frame(self.current_left, palms.left)
        self._set_frame(self.current_right, palms.right)
        self._set_frame(self.target_left, targets.left)
        self._set_frame(self.target_right, targets.right)

        target_wrists = self.contact.wrists_from_palms(targets)
        result = self.ik.solve(
            preview, target_wrists.left, target_wrists.right
        )
        self.last_result = result
        self.ghost.update_cfg(self.ik.to_pyroki(result.configuration))
        solved_wrists = self.ik.forward(result.configuration)
        solved_palms = self.contact.palms_from_wrists(solved_wrists)
        self._set_frame(self.solved_left, solved_palms.left)
        self._set_frame(self.solved_right, solved_palms.right)
        wrist_delta_deg = math.degrees(
            float(
                np.max(
                    np.abs(
                        result.configuration.q_sdk[WRIST_SDK_INDICES]
                        - preview.q_sdk[WRIST_SDK_INDICES]
                    )
                )
            )
        )
        residual_deg = math.degrees(
            result.diagnostics.max_orientation_error_rad
        )
        imu_detail = ""
        if state.imu_rpy is not None:
            roll, pitch, yaw = (
                math.degrees(float(value)) for value in state.imu_rpy
            )
            imu_detail = f" | pelvis rpy=({roll:.1f}, {pitch:.1f}, {yaw:.1f}) deg"
        self.imu_status.value = (
            "valid | elbows=-60 deg | palm +X inward | thumbless edge level"
            + imu_detail
        )
        if result.success:
            self.diagnostics.value = (
                f"ready | wrist delta max={wrist_delta_deg:.1f} deg | "
                f"ori={residual_deg:.3f} deg"
            )
        else:
            reasons = ",".join(result.reasons) or "solver_invalid"
            self.diagnostics.value = (
                f"best effort | reasons={reasons} | "
                f"wrist delta max={wrist_delta_deg:.1f} deg | "
                f"ori={residual_deg:.1f} deg"
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.monitor.close()
        self.server.stop()
