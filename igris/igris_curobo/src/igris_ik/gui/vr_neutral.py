"""Read-only Viser UI for robot/VIVE neutral calibration and preview."""

from __future__ import annotations

from typing import Any

from igris_ik.assets import load_visual_urdf, urdf_configuration
from igris_ik.configuration import RobotConfiguration
from igris_ik.gui._viser_compat import (
    resolve_viser_port,
    viser_urdf_with_rgba,
)
from igris_ik.hand_ik import HandIK
from igris_ik.realtime.teleop import VRTeleopState
from igris_ik.realtime.tracker_packet import TrackerRole


class VRNeutralViewer:
    """Visualize measured, IK, and generated states without command controls."""

    control_labels = (
        "Capture robot neutral",
        "Begin VR neutral capture",
        "Capture VR neutral",
        "Start preview",
        "Reset calibration",
        "Close",
    )

    def __init__(
        self,
        ik: HandIK,
        session: Any,
        *,
        port: int = 8080,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, HandIK):
            raise ValueError("ik must be a HandIK")
        for name in (
            "status",
            "poll",
            "capture_robot_neutral",
            "begin_vr_neutral_capture",
            "capture_vr_neutral",
            "start_preview",
            "reset_calibration",
            "close",
        ):
            if not callable(getattr(session, name, None)):
                raise ValueError(f"session must provide {name}()")
        self.ik = ik
        self.session = session
        self.port = resolve_viser_port(port)
        self.url = f"http://localhost:{self.port}"
        self.close_requested = False
        self._closed = False

        self.server = viser.ViserServer(port=self.port)
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.server.scene.add_frame(
            "/igris", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        self.urdf = load_visual_urdf(load_meshes=True)
        self.measured = ViserUrdf(
            self.server,
            self.urdf,
            root_node_name="/igris/measured",
        )
        self.ik_preview = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/igris/ik",
            rgba=(255, 175, 45, 0.38),
        )
        self.generated = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/igris/generated",
            rgba=(80, 190, 255, 0.42),
        )
        initial = self.ik.default_configuration()
        q_initial = urdf_configuration(self.urdf, initial)
        self.measured.update_cfg(q_initial)
        self.ik_preview.update_cfg(q_initial)
        self.generated.update_cfg(q_initial)

        self.tracker_frames = {
            role: self.server.scene.add_frame(
                f"/trackers/{role.value}",
                axes_length=0.12,
                axes_radius=0.006,
                visible=False,
            )
            for role in TrackerRole
        }

        self.robot_state = self.server.gui.add_text(
            "Robot Neutral", "WAITING", disabled=True
        )
        self.tracker_state = self.server.gui.add_text(
            "Trackers", "no tracker packets", disabled=True
        )
        self.preview_state = self.server.gui.add_text(
            "Preview", "WAITING", disabled=True
        )
        self.blockers = self.server.gui.add_text(
            "Preview blockers", "robot_home_not_ready", disabled=True
        )
        self.diagnostics = self.server.gui.add_text(
            "Diagnostics", "not solved", disabled=True
        )
        self.capture_robot = self.server.gui.add_button(
            "Capture robot neutral", disabled=True
        )
        self.begin_vr_capture = self.server.gui.add_button(
            "Begin VR neutral capture", disabled=True
        )
        self.capture_vr = self.server.gui.add_button(
            "Capture VR neutral", disabled=True
        )
        self.start_preview = self.server.gui.add_button(
            "Start preview", disabled=True
        )
        self.reset_calibration = self.server.gui.add_button("Reset calibration")
        self.close_button = self.server.gui.add_button("Close")

        @self.capture_robot.on_click
        def _capture_robot(_event) -> None:
            self._action(self.session.capture_robot_neutral)

        @self.begin_vr_capture.on_click
        def _begin_vr(_event) -> None:
            self._action(self.session.begin_vr_neutral_capture)

        @self.capture_vr.on_click
        def _capture_vr(_event) -> None:
            self._action(self.session.capture_vr_neutral)

        @self.start_preview.on_click
        def _start_preview(_event) -> None:
            self._action(self.session.start_preview)

        @self.reset_calibration.on_click
        def _reset(_event) -> None:
            self._action(self.session.reset_calibration)

        @self.close_button.on_click
        def _close(_event) -> None:
            self.close_requested = True

        self.tick()

    def _action(self, action: Any) -> None:
        try:
            action()
        except Exception as exc:
            self.diagnostics.value = f"action_failed | {exc}"
        else:
            self.tick()

    def _progress(self) -> float:
        progress = getattr(self.session, "vr_capture_progress", None)
        return float(progress()) if callable(progress) else 0.0

    def _latest_tracker(self) -> Any | None:
        latest = getattr(self.session, "latest_tracker_receive", None)
        return latest() if callable(latest) else None

    def _generator_lag(self) -> float:
        generator = getattr(self.session, "target_generator", None)
        status = getattr(generator, "status", None)
        if callable(status):
            try:
                return float(status().generator_lag_rad)
            except RuntimeError:
                return 0.0
        return 0.0

    def tick(self) -> None:
        self.session.poll()
        status = self.session.status()
        progress = self._progress()
        self.robot_state.value = status.robot_home_state.value
        tracker_text = status.tracker_summary
        if status.state is VRTeleopState.VR_NEUTRAL_CAPTURING:
            tracker_text += f" | capture={progress * 2.0:.2f} / 2.00 s"
        self.tracker_state.value = tracker_text
        self.preview_state.value = status.state.value
        self.blockers.value = ",".join(status.blockers) if status.blockers else "none"

        fault_locked = status.state is VRTeleopState.VR_FAULT_LOCKED
        self.capture_robot.disabled = fault_locked or (
            status.state is not VRTeleopState.HOME_READY
        )
        self.begin_vr_capture.disabled = fault_locked or status.state not in (
            VRTeleopState.WAITING_FOR_TRACKERS,
            VRTeleopState.VR_NEUTRAL_CAPTURING,
        )
        self.capture_vr.disabled = fault_locked or not (
            status.state is VRTeleopState.VR_NEUTRAL_CAPTURING
            and progress >= 1.0
        )
        self.start_preview.disabled = fault_locked or (
            status.state is not VRTeleopState.PREVIEW_READY
        )
        self.reset_calibration.disabled = status.state is VRTeleopState.CLOSED

        if status.latest_lowstate is not None:
            self.measured.update_cfg(
                urdf_configuration(
                    self.urdf,
                    RobotConfiguration.from_sdk(status.latest_lowstate.q_joint),
                )
            )
        if status.latest_ik is not None:
            self.ik_preview.update_cfg(
                urdf_configuration(self.urdf, status.latest_ik.configuration)
            )
        if status.latest_generated is not None:
            self.generated.update_cfg(
                urdf_configuration(self.urdf, status.latest_generated.configuration)
            )

        receive = self._latest_tracker()
        lower_bound_age_ms = 0.0
        if receive is not None:
            lower_bound_age_ms = receive.bridge_age_ns / 1.0e6
            for role, record in receive.packet.by_role.items():
                frame = self.tracker_frames[role]
                frame.position = record.pose.position
                frame.wxyz = record.pose.wxyz
                frame.visible = record.valid
        solve_ms = (
            0.0
            if status.latest_ik is None or status.latest_ik.diagnostics is None
            else status.latest_ik.diagnostics.solve_time_s * 1000.0
        )
        self.diagnostics.value = (
            f"{status.diagnostic_text}"
            f" | lower-bound age={lower_bound_age_ms:.1f} ms"
            f" | solve={solve_ms:.1f} ms"
            f" | generator lag={self._generator_lag():.4f} rad"
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.session.close()
        finally:
            self.server.stop()
