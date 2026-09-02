"""DDS-free Viser interaction for live hand-to-object grasp teleoperation."""

from __future__ import annotations

import math
import socket
import time
from typing import Callable, Sequence

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose, UpperBodyPoses
from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
from igris_pyroki.live_grasp import (
    LiveGraspInput,
    LiveGraspMode,
    LiveGraspResult,
    LiveGraspTeleopSession,
)
from igris_pyroki.object_pose import ObjectPoseSample
from igris_pyroki.realtime.transforms import compose_pose, inverse_pose, relative_pose
from igris_pyroki.solver import load_pyroki_urdf
from igris_pyroki.upper_body import UpperBodyIK
from igris_pyroki.vr_object_fusion import VrControllerSample


ROLE_COLORS = {
    "controller": {"left": (20, 70, 210), "right": (100, 190, 255)},
    "contact": {"left": (190, 30, 45), "right": (255, 115, 125)},
    "raw": {"left": (95, 35, 180), "right": (195, 140, 255)},
    "solved": {"left": (0, 120, 70), "right": (90, 225, 160)},
    "object": {"measured": (0, 145, 155), "desired": (255, 115, 20)},
    "chest": (105, 115, 130),
}


class ViserLiveGraspSource:
    """Sample ideal chest, controller, and measured marker handles atomically."""

    def __init__(
        self,
        chest_handle,
        left_handle,
        right_handle,
        marker_handle,
        *,
        clock: Callable[[], float] = time.monotonic,
        vr_session_id: str = "viser-live-vr",
        object_source: str = "viser-live-object",
    ) -> None:
        if not callable(clock):
            raise ValueError("clock must be callable")
        for name, handle in (
            ("chest_handle", chest_handle),
            ("left_handle", left_handle),
            ("right_handle", right_handle),
            ("marker_handle", marker_handle),
        ):
            if not hasattr(handle, "position") or not hasattr(handle, "wxyz"):
                raise ValueError(f"{name} must provide position and wxyz")
        if not isinstance(vr_session_id, str) or not vr_session_id:
            raise ValueError("vr_session_id must be a non-empty string")
        if not isinstance(object_source, str) or not object_source:
            raise ValueError("object_source must be a non-empty string")
        self.chest_handle = chest_handle
        self.left_handle = left_handle
        self.right_handle = right_handle
        self.marker_handle = marker_handle
        self.clock = clock
        self.vr_session_id = vr_session_id
        self.object_source = object_source
        self._sequence = 0

    @staticmethod
    def _pose(handle) -> Pose:
        return Pose(handle.position, handle.wxyz)

    def sample(self) -> LiveGraspInput:
        timestamp = float(self.clock())
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("clock must return a finite non-negative timestamp")
        self._sequence += 1
        vr = VrControllerSample(
            poses=UpperBodyPoses(
                self._pose(self.chest_handle),
                self._pose(self.left_handle),
                self._pose(self.right_handle),
            ),
            source_timestamp_s=timestamp,
            received_at_s=timestamp,
            sequence=self._sequence,
            valid=True,
            session_id=self.vr_session_id,
        )
        measured = ObjectPoseSample(
            marker=self._pose(self.marker_handle),
            source_timestamp_s=timestamp,
            received_at_s=timestamp,
            sequence=self._sequence,
            valid=True,
            source=self.object_source,
        )
        return LiveGraspInput(vr, measured)


class LiveGraspTeleopViewer:
    """Show ideal controller approach, grasp lock, and object teleoperation."""

    _HAND_COLOR = ROLE_COLORS["object"]["measured"]
    _APPROACH_COLOR = (90, 135, 210)
    _READY_COLOR = (40, 175, 95)
    _BLOCKED_COLOR = (220, 70, 70)

    def __init__(
        self,
        session: LiveGraspTeleopSession,
        q_sdk: RobotConfiguration | Sequence[float],
        *,
        port: int = 8080,
        box_dimensions_m: Sequence[float] = (0.30, 0.20, 0.15),
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(session, LiveGraspTeleopSession):
            raise ValueError("session must be a LiveGraspTeleopSession")
        dimensions = tuple(float(value) for value in box_dimensions_m)
        if (
            len(dimensions) != 3
            or not all(math.isfinite(value) and value > 0.0 for value in dimensions)
        ):
            raise ValueError("box_dimensions_m must contain three positive values")
        self.session = session
        self.configuration = (
            q_sdk
            if isinstance(q_sdk, RobotConfiguration)
            else RobotConfiguration.from_sdk(q_sdk)
        )
        self.ghost_configuration = self.configuration
        self.box_dimensions_m = dimensions

        resolved_port = int(port)
        if resolved_port == 0:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                resolved_port = int(probe.getsockname()[1])
        if not 1 <= resolved_port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        self.server = viser.ViserServer(port=resolved_port)
        self.port = int(self.server.get_port())
        self.url = f"http://localhost:{self.port}"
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
            root_node_name="/igris/live_grasp_ghost",
            rgba=(80, 190, 255, 0.35),
        )
        q_pyroki = self.session.ik.to_pyroki(self.configuration)
        self.actual.update_cfg(q_pyroki)
        self.ghost.update_cfg(q_pyroki)

        self.chest = self.server.scene.add_transform_controls(
            "/igris/operator/chest", scale=0.12
        )
        self.left_controller = self.server.scene.add_transform_controls(
            "/igris/operator/controller_left", scale=0.10
        )
        self.right_controller = self.server.scene.add_transform_controls(
            "/igris/operator/controller_right", scale=0.10
        )
        self.marker = self.server.scene.add_transform_controls(
            "/igris/object/measured_marker", scale=0.10
        )
        self.box = self.server.scene.add_box(
            "/igris/object/measured_box",
            dimensions=self.box_dimensions_m,
            color=ROLE_COLORS["object"]["measured"],
            opacity=0.45,
        )
        self.measured_object_frame = self.server.scene.add_frame(
            "/igris/object/measured_frame", axes_length=0.10
        )
        self.desired_object_frame = self.server.scene.add_frame(
            "/igris/object/desired_frame", axes_length=0.12, visible=False
        )
        self.left_grasp_site = self.server.scene.add_frame(
            "/igris/object/grasp_site_left", axes_length=0.07
        )
        self.right_grasp_site = self.server.scene.add_frame(
            "/igris/object/grasp_site_right", axes_length=0.07
        )
        self.left_raw_palm = self.server.scene.add_frame(
            "/igris/targets/raw_palm_left", axes_length=0.06, visible=False
        )
        self.right_raw_palm = self.server.scene.add_frame(
            "/igris/targets/raw_palm_right", axes_length=0.06, visible=False
        )
        self.left_assisted_palm = self.server.scene.add_frame(
            "/igris/targets/assisted_palm_left", axes_length=0.07, visible=False
        )
        self.right_assisted_palm = self.server.scene.add_frame(
            "/igris/targets/assisted_palm_right", axes_length=0.07, visible=False
        )
        self.left_solved_palm = self.server.scene.add_frame(
            "/igris/solved/palm_left", axes_length=0.08
        )
        self.right_solved_palm = self.server.scene.add_frame(
            "/igris/solved/palm_right", axes_length=0.08
        )
        self.left_virtual_object = self.server.scene.add_frame(
            "/igris/operator/object_from_left", axes_length=0.07, visible=False
        )
        self.right_virtual_object = self.server.scene.add_frame(
            "/igris/operator/object_from_right", axes_length=0.07, visible=False
        )

        self.role_origins = {
            "chest": self._add_role_origin(self.chest, ROLE_COLORS["chest"]),
            "controller_left": self._add_role_origin(
                self.left_controller, ROLE_COLORS["controller"]["left"]
            ),
            "controller_right": self._add_role_origin(
                self.right_controller, ROLE_COLORS["controller"]["right"]
            ),
            "object_measured": self._add_role_origin(
                self.marker, ROLE_COLORS["object"]["measured"]
            ),
            "object_measured_frame": self._add_role_origin(
                self.measured_object_frame, ROLE_COLORS["object"]["measured"]
            ),
            "object_desired": self._add_role_origin(
                self.desired_object_frame, ROLE_COLORS["object"]["desired"]
            ),
            "contact_left": self._add_role_origin(
                self.left_grasp_site, ROLE_COLORS["contact"]["left"]
            ),
            "contact_right": self._add_role_origin(
                self.right_grasp_site, ROLE_COLORS["contact"]["right"]
            ),
            "raw_left": self._add_role_origin(
                self.left_raw_palm, ROLE_COLORS["raw"]["left"]
            ),
            "raw_right": self._add_role_origin(
                self.right_raw_palm, ROLE_COLORS["raw"]["right"]
            ),
            "align_left": self._add_role_origin(
                self.left_assisted_palm, ROLE_COLORS["contact"]["left"]
            ),
            "align_right": self._add_role_origin(
                self.right_assisted_palm, ROLE_COLORS["contact"]["right"]
            ),
            "solved_left": self._add_role_origin(
                self.left_solved_palm, ROLE_COLORS["solved"]["left"]
            ),
            "solved_right": self._add_role_origin(
                self.right_solved_palm, ROLE_COLORS["solved"]["right"]
            ),
        }

        self.mode = self.server.gui.add_text(
            "Mode", LiveGraspMode.HAND_TELEOP.value, disabled=True
        )
        self.control_owner = self.server.gui.add_text(
            "Control owner", "left+right controllers", disabled=True
        )
        self.alignment_status = self.server.gui.add_text(
            "Alignment", "idle", disabled=True
        )
        self.candidate_status = self.server.gui.add_text(
            "Candidate", "valid", disabled=True
        )
        self.ik_quality = self.server.gui.add_text(
            "IK quality", "ok", disabled=True
        )
        self.grasp_readiness = self.server.gui.add_text(
            "Grasp readiness", "FAR", disabled=True
        )
        self.warnings = self.server.gui.add_text(
            "Warnings", "none", disabled=True
        )
        self.hard_reasons = self.server.gui.add_text(
            "Hard reasons", "none", disabled=True
        )
        self.lock_blockers = self.server.gui.add_text(
            "Lock blockers", "grasp_not_evaluated", disabled=True
        )
        self.command_reasons = self.server.gui.add_text(
            "Command reasons", "none", disabled=True
        )
        self.palm_errors = self.server.gui.add_text(
            "Palm errors", "not evaluated", disabled=True
        )
        self.operator_closure = self.server.gui.add_text(
            "Operator closure", "not locked", disabled=True
        )
        self.object_errors = self.server.gui.add_text(
            "Object errors", "not locked", disabled=True
        )
        self.show_grasp_guides = self.server.gui.add_checkbox(
            "Show grasp guides", True
        )
        self.place_box_button = self.server.gui.add_button(
            "Reset box 35 cm from torso"
        )
        self.place_controllers_button = self.server.gui.add_button(
            "Place controllers at grasp sites"
        )
        self.grasp_lock_button = self.server.gui.add_button(
            "Grasp lock", disabled=True
        )
        self.unlock_button = self.server.gui.add_button("Unlock", disabled=True)
        self.reset_fault_button = self.server.gui.add_button(
            "Reset fault", disabled=True
        )

        upper_body = UpperBodyIK.forward(self.session.ik, self.configuration)
        self.initial_torso = upper_body.torso
        self._set_pose(self.chest, self.initial_torso)
        self._set_controller_poses(self.session.ik.forward(self.configuration))
        self.place_box_in_front_of_torso()
        self.source = ViserLiveGraspSource(
            self.chest,
            self.left_controller,
            self.right_controller,
            self.marker,
        )
        initial = self.session.initialize(self.source.sample(), self.configuration)
        self._redraw(initial)

        @self.place_box_button.on_click
        def _place_box(_event) -> None:
            self.place_box_in_front_of_torso()

        @self.place_controllers_button.on_click
        def _place_controllers(_event) -> None:
            self.place_controllers_at_grasp_sites()

        @self.grasp_lock_button.on_click
        def _lock(_event) -> None:
            self.lock()

        @self.unlock_button.on_click
        def _unlock(_event) -> None:
            self.unlock()

        @self.reset_fault_button.on_click
        def _reset(_event) -> None:
            self.reset_fault()

        @self.show_grasp_guides.on_update
        def _show_guides(_event) -> None:
            self._set_grasp_guide_visibility(bool(self.show_grasp_guides.value))

    @staticmethod
    def _set_pose(handle, value: Pose) -> None:
        handle.position = value.position
        handle.wxyz = value.wxyz

    def _add_role_origin(self, parent, color):
        return self.server.scene.add_frame(
            f"{parent.name}/origin_marker",
            show_axes=False,
            origin_radius=0.012,
            origin_color=color,
        )

    def _set_grasp_guide_visibility(self, visible: bool) -> None:
        self.left_grasp_site.visible = visible
        self.right_grasp_site.visible = visible

    def _set_controller_poses(self, wrists: HandPoses) -> None:
        self._set_pose(self.left_controller, wrists.left)
        self._set_pose(self.right_controller, wrists.right)

    @property
    def measured_object(self) -> Pose:
        marker = Pose(self.marker.position, self.marker.wxyz)
        return compose_pose(
            marker,
            self.session.object_controller.grasp.marker_object,
        )

    def _set_measured_object(self, value: Pose) -> None:
        marker = compose_pose(
            value,
            inverse_pose(self.session.object_controller.grasp.marker_object),
        )
        self._set_pose(self.marker, marker)

    def place_box_in_front_of_torso(self) -> None:
        if self.session.mode in {
            LiveGraspMode.GRASP_ALIGN,
            LiveGraspMode.OBJECT_TELEOP,
            LiveGraspMode.FAULT_LOCKED,
        }:
            return
        world_object = compose_pose(
            self.initial_torso,
            Pose([0.35, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
        )
        self._set_measured_object(world_object)
        self._redraw_static_object()

    def place_controllers_at_grasp_sites(self) -> None:
        if self.session.mode in {
            LiveGraspMode.GRASP_ALIGN,
            LiveGraspMode.OBJECT_TELEOP,
            LiveGraspMode.FAULT_LOCKED,
        }:
            return
        palms = self.session.contact.grasp_palms(self.measured_object)
        self._set_controller_poses(
            self.session.contact.wrists_from_palms(palms)
        )

    def _redraw_static_object(self) -> None:
        value = self.measured_object
        self._set_pose(self.box, value)
        self._set_pose(self.measured_object_frame, value)
        grasp_sites = self.session.contact.grasp_palms(value)
        self._set_pose(self.left_grasp_site, grasp_sites.left)
        self._set_pose(self.right_grasp_site, grasp_sites.right)

    def _redraw_targets(self, result: LiveGraspResult) -> None:
        for handles, wrists in (
            (
                (self.left_raw_palm, self.right_raw_palm),
                result.raw_wrist_targets,
            ),
            (
                (self.left_assisted_palm, self.right_assisted_palm),
                result.assisted_wrist_targets,
            ),
        ):
            visible = wrists is not None
            handles[0].visible = visible
            handles[1].visible = visible
            if wrists is not None:
                palms = self.session.contact.palms_from_wrists(wrists)
                self._set_pose(handles[0], palms.left)
                self._set_pose(handles[1], palms.right)
        solved = self.session.contact.palms_from_wrists(
            self.session.ik.forward(result.configuration)
        )
        self._set_pose(self.left_solved_palm, solved.left)
        self._set_pose(self.right_solved_palm, solved.right)

    def _redraw_virtual_objects(self) -> None:
        record = self.session.virtual_object.record
        visible = record is not None
        self.left_virtual_object.visible = visible
        self.right_virtual_object.visible = visible
        if record is None:
            return
        chest = Pose(self.chest.position, self.chest.wxyz)
        controllers = HandPoses(
            relative_pose(chest, Pose(self.left_controller.position, self.left_controller.wxyz)),
            relative_pose(chest, Pose(self.right_controller.position, self.right_controller.wxyz)),
        )
        left = compose_pose(
            controllers.left,
            inverse_pose(record.virtual_object_controllers.left),
        )
        right = compose_pose(
            controllers.right,
            inverse_pose(record.virtual_object_controllers.right),
        )
        self._set_pose(self.left_virtual_object, left)
        self._set_pose(self.right_virtual_object, right)

    def _redraw_diagnostics(self, result: LiveGraspResult) -> None:
        diagnostics = result.diagnostics
        self.mode.value = result.mode.value
        owners = {
            LiveGraspMode.HAND_TELEOP: "left+right controllers",
            LiveGraspMode.GRASP_ALIGN: "contact aligner",
            LiveGraspMode.OBJECT_TELEOP: "fused object",
            LiveGraspMode.FAULT_LOCKED: "none",
        }
        self.control_owner.value = owners[result.mode]
        self.alignment_status.value = (
            f"{100.0 * result.alignment_progress:.0f}%"
            if result.mode is LiveGraspMode.GRASP_ALIGN
            and result.alignment_progress is not None
            else "complete"
            if result.mode is LiveGraspMode.OBJECT_TELEOP
            else "idle"
        )
        self.candidate_status.value = "valid" if result.candidate_valid else "blocked"
        self.ik_quality.value = (
            "blocked"
            if not result.candidate_valid
            else "ok"
            if result.quality_ok
            else "advisory"
        )
        self.grasp_readiness.value = diagnostics.grasp_readiness.value
        self.warnings.value = (
            ",".join(diagnostics.warnings) if diagnostics.warnings else "none"
        )
        self.hard_reasons.value = (
            ",".join(diagnostics.hard_reasons)
            if diagnostics.hard_reasons
            else "none"
        )
        self.lock_blockers.value = (
            ",".join(diagnostics.lock_blockers)
            if diagnostics.lock_blockers
            else "none"
        )
        self.command_reasons.value = (
            ",".join(diagnostics.command_reasons)
            if diagnostics.command_reasons
            else "none"
        )
        residuals = diagnostics.palm_residuals
        self.palm_errors.value = (
            f"left={residuals.left.position_m:.4f} m,"
            f"{residuals.left.orientation_rad:.4f} rad"
            f" | right={residuals.right.position_m:.4f} m,"
            f"{residuals.right.orientation_rad:.4f} rad"
        )
        if diagnostics.operator_closure is None:
            self.operator_closure.value = "not locked"
        else:
            self.operator_closure.value = (
                f"{diagnostics.operator_closure.position_m:.4f} m,"
                f"{diagnostics.operator_closure.orientation_rad:.4f} rad"
            )
        if diagnostics.object_diagnostics is None:
            self.object_errors.value = "not solved"
        else:
            value = diagnostics.object_diagnostics
            self.object_errors.value = (
                f"left={value.left_object_error.position_m:.4f} m"
                f" | right={value.right_object_error.position_m:.4f} m"
                f" | closure={value.closure_error.position_m:.4f} m"
                f" | solve={value.solve_time_s * 1000.0:.1f} ms"
            )

    def _redraw(self, result: LiveGraspResult) -> None:
        self._redraw_static_object()
        self._redraw_targets(result)
        self._redraw_virtual_objects()
        self.desired_object_frame.visible = result.desired_object is not None
        if result.desired_object is not None:
            self._set_pose(self.desired_object_frame, result.desired_object)
        self._redraw_diagnostics(result)
        self.grasp_lock_button.disabled = not self.session.can_lock
        self.unlock_button.disabled = result.mode not in {
            LiveGraspMode.GRASP_ALIGN,
            LiveGraspMode.OBJECT_TELEOP,
        }
        self.reset_fault_button.disabled = result.mode is not LiveGraspMode.FAULT_LOCKED
        self.place_box_button.disabled = result.mode in {
            LiveGraspMode.GRASP_ALIGN,
            LiveGraspMode.OBJECT_TELEOP,
            LiveGraspMode.FAULT_LOCKED,
        }
        self.place_controllers_button.disabled = self.place_box_button.disabled
        if result.mode is LiveGraspMode.FAULT_LOCKED or not result.success:
            self.box.color = self._BLOCKED_COLOR
        elif result.diagnostics.grasp_readiness.value == "ALIGNED":
            self.box.color = self._READY_COLOR
        elif result.diagnostics.grasp_readiness.value == "NEAR":
            self.box.color = self._APPROACH_COLOR
        else:
            self.box.color = self._HAND_COLOR

    def update_once(self) -> LiveGraspResult:
        result = self.session.update(self.source.sample())
        if result.success:
            self.ghost_configuration = result.configuration
            self.ghost.update_cfg(self.session.ik.to_pyroki(result.configuration))
            if (
                result.mode is LiveGraspMode.OBJECT_TELEOP
                and result.desired_object is not None
            ):
                self._set_measured_object(result.desired_object)
        self._redraw(result)
        return result

    def lock(self) -> LiveGraspResult:
        result = self.session.lock()
        self._redraw(result)
        return result

    def unlock(self) -> LiveGraspResult:
        result = self.session.unlock()
        self._redraw(result)
        return result

    def reset_fault(self) -> LiveGraspResult:
        result = self.session.reset_fault()
        self._redraw(result)
        return result

    def close(self) -> None:
        self.server.stop()
