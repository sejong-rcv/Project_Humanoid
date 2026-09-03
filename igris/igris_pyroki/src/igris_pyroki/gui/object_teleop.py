"""DDS-free Viser simulation for object-centric grasp-lock teleoperation."""

from __future__ import annotations

import math
import socket
import time
from typing import Callable, Sequence

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose
from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
from igris_pyroki.object_control import (
    ObjectCentricBimanualIK,
    ObjectCentricIKResult,
)
from igris_pyroki.object_pose import (
    GraspLockRecord,
    ObjectPoseSample,
    ObjectTeleopState,
)
from igris_pyroki.realtime.transforms import compose_pose
from igris_pyroki.solver import load_pyroki_urdf


class ViserObjectPoseSource:
    """Convert a Viser transform handle into ordered object-pose samples."""

    def __init__(
        self,
        marker_handle,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not callable(clock):
            raise ValueError("clock must be callable")
        if not hasattr(marker_handle, "position") or not hasattr(
            marker_handle, "wxyz"
        ):
            raise ValueError("marker_handle must provide position and wxyz")
        self.marker_handle = marker_handle
        self.clock = clock
        self._sequence = 0

    def sample(self) -> ObjectPoseSample:
        timestamp = float(self.clock())
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("clock must return a finite non-negative timestamp")
        self._sequence += 1
        return ObjectPoseSample(
            marker=Pose(self.marker_handle.position, self.marker_handle.wxyz),
            source_timestamp_s=timestamp,
            received_at_s=timestamp,
            sequence=self._sequence,
            valid=True,
            source="viser",
        )


class ObjectCentricIKViewer:
    """Manipulate a virtual marker and solve one rigid bimanual grasp."""

    _UNLOCKED_COLOR = (160, 160, 160)
    _ACCEPTED_COLOR = (70, 190, 100)
    _BLOCKED_COLOR = (220, 70, 70)

    def __init__(
        self,
        controller: ObjectCentricBimanualIK,
        q_sdk: RobotConfiguration | Sequence[float],
        *,
        port: int = 8080,
        box_dimensions_m: Sequence[float] = (0.30, 0.20, 0.15),
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(controller, ObjectCentricBimanualIK):
            raise ValueError("controller must be an ObjectCentricBimanualIK")
        dimensions = tuple(float(value) for value in box_dimensions_m)
        if (
            len(dimensions) != 3
            or not all(math.isfinite(value) and value > 0.0 for value in dimensions)
        ):
            raise ValueError("box_dimensions_m must contain three positive values")
        self.controller = controller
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
            root_node_name="/igris/object_ik_ghost",
            rgba=(80, 190, 255, 0.35),
        )
        q_pyroki = self.controller.ik.to_pyroki(self.configuration)
        self.actual.update_cfg(q_pyroki)
        self.ghost.update_cfg(q_pyroki)

        self.marker = self.server.scene.add_transform_controls(
            "/igris/object/aruco_marker", scale=0.12
        )
        self.box = self.server.scene.add_box(
            "/igris/object/box",
            dimensions=self.box_dimensions_m,
            color=self._UNLOCKED_COLOR,
            opacity=0.45,
        )
        self.object_frame = self.server.scene.add_frame(
            "/igris/object/frame", axes_length=0.12
        )
        self.left_grasp_frame = self.server.scene.add_frame(
            "/igris/object/grasp_left", axes_length=0.09, visible=False
        )
        self.right_grasp_frame = self.server.scene.add_frame(
            "/igris/object/grasp_right", axes_length=0.09, visible=False
        )
        self.left_target_frame = self.server.scene.add_frame(
            "/igris/object/target_left", axes_length=0.07, visible=False
        )
        self.right_target_frame = self.server.scene.add_frame(
            "/igris/object/target_right", axes_length=0.07, visible=False
        )
        self.source = ViserObjectPoseSource(self.marker)

        self.status = self.server.gui.add_text(
            "Object teleop", "UNLOCKED", disabled=True
        )
        self.session = self.server.gui.add_text("Session", "none", disabled=True)
        self.diagnostics = self.server.gui.add_text(
            "Diagnostics", "reasons=none | state=UNLOCKED", disabled=True
        )
        place_button = self.server.gui.add_button("Place object between palms")
        capture_button = self.server.gui.add_button("Capture grasp & lock")
        unlock_button = self.server.gui.add_button("Unlock")

        self.place_object_between_palms()

        @place_button.on_click
        def _place(_event) -> None:
            self.place_object_between_palms()

        @capture_button.on_click
        def _capture(_event) -> None:
            self.capture_grasp_lock()

        @unlock_button.on_click
        def _unlock(_event) -> None:
            self.unlock()

        @self.marker.on_update
        def _marker_update(_event) -> None:
            if self.controller.grasp.state is ObjectTeleopState.UNLOCKED:
                self._redraw_object()
            elif self.controller.grasp.state is ObjectTeleopState.LOCKED:
                self.solve_once()
            else:
                self._set_color(self._BLOCKED_COLOR)
                self.status.value = "FAULT_LOCKED"

    @property
    def object_pose(self) -> Pose:
        marker = Pose(self.marker.position, self.marker.wxyz)
        return compose_pose(marker, self.controller.grasp.marker_object)

    def _set_color(self, color: tuple[int, int, int]) -> None:
        self.box.color = color

    @staticmethod
    def _set_pose(handle, pose: Pose) -> None:
        handle.position = pose.position
        handle.wxyz = pose.wxyz

    def _redraw_object(self) -> None:
        value = self.object_pose
        self._set_pose(self.box, value)
        self._set_pose(self.object_frame, value)

    def _redraw_grasp_frames(self, record: GraspLockRecord) -> None:
        self._set_pose(self.left_grasp_frame, record.world_hands.left)
        self._set_pose(self.right_grasp_frame, record.world_hands.right)
        self.left_grasp_frame.visible = True
        self.right_grasp_frame.visible = True

    def _redraw_target_frames(self) -> None:
        record = self.controller.grasp.record
        if record is None:
            return
        value = self.object_pose
        left = compose_pose(value, record.object_hands.left)
        right = compose_pose(value, record.object_hands.right)
        self._set_pose(self.left_target_frame, left)
        self._set_pose(self.right_target_frame, right)
        self.left_target_frame.visible = True
        self.right_target_frame.visible = True

    def place_object_between_palms(self) -> None:
        if self.controller.grasp.state is not ObjectTeleopState.UNLOCKED:
            return
        hands = self.controller.ik.forward(self.ghost_configuration)
        marker = self.controller.grasp.place_marker_between_hands(hands)
        self.marker.position = marker.position
        self.marker.wxyz = marker.wxyz
        self._redraw_object()
        self._set_color(self._UNLOCKED_COLOR)
        self.status.value = "UNLOCKED"

    def capture_grasp_lock(self) -> GraspLockRecord:
        sample = self.source.sample()
        record = self.controller.capture(
            sample,
            self.ghost_configuration,
            configuration_id=f"viser-q-{sample.sequence}",
        )
        self._redraw_object()
        self._redraw_grasp_frames(record)
        self._redraw_target_frames()
        self._set_color(self._ACCEPTED_COLOR)
        self.status.value = "LOCKED"
        self.session.value = str(record.session_id)
        self.diagnostics.value = (
            f"reasons=none | state=LOCKED | session={record.session_id}"
            f" | object sequence={sample.sequence} | grasp captured"
        )
        return record

    def _format_diagnostics(self, result: ObjectCentricIKResult) -> str:
        value = result.diagnostics
        ik = value.ik
        hand_position = ik.max_position_error_m if ik is not None else 0.0
        hand_orientation = ik.max_orientation_error_rad if ik is not None else 0.0
        reasons = ",".join(result.reasons) if result.reasons else "none"
        return (
            f"reasons={reasons} | state={result.state.value}"
            f" | session={value.session_id}"
            f" | object sequence={value.object_sequence}"
            f" | left object={value.left_object_error.position_m:.4f} m,"
            f"{value.left_object_error.orientation_rad:.4f} rad"
            f" | right object={value.right_object_error.position_m:.4f} m,"
            f"{value.right_object_error.orientation_rad:.4f} rad"
            f" | closure={value.closure_error.position_m:.4f} m,"
            f"{value.closure_error.orientation_rad:.4f} rad"
            f" | hand position={hand_position:.4f} m"
            f" | hand orientation={hand_orientation:.4f} rad"
            f" | solve={value.solve_time_s * 1000.0:.1f} ms"
        )

    def solve_once(self) -> ObjectCentricIKResult:
        sample = self.source.sample()
        record = self.controller.grasp.record
        result = self.controller.solve(
            sample,
            expected_session_id=record.session_id if record is not None else None,
        )
        self._redraw_object()
        self._redraw_target_frames()
        self.diagnostics.value = self._format_diagnostics(result)
        if result.success:
            self.ghost_configuration = result.configuration
            self.ghost.update_cfg(
                self.controller.ik.to_pyroki(self.ghost_configuration)
            )
            self.status.value = "LOCKED"
            self._set_color(self._ACCEPTED_COLOR)
        elif result.state is ObjectTeleopState.FAULT_LOCKED:
            self.status.value = "FAULT_LOCKED"
            self._set_color(self._BLOCKED_COLOR)
        else:
            self.status.value = "OBJECT_IK_BLOCKED"
            self._set_color(self._BLOCKED_COLOR)
        return result

    def unlock(self) -> None:
        self.controller.unlock()
        self.left_grasp_frame.visible = False
        self.right_grasp_frame.visible = False
        self.left_target_frame.visible = False
        self.right_target_frame.visible = False
        self._set_color(self._UNLOCKED_COLOR)
        self.status.value = "UNLOCKED"
        self.session.value = "none"
        self.diagnostics.value = "reasons=none | state=UNLOCKED"

    def close(self) -> None:
        self.server.stop()
