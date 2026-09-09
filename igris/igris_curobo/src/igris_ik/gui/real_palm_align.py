"""Read-only LowState/IMU palm-orientation preview in Viser.

The robot state comes from the bridge's JSON-over-ZMQ state stream
(:class:`igris_ik.realtime.robot_io.RobotStateSubscriber`), not from the native SDK: this
process only subscribes and never publishes a command.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from igris_ik.assets import load_visual_urdf, urdf_configuration
from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import ARM_SDK_INDICES, WRIST_SDK_INDICES
from igris_ik.gui._viser_compat import resolve_viser_port, viser_urdf_with_rgba
from igris_ik.hand_ik import BimanualIK, WristAxisAlignmentIK, WristOrientationIK
from igris_ik.palm_approach import (
    DEFAULT_MINIMUM_PALM_GAP_M,
    solve_minimum_motion_palm_approach,
)
from igris_ik.palm_facing import (
    palm_center_poses,
    solve_ground_aligned_facing_palms,
)
from igris_ik.palm_twist import solve_parallel_palm_twist
from igris_ik.realtime.gravity import (
    pelvis_tilt_deg_from_torso_imu,
    pelvis_wxyz_from_torso_imu,
)

_FRAME_COLORS = {
    "hand_root_left": (20, 70, 180),
    "hand_root_right": (90, 200, 255),
    "palm_target_left": (0, 150, 50),
    "palm_target_right": (100, 255, 150),
    "palm_solved_left": (0, 130, 170),
    "palm_solved_right": (90, 230, 255),
}


def _imu_wxyz(state: Any):
    """The frame's IMU quaternion, or ``None`` when the stream carries no usable one.

    ``None`` covers an older bridge that sends no IMU block and an uninitialised IMU that
    publishes zeros -- the gravity math would divide by that norm.
    """
    quaternion = getattr(state, "imu_quat", None)
    if quaternion is None or float(np.linalg.norm(quaternion)) < 1.0e-9:
        return None
    return quaternion


class RealPalmAlignmentViewer:
    """Show read-only ground/facing/approach/rotation IK candidates."""

    def __init__(
        self,
        ground_ik: WristAxisAlignmentIK,
        facing_ik: WristOrientationIK,
        approach_ik: BimanualIK,
        state_source: Any,
        *,
        port: int = 8080,
        minimum_palm_gap_m: float = DEFAULT_MINIMUM_PALM_GAP_M,
        lowstate_timeout_s: float = 0.10,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ground_ik, WristAxisAlignmentIK):
            raise ValueError("ground_ik must be a WristAxisAlignmentIK")
        if not isinstance(facing_ik, WristOrientationIK) or isinstance(
            facing_ik, WristAxisAlignmentIK
        ):
            raise ValueError("facing_ik must be a full WristOrientationIK")
        if not isinstance(approach_ik, BimanualIK):
            raise ValueError("approach_ik must be a full-arm BimanualIK")
        if (
            isinstance(minimum_palm_gap_m, (bool, np.bool_))
            or not math.isfinite(float(minimum_palm_gap_m))
            or float(minimum_palm_gap_m) < 0.0
        ):
            raise ValueError("minimum_palm_gap_m must be finite and non-negative")
        for name in ("receive", "age_s", "close"):
            if not callable(getattr(state_source, name, None)):
                raise ValueError(f"state_source must provide {name}()")
        if not hasattr(state_source, "last_state"):
            raise ValueError("state_source must provide last_state")
        if (
            isinstance(lowstate_timeout_s, (bool, np.bool_))
            or not math.isfinite(float(lowstate_timeout_s))
            or float(lowstate_timeout_s) <= 0.0
        ):
            raise ValueError("lowstate_timeout_s must be finite and positive")
        self.ik = ground_ik
        self.facing_ik = facing_ik
        self.approach_ik = approach_ik
        self.minimum_palm_gap_m = float(minimum_palm_gap_m)
        self.lowstate_timeout_s = float(lowstate_timeout_s)
        self.state_source = state_source
        self.close_requested = False
        self._closed = False
        self.last_result = None
        self.last_solution = None
        self.last_facing_solution = None
        self.last_approach_solution = None
        self.last_twist_solution = None
        self._last_state = None
        self._measured = None
        self._pelvis_tilt_deg = (0.0, 0.0)
        self._candidates_visible = True
        self._approach_dirty = True
        self._twist_dirty = True
        self.port = resolve_viser_port(port)
        self.url = f"http://localhost:{self.port}"

        self.server = viser.ViserServer(port=self.port)
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.root = self.server.scene.add_frame(
            "/igris", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        self.urdf = load_visual_urdf(load_meshes=True)
        self.actual = ViserUrdf(
            self.server, self.urdf, root_node_name="/igris/measured"
        )
        self.ground_ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/igris/ground_aligned",
            rgba=(255, 175, 45, 0.35),
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/igris/palm_facing",
            rgba=(45, 220, 235, 0.35),
        )
        self.approach_ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/igris/palm_approach",
            rgba=(190, 65, 255, 0.42),
        )
        self.rotation_ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/igris/palm_rotation",
            rgba=(255, 75, 55, 0.48),
        )
        q0 = self.ik.default_configuration()
        q_urdf = urdf_configuration(self.urdf, q0)
        self.actual.update_cfg(q_urdf)
        self.ground_ghost.update_cfg(q_urdf)
        self.ghost.update_cfg(q_urdf)
        self.approach_ghost.update_cfg(q_urdf)
        self.rotation_ghost.update_cfg(q_urdf)

        self.hand_root_left = self._add_role_frame("hand_root_left")
        self.hand_root_right = self._add_role_frame("hand_root_right")
        self.palm_target_left = self._add_role_frame("palm_target_left")
        self.palm_target_right = self._add_role_frame("palm_target_right")
        self.palm_solved_left = self._add_role_frame("palm_solved_left")
        self.palm_solved_right = self._add_role_frame("palm_solved_right")
        self.mode = self.server.gui.add_text(
            "Mode", "read-only | no command publisher", disabled=True
        )
        self.frame_legend = self.server.gui.add_text(
            "Frames",
            (
                "HAND ROOT current: blue | Palm center target: green | "
                "Palm center solved: cyan | frames follow final rotation | "
                "center=HAND ROOT +Z 0.125 m | "
                "rotation axis=L -Y/R +Y | "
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
        self.approach_ratio = self.server.gui.add_slider(
            "Palm approach (%)",
            min=0.0,
            max=100.0,
            step=1.0,
            initial_value=0.0,
        )
        self.approach_status = self.server.gui.add_text(
            "Palm approach",
            f"waiting | minimum gap={self.minimum_palm_gap_m * 100.0:.1f} cm",
            disabled=True,
        )
        self.palm_rotation_deg = self.server.gui.add_slider(
            "Palm rotation (deg)",
            min=-90.0,
            max=90.0,
            step=1.0,
            initial_value=0.0,
        )
        self.palm_rotation_status = self.server.gui.add_text(
            "Palm rotation",
            "waiting | rotation axis=L -Y/R +Y",
            disabled=True,
        )
        self.close_button = self.server.gui.add_button("Close")

        @self.approach_ratio.on_update
        def _request_approach(_event) -> None:
            self._approach_dirty = True
            self._twist_dirty = True

        @self.palm_rotation_deg.on_update
        def _request_rotation(_event) -> None:
            self._twist_dirty = True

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

    @staticmethod
    def _state_label_and_reasons(solution: Any) -> tuple[str, str]:
        if solution.success:
            return "ready", ""
        reasons = ",".join(solution.reasons) or "solver_invalid"
        return "best effort", f" | reasons={reasons}"

    def _set_palm_frames(self, target_hands: Any, solved_hands: Any) -> None:
        targets = palm_center_poses(target_hands)
        solved = palm_center_poses(solved_hands)
        self._set_frame(self.palm_target_left, targets.left)
        self._set_frame(self.palm_target_right, targets.right)
        self._set_frame(self.palm_solved_left, solved.left)
        self._set_frame(self.palm_solved_right, solved.right)

    def _set_candidate_visibility(self, visible: bool) -> None:
        if self._candidates_visible == visible:
            return
        for ghost in (
            self.ground_ghost,
            self.ghost,
            self.approach_ghost,
            self.rotation_ghost,
        ):
            ghost.show_visual = visible
        for frame in (
            self.palm_target_left,
            self.palm_target_right,
            self.palm_solved_left,
            self.palm_solved_right,
        ):
            frame.visible = visible
        self._candidates_visible = visible

    def _invalidate_candidates(self, reason: str) -> None:
        self.last_result = None
        self.last_solution = None
        self.last_facing_solution = None
        self.last_approach_solution = None
        self.last_twist_solution = None
        self._last_state = None
        self._approach_dirty = True
        self._twist_dirty = True
        self._set_candidate_visibility(False)
        self.approach_status.value = f"unavailable | reasons={reason}"
        self.palm_rotation_status.value = f"unavailable | reasons={reason}"

    def _refresh_approach(self, facing: Any) -> None:
        if not self._approach_dirty:
            return
        try:
            approach = solve_minimum_motion_palm_approach(
                self.approach_ik,
                facing,
                approach_ratio=float(self.approach_ratio.value) / 100.0,
                minimum_gap_m=self.minimum_palm_gap_m,
            )
        except ValueError as exc:
            self.approach_status.value = f"invalid | {exc}"
        else:
            self.last_approach_solution = approach
            self._twist_dirty = True
            self.approach_ghost.update_cfg(
                urdf_configuration(self.urdf, approach.configuration)
            )
            arm_delta = (
                approach.configuration.q_sdk[ARM_SDK_INDICES]
                - facing.configuration.q_sdk[ARM_SDK_INDICES]
            )
            state_label, reasons = self._state_label_and_reasons(approach)
            self.approach_status.value = (
                f"{state_label} | ratio={self.approach_ratio.value:.0f}% | "
                f"initial={approach.initial_gap_m * 100.0:.1f} cm | "
                f"minimum={self.minimum_palm_gap_m * 100.0:.1f} cm | "
                f"target={approach.target_gap_m * 100.0:.1f} cm | "
                f"actual={approach.actual_gap_m * 100.0:.1f} cm | "
                f"arm delta L2={np.linalg.norm(arm_delta):.3f} rad"
                f"{reasons}"
            )
        self._approach_dirty = False

    def _refresh_twist(self) -> None:
        if not self._twist_dirty or self.last_approach_solution is None:
            return
        try:
            twist = solve_parallel_palm_twist(
                self.approach_ik,
                self.last_approach_solution,
                twist_angle_rad=math.radians(
                    float(self.palm_rotation_deg.value)
                ),
            )
        except ValueError as exc:
            self.palm_rotation_status.value = f"invalid | {exc}"
        else:
            self.last_twist_solution = twist
            self.rotation_ghost.update_cfg(
                urdf_configuration(self.urdf, twist.configuration)
            )
            state_label, reasons = self._state_label_and_reasons(twist)
            self.palm_rotation_status.value = (
                f"{state_label} | angle={self.palm_rotation_deg.value:.1f} deg | "
                f"target/actual gap={twist.target_gap_m * 100.0:.1f}/"
                f"{twist.actual_gap_m * 100.0:.1f} cm | "
                f"center error={twist.max_center_error_m * 1000.0:.1f} mm | "
                f"orientation error="
                f"{math.degrees(twist.max_orientation_error_rad):.2f} deg"
                f"{reasons}"
            )
        self._twist_dirty = False

    def _update_alignment_status(self, facing: Any) -> None:
        ground = facing.ground_solution
        wrist_delta_deg = math.degrees(
            float(
                np.max(
                    np.abs(
                        facing.configuration.q_sdk[WRIST_SDK_INDICES]
                        - ground.seed_configuration.q_sdk[WRIST_SDK_INDICES]
                    )
                )
            )
        )
        ground_error_deg = math.degrees(
            facing.diagnostics.ground_axis_error_rad
        )
        left_facing_deg = math.degrees(
            facing.diagnostics.left_facing_error_rad
        )
        right_facing_deg = math.degrees(
            facing.diagnostics.right_facing_error_rad
        )
        pitch, roll = self._pelvis_tilt_deg
        self.imu_status.value = (
            "valid | elbows=-60 deg | hand-root L -Y/R +Y="
            "ground normal | +X/+Z=ground"
            f" | pelvis tilt pitch/roll=({pitch:.1f}, {roll:.1f}) deg"
        )
        if facing.success:
            self.diagnostics.value = (
                f"ready | wrist delta max={wrist_delta_deg:.1f} deg | "
                f"ground-axis={ground_error_deg:.3f} deg | "
                f"palm L/R={left_facing_deg:.3f}/{right_facing_deg:.3f} deg"
            )
            return
        reasons = ",".join(facing.reasons) or "solver_invalid"
        self.diagnostics.value = (
            f"best effort | reasons={reasons} | "
            f"wrist delta max={wrist_delta_deg:.1f} deg | "
            f"ground-axis={ground_error_deg:.1f} deg | "
            f"palm L/R={left_facing_deg:.1f}/{right_facing_deg:.1f} deg"
        )

    def tick(self) -> None:
        self.state_source.receive()
        state = self.state_source.last_state
        if state is None:
            self._invalidate_candidates("lowstate_unavailable")
            self.imu_status.value = "waiting for LowState"
            self.diagnostics.value = "reasons=lowstate_unavailable"
            return
        age_s = max(0.0, float(self.state_source.age_s()))
        if age_s > self.lowstate_timeout_s:
            self._invalidate_candidates("lowstate_stale")
            self.imu_status.value = f"stale | age={age_s:.3f} s"
            self.diagnostics.value = "reasons=lowstate_stale"
            return
        self._set_candidate_visibility(True)
        # Only a new frame moves the robot or its candidates; the sliders carry their own
        # dirty flags. Re-solving an unchanged posture would just repay the wrist solver's
        # relock (~0.3 s) for the same answer.
        changed = state is not self._last_state
        if changed:
            self._last_state = state
            self._approach_dirty = True
            self._twist_dirty = True
            self._measured = RobotConfiguration.from_sdk(state.q)
            self.actual.update_cfg(urdf_configuration(self.urdf, self._measured))
            measured_hands = self.ik.forward(self._measured)
            self._set_frame(self.hand_root_left, measured_hands.left)
            self._set_frame(self.hand_root_right, measured_hands.right)
        imu_wxyz = _imu_wxyz(state)
        if imu_wxyz is None:
            self._invalidate_candidates("imu_unavailable")
            self.imu_status.value = "unavailable"
            self.diagnostics.value = "reasons=imu_unavailable"
            return

        if changed or self.last_facing_solution is None:
            # The IMU site sits on the torso, above the waist, so the measured waist angle is
            # taken back out of its reading: this is the pelvis the ground-aligned palm
            # targets are authored against, and the orientation the drawn robot leans with.
            torso_wxyz = self.approach_ik.forward_upper_body(self._measured).torso.wxyz
            pelvis_wxyz = pelvis_wxyz_from_torso_imu(imu_wxyz, torso_wxyz)
            self._pelvis_tilt_deg = pelvis_tilt_deg_from_torso_imu(
                imu_wxyz, torso_wxyz
            )
            self.root.wxyz = pelvis_wxyz
            try:
                facing = solve_ground_aligned_facing_palms(
                    self.ik,
                    self.facing_ik,
                    self._measured,
                    pelvis_wxyz,
                )
            except ValueError as exc:
                self._invalidate_candidates("alignment_invalid")
                self.imu_status.value = "valid"
                self.diagnostics.value = f"reasons=alignment_invalid | {exc}"
                return
            self.last_solution = facing.ground_solution
            self.ground_ghost.update_cfg(
                urdf_configuration(self.urdf, facing.ground_solution.configuration)
            )
            self.last_facing_solution = facing
            self.last_result = facing.ik_result
            self._set_palm_frames(facing.target_hands, facing.solved_hands)
            self.ghost.update_cfg(
                urdf_configuration(self.urdf, facing.configuration)
            )
        facing = self.last_facing_solution
        self._refresh_approach(facing)
        self._refresh_twist()
        if self.last_twist_solution is not None:
            self._set_palm_frames(
                self.last_twist_solution.target_hands,
                self.last_twist_solution.solved_hands,
            )
        self._update_alignment_status(facing)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.state_source.close()
        self.server.stop()
