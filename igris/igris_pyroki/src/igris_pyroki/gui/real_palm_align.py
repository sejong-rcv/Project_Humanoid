"""Read-only LowState/IMU palm-orientation preview in Viser."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from igris_pyroki._rigid import rotate_vector
from igris_pyroki.background_approach import BackgroundApproachPlanner
from igris_pyroki.collision_editor import CollisionEnvelope, CollisionPrimitive
from igris_pyroki.constants import ARM_SDK_INDICES, WRIST_SDK_INDICES
from igris_pyroki.gui._viser_compat import resolve_viser_port, viser_urdf_with_rgba
from igris_pyroki.hand_ground_alignment import (
    ELBOW_SDK_INDICES,
)
from igris_pyroki.palm_approach import (
    DEFAULT_MINIMUM_PALM_GAP_M,
    PalmApproachSolution,
    palm_approach_hand_root_targets,
    palm_gap_m,
    solve_collision_aware_palm_approach,
)
from igris_pyroki.palm_facing import (
    palm_center_poses,
    solve_ground_aligned_facing_palms,
)
from igris_pyroki.palm_twist import solve_parallel_palm_twist
from igris_pyroki.result import IKResult
from igris_pyroki.solver import (
    COLLISION_SPHERES,
    BimanualIK,
    load_pyroki_urdf,
)
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK

_FRAME_COLORS = {
    "hand_root_left": (20, 70, 180),
    "hand_root_right": (90, 200, 255),
    "palm_target_left": (0, 150, 50),
    "palm_target_right": (100, 255, 150),
    "palm_solved_left": (0, 130, 170),
    "palm_solved_right": (90, 230, 255),
}


@dataclass(frozen=True)
class _BackgroundApproachAnchor:
    facing: Any
    collision_spheres: dict[str, dict[str, list]]


class RealPalmAlignmentViewer:
    """Show read-only ground/facing/approach/rotation IK candidates."""

    def __init__(
        self,
        ground_ik: WristAxisAlignmentIK,
        facing_ik: WristOrientationIK,
        approach_ik: BimanualIK,
        monitor: Any,
        *,
        port: int = 8080,
        minimum_palm_gap_m: float = DEFAULT_MINIMUM_PALM_GAP_M,
        lowstate_timeout_s: float = 0.10,
        collision_output_path: str | Path = "igris_collision_spheres.json",
        collision_envelope: CollisionEnvelope | None = None,
        background_planner: Any | None = None,
        enable_background_planning: bool = False,
        approach_precompute_lookahead_ratio: float = 0.20,
        approach_planning_deadline_s: float = 2.0,
        approach_backend: str = "cpu",
        detour_candidate_count: int = 16,
        view_mode: str = "combined",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ground_ik, WristAxisAlignmentIK):
            raise ValueError("ground_ik must be a WristAxisAlignmentIK")
        if not isinstance(facing_ik, WristOrientationIK) or isinstance(
            facing_ik, WristAxisAlignmentIK
        ):
            raise ValueError("facing_ik must be a full WristOrientationIK")
        if not isinstance(approach_ik, BimanualIK) or isinstance(
            approach_ik, WristOrientationIK
        ):
            raise ValueError("approach_ik must be a full-arm BimanualIK")
        if (
            isinstance(minimum_palm_gap_m, (bool, np.bool_))
            or not math.isfinite(float(minimum_palm_gap_m))
            or float(minimum_palm_gap_m) < 0.0
        ):
            raise ValueError("minimum_palm_gap_m must be finite and non-negative")
        if not hasattr(monitor, "latest_lowstate") or not hasattr(monitor, "close"):
            raise ValueError("monitor must provide latest_lowstate and close")
        if (
            isinstance(lowstate_timeout_s, (bool, np.bool_))
            or not math.isfinite(float(lowstate_timeout_s))
            or float(lowstate_timeout_s) <= 0.0
        ):
            raise ValueError("lowstate_timeout_s must be finite and positive")
        if not callable(clock):
            raise ValueError("clock must be callable")
        if view_mode not in ("alignment", "collision_editor", "combined"):
            raise ValueError(
                "view_mode must be alignment, collision_editor, or combined"
            )
        lookahead = float(approach_precompute_lookahead_ratio)
        if not math.isfinite(lookahead) or not 0.0 < lookahead <= 1.0:
            raise ValueError(
                "approach_precompute_lookahead_ratio must be within (0, 1]"
            )
        planning_deadline = float(approach_planning_deadline_s)
        if not math.isfinite(planning_deadline) or planning_deadline <= 0.0:
            raise ValueError(
                "approach_planning_deadline_s must be finite and positive"
            )
        self.ik = ground_ik
        self.facing_ik = facing_ik
        self.approach_ik = approach_ik
        self._rendered_robot_configurations: dict[int, tuple[Any, np.ndarray]] = {}
        self._background_approach_ik = None
        self._owns_background_planner = False
        if approach_backend not in ("cpu", "hybrid"):
            raise ValueError("approach_backend must be cpu or hybrid")
        self.approach_backend = approach_backend
        self.detour_candidate_count = detour_candidate_count
        if background_planner is not None:
            required = ("rebuild", "request", "snapshot", "close")
            if any(not hasattr(background_planner, name) for name in required):
                raise ValueError(
                    "background_planner must provide rebuild, request, "
                    "snapshot, and close"
                )
            self.approach_planner = background_planner
        elif enable_background_planning and view_mode != "collision_editor":
            worker_ik = BimanualIK(approach_ik.config)
            initial_collision_spheres = approach_ik.collision_spheres
            worker_ik.replace_collision_spheres(initial_collision_spheres)
            worker_ik.warmup(worker_ik.default_configuration())
            active_model = [initial_collision_spheres]
            hybrid = None
            if approach_backend == "hybrid":
                from igris_pyroki.hybrid_approach import HybridPalmApproach
                hybrid = HybridPalmApproach(worker_ik, candidate_count=detour_candidate_count,
                                            deadline_s=planning_deadline)
                hybrid.warmup()

            def _solve_background_route(
                anchor: _BackgroundApproachAnchor,
                start_configuration: Any,
                ratio: float,
            ):
                if active_model[0] != anchor.collision_spheres:
                    worker_ik.replace_collision_spheres(
                        anchor.collision_spheres
                    )
                    active_model[0] = anchor.collision_spheres
                if hybrid is not None:
                    return hybrid.solve(
                        anchor.facing, approach_ratio=ratio,
                        minimum_gap_m=self.minimum_palm_gap_m,
                        start_configuration=start_configuration,
                    )
                return solve_collision_aware_palm_approach(
                    worker_ik,
                    anchor.facing,
                    approach_ratio=ratio,
                    minimum_gap_m=self.minimum_palm_gap_m,
                    start_configuration=start_configuration,
                )

            self._background_approach_ik = worker_ik
            self.approach_planner = BackgroundApproachPlanner(
                _solve_background_route,
                coarse_step=0.05,
                lookahead_ratio=lookahead,
                planning_deadline_s=planning_deadline,
            )
            self._owns_background_planner = True
        else:
            self.approach_planner = None
        self.minimum_palm_gap_m = float(minimum_palm_gap_m)
        self.approach_precompute_lookahead_ratio = lookahead
        self.approach_planning_deadline_s = planning_deadline
        self.view_mode = view_mode
        self.lowstate_timeout_s = float(lowstate_timeout_s)
        self._clock = clock
        self.monitor = monitor
        self.close_requested = False
        self._closed = False
        self.last_result = None
        self.last_solution = None
        self.last_facing_solution = None
        self.last_approach_solution = None
        self.last_approach_route = None
        self.last_twist_solution = None
        self._last_state = None
        self._planning_state = None
        self._capture_requested = False
        self._alignment_key = None
        self._candidates_visible = True
        self._approach_dirty = True
        self._twist_dirty = True
        self._background_anchor_ready = False
        self._background_rebuild_requested = False
        self._collision_editor_syncing = False
        self._collision_editor_lock = threading.RLock()
        self._last_collision_configuration = self.ik.default_configuration()
        self.collision_envelope = (
            CollisionEnvelope.from_pyroki(self.approach_ik.collision_spheres)
            if collision_envelope is None
            else collision_envelope
        )
        self.collision_preview: CollisionPrimitive | None = None
        self.collision_preview_spheres: list[tuple[Any, int]] = []
        self.collision_output_path = Path(collision_output_path).expanduser().resolve()
        self.port = resolve_viser_port(port)
        self.url = f"http://localhost:{self.port}"

        self.server = viser.ViserServer(port=self.port)
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.root = self.server.scene.add_frame(
            "/igris", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        self.measured_root = self.server.scene.add_frame(
            "/igris_measured", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        visual_urdf = load_pyroki_urdf(load_meshes=True)
        self.actual = ViserUrdf(
            self.server, visual_urdf, root_node_name="/igris_measured/robot"
        )
        self.ground_ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/ground_aligned",
            rgba=(255, 175, 45, 0.35),
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/palm_facing",
            rgba=(45, 220, 235, 0.35),
        )
        self.approach_ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/palm_approach",
            rgba=(190, 65, 255, 0.42),
        )
        self.detour_ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/elbow_out_waypoint",
            rgba=(40, 235, 105, 0.46),
        )
        self.rotation_ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            visual_urdf,
            root_node_name="/igris/palm_rotation",
            rgba=(255, 75, 55, 0.48),
        )
        q0 = self.ik.default_configuration()
        q_pyroki = self.ik.to_pyroki(q0)
        self.actual.update_cfg(q_pyroki)
        self.ground_ghost.update_cfg(q_pyroki)
        self.ghost.update_cfg(q_pyroki)
        self.approach_ghost.update_cfg(q_pyroki)
        self.detour_ghost.update_cfg(q_pyroki)
        self.detour_ghost.show_visual = False
        self.rotation_ghost.update_cfg(q_pyroki)

        self.hand_root_left = self._add_role_frame("hand_root_left")
        self.hand_root_right = self._add_role_frame("hand_root_right")
        self.palm_target_left = self._add_role_frame("palm_target_left")
        self.palm_target_right = self._add_role_frame("palm_target_right")
        self.palm_solved_left = self._add_role_frame("palm_solved_left")
        self.palm_solved_right = self._add_role_frame("palm_solved_right")
        self.collision_spheres = self._add_collision_spheres()
        self._add_collision_editor()
        self.alignment_folder = self.server.gui.add_folder(
            "Palm Alignment", expand_by_default=True
        )
        with self.alignment_folder:
            self._add_alignment_controls()

        self.alignment_folder.visible = view_mode != "collision_editor"
        self.collision_editor_folder.visible = view_mode != "alignment"
        self.collision_link_frame.visible = view_mode != "alignment"
        self.collision_gizmo.visible = view_mode != "alignment"
        if view_mode == "alignment":
            self.show_collision_spheres.value = False
            self._set_collision_sphere_visibility()
        elif view_mode == "collision_editor":
            for ghost in (
                self.ground_ghost,
                self.ghost,
                self.approach_ghost,
                self.detour_ghost,
                self.rotation_ghost,
            ):
                ghost.show_visual = False
            for frame in (
                self.hand_root_left,
                self.hand_root_right,
                self.palm_target_left,
                self.palm_target_right,
                self.palm_solved_left,
                self.palm_solved_right,
            ):
                frame.visible = False

        @self.approach_ratio.on_update
        def _request_approach(_event) -> None:
            self._approach_dirty = True
            if self.approach_planner is None:
                self._twist_dirty = True
            else:
                self.approach_planner.request(
                    float(self.approach_ratio.value) / 100.0
                )

        @self.rebuild_approach_button.on_click
        def _request_approach_rebuild(_event) -> None:
            self.request_plan_capture()

        @self.palm_rotation_deg.on_update
        def _request_rotation(_event) -> None:
            self._twist_dirty = True

        def _request_elbow_rebuild(_event) -> None:
            self._approach_dirty = True
            self._twist_dirty = True
            self._background_rebuild_requested = True

        self.force_elbow_seed.on_update(_request_elbow_rebuild)
        self.left_elbow_seed_deg.on_update(_request_elbow_rebuild)
        self.right_elbow_seed_deg.on_update(_request_elbow_rebuild)

        @self.show_collision_spheres.on_update
        def _toggle_collision_spheres(_event) -> None:
            self._set_collision_sphere_visibility()

        @self.collision_link.on_update
        def _select_collision_link(_event) -> None:
            if not self._collision_editor_syncing:
                self._refresh_collision_editor_selection(
                    preferred_link=str(self.collision_link.value)
                )

        @self.collision_sphere.on_update
        def _select_collision_sphere(_event) -> None:
            if not self._collision_editor_syncing:
                self._refresh_collision_editor_selection(
                    preferred_id=self._selected_collision_sphere_id()
                )

        @self.collision_group.on_update
        def _select_collision_group(_event) -> None:
            if not self._collision_editor_syncing:
                group_id = self._selected_collision_group_id()
                if group_id is not None:
                    group = self.collision_envelope.group(group_id)
                    preferred_id = group.sphere_ids[0] if group.sphere_ids else None
                    self._refresh_collision_editor_selection(
                        preferred_link=group.link_name,
                        preferred_id=preferred_id,
                        preferred_group_id=group_id,
                    )

        @self.collision_gizmo.on_update
        def _move_collision_sphere(_event) -> None:
            if not self._collision_editor_syncing:
                self._update_collision_preview_from_gizmo()

        for center_control in (
            self.collision_center_x,
            self.collision_center_y,
            self.collision_center_z,
        ):
            center_control.on_update(self._update_collision_sphere_from_gui)

        @self.collision_radius.on_update
        def _resize_collision_sphere(_event) -> None:
            if not self._collision_editor_syncing:
                self._refresh_collision_primitive_preview()

        for preview_control in (
            self.collision_shape,
            self.collision_capsule_length,
            self.collision_box_x,
            self.collision_box_y,
            self.collision_box_z,
        ):
            preview_control.on_update(self._refresh_collision_primitive_preview)

        @self.show_robot_meshes.on_update
        def _toggle_robot_meshes(_event) -> None:
            self._set_robot_mesh_visibility()

        @self.collision_add_button.on_click
        def _add_collision_shape(_event) -> None:
            self._run_collision_editor_action(self._place_collision_primitive)

        @self.collision_duplicate_button.on_click
        def _duplicate_collision_sphere(_event) -> None:
            self._run_collision_editor_action(self._duplicate_editor_sphere)

        @self.collision_delete_button.on_click
        def _delete_collision_sphere(_event) -> None:
            self._run_collision_editor_action(self._delete_editor_sphere)

        @self.collision_delete_group_button.on_click
        def _delete_collision_group(_event) -> None:
            self._run_collision_editor_action(self._delete_editor_group)

        @self.collision_mirror_button.on_click
        def _mirror_collision_sphere(_event) -> None:
            self._run_collision_editor_action(self._mirror_editor_sphere)

        @self.collision_apply_button.on_click
        def _apply_collision_model(_event) -> None:
            self._run_collision_editor_action(self._apply_collision_envelope)

        @self.collision_save_button.on_click
        def _save_collision_model(_event) -> None:
            self._run_collision_editor_action(self._save_collision_envelope)

        @self.close_button.on_click
        def _close(_event) -> None:
            self.close_requested = True

        @self.export_box_snapshot_button.on_click
        def _export_box_snapshot(_event) -> None:
            try:
                path = self.export_box_skill_snapshot()
                self.export_box_snapshot_status.value = str(path)
            except ValueError as exc:
                self.export_box_snapshot_status.value = f"BLOCKED | {exc}"

        @self.collision_close_button.on_click
        def _close_editor(_event) -> None:
            self.close_requested = True

    def _add_alignment_controls(self) -> None:
        self.export_box_snapshot_button = self.server.gui.add_button(
            "Export box skill snapshot"
        )
        self.export_box_snapshot_status = self.server.gui.add_text(
            "Box skill snapshot", "Exports successful preview + measured return posture", disabled=True
        )
        self.mode = self.server.gui.add_text(
            "Mode", "read-only | no LowCmd publisher", disabled=True
        )
        self.planning_reference = self.server.gui.add_text(
            "Planning reference", "Waiting for first valid LowState/IMU capture", disabled=True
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
        self.force_elbow_seed = self.server.gui.add_checkbox(
            "Use adjustable elbow seed",
            initial_value=True,
        )
        self.left_elbow_seed_deg = self.server.gui.add_slider(
            "Left elbow seed (deg)",
            min=-120.0,
            max=0.0,
            step=1.0,
            initial_value=-60.0,
        )
        self.right_elbow_seed_deg = self.server.gui.add_slider(
            "Right elbow seed (deg)",
            min=-120.0,
            max=0.0,
            step=1.0,
            initial_value=-60.0,
        )
        self.elbow_status = self.server.gui.add_text(
            "Elbow pitch",
            "waiting | mode=fixed -60 deg",
            disabled=True,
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
        self.approach_planning_status = self.server.gui.add_text(
            "Approach planner",
            (
                "background=waiting"
                if self.approach_planner is not None
                else "background=disabled | synchronous fallback"
            ),
            disabled=True,
        )
        self.approach_timing_status = self.server.gui.add_text(
            "Approach timings", "waiting", disabled=True,
        )
        self.approach_backend_status = self.server.gui.add_text(
            "Planning backend",
            (f"CPU direct + GPU detour | {self.detour_candidate_count} candidates | 1–8 cm | CPU revalidated"
             if self.approach_backend == "hybrid" else "CPU direct + sequential detour"),
            disabled=True,
        )
        self.rebuild_approach_button = self.server.gui.add_button(
            "Capture state & IMU / rebuild"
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

    @staticmethod
    def _set_frame(handle: Any, pose) -> None:
        handle.position = pose.position
        handle.wxyz = pose.wxyz

    def _add_role_frame(self, role: str) -> Any:
        parent = "/igris_measured" if role.startswith("hand_root_") else "/igris"
        return self.server.scene.add_frame(
            f"{parent}/frames/{role}",
            axes_length=0.075,
            axes_radius=0.0035,
            origin_radius=0.008,
            origin_color=_FRAME_COLORS[role],
            show_axes=True,
        )

    def _add_collision_editor(self) -> None:
        envelope_links = {
            self.collision_envelope.sphere(sphere_id).link_name
            for sphere_id in self.collision_envelope.sphere_ids()
        }
        links = tuple(
            link
            for link in self.approach_ik.robot.links.names
            if link in set(COLLISION_SPHERES) | envelope_links
        )
        if not links:
            raise ValueError("collision editor requires at least one robot link")
        initial_link = links[0]
        initial_ids = self.collision_envelope.sphere_ids(initial_link)
        initial_sphere = str(initial_ids[0]) if initial_ids else "none"
        initial_groups = self.collision_envelope.group_ids(initial_link)
        initial_group = (
            self._collision_group_option(initial_groups[0])
            if initial_groups
            else "none"
        )
        self.collision_editor_folder = self.server.gui.add_folder(
            "Collision Editor", expand_by_default=True
        )
        with self.collision_editor_folder:
            self.collision_editor_status = self.server.gui.add_text(
                "Status",
                f"preview=active model | output={self.collision_output_path}",
                disabled=True,
            )
            self.show_collision_spheres = self.server.gui.add_checkbox(
                "Show collision spheres",
                initial_value=True,
            )
            self.collision_link = self.server.gui.add_dropdown(
                "Link", links, initial_value=initial_link
            )
            self.collision_sphere = self.server.gui.add_dropdown(
                "Sphere",
                tuple(str(value) for value in initial_ids) or ("none",),
                initial_value=initial_sphere,
            )
            self.collision_group = self.server.gui.add_dropdown(
                "Primitive group",
                tuple(self._collision_group_option(value) for value in initial_groups)
                or ("none",),
                initial_value=initial_group,
            )
            self.collision_center_x = self.server.gui.add_number(
                "Center X (m)", 0.0, min=-1.0, max=1.0, step=0.005
            )
            self.collision_center_y = self.server.gui.add_number(
                "Center Y (m)", 0.0, min=-1.0, max=1.0, step=0.005
            )
            self.collision_center_z = self.server.gui.add_number(
                "Center Z (m)", 0.0, min=-1.0, max=1.0, step=0.005
            )
            self.collision_shape = self.server.gui.add_dropdown(
                "Preview shape",
                ("Sphere", "Capsule", "Box fill"),
                initial_value="Sphere",
            )
            self.collision_radius = self.server.gui.add_slider(
                "Radius (m)",
                min=0.005,
                max=0.150,
                step=0.001,
                initial_value=0.040,
            )
            self.collision_capsule_length = self.server.gui.add_slider(
                "Capsule length (m)",
                min=0.010,
                max=0.500,
                step=0.005,
                initial_value=0.100,
            )
            self.collision_box_x = self.server.gui.add_slider(
                "Box X (m)", min=0.010, max=0.500, step=0.005, initial_value=0.100
            )
            self.collision_box_y = self.server.gui.add_slider(
                "Box Y (m)", min=0.010, max=0.500, step=0.005, initial_value=0.100
            )
            self.collision_box_z = self.server.gui.add_slider(
                "Box Z (m)", min=0.010, max=0.500, step=0.005, initial_value=0.100
            )
            self.show_robot_meshes = self.server.gui.add_checkbox(
                "Show robot meshes",
                initial_value=True,
            )
            self.collision_add_button = self.server.gui.add_button("Place preview")
            self.collision_duplicate_button = self.server.gui.add_button(
                "Duplicate sphere"
            )
            self.collision_mirror_button = self.server.gui.add_button(
                "Mirror sphere L/R"
            )
            self.collision_delete_button = self.server.gui.add_button(
                "Delete sphere"
            )
            self.collision_delete_group_button = self.server.gui.add_button(
                "Delete group"
            )
            self.collision_apply_button = self.server.gui.add_button(
                "Apply & rebuild IK"
            )
            self.collision_save_button = self.server.gui.add_button("Save JSON")
            self.collision_close_button = self.server.gui.add_button("Close")
        self.collision_link_frame = self.server.scene.add_frame(
            "/igris/collision_editor/link",
            show_axes=True,
            axes_length=0.06,
            axes_radius=0.0025,
            origin_radius=0.006,
            origin_color=(255, 200, 0),
        )
        self.collision_gizmo = self.server.scene.add_transform_controls(
            "/igris/collision_editor/link/gizmo",
            scale=0.16,
            line_width=4.0,
            depth_test=False,
            position=(0.0, 0.0, 0.0),
        )
        self._refresh_collision_editor_selection(
            preferred_link=initial_link,
            preferred_id=int(initial_sphere) if initial_sphere != "none" else None,
        )
        self._refresh_collision_primitive_preview()

    def _add_collision_spheres(self) -> list[tuple[Any, int]]:
        handles: list[tuple[Any, int]] = []
        for sphere_id in self.collision_envelope.sphere_ids():
            sphere = self.collision_envelope.sphere(sphere_id)
            handle = self.server.scene.add_icosphere(
                f"/igris/collision_spheres/{sphere.link_name}_{sphere_id}",
                radius=float(sphere.radius_m),
                color=(255, 55, 35),
                wireframe=True,
                opacity=0.35,
                cast_shadow=False,
                receive_shadow=False,
            )
            handles.append((handle, sphere_id))
        return handles

    def _rebuild_collision_sphere_handles(self) -> None:
        with self._collision_editor_lock:
            for handle, _sphere_id in self.collision_spheres:
                handle.remove()
            self.collision_spheres = self._add_collision_spheres()
            self._update_collision_spheres(self._last_collision_configuration)

    def _rebuild_collision_preview_handles(self) -> None:
        with self._collision_editor_lock:
            for handle, _index in self.collision_preview_spheres:
                handle.remove()
            self.collision_preview_spheres = []
            if self.collision_preview is None:
                return
            for index, radius in enumerate(self.collision_preview.radii):
                handle = self.server.scene.add_icosphere(
                    f"/igris/collision_editor/preview/sphere_{index}",
                    radius=float(radius),
                    color=(0, 225, 255),
                    wireframe=True,
                    opacity=0.72,
                    cast_shadow=False,
                    receive_shadow=False,
                )
                self.collision_preview_spheres.append((handle, index))
            self._update_collision_spheres(self._last_collision_configuration)

    def _set_collision_sphere_visibility(self) -> None:
        with self._collision_editor_lock:
            visible = (
                bool(self.show_collision_spheres.value)
                and self._candidates_visible
            )
            for handle, _sphere_id in self.collision_spheres:
                handle.visible = visible
            for handle, _index in self.collision_preview_spheres:
                handle.visible = visible

    def _update_collision_spheres(self, configuration: Any) -> None:
        with self._collision_editor_lock:
            self._last_collision_configuration = configuration
            q = self.approach_ik.to_pyroki(configuration)
            fk = np.asarray(
                self.approach_ik.robot.forward_kinematics(q)
            )
            collision_links = {
                self.collision_envelope.sphere(value).link_name
                for value in self.collision_envelope.sphere_ids()
            }
            if self.collision_preview is not None:
                collision_links.add(self.collision_preview.link_name)
            selected_link = str(self.collision_link.value)
            link_indices = {
                name: self.approach_ik.robot.links.names.index(name)
                for name in collision_links | {selected_link}
            }
            for handle, sphere_id in self.collision_spheres:
                sphere = self.collision_envelope.sphere(sphere_id)
                link_pose = fk[link_indices[sphere.link_name]]
                handle.position = link_pose[4:] + rotate_vector(
                    link_pose[:4], sphere.center
                )
            if self.collision_preview is not None:
                preview_pose = fk[link_indices[self.collision_preview.link_name]]
                for handle, index in self.collision_preview_spheres:
                    handle.position = preview_pose[4:] + rotate_vector(
                        preview_pose[:4], self.collision_preview.centers[index]
                    )
            link_pose = fk[link_indices[selected_link]]
            self.collision_link_frame.wxyz = link_pose[:4]
            self.collision_link_frame.position = link_pose[4:]
            self._set_collision_sphere_visibility()

    def _selected_collision_sphere_id(self) -> int | None:
        value = str(self.collision_sphere.value)
        return None if value == "none" else int(value)

    def _collision_group_option(self, group_id: int) -> str:
        group = self.collision_envelope.group(group_id)
        return (
            f"{group.group_id} | {group.link_name} | "
            f"{group.shape_kind} | {len(group.sphere_ids)}"
        )

    def _selected_collision_group_id(self) -> int | None:
        value = str(self.collision_group.value)
        if value == "none":
            return None
        try:
            return int(value.split("|", maxsplit=1)[0].strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid collision group selection: {value}") from exc

    def _refresh_collision_editor_selection(
        self,
        *,
        preferred_link: str | None = None,
        preferred_id: int | None = None,
        preferred_group_id: int | None = None,
    ) -> None:
        self._collision_editor_syncing = True
        try:
            link = preferred_link or str(self.collision_link.value)
            if preferred_id is not None:
                candidate = self.collision_envelope.sphere(preferred_id)
                link = candidate.link_name
            self.collision_link.value = link
            ids = self.collision_envelope.sphere_ids(link)
            options = tuple(str(value) for value in ids) or ("none",)
            self.collision_sphere.options = options
            selected = preferred_id if preferred_id in ids else (ids[0] if ids else None)
            self.collision_sphere.value = "none" if selected is None else str(selected)
            group_ids = self.collision_envelope.group_ids(link)
            group_options = tuple(
                self._collision_group_option(group_id) for group_id in group_ids
            ) or ("none",)
            self.collision_group.options = group_options
            if preferred_group_id not in group_ids:
                preferred_group_id = (
                    self.collision_envelope.group_for_sphere(selected).group_id
                    if selected is not None
                    else (group_ids[0] if group_ids else None)
                )
            self.collision_group.value = (
                "none"
                if preferred_group_id is None
                else self._collision_group_option(preferred_group_id)
            )
            if selected is None:
                self.collision_gizmo.visible = True
                self.collision_gizmo.position = (0.0, 0.0, 0.0)
                self._set_collision_center_controls((0.0, 0.0, 0.0))
            else:
                sphere = self.collision_envelope.sphere(selected)
                self.collision_gizmo.visible = True
                self.collision_gizmo.position = sphere.center
                self._set_collision_center_controls(sphere.center)
                self.collision_radius.value = sphere.radius_m
            self._update_collision_spheres(self._last_collision_configuration)
        finally:
            self._collision_editor_syncing = False
        self._refresh_collision_primitive_preview()

    def _update_collision_preview_from_gizmo(self) -> None:
        self._collision_editor_syncing = True
        try:
            self._set_collision_center_controls(self.collision_gizmo.position)
        finally:
            self._collision_editor_syncing = False
        self._refresh_collision_primitive_preview()

    def _set_collision_center_controls(self, center: Any) -> None:
        self.collision_center_x.value = float(center[0])
        self.collision_center_y.value = float(center[1])
        self.collision_center_z.value = float(center[2])

    def _update_collision_sphere_from_gui(self, _event: Any) -> None:
        if not self._collision_editor_syncing:
            self._update_collision_preview_from_fields()

    def _update_collision_preview_from_fields(self) -> None:
        center = (
            float(self.collision_center_x.value),
            float(self.collision_center_y.value),
            float(self.collision_center_z.value),
        )
        self._collision_editor_syncing = True
        try:
            self.collision_gizmo.position = center
        finally:
            self._collision_editor_syncing = False
        self._refresh_collision_primitive_preview()

    def _set_robot_mesh_visibility(self) -> None:
        visible = bool(self.show_robot_meshes.value)
        self.actual.show_visual = visible
        for ghost in (
            self.ground_ghost,
            self.ghost,
            self.approach_ghost,
            self.rotation_ghost,
        ):
            ghost.show_visual = visible and self._candidates_visible
        self.detour_ghost.show_visual = (
            visible
            and self._candidates_visible
            and self.last_approach_route is not None
            and self.last_approach_route.mode == "detour"
        )

    def _collision_primitive_from_controls(self) -> CollisionPrimitive:
        link = str(self.collision_link.value)
        center = self.collision_gizmo.position
        wxyz = self.collision_gizmo.wxyz
        radius = float(self.collision_radius.value)
        shape = str(self.collision_shape.value)
        if shape == "Sphere":
            return CollisionPrimitive.sphere(
                link,
                center=center,
                radius_m=radius,
            )
        if shape == "Capsule":
            return CollisionPrimitive.capsule(
                link,
                center=center,
                wxyz=wxyz,
                length_m=float(self.collision_capsule_length.value),
                radius_m=radius,
                max_spacing_m=radius,
            )
        if shape == "Box fill":
            return CollisionPrimitive.box_fill(
                link,
                center=center,
                wxyz=wxyz,
                size_m=(
                    float(self.collision_box_x.value),
                    float(self.collision_box_y.value),
                    float(self.collision_box_z.value),
                ),
                radius_m=radius,
            )
        raise ValueError(f"unsupported collision shape: {shape}")

    def _refresh_collision_primitive_preview(self, _event: Any = None) -> None:
        with self._collision_editor_lock:
            if self._collision_editor_syncing:
                return
            try:
                self.collision_preview = self._collision_primitive_from_controls()
            except ValueError as exc:
                self.collision_preview = None
                self._rebuild_collision_preview_handles()
                self.collision_editor_status.value = f"invalid preview | {exc}"
                return
            self._rebuild_collision_preview_handles()
            self.collision_editor_status.value = (
                f"preview ready | {self.collision_preview.shape_kind} | "
                f"spheres={len(self.collision_preview.centers)} | not placed"
            )

    def _place_collision_primitive(self) -> int:
        self._refresh_collision_primitive_preview()
        if self.collision_preview is None:
            raise ValueError("no valid collision preview")
        primitive = self.collision_preview
        group_id = self.collision_envelope.place_primitive(primitive)
        group = self.collision_envelope.group(group_id)
        self._rebuild_collision_sphere_handles()
        self._refresh_collision_editor_selection(
            preferred_link=group.link_name,
            preferred_id=group.sphere_ids[0],
            preferred_group_id=group_id,
        )
        self.collision_editor_status.value = (
            f"placed group={group_id} | {group.shape_kind} | "
            f"spheres={len(group.sphere_ids)} | pending Apply"
        )
        return group_id

    def _duplicate_editor_sphere(self) -> int:
        sphere_id = self._selected_collision_sphere_id()
        if sphere_id is None:
            raise ValueError("no selected sphere")
        created = self.collision_envelope.duplicate_sphere(sphere_id)
        self._rebuild_collision_sphere_handles()
        self._refresh_collision_editor_selection(preferred_id=created)
        self.collision_editor_status.value = (
            f"preview duplicated sphere={created} | pending Apply"
        )
        return created

    def _mirror_editor_sphere(self) -> int:
        sphere_id = self._selected_collision_sphere_id()
        if sphere_id is None:
            raise ValueError("no selected sphere")
        created = self.collision_envelope.mirror_sphere(sphere_id)
        self._rebuild_collision_sphere_handles()
        self._refresh_collision_editor_selection(preferred_id=created)
        self.collision_editor_status.value = (
            f"preview mirrored sphere={created} | pending Apply"
        )
        return created

    def _delete_editor_sphere(self) -> None:
        sphere_id = self._selected_collision_sphere_id()
        if sphere_id is None:
            raise ValueError("no selected sphere")
        link = self.collision_envelope.sphere(sphere_id).link_name
        self.collision_envelope.delete_sphere(sphere_id)
        self._rebuild_collision_sphere_handles()
        self._refresh_collision_editor_selection(preferred_link=link)
        self.collision_editor_status.value = (
            f"preview deleted sphere={sphere_id} | pending Apply"
        )

    def _delete_editor_group(self) -> None:
        group_id = self._selected_collision_group_id()
        if group_id is None:
            raise ValueError("no selected collision group")
        group = self.collision_envelope.group(group_id)
        self.collision_envelope.delete_group(group_id)
        self._rebuild_collision_sphere_handles()
        self._refresh_collision_editor_selection(preferred_link=group.link_name)
        self.collision_editor_status.value = (
            f"deleted group={group_id} | {group.shape_kind} | "
            f"spheres={len(group.sphere_ids)} | pending Apply"
        )

    def _apply_collision_envelope(self) -> None:
        self.approach_ik.replace_collision_spheres(
            self.collision_envelope.to_pyroki()
        )
        self._approach_dirty = True
        self._twist_dirty = True
        self._background_rebuild_requested = True
        self.collision_editor_status.value = (
            f"applied {len(self.collision_envelope.sphere_ids())} spheres | "
            "next IK solve recompiles"
        )

    def _save_collision_envelope(self) -> Path:
        output = self.collision_envelope.save_json(self.collision_output_path)
        self.collision_editor_status.value = f"saved {output}"
        return output

    def _run_collision_editor_action(self, action: Callable[[], Any]) -> None:
        with self._collision_editor_lock:
            try:
                action()
            except ValueError as exc:
                self.collision_editor_status.value = f"invalid | {exc}"

    def export_box_skill_snapshot(self) -> Path:
        """Export the current successful candidate, not a physical grasp claim."""
        import json

        state = self.monitor.latest_lowstate()
        if state is None or float(self._clock()) - state.received_at_s > self.lowstate_timeout_s:
            raise ValueError("fresh_lowstate_required_for_snapshot")
        # Never silently substitute an earlier stage for a failed requested twist.
        solution = self.last_twist_solution
        if solution is None or not solution.success:
            raise ValueError("successful_final_palm_preview_required")
        path = self.collision_output_path.parent / "palm_skill_snapshot.json"
        reference = getattr(self, "_planning_state", None) or state
        payload = {
            "source": "offline_palm_preview_not_physical_grasp",
            "q_sdk": solution.configuration.q_sdk.tolist(),
            "return_q_sdk": np.asarray(reference.q_joint).tolist(),
            "imu_wxyz": None if reference.imu_wxyz is None else np.asarray(reference.imu_wxyz).tolist(),
            "collision_spheres": self.approach_ik.collision_spheres,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n")
        return path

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
        self.detour_ghost.show_visual = (
            visible
            and self.last_approach_route is not None
            and self.last_approach_route.mode == "detour"
        )
        for frame in (
            self.palm_target_left,
            self.palm_target_right,
            self.palm_solved_left,
            self.palm_solved_right,
        ):
            frame.visible = visible
        self._candidates_visible = visible
        self._set_collision_sphere_visibility()

    def _invalidate_candidates(self, reason: str) -> None:
        self._capture_requested = False
        self.last_result = None
        self.last_solution = None
        self.last_facing_solution = None
        self.last_approach_solution = None
        self.last_approach_route = None
        self.last_twist_solution = None
        self._last_state = None
        self._approach_dirty = True
        self._twist_dirty = True
        self._background_anchor_ready = False
        self._background_rebuild_requested = True
        self._set_candidate_visibility(False)
        self.rebuild_approach_button.disabled = True
        self.approach_status.value = f"unavailable | reasons={reason}"
        self.palm_rotation_status.value = f"unavailable | reasons={reason}"
        self.elbow_status.value = f"unavailable | reasons={reason}"

    def _update_robot_configuration(self, robot: Any, q: Any) -> None:
        """Skip identical URDF submissions, without rounding measured motion."""
        values = np.asarray(q)
        cached = self._rendered_robot_configurations.get(id(robot))
        if cached is not None and cached[0] is robot and np.array_equal(cached[1], values):
            return
        robot.update_cfg(values)
        self._rendered_robot_configurations[id(robot)] = (robot, values.copy())

    def _show_approach_route(
        self,
        route: Any,
        *,
        requested_ratio: float,
        planned_ratio: float,
        preview_configuration: Any | None = None,
        background_label: str | None = None,
    ) -> None:
        approach = route.approach_solution
        previous_route = self.last_approach_route
        previous_configuration = (
            self.last_approach_solution.configuration
            if self.last_approach_solution is not None
            else None
        )
        if preview_configuration is not None:
            target_hands = palm_approach_hand_root_targets(
                approach.facing_solution.solved_hands,
                approach_ratio=planned_ratio,
                minimum_gap_m=self.minimum_palm_gap_m,
            )
            solved_hands = self.approach_ik.forward(preview_configuration)
            approach = PalmApproachSolution(
                facing_solution=approach.facing_solution,
                approach_ratio=planned_ratio,
                initial_gap_m=palm_gap_m(
                    approach.facing_solution.solved_hands
                ),
                target_gap_m=palm_gap_m(target_hands),
                target_hands=target_hands,
                ik_result=IKResult(
                    preview_configuration,
                    success=True,
                    collision_free=True,
                ),
                solved_hands=solved_hands,
                actual_gap_m=palm_gap_m(solved_hands),
            )
        self.last_approach_route = route
        if not route.success:
            self.last_approach_solution = None
            self.last_twist_solution = None
            self._update_robot_configuration(self.approach_ghost,
                self.approach_ik.to_pyroki(route.last_safe_configuration)
            )
            self.approach_ghost.show_visual = True
            self.detour_ghost.show_visual = False
            self.rotation_ghost.show_visual = False
            self._update_collision_spheres(route.last_safe_configuration)
            self._set_palm_frames(
                approach.target_hands,
                self.approach_ik.forward(route.last_safe_configuration),
            )
            self.approach_status.value = (
                "COLLISION_BLOCKED | "
                f"requested={requested_ratio * 100.0:.0f}% | "
                f"planned={planned_ratio * 100.0:.0f}% | "
                "clearance="
                f"{route.min_collision_distance_m * 1000.0:.1f} mm | "
                "direct+elbow-out search exhausted"
            )
            self.palm_rotation_status.value = (
                "unavailable | reasons=approach_collision_blocked"
            )
            self._twist_dirty = False
            return

        self.last_approach_solution = approach
        if (
            previous_route is not route
            or previous_configuration is None
            or not np.array_equal(
                previous_configuration.q_sdk,
                approach.configuration.q_sdk,
            )
        ):
            self._twist_dirty = True
        if route.waypoint_configuration is None:
            self.detour_ghost.show_visual = False
        else:
            self._update_robot_configuration(self.detour_ghost,
                self.approach_ik.to_pyroki(route.waypoint_configuration)
            )
            self.detour_ghost.show_visual = True
        self._update_robot_configuration(self.approach_ghost,
            self.approach_ik.to_pyroki(approach.configuration)
        )
        self.approach_ghost.show_visual = True
        self._update_collision_spheres(approach.configuration)
        state_label, reasons = self._state_label_and_reasons(approach)
        background = f" | {background_label}" if background_label else ""
        self.approach_status.value = (
            f"{state_label} | route={route.mode} | "
            f"requested={requested_ratio * 100.0:.0f}% | "
            f"planned={planned_ratio * 100.0:.0f}% | "
            f"previewed={planned_ratio * 100.0:.0f}%{background} | "
            f"initial={approach.initial_gap_m * 100.0:.1f} cm | "
            f"minimum={self.minimum_palm_gap_m * 100.0:.1f} cm | "
            f"target={approach.target_gap_m * 100.0:.1f} cm | "
            f"actual={approach.actual_gap_m * 100.0:.1f} cm | "
            f"elbow out={route.elbow_outward_offset_m * 100.0:.1f} cm | "
            f"clearance={route.min_collision_distance_m * 1000.0:.1f} mm | "
            f"arm path={route.total_arm_motion_rad:.3f} rad"
            f"{reasons}"
        )

    def _refresh_approach(self, facing: Any) -> None:
        if self.approach_planner is not None:
            requested = float(self.approach_ratio.value) / 100.0
            if (
                not self._background_anchor_ready
                or self._background_rebuild_requested
            ):
                anchor = _BackgroundApproachAnchor(
                    facing=facing,
                    collision_spheres=self.approach_ik.collision_spheres,
                )
                self.approach_planner.rebuild(
                    anchor,
                    initial_configuration=facing.configuration,
                    requested_ratio=requested,
                )
                self._background_anchor_ready = True
                self._background_rebuild_requested = False
                self.last_approach_route = None
                self.last_approach_solution = None
                self.last_twist_solution = None
            self.approach_planner.request(requested)
            snapshot = self.approach_planner.snapshot()
            timing = getattr(snapshot, "timing_totals", {})
            self.approach_timing_status.value = (
                "generation totals | "
                f"IK+FK={timing.get('ik_s', 0)*1000:.1f} ms "
                f"({timing.get('ik_calls', 0):.0f} calls) | "
                f"path collision={timing.get('collision_s', 0)*1000:.1f} ms "
                f"({timing.get('path_checks', 0):.0f} checks) | "
                f"detour inclusive={timing.get('detour_s', 0)*1000:.1f} ms | "
                f"returned-route compute={timing.get('total_s', 0)*1000:.1f} ms | "
                f"worker wall={timing.get('worker_wall_s', 0)*1000:.1f} ms "
                f"({timing.get('worker_calls', 0):.0f} attempts) | "
                f"failed attempts={timing.get('failed_wall_s', 0)*1000:.1f} ms"
            )
            background = "running" if snapshot.planning else "ready"
            planned = (
                "none"
                if snapshot.planned_ratio is None
                else f"{snapshot.planned_ratio * 100.0:.0f}%"
            )
            safe_max = (
                "none"
                if snapshot.safe_max_ratio is None
                else f"{snapshot.safe_max_ratio * 100.0:.0f}%"
            )
            blocked = (
                "none"
                if snapshot.blocked_ratio is None
                else f"{snapshot.blocked_ratio * 100.0:.0f}%"
            )
            self.approach_planning_status.value = (
                f"background={background} | generation={snapshot.generation} | "
                f"requested={snapshot.requested_ratio * 100.0:.0f}% | "
                f"planned={planned} | safe max={safe_max} | blocked={blocked} | "
                f"completed={snapshot.completed_count} | "
                f"pending={snapshot.pending_count} | "
                f"elapsed={snapshot.planning_elapsed_s:.3f}s | "
                f"deadline={'exceeded' if snapshot.deadline_exceeded else 'ok'} | "
                f"error={snapshot.last_error or 'none'}"
            )
            if snapshot.preview_route is None:
                self.last_approach_solution = None
                self.last_approach_route = None
                self.last_twist_solution = None
                self.detour_ghost.show_visual = False
                self.approach_ghost.show_visual = False
                self.rotation_ghost.show_visual = False
                suffix = (
                    f" | error={snapshot.last_error}"
                    if snapshot.last_error is not None
                    else ""
                )
                self.approach_status.value = (
                    f"planning | requested={requested * 100.0:.0f}% | "
                    f"planned=none | previewed=none | background={background}"
                    f"{suffix}"
                )
            else:
                self._show_approach_route(
                    snapshot.preview_route,
                    requested_ratio=requested,
                    planned_ratio=float(snapshot.previewed_ratio),
                    preview_configuration=snapshot.preview_configuration,
                    background_label=f"background={background}",
                )
            self._approach_dirty = False
            return

        if not self._approach_dirty:
            return
        requested = float(self.approach_ratio.value) / 100.0
        try:
            route = solve_collision_aware_palm_approach(
                self.approach_ik,
                facing,
                approach_ratio=requested,
                minimum_gap_m=self.minimum_palm_gap_m,
            )
        except ValueError as exc:
            self.last_approach_solution = None
            self.last_approach_route = None
            self.last_twist_solution = None
            self.detour_ghost.show_visual = False
            self.rotation_ghost.show_visual = False
            self.approach_status.value = f"invalid | {exc}"
            self.palm_rotation_status.value = (
                "unavailable | reasons=approach_invalid"
            )
        else:
            self._show_approach_route(
                route,
                requested_ratio=requested,
                planned_ratio=requested,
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
            self.last_twist_solution = None
            self.rotation_ghost.show_visual = False
            self.palm_rotation_status.value = f"invalid | {exc}"
        else:
            path = self.approach_ik.check_self_collision_path(
                self.last_approach_solution.configuration,
                twist.configuration,
            )
            if not path.collision_free:
                self.last_twist_solution = None
                self._update_robot_configuration(self.rotation_ghost,
                    self.approach_ik.to_pyroki(
                        path.last_safe_configuration
                    )
                )
                self.rotation_ghost.show_visual = True
                self._update_collision_spheres(path.last_safe_configuration)
                self._set_palm_frames(
                    twist.target_hands,
                    self.approach_ik.forward(path.last_safe_configuration),
                )
                self.palm_rotation_status.value = (
                    "COLLISION_BLOCKED | "
                    f"angle={self.palm_rotation_deg.value:.1f} deg | "
                    "clearance="
                    f"{path.min_collision_distance_m * 1000.0:.1f} mm | "
                    f"stopped={path.first_blocked_fraction * 100.0:.1f}% | "
                    f"samples={path.checked_samples}"
                )
                self._twist_dirty = False
                return
            self.last_twist_solution = twist
            self._update_robot_configuration(self.rotation_ghost,
                self.approach_ik.to_pyroki(twist.configuration)
            )
            self.rotation_ghost.show_visual = True
            self._update_collision_spheres(twist.configuration)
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

    def _update_alignment_status(self, state: Any, facing: Any) -> None:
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
        imu_detail = ""
        if state.imu_rpy is not None:
            roll, pitch, yaw = (
                math.degrees(float(value)) for value in state.imu_rpy
            )
            imu_detail = f" | pelvis rpy=({roll:.1f}, {pitch:.1f}, {yaw:.1f}) deg"
        self.imu_status.value = (
            "valid | hand-root L -Y/R +Y="
            "ground normal | +X/+Z=ground"
            + imu_detail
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

    def _update_elbow_status(self, facing: Any) -> None:
        final = (
            self.last_twist_solution
            or self.last_approach_solution
            or facing
        )
        seed_deg = np.degrees(
            facing.ground_solution.seed_configuration.q_sdk[
                list(ELBOW_SDK_INDICES)
            ]
        )
        final_deg = np.degrees(
            final.configuration.q_sdk[list(ELBOW_SDK_INDICES)]
        )
        delta_deg = final_deg - seed_deg
        mode = (
            "custom"
            if self.force_elbow_seed.value
            else "measured/free"
        )
        self.elbow_status.value = (
            f"mode={mode} | seed L/R={seed_deg[0]:.1f}/{seed_deg[1]:.1f} deg | "
            f"final L/R={final_deg[0]:.1f}/{final_deg[1]:.1f} deg | "
            f"delta L/R={delta_deg[0]:+.1f}/{delta_deg[1]:+.1f} deg"
        )

    def request_plan_capture(self) -> None:
        """Queue an explicit recapture on the GUI tick, never command hardware."""
        self._capture_requested = True

    def tick(self) -> None:
        state = self.monitor.latest_lowstate()
        if state is None:
            self._invalidate_candidates("lowstate_unavailable")
            self.imu_status.value = "waiting for LowState"
            self.diagnostics.value = "reasons=lowstate_unavailable"
            return
        age_s = max(0.0, float(self._clock()) - state.received_at_s)
        if age_s > self.lowstate_timeout_s:
            self._invalidate_candidates("lowstate_stale")
            self.imu_status.value = f"stale | age={age_s:.3f} s"
            self.diagnostics.value = "reasons=lowstate_stale"
            return
        if self.view_mode == "collision_editor":
            measured = state.q_joint
            self._update_robot_configuration(self.actual, self.ik.to_pyroki(measured))
            if state.imu_wxyz is not None:
                self.root.wxyz = state.imu_wxyz
                self.measured_root.wxyz = state.imu_wxyz
            self._candidates_visible = True
            self._update_collision_spheres(measured)
            return
        self._set_candidate_visibility(True)
        self._last_state = state
        measured = state.q_joint
        self._update_robot_configuration(self.actual, self.ik.to_pyroki(measured))
        measured_hands = self.ik.forward(measured)
        self._set_frame(self.hand_root_left, measured_hands.left)
        self._set_frame(self.hand_root_right, measured_hands.right)
        if state.imu_wxyz is None:
            self._invalidate_candidates("imu_unavailable")
            self.imu_status.value = "unavailable"
            self.diagnostics.value = "reasons=imu_unavailable"
            return

        self.measured_root.wxyz = state.imu_wxyz
        self.rebuild_approach_button.disabled = False
        if self._planning_state is None or self._capture_requested:
            self._planning_state = state
            self._capture_requested = False
        reference = self._planning_state
        self.root.wxyz = reference.imu_wxyz
        self.planning_reference.value = (
            f"FROZEN | captured={reference.received_at_s:.3f}s | "
            "joints + pelvis IMU | Capture to recapture; solid joints/IMU remain live"
        )
        key = (id(reference), bool(self.force_elbow_seed.value),
               float(self.left_elbow_seed_deg.value), float(self.right_elbow_seed_deg.value))
        facing = self.last_facing_solution
        if facing is None or key != self._alignment_key:
            try:
                facing = solve_ground_aligned_facing_palms(
                    self.ik,
                    self.facing_ik,
                    reference.q_joint,
                    reference.imu_wxyz,
                    elbow_pitch_rad=(
                        np.radians(
                            (
                                float(self.left_elbow_seed_deg.value),
                                float(self.right_elbow_seed_deg.value),
                            )
                        )
                        if self.force_elbow_seed.value
                        else None
                    ),
                )
            except ValueError as exc:
                self._invalidate_candidates("alignment_invalid")
                self.imu_status.value = "valid"
                self.diagnostics.value = f"reasons=alignment_invalid | {exc}"
                return
            self._alignment_key = key
            self._background_rebuild_requested = True
            self._approach_dirty = True
            self._twist_dirty = True
        solution = facing.ground_solution
        self.last_solution = solution
        self._update_robot_configuration(self.ground_ghost,
            self.ik.to_pyroki(solution.configuration)
        )
        self.last_facing_solution = facing
        result = facing.ik_result
        self.last_result = result
        self._set_palm_frames(facing.target_hands, facing.solved_hands)
        self._update_robot_configuration(self.ghost, self.facing_ik.to_pyroki(facing.configuration))
        self._refresh_approach(facing)
        self._refresh_twist()
        if self.last_twist_solution is not None:
            self._set_palm_frames(
                self.last_twist_solution.target_hands,
                self.last_twist_solution.solved_hands,
            )
        self._update_elbow_status(facing)
        self._update_alignment_status(state, facing)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.approach_planner is not None:
            self.approach_planner.close()
        self.monitor.close()
        self.server.stop()
