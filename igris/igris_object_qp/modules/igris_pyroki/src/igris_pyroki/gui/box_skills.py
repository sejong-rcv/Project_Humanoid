"""Manually advanced skill preview with optional read-only robot telemetry."""

from concurrent.futures import ThreadPoolExecutor
import math
import threading
import time

import numpy as np

from igris_pyroki._rigid import slerp_wxyz
from igris_pyroki.box_skills import BoxSkillSession
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose
from igris_pyroki.gui._viser_compat import resolve_viser_port, viser_urdf_with_rgba
from igris_pyroki.palm_facing import palm_center_poses
from igris_pyroki.solver import load_pyroki_urdf


class BoxSkillsViewer:
    """Frozen plan reference, optionally overlaid with a caller-owned monitor."""

    def __init__(self, ik, configuration, *, return_configuration=None,
                 pelvis_wxyz=(1, 0, 0, 0), port=8093, monitor=None,
                 lowstate_timeout_s=0.25, clock=time.monotonic):
        import viser
        from viser.extras import ViserUrdf

        if not math.isfinite(lowstate_timeout_s) or lowstate_timeout_s <= 0:
            raise ValueError("lowstate_timeout_s must be finite and positive")
        self.monitor = monitor
        self._clock = clock
        self.lowstate_timeout_s = lowstate_timeout_s
        self._measured_state = None
        self.ik = ik
        self.session = BoxSkillSession(
            ik, return_configuration=configuration if return_configuration is None else return_configuration,
        )
        self.session.configuration = configuration
        self._initial = configuration
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="box-skills")
        self._cancel = threading.Event()
        self._future = None
        self._pending = None
        self._parked_object = None
        self._last_display = None
        self._requests = []
        self._request_lock = threading.Lock()
        port = resolve_viser_port(port)
        self.server = viser.ViserServer(host="127.0.0.1", port=port)
        self.url = f"http://localhost:{port}"
        self.root = self.server.scene.add_frame("/robot", show_axes=False, wxyz=tuple(pelvis_wxyz))
        urdf = load_pyroki_urdf(load_meshes=True)
        if monitor is None:
            self.robot = ViserUrdf(self.server, urdf, root_node_name="/robot/accepted")
        else:
            self.robot = viser_urdf_with_rgba(
                ViserUrdf, self.server, urdf, root_node_name="/robot/accepted",
                rgba=(220, 145, 40, 0.25),
            )
            self.measured_root = self.server.scene.add_frame("/measured", show_axes=False, visible=False)
            self.measured = ViserUrdf(self.server, urdf, root_node_name="/measured/robot")
            self.measured_palms = [self.server.scene.add_frame(
                f"/measured/{side}_palm", axes_length=0.035, axes_radius=0.001,
                origin_radius=0.002, origin_color=color,
            ) for side, color in (("left", (20, 70, 180)), ("right", (90, 200, 255)))]
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf, self.server, urdf, root_node_name="/robot/candidate",
            rgba=(60, 210, 240, 0.5),
        )
        self.frames = [self.server.scene.add_frame(
            f"/robot/{name}", axes_length=0.045, axes_radius=0.0015,
            origin_radius=0.003, origin_color=color,
        ) for name, color in (("left_palm", (20, 70, 180)),
                               ("right_palm", (90, 200, 255)),
                               ("virtual_object", (30, 180, 90)))]
        self.target = self.server.scene.add_transform_controls(
            "/robot/slot_target", scale=0.12, position=(0.4, 0, 0.4), visible=False,
        )
        self.box = self.server.scene.add_box(
            "/robot/virtual_box", dimensions=(0.2, 0.2, 0.15),
            color=(170, 105, 55), opacity=0.35, visible=False,
        )
        self.server.gui.add_markdown(
            ("**Offline skill preview — no DDS / no LowCmd.**\n\nSolid: accepted preview. "
             if monitor is None else
             "**Read-only robot + offline skill preview — no LowCmd publisher.**\n\n"
             "Solid: measured LowState/IMU. Amber: accepted preview. "
             "Measured moves live; preview uses a frozen capture frame. "
             "Root translation is not measured. ") +
            "Cyan: planned candidate. The box is a planned visual proxy, not measured; "
            "contact, payload collision, support and physical tracking are not validated."
        )
        self.status = self.server.gui.add_text("Status", initial_value="HAND_CONTROL", disabled=True)
        self.details = self.server.gui.add_text("Plan diagnostics", initial_value="not planned", disabled=True)
        if monitor is not None:
            self.telemetry = self.server.gui.add_text("Measured telemetry", initial_value="WAITING | lowstate_unavailable", disabled=True)
            self.capture_measured = self.server.gui.add_button("Capture measured posture / reset preview", disabled=True)
            def queue_capture(_):
                with self._request_lock:
                    self._requests.append(self._capture_measured)
            self.capture_measured.on_click(queue_capture)
            self.server.gui.add_markdown(
                "Capture resets only this preview and saves a return posture. "
                "Plan / Accept endpoint never command the robot or confirm real execution."
            )
        self.buttons = []
        with self.server.gui.add_folder("1. Capture the prepared hand pose"):
            self.grasp_confirm = self.server.gui.add_checkbox("Operator confirms grasp (preview assumption)", initial_value=False)
            self._button("Capture virtual grasp", self._capture)
            self.dimensions = self.server.gui.add_vector3("Proxy size X/Y/Z (m)", initial_value=(0.2, 0.2, 0.15), min=(0.01,)*3, step=0.01)
            self.server.gui.add_markdown("Virtual frame: palm midpoint, initial orientation = torso. No camera calibration.")
        with self.server.gui.add_folder("2. Retract / stand box upright"):
            self.inward = self.server.gui.add_slider("Inward along torso -X (m)", min=0, max=0.3, step=0.005, initial_value=0.03)
            self.lift = self.server.gui.add_slider("Torso +Z translation (m)", min=-0.1, max=0.2, step=0.005, initial_value=0.0)
            self.tilt = self.server.gui.add_slider("Object local Y tilt (deg)", min=-90, max=90, step=1, initial_value=10)
            self._button("Plan box retract", lambda: self._submit(
                self.session.plan_retract, inward_m=float(self.inward.value),
                tilt_rad=math.radians(self.tilt.value), lift_m=float(self.lift.value)))
        with self.server.gui.add_folder("3. Waist yaw"):
            lower, upper = ik.sdk_limits
            self.yaw = self.server.gui.add_slider("Absolute waist yaw (deg)", min=math.degrees(lower[0]), max=math.degrees(upper[0]), step=1, initial_value=math.degrees(configuration.q_sdk[0]))
            self._button("Plan waist turn", lambda: self._submit(self.session.plan_turn, waist_yaw_rad=math.radians(self.yaw.value)))
        with self.server.gui.add_folder("4. User-specified slot target"):
            self._button("Set slot target from current object", self._set_slot)
            self.entrance = self.server.gui.add_number("Entrance offset along target -X (m)", initial_value=0.03, min=0, max=0.3, step=0.005)
            self._button("Plan placement", self._place)
            self.server.gui.add_markdown("Drag the target's 6D handle. Target means the virtual center's pose, not a detected shelf or box bottom.")
        with self.server.gui.add_folder("5. Release / return"):
            self.support = self.server.gui.add_checkbox("Operator confirms box support", initial_value=False)
            self.opening = self.server.gui.add_slider("Separation per hand (m)", min=0.005, max=0.15, step=0.005, initial_value=0.03)
            self._button("Plan release", lambda: self._submit(
                self.session.plan_release, separation_per_hand_m=float(self.opening.value), support_confirmed=bool(self.support.value)))
            self._button("Plan return to saved posture", lambda: self._submit(self.session.plan_return))
        with self.server.gui.add_folder("Preview / explicit completion"):
            self.progress = self.server.gui.add_slider("Path preview (%)", min=0, max=100, step=1, initial_value=0)
            self.accept = self._button("Accept endpoint in preview", self._accept)
            self.accept.disabled = True
            self.cancel_button = self.server.gui.add_button("Cancel plan (keep grasp)")
            self.cancel_button.on_click(lambda _: self._cancel.set())
            self.handover = self.server.gui.add_checkbox("Confirm hand-control handover", initial_value=False)
            self._button("Return hand control (no motion)", self._hand_back)
            self._button("Reset entire offline preview", self._reset)
        self._render(configuration, None)

    def _button(self, label, fn):
        button = self.server.gui.add_button(label)
        def enqueue(_):
            with self._request_lock:
                self._requests.append(fn)
        button.on_click(enqueue)
        self.buttons.append(button)
        return button

    def _fresh_measured(self):
        state = self.monitor.latest_lowstate()
        if state is None:
            raise ValueError("lowstate_unavailable")
        age = self._clock() - state.received_at_s
        if not 0 <= age <= self.lowstate_timeout_s:
            raise ValueError("lowstate_stale")
        if state.imu_wxyz is None:
            raise ValueError("imu_unavailable")
        return state

    def _update_measured(self):
        if self.monitor is None:
            return
        try:
            state = self._fresh_measured()
        except ValueError as exc:
            label = "STALE" if str(exc) == "lowstate_stale" else "UNAVAILABLE"
            self.telemetry.value = f"{label} | {exc} | last valid pose retained (if any)"
            self.capture_measured.disabled = True
            return
        age = self._clock() - state.received_at_s
        self.telemetry.value = f"LIVE | LowState age={age * 1000:.0f} ms | pelvis IMU"
        self.capture_measured.disabled = self._future is not None
        if state is self._measured_state:
            return
        self._measured_state = state
        self.measured_root.visible = True
        self.measured_root.wxyz = tuple(state.imu_wxyz)
        self.measured.update_cfg(self.ik.to_pyroki(state.q_joint))
        palms = palm_center_poses(self.ik.forward(state.q_joint))
        for handle, pose in zip(self.measured_palms, (palms.left, palms.right)):
            handle.position, handle.wxyz = tuple(pose.position), tuple(pose.wxyz)

    def _capture_measured(self):
        state = self._fresh_measured()
        if self._future is not None:
            raise ValueError("planning_in_progress")
        configuration = RobotConfiguration(state.q_joint)
        self._initial = configuration
        self.root.wxyz = tuple(state.imu_wxyz)
        self.session = BoxSkillSession(self.ik, return_configuration=configuration)
        self._cancel.clear()
        self._reset()
        self.progress.value = 0
        self.yaw.value = math.degrees(configuration.q_sdk[0])
        self.details.value = "Measured snapshot captured; planning/acceptance remains preview only"

    def _capture(self):
        grasp = self.session.capture_grasp(self.session.configuration, operator_confirmed=bool(self.grasp_confirm.value))
        self._pending = None
        self._parked_object = None
        self.support.value = False
        self._set_slot()
        self._render(self.session.configuration, grasp.object_pose)

    def _set_slot(self):
        if self.session.object_pose is None:
            raise ValueError("grasp_required")
        self.target.position = tuple(self.session.object_pose.position)
        self.target.wxyz = tuple(self.session.object_pose.wxyz)
        self.target.visible = True

    def _place(self):
        from igris_pyroki._rigid import rotate_vector
        if not self.target.visible:
            raise ValueError("set_slot_target_first")
        target = Pose(self.target.position, self.target.wxyz)
        via = target.translated(rotate_vector(target.wxyz, [-float(self.entrance.value), 0, 0]))
        self._submit(self.session.plan_place, target=target, via=via)

    def _submit(self, fn, **kwargs):
        self._cancel.clear()
        self._pending = None
        self.accept.disabled = True
        self._future = self._pool.submit(fn, cancelled=self._cancel.is_set, **kwargs)
        self.status.value = "PLANNING (offline)"
        for button in self.buttons:
            button.disabled = True

    def _accept(self):
        if self._pending is None or not self._pending.success:
            raise ValueError("successful_plan_required")
        # This is explicitly an offline preview acknowledgement, not LowState.
        previous_object = self.session.object_pose
        releasing = self._pending.skill == "box_release"
        self.session.complete(self._pending, self._pending.configuration)
        if releasing:
            self._parked_object = previous_object
        self._pending = None
        self.support.value = False
        self.accept.disabled = True
        self._render(self.session.configuration, self.session.object_pose)
        self.details.value = "Preview endpoint accepted; physical execution unverified"

    def _hand_back(self):
        self.session.hand_back(self.session.configuration, operator_confirmed=bool(self.handover.value))
        self._pending = None
        self._parked_object = None
        self.accept.disabled = True
        self.target.visible = False
        self.grasp_confirm.value = False
        self.support.value = False
        self._render(self.session.configuration, None)

    def _reset(self):
        self.session = BoxSkillSession(self.ik, return_configuration=self.session.return_configuration)
        self.session.configuration = self._initial
        self._pending = None
        self._parked_object = None
        self.accept.disabled = True
        self.target.visible = False
        self.grasp_confirm.value = False
        self.support.value = False
        self._render(self._initial, None)

    def _render(self, candidate, pose):
        self.robot.update_cfg(self.ik.to_pyroki(self.session.configuration))
        self.ghost.update_cfg(self.ik.to_pyroki(candidate))
        centers = palm_center_poses(self.ik.forward(candidate))
        for handle, value in zip(self.frames[:2], (centers.left, centers.right)):
            handle.position, handle.wxyz = tuple(value.position), tuple(value.wxyz)
        self.frames[2].visible = pose is not None
        if pose is not None:
            self.frames[2].position, self.frames[2].wxyz = tuple(pose.position), tuple(pose.wxyz)
        # Release separates hands; keep the assumed supported proxy at its
        # last placement pose. It is still not an observed physical box.
        box_pose = pose or self._parked_object
        if box_pose is None and self._pending is not None and self._pending.skill == "box_release":
            box_pose = self.session.object_pose
        self.box.visible = box_pose is not None
        if box_pose is not None:
            self.box.position, self.box.wxyz = tuple(box_pose.position), tuple(box_pose.wxyz)
        self.box.dimensions = tuple(self.dimensions.value)
        self.status.value = f"{self.session.phase.value} | preview only"

    def update_once(self):
        # Never wait for IK or a preview slider before refreshing actual telemetry.
        self._update_measured()
        if self._future is not None:
            if not self._future.done():
                return
            try:
                plan = self._future.result()
                self._pending = plan if not self._cancel.is_set() else None
                self.details.value = (f"{plan.skill}: {'PLAN_READY' if plan.success else 'BLOCKED'} | "
                                      f"reasons={','.join(plan.reasons) or 'none'} | "
                                      f"waypoints={len(plan.configurations)} | "
                                      f"self clearance={plan.min_self_clearance_m*1000:.1f} mm")
                self.progress.value = 0
            except Exception as exc:
                self._pending = None
                self.details.value = f"ERROR | {exc}"
            self._future = None
            for button in self.buttons:
                button.disabled = False
            self.accept.disabled = self._pending is None or not self._pending.success
        if self._cancel.is_set():
            self.session.cancel()
            self._pending = None
            self._cancel.clear()
            self.accept.disabled = True
            self.details.value = "Plan cancelled; grasp state retained"
        with self._request_lock:
            requests, self._requests = self._requests, []
        for fn in requests:
            if self._future is not None:
                break
            try:
                fn()
            except (ValueError, RuntimeError) as exc:
                self.details.value = f"BLOCKED | {exc}"
        if self._future is not None:
            return
        key = (id(self._pending), float(self.progress.value), self.session.revision, tuple(self.dimensions.value))
        if key == self._last_display:
            return
        self._last_display = key
        if self._pending is None:
            self._render(self.session.configuration, self.session.object_pose)
            return
        plan = self._pending
        # A blocked prefix is inspectable, but can never be accepted as a skill.
        value = (len(plan.configurations) - 1) * float(self.progress.value) / 100
        lo, hi = math.floor(value), math.ceil(value)
        t = value - lo
        a, b = plan.configurations[lo], plan.configurations[hi]
        candidate = RobotConfiguration(a.q_sdk + t * (b.q_sdk - a.q_sdk))
        pa, pb = plan.object_poses[lo], plan.object_poses[hi]
        pose = None if pa is None or pb is None else Pose(
            pa.position + t * (pb.position - pa.position), slerp_wxyz(pa.wxyz, pb.wxyz, t))
        self._render(candidate, pose)

    def close(self):
        self._cancel.set()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self.server.stop()
