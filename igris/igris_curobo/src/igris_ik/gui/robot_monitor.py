"""Viser monitor: measured robot over IK ghost, two-arm command toggle, CSV logging.

Design spec sections 2 (layout) and 3 (safety). Three threads share one monitor:

* the **control thread** (``control.cmd_hz``, 50 Hz) receives state, ticks
  :class:`~igris_ik.realtime.robot_control.ArmController`, publishes the command and writes
  the CSV row -- it never touches viser directly, only hands a value to the render worker;
* the **viser threadpool** runs the button/slider/gizmo callbacks, which is where IK solves
  happen (``UpperBodyIK`` serialises on its own re-entrant lock) and where the result is
  cached for the control thread;
* the **render worker** (``_LatestRenderWorker``, 30 Hz) drops stale frames instead of
  queueing them, so a slow browser cannot back up the control loop.

One monitor lock guards the controller, the cached IK result and the log file. Every holder
does array arithmetic or a buffered write -- an IK solve and viser round trips stay outside.

Frames: the three gizmos live in the **gravity-aligned frame** ``G`` (origin at the pelvis,
z opposite gravity), and every solve turns them into the pelvis frame ``P`` the IK works in
with the measured pelvis tilt -- see :mod:`igris_ik.realtime.gravity`. ``gravity_align=False``
(CLI ``--no-gravity-align``) makes the two frames one again, which is the pre-IMU behaviour.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import threading
import time

import numpy as np

from igris_ik.assets import load_visual_urdf, urdf_configuration
from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import (
    ARM_SDK_INDICES,
    UPPER_BODY_SDK_INDICES,
    URDF_JOINT_NAMES,
    WAIST_SDK_INDICES,
)
from igris_ik.geometry import Pose, UpperBodyTargets, conjugate_wxyz
from igris_ik.gui._viser_compat import viser_urdf_with_rgba
from igris_ik.gui.gmr_replay import _port
from igris_ik.gui.realtime_benchmark import _LatestRenderWorker
from igris_ik.ik import UpperBodyIK
from igris_ik.realtime.gravity import (
    pelvis_tilt_deg,
    pelvis_tilt_deg_from_torso_imu,
    pelvis_wxyz_from_torso_imu,
    targets_gravity_to_pelvis,
    targets_pelvis_to_gravity,
    tilt_quaternion,
)
from igris_ik.realtime.robot_control import (
    ARM_GAIN_INIT,
    ARM_GAIN_MAX,
    ARM_GROUPS,
    ArmController,
    ControlConfig,
)
from igris_ik.realtime.robot_io import JOINT_COUNT, RobotCommandPublisher, RobotStateSubscriber
from igris_ik.result import SolveResult
from igris_ik.vendor_limits import coupled_halfspaces

try:   # optional (``sim`` extra): without it the robot hangs at the fixed pelvis height
    import mujoco

    from igris_ik.gui.mujoco_view import _place_on_floor, floor_ids, torso_in_pelvis_wxyz
    from igris_ik.sim.mujoco_model import load_fixed_hand_model
except ImportError:   # pragma: no cover - depends on the venv's extras
    mujoco = None

CSV_HEADER = tuple(
    ["t_wall", "seq", "mode", "trip"]
    + [f"ik_q_{index}" for index in ARM_SDK_INDICES]
    + [f"cmd_q_{index}" for index in ARM_SDK_INDICES]
    + [f"q_{index}" for index in range(JOINT_COUNT)]
    + [f"dq_{index}" for index in range(JOINT_COUNT)]
    + [f"tau_{index}" for index in range(JOINT_COUNT)]
    + [f"kp_{index}" for index in ARM_SDK_INDICES]
    + [f"kd_{index}" for index in ARM_SDK_INDICES]
    # appended, so a reader written against the arms-only layout keeps working
    + [f"ik_q_{index}" for index in WAIST_SDK_INDICES]
    + [f"cmd_q_{index}" for index in WAIST_SDK_INDICES]
    + ["imu_qw", "imu_qx", "imu_qy", "imu_qz"]
)


def _floats(values) -> list[str]:
    return [f"{value:.6f}" for value in np.asarray(values, dtype=np.float64).ravel()]


def csv_row(
    t_wall: float,
    state,
    mode: str,
    trip: str | None,
    ik_q_arm,
    q_cmd,
    kp,
    kd,
    ik_q_waist=None,
) -> list[str]:
    """One log line in :data:`CSV_HEADER` order; ``ik_q_arm``/``ik_q_waist`` ``None`` log ``nan``.

    ``seq`` is the *measured* frame's sequence number, so a row can be joined back to the
    robot's own stream; ``q_cmd``, ``kp`` and ``kd`` are the full 31-axis command vectors and
    are sliced down to the 14 arm axes here. The four ``imu_q*`` columns are the measured IMU
    quaternion (``nan`` when the publisher sends none), so a row can be replayed in ``G``.
    """
    command = np.asarray(q_cmd, dtype=np.float64)
    gain_p = np.asarray(kp, dtype=np.float64)
    gain_d = np.asarray(kd, dtype=np.float64)
    return (
        [f"{float(t_wall):.6f}", str(int(state.seq)), str(mode), "" if trip is None else str(trip)]
        + (["nan"] * len(ARM_SDK_INDICES) if ik_q_arm is None else _floats(ik_q_arm))
        + _floats(command[ARM_SDK_INDICES])
        + _floats(state.q)
        + _floats(state.dq)
        + _floats(state.tau)
        + _floats(gain_p[ARM_SDK_INDICES])
        + _floats(gain_d[ARM_SDK_INDICES])
        + (["nan"] * len(WAIST_SDK_INDICES) if ik_q_waist is None else _floats(ik_q_waist))
        + _floats(command[WAIST_SDK_INDICES])
        + (["nan"] * 4 if state.imu_quat is None else _floats(state.imu_quat))
    )


class RobotMonitor:
    """Overlay the measured pose and the IK ghost, and command the 14 arm axes.

    With ``ControlConfig.command_waist`` the IK's waist solution is commanded too, instead of
    being solved, drawn on the ghost and then held at the Arm snapshot on the robot --
    or :meth:`set_waist_yaw_target`'s yaw in its place, for a waist driven from outside the IK.

    With ``gravity_align`` (the default) the gizmos are read as poses in the gravity-aligned
    frame ``G`` and turned into the pelvis frame ``P`` with the measured IMU tilt before every
    solve; without an ``imu_quat`` in the stream the two frames stay identical.

    ``resolve_on_failure`` (the default) re-solves a failed frame on the global solver. That
    global solve can land on another arm branch (measured 2026-09-07: 111 branch jumps a
    minute), so ``branch_guard_rad`` accepts its result only when it stays within that many
    radians of the measured upper body, and otherwise keeps the local one.

    The GUI buttons call the same public methods a headless caller does: :meth:`arm`,
    :meth:`follow`, :meth:`stop`, :meth:`disarm`, :meth:`sync_ik_to_robot`,
    :meth:`set_hand_targets` and :meth:`set_recording`.
    """

    def __init__(
        self,
        ik: UpperBodyIK,
        state_endpoint: str,
        cmd_endpoint: str,
        *,
        port: int = 8083,
        control: ControlConfig = ControlConfig(),
        log_dir: Path | str = Path("~/igris_monitor_logs"),
        gravity_align: bool = True,
        resolve_on_failure: bool = True,
        branch_guard_rad: float | None = None,
        allow_manual_follow: bool = True,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        if not isinstance(ik, UpperBodyIK):
            raise ValueError("ik must be an UpperBodyIK")
        if not isinstance(control, ControlConfig):
            raise ValueError("control must be a ControlConfig")
        self.ik = ik
        self.control = control
        self.gravity_align = bool(gravity_align) and ik.config.base_link != 'torso'
        self.resolve_on_failure = bool(resolve_on_failure)
        self.branch_guard_rad = None if branch_guard_rad is None else float(branch_guard_rad)
        self.branch_guard_rejections = 0
        self.allow_manual_follow = bool(allow_manual_follow)
        self._third_keypoint = ik.config.third_keypoint   # "torso" (default) or "head"
        self.log_dir = Path(log_dir).expanduser()
        self.csv_path: Path | None = None
        self.port = _port(port)
        self.controller = ArmController(control, *ik.model.full_joint_limits(),
                                       joint_halfspaces=coupled_halfspaces(list(URDF_JOINT_NAMES)))
        if ik.config.base_link == 'torso':
            from igris_ik.robot_geometry import RobotGeometry
            # CPU geometry has its own instance; command safety never waits for IK's CUDA lock.
            self.controller.command_guard = RobotGeometry(ik.config.self_collision_buffer_m).command_guard
        self.subscriber = RobotStateSubscriber(state_endpoint, recv_timeout_ms=20)
        self.publisher = RobotCommandPublisher(cmd_endpoint)

        self._default = ik.default_configuration()
        self._lock = threading.Lock()
        self._joint_target_mode = False   # set_arm_joint_targets owns the cache below
        self._ik_arm_q: np.ndarray | None = None
        self._ik_waist_q: np.ndarray | None = None
        self._waist_target: np.ndarray | None = None   # set_waist_yaw_target owns this
        self._ik_ok = True
        self._ik_error_m = 0.0
        self._ik_orientation_error_rad = 0.0
        self._ik_relative_error_m = 0.0
        self._reference_at: float | None = None
        self._reference_active = False
        self._ik_configuration = self._default
        self._gains = dict(control.arm_gains or ARM_GAIN_INIT)
        self._state_hz: float | None = None
        self._loop_error: str | None = None
        self._state_at_s: float | None = None
        self._state_seq: int | None = None
        self._no_imu_warned = False
        self._torso_in_pelvis = None   # waist angle, written by the render worker (see _render)
        self._file = None
        self._writer = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.server = viser.ViserServer(port=self.port)
        self.port = int(self.server.get_port())
        self.url = f"http://localhost:{self.port}"
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        # /igris is the gravity-aligned frame G (the ground grid is G too), and the gizmos
        # below are its children. The meshes hang off /igris/pelvis instead, which carries the
        # measured tilt R_GP, so the robot leans against the grid the way it really does while
        # the targets stay upright. Its height is redone every frame from the measured legs
        # the way the MuJoCo window does it -- in WALK_LOW the knees bend and a fixed 0.89064
        # leaves the feet ~10 cm above the grid. Without mujoco that fixed height stands.
        self._mj = None
        if mujoco is not None:
            bundle = load_fixed_hand_model()
            self._mj = (
                bundle.model,
                mujoco.MjData(bundle.model),
                np.asarray(bundle.qpos_addresses),
                *floor_ids(bundle.model),
            )
        self.base = self.server.scene.add_frame(
            "/igris", position=(0.0, 0.0, 0.89064), show_axes=False
        )
        self.pelvis = self.server.scene.add_frame("/igris/pelvis", show_axes=False)
        self.urdf = load_visual_urdf(load_meshes=True)
        self.measured = ViserUrdf(
            self.server, self.urdf, root_node_name="/igris/pelvis/measured"
        )
        self.ghost = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            self.urdf,
            root_node_name="/igris/pelvis/ghost",
            rgba=(80, 190, 255, 0.55),
        )
        q_urdf = urdf_configuration(self.urdf, self._default)
        self.measured.update_cfg(q_urdf)
        self.ghost.update_cfg(q_urdf)
        target_root = '/igris'
        self._torso_frame = None
        if ik.config.base_link == 'torso':
            target_root = '/igris/pelvis/arm_targets'
            self._torso_frame = self.server.scene.add_frame(target_root, show_axes=False)
        self.left = self.server.scene.add_transform_controls(f"{target_root}/target_left", scale=0.12)
        self.right = self.server.scene.add_transform_controls(f"{target_root}/target_right", scale=0.12)
        # The third keypoint: the torso gizmo by default, the head gizmo with third_keypoint="head".
        self.third = self.server.scene.add_transform_controls(
            f"{target_root}/target_{self._third_keypoint}", scale=0.12
        )
        if self._torso_frame is not None:
            self.third.visible = False
        self._apply_targets(ik.forward(self._default))
        self._add_panel()
        self._renderer = _LatestRenderWorker(self._render, max_hz=30.0)

    # ---------------------------------------------------------------- GUI construction

    def _add_panel(self) -> None:
        gui = self.server.gui
        self.status = gui.add_text("Control", "DISARMED", disabled=True)
        self.stream = gui.add_text("Stream", "waiting", disabled=True)
        self.error = gui.add_text("Arm error", "no IK result", disabled=True)
        self.gain_text = gui.add_text("Gains", "vendor hold", disabled=True)
        self.tilt_text = gui.add_text("Pelvis tilt", "no IMU", disabled=True)
        # the render worker rewrites the fields above 30 times a second, so a refused
        # action needs a line of its own to stay readable
        self.action = gui.add_text("Last action", "idle", disabled=True)
        if self.ik.config.neck_mode == "fixed":
            name = "torso" if self._third_keypoint == "torso" else "head"
            gui.add_text(
                f"{name.capitalize()} target",
                f"neck locked: the {name} gizmo turns the waist -- commanded"
                if self.control.command_waist
                else f"neck locked: the {name} gizmo turns the waist -- display-only here;"
                " the robot's waist stays at the Arm snapshot",
                disabled=True,
            )
        sync = gui.add_button("Sync IK to robot", disabled=not self.allow_manual_follow)
        arm = gui.add_button("Arm", disabled=not self.allow_manual_follow)
        self._follow_button = gui.add_button("Follow IK", disabled=True)
        halt = gui.add_button("STOP")
        disarm = gui.add_button("Disarm")
        self.record = gui.add_checkbox("Record", False)
        initial_slew = min(3.0, max(0.1, float(self.control.slew_rad_s)))
        self.slew = gui.add_slider("slew_rad_s", 0.1, 3.0, 0.05, initial_slew)
        self._gain_sliders = {}
        for group, (kp, kd) in self._gains.items():
            kp_max, kd_max = np.maximum(ARM_GAIN_MAX[group], (kp, kd))
            self._gain_sliders[group] = (
                gui.add_slider(f"{group} kp", 0.0, kp_max, kp_max / 200.0, kp),
                gui.add_slider(f"{group} kd", 0.0, kd_max, kd_max / 200.0, kd),
            )

        sync.on_click(lambda _event: self._guard("sync", self.sync_ik_to_robot))
        arm.on_click(lambda _event: self._guard("arm", self.arm))
        self._follow_button.on_click(lambda _event: self._guard("follow", self.follow))
        halt.on_click(lambda _event: self._guard("stop", self.stop))
        disarm.on_click(lambda _event: self._guard("disarm", self.disarm))
        self.record.on_update(
            lambda _event: self._guard("record", lambda: self.set_recording(self.record.value))
        )
        self.slew.on_update(lambda _event: self.controller.set_slew(self.slew.value))
        for group, (kp_slider, kd_slider) in self._gain_sliders.items():
            kp_slider.on_update(lambda _event, name=group: self._apply_gains(name))
            kd_slider.on_update(lambda _event, name=group: self._apply_gains(name))
        for control in (self.left, self.right, self.third):
            control.on_update(lambda _event: self._guard("solve", self._solve_guarded))

    def _guard(self, name: str, action) -> None:
        """Run a GUI action; a refusal belongs in the panel, not in viser's threadpool."""
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - the panel is the operator's error channel
            self.action.value = f"{name}: {type(exc).__name__}: {exc}"
        else:
            self.action.value = f"{name}: ok"

    def _apply_gains(self, group: str) -> None:
        kp_slider, kd_slider = self._gain_sliders[group]
        with self._lock:
            self.controller.set_gains(group, kp_slider.value, kd_slider.value)

    def _apply_targets(self, targets: UpperBodyTargets) -> None:
        """Put pelvis-frame targets (FK output) on the gizmos, which live in ``G``."""
        q_imu = self._align_quat()
        if q_imu is not None:
            targets = targets_pelvis_to_gravity(targets, q_imu)
        for control, pose in (
            (self.left, targets.left),
            (self.right, targets.right),
            (
                self.third,
                targets.head if self._third_keypoint == "head" else targets.torso,
            ),
        ):
            control.position, control.wxyz = pose.position, pose.wxyz

    # ---------------------------------------------------------------------- public API

    def start(self, *, wait_for_state_s: float = 1.0) -> None:
        """Start the control thread and sync the targets to the first measured pose."""
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._control_loop, name="igris-robot-monitor", daemon=True
            )
            self._thread.start()
        deadline = time.monotonic() + float(wait_for_state_s)
        while self.subscriber.last_state is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.sync_ik_to_robot()

    def arm(self) -> None:
        """Snapshot the measured pose as the 31-axis hold target and start commanding.

        Refuses a stale snapshot: ``last_state`` is the *newest* frame, not a fresh one, so a
        dead stream would otherwise arm against a pose the robot left seconds ago -- and the
        controller's own ``state_timeout`` gate only runs in FOLLOWING, too late to help.
        """
        state = self._fresh_state()
        with self._lock:
            self.controller.arm(state)
        self._follow_button.disabled = not self.allow_manual_follow

    def follow(self) -> None:
        """Slew the 14 arm axes towards the cached IK solution."""
        with self._lock:
            self.controller.follow()

    def stop(self, reason: str = "manual") -> None:
        """Freeze the arm targets at the last commanded values and keep holding."""
        with self._lock:
            self.controller.stop(reason)

    def set_reference_active(self, active: bool) -> None:
        """Refresh the VR deadman; expiry is checked by the independent command thread."""
        with self._lock:
            self._reference_active = bool(active)
            self._reference_at = time.monotonic()

    def disarm(self) -> None:
        """Stop sending; the bridge keeps republishing the last command."""
        with self._lock:
            self.controller.disarm()
        self._follow_button.disabled = True

    def sync_ik_to_robot(self) -> SolveResult:
        """Reset the three transform controls to the measured pose FK and re-solve."""
        self._apply_targets(self.ik.forward(self._seed()))
        return self._solve_guarded()

    def set_hand_targets(
        self,
        left: Pose | None,
        right: Pose | None,
        third: Pose | None = None,
        *,
        head: Pose | None = None,
        elbow_targets=None,
        reject_invalid: bool = False,
        cartesian_step: bool = False,
    ) -> SolveResult:
        """Move the transform controls (``None`` keeps one where it is) and re-solve.

        The poses are gravity-aligned (``G``), like the gizmos themselves.

        ``third`` is the third keypoint: a torso pose by default (only its orientation is a
        goal -- the gizmo snaps back to the solved chest position) or a head pose with
        ``third_keypoint="head"``. The older keyword ``head=`` still names the same control.
        """
        if third is None:
            third = head
        for control, pose in ((self.left, left), (self.right, right), (self.third, third)):
            if pose is None:
                continue
            if not isinstance(pose, Pose):
                raise ValueError("targets must be Pose values or None")
            control.position, control.wxyz = pose.position, pose.wxyz
        if reject_invalid:
            if self._joint_target_mode:
                raise RuntimeError("candidate targets cannot replace joint-target control")
            return self._solve(elbow_targets=elbow_targets, reject_invalid=True, cartesian_step=cartesian_step)
        return self._solve_guarded(elbow_targets=elbow_targets)

    def begin_cartesian(self, held: RobotConfiguration) -> SolveResult:
        """Start from the already-held command, retaining contact preload across clutch."""
        target = self.ik.forward(held)
        result = self.ik.check_configuration(held, target, update_warm_start=True)
        if result.success:
            self._apply_targets(target)
            self._cache_ik(result)
        return result

    def check_cartesian_hold(self) -> SolveResult:
        """Revalidate the cached waypoint against the current locked balance posture."""
        with self._lock:
            q = self._ik_configuration.q_sdk.copy()
        held_waist = q[WAIST_SDK_INDICES].copy()
        current = self._seed().q_sdk
        active = self.ik.joint_map.sdk_to_active(q)
        q = self.ik.joint_map.active_to_sdk(active, current)
        if self.control.command_waist:
            q[WAIST_SDK_INDICES] = held_waist
            if self.ik.config.base_link == 'torso':
                q[WAIST_SDK_INDICES] = self.controller.q_cmd[WAIST_SDK_INDICES]
        return self.ik.check_configuration(q, self.ik.forward(q))

    def set_arm_joint_targets(self, q_arm) -> None:
        """Drive the 14 arm axes from joint values instead of the IK, or ``None`` to stop.

        The trajectory runner (:mod:`igris_ik.realtime.arm_trajectory`) replays a plan through
        here: while it is on, a gizmo solve still runs and still draws, but it no longer feeds
        the control thread. The ghost follows the commanded pose, so previewing a plan in
        ``ARMED`` -- where the controller sends the hold command whatever the cache says --
        moves the ghost alone.
        """
        if q_arm is None:
            with self._lock:
                self._joint_target_mode = False
            return
        arm = np.asarray(q_arm, dtype=np.float64)
        if arm.shape != ARM_SDK_INDICES.shape or not np.isfinite(arm).all():
            raise ValueError(f"q_arm must contain {ARM_SDK_INDICES.size} finite values")
        with self._lock:
            q_sdk = self._ik_configuration.q_sdk.copy()
            q_sdk[ARM_SDK_INDICES] = arm
            self._ik_arm_q = arm
            self._ik_ok = True
            self._ik_error_m = 0.0
            self._ik_orientation_error_rad = 0.0
            self._ik_relative_error_m = 0.0
            self._ik_configuration = RobotConfiguration.from_sdk(q_sdk)
            self._joint_target_mode = True

    def set_waist_yaw_target(self, yaw_sdk_rad: float) -> None:
        """Command the waist yaw from outside the IK (SDK sign: positive turns right).

        For the teleop mapping, where the operator's torso turn is a *joint* command and the
        IK keeps the waist locked -- so ``_ik_waist_q`` is never what the controller follows
        once this has been called. Torso-root IK commands roll/pitch zero; the legacy
        pelvis-root monitor keeps the hold snapshot: the first call reads
        them off ``controller.q_cmd``, which nothing but this method writes, so they are still
        the pose :meth:`arm` snapshotted.

        Needs ``ControlConfig.command_waist``; without it the controller ignores the waist.
        """
        yaw = float(yaw_sdk_rad)
        if not np.isfinite(yaw):
            raise ValueError("yaw_sdk_rad must be finite")
        with self._lock:
            if self._waist_target is None:
                self._waist_target = self.controller.q_cmd[WAIST_SDK_INDICES]
            self._waist_target[0] = yaw
            if self.ik.config.base_link == 'torso':
                self._waist_target[1:3] = 0.

    def _waist_q_locked(self) -> np.ndarray | None:
        """The waist the controller is asked to follow: the external target, else the IK's."""
        return self._ik_waist_q if self._waist_target is None else self._waist_target

    def _solve_guarded(self, *, elbow_targets=None) -> SolveResult:
        """:meth:`_solve`, with the cache left alone while joint targets are driving it."""
        if not self._joint_target_mode:
            return self._solve(elbow_targets=elbow_targets)
        with self._lock:
            cache = (
                self._ik_arm_q,
                self._ik_waist_q,
                self._ik_ok,
                self._ik_error_m,
                self._ik_orientation_error_rad,
                self._ik_relative_error_m,
                self._ik_configuration,
            )
        result = self._solve(elbow_targets=elbow_targets)
        with self._lock:
            (
                self._ik_arm_q,
                self._ik_waist_q,
                self._ik_ok,
                self._ik_error_m,
                self._ik_orientation_error_rad,
                self._ik_relative_error_m,
                self._ik_configuration,
            ) = cache
        return result

    def set_recording(self, enabled: bool) -> None:
        """Open or close ``<log_dir>/<YYYYmmdd_HHMMSS>.csv``; the control thread writes rows.

        Only the writer swap is taken under the control lock -- ``mkdir``/``open``/``close`` are
        filesystem round trips, and the 50 Hz loop must not wait on a slow disk to send.
        """
        if bool(enabled) == (self._writer is not None):
            return
        if not enabled:
            with self._lock:
                file, self._writer, self._file = self._file, None, None
            if file is not None:
                file.close()
            self.record.value = False
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        file = path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(file)
        writer.writerow(CSV_HEADER)
        with self._lock:
            self.csv_path, self._file, self._writer = path, file, writer
        self.record.value = True

    def snapshot(self) -> dict:
        """Panel state: rates, controller mode, arm error, gains, logging."""
        with self._lock:
            return self._snapshot_locked()

    def visual_feedback_state(self):
        """Copy command/IK state for a read-only renderer; no IK under the control lock."""
        with self._lock:
            return (self.subscriber.last_state, self._ik_configuration.q_sdk.copy(),
                    self.controller.q_cmd.copy(), self._snapshot_locked())

    def close(self) -> None:
        """Stop the threads and release the sockets; the controller is left as it is.

        Deliberately no :meth:`disarm`: the bridge keeps republishing the last command, so a
        closing monitor leaves the robot holding rather than dropping into a JOINT_HOLD trip.
        """
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.set_recording(False)
        try:
            self._renderer.close()
        finally:
            self.server.stop()
            self.subscriber.close()
            self.publisher.close()

    # ------------------------------------------------------------------------ internals

    def _fresh_state(self):
        """The last state if it arrived within ``state_timeout_s``, else raise.

        The only place a measurement becomes a *command*; the display paths (``_seed``,
        ``snapshot``) stay tolerant of a gap and show the age instead.
        """
        age_s = self.subscriber.age_s()
        state = self.subscriber.last_state
        if state is None or age_s > self.control.state_timeout_s:
            raise RuntimeError(
                f"state stale: age {age_s:.3f} s > state_timeout_s {self.control.state_timeout_s:.3f} s"
            )
        return state

    def _seed(self) -> RobotConfiguration:
        state = self.subscriber.last_state
        return self._default if state is None else RobotConfiguration.from_sdk(state.q)

    def _imu_quat(self):
        """The newest usable IMU quaternion, or ``None``.

        ``None`` covers an older bridge that sends no IMU block and an uninitialised IMU that
        publishes zeros -- the gravity math would divide by that norm, and every reader of the
        tilt goes through here.
        """
        state = self.subscriber.last_state
        quaternion = None if state is None else state.imu_quat
        if quaternion is None or float(np.linalg.norm(quaternion)) < 1e-9:
            return None
        return quaternion

    def _pelvis_wxyz(self, q_measured):
        """``(R_GP for /igris/pelvis, pelvis height)`` from the measured pose; height ``None``
        without mujoco.

        How the robot really leans: the IMU sits on the torso, so the measured waist angle is
        taken back out of its reading -- in ``WALK_LOW`` the two differ by ~30 deg. Shown
        whatever ``gravity_align`` says; the flag only governs the target conversion.

        Render worker only. The mujoco model/data are touched on that thread alone (the
        control thread just reads :attr:`_torso_in_pelvis` back), so there is no lock here.
        """
        imu = self._imu_quat()
        if self._mj is None:   # no mujoco: the torso tilt is the only reading left, no height
            upright = (1.0, 0.0, 0.0, 0.0)
            return (upright if imu is None else conjugate_wxyz(tilt_quaternion(imu))), None
        model, data, addresses, base_id, torso_id, foot_geom_ids = self._mj
        data.qpos[addresses] = q_measured
        self._torso_in_pelvis = torso_in_pelvis_wxyz(model, data, torso_id, base_id)
        wxyz = (
            (1.0, 0.0, 0.0, 0.0)
            if imu is None
            else pelvis_wxyz_from_torso_imu(imu, self._torso_in_pelvis)
        )
        _place_on_floor(model, data, base_id, foot_geom_ids, wxyz)
        return wxyz, float(data.xpos[base_id][2])

    def _tilt_deg(self, imu) -> tuple[float, float]:
        """``(pitch, roll)`` of the pelvis; the raw torso reading until a render has run."""
        if self._torso_in_pelvis is None:
            return pelvis_tilt_deg(imu)
        return pelvis_tilt_deg_from_torso_imu(imu, self._torso_in_pelvis)

    def _align_quat(self):
        """The quaternion the G <-> P transforms use, or ``None`` when there is no alignment."""
        return self._imu_quat() if self.gravity_align else None

    def _on_branch(self, result: SolveResult, seed: RobotConfiguration) -> bool:
        """Stay on the accepted target branch during contact preload."""
        if self.branch_guard_rad is None:
            return True
        # Contact intentionally separates q_target from q_measured. Compare recovery
        # with the preceding target while following; arming still uses measurement.
        # The independent controller tracking-error gate continues to bound preload.
        with self._lock:
            reference = self._ik_configuration if self.controller.mode == "FOLLOWING" and self._ik_ok else seed
        indices = UPPER_BODY_SDK_INDICES if self.control.command_waist else ARM_SDK_INDICES
        if getattr(getattr(self.ik, 'config', None), 'base_link', None) == 'torso':
            indices = ARM_SDK_INDICES
        return float(np.abs(result.q_sdk[indices] - reference.q_sdk[indices]).max()) <= self.branch_guard_rad

    def _continue_recovery(self, result, seed, targets):
        """Connect a valid global solution with checked, branch-limited waypoints."""
        if self.controller.mode != "FOLLOWING" or not result.success or self.branch_guard_rad is None:
            return None
        with self._lock:
            reference = self._ik_configuration if self._ik_ok else seed
        indices = UPPER_BODY_SDK_INDICES if self.control.command_waist else ARM_SDK_INDICES
        delta = result.q_sdk[indices] - reference.q_sdk[indices]
        distance = float(np.max(np.abs(delta)))
        if distance <= self.branch_guard_rad:
            return None
        delta *= .9 * self.branch_guard_rad / distance
        # ponytail: sampled static corridor (<=0.02 rad); continuous swept-volume checking
        # would be needed for a collision guarantee between samples or against moving obstacles.
        samples = max(1, int(np.ceil(np.max(np.abs(delta)) / .02)))
        q = result.q_sdk.copy()
        for alpha in np.linspace(0., 1., samples + 1):
            q[indices] = reference.q_sdk[indices] + alpha * delta
            if not self.ik.check_configuration(q, targets).feasible:
                return None
        # Only the endpoint is commanded; it must also meet the original pose gates.
        checked = self.ik.check_configuration(q, targets, update_warm_start=True)
        return checked if checked.success else None

    def _solve(self, *, elbow_targets=None, reject_invalid=False, cartesian_step=False) -> SolveResult:
        """Solve for the current control poses and cache the result for the control thread."""
        third = Pose(self.third.position, self.third.wxyz)
        head_target = third if self._third_keypoint == "head" else None
        targets = UpperBodyTargets(
            left=Pose(self.left.position, self.left.wxyz),
            right=Pose(self.right.position, self.right.wxyz),
            head=head_target,
            torso=None if head_target is not None else third,
        )
        q_imu = self._align_quat()
        if q_imu is not None:
            targets = targets_gravity_to_pelvis(targets, q_imu)
        elif self.gravity_align and not self._no_imu_warned:
            # the panel, not the control thread: a viser write belongs on this thread
            self._no_imu_warned = True
            self.action.value = "no IMU: gravity align off"
        seed = self._seed()
        solve_options = {}
        if elbow_targets is not None:
            elbow_targets = np.asarray(elbow_targets, dtype=float)
            if q_imu is not None:
                from igris_ik.realtime.gravity import tilt_rotation
                elbow_targets = elbow_targets @ tilt_rotation(q_imu).T
            solve_options["elbow_targets"] = elbow_targets
        previous_warm = self.ik.warm_start()
        result = self.ik.solve(seed, targets, **solve_options)
        on_branch = self.controller.mode != "FOLLOWING" or self._on_branch(result, seed)
        if (not result.success or not on_branch) and self.resolve_on_failure and not cartesian_step:
            # Retry globally while preserving target continuity. A distant valid solution
            # may supply a checked intermediate pose; failed recovery restores the warm start.
            warm = self.ik.warm_start() if on_branch else previous_warm
            self.ik.reset()
            global_result = self.ik.solve(seed, targets, **solve_options)
            if self._on_branch(global_result, seed):
                result = global_result
            else:
                continuation = self._continue_recovery(global_result, seed, targets)
                if continuation is not None:
                    result = continuation
                else:
                    self.branch_guard_rejections += 1
                    self.ik.restore_warm_start(warm)
        if self.controller.mode == "FOLLOWING" and not self._on_branch(result, seed):
            self.branch_guard_rejections += 1
            self.ik.restore_warm_start(previous_warm)
            # Never publish a discontinuous local, reset, or recovery solution.
            # Keep the last command and require a fresh clutch after this refusal.
            if not reject_invalid:
                self.stop("ik_branch_jump")
            return replace(result, success=False, reasons=(*result.reasons, "ik_branch_jump"))
        if cartesian_step and result.success:
            with self._lock:
                previous = self._ik_configuration if self.controller.mode == "FOLLOWING" and self._ik_ok else seed
            motion = self.ik.check_motion(previous, result.configuration, targets)
            result = replace(motion, diagnostics=result.diagnostics)
        relative_error = 0.0
        if self.control.ik_relative_gate_m is not None:
            actual = self.ik.forward(result.configuration)
            relative_error = float(np.linalg.norm(
                (np.asarray(actual.left.position) - actual.right.position) -
                (np.asarray(targets.left.position) - targets.right.position)))
        if reject_invalid and (not result.success or
                result.diagnostics.max_hand_position_error_m > self.control.ik_residual_gate_m or
                (self.control.ik_orientation_gate_rad is not None and
                 result.diagnostics.max_hand_orientation_error_rad > self.control.ik_orientation_gate_rad) or
                (self.control.ik_relative_gate_m is not None and relative_error > self.control.ik_relative_gate_m)):
            # Candidate generation may back off, but an invalid q never reaches the
            # independently running command thread, even for one tick.
            self.ik.restore_warm_start(previous_warm)
            return replace(result, success=False, reasons=result.reasons or ("relative_pose_residual",))
        if self._third_keypoint == "torso":
            # The torso position is never a goal, so the gizmo is put back on the solved
            # torso origin instead of being left wherever a drag pulled it -- in G, like the gizmo.
            solved = self.ik.forward(result.configuration)
            if q_imu is not None:
                solved = targets_pelvis_to_gravity(solved, q_imu)
            self.third.position = solved.torso.position
        self._cache_ik(result, relative_error)
        return result

    def _cache_ik(self, result, relative_error=0.):
        with self._lock:
            self._ik_arm_q = result.q_sdk[ARM_SDK_INDICES].copy()
            self._ik_waist_q = result.q_sdk[WAIST_SDK_INDICES].copy()
            self._ik_ok = result.feasible
            self._ik_error_m = result.diagnostics.max_hand_position_error_m
            self._ik_orientation_error_rad = result.diagnostics.max_hand_orientation_error_rad
            self._ik_relative_error_m = relative_error
            self._ik_configuration = result.configuration

    def _control_loop(self) -> None:
        period_s = 1.0 / self.control.cmd_hz
        next_at = time.perf_counter()
        while not self._stop_event.is_set():
            try:
                self._tick()
            except Exception as exc:  # noqa: BLE001 - a dead loop must not look healthy
                # A raise here (log write, publisher socket, a closed render worker) would
                # otherwise leave the thread gone while the panel still reads FOLLOWING.
                # Drop to hold, say why, and stop: the bridge keeps the last command.
                with self._lock:
                    self._loop_error = f"{type(exc).__name__}: {exc}"
                    self.controller.stop("loop_error")
                self.action.value = f"control loop stopped: {self._loop_error}"
                return
            next_at += period_s
            delay = next_at - time.perf_counter()
            if delay > 0.0:
                self._stop_event.wait(delay)
            elif delay < -period_s:
                next_at = time.perf_counter()

    def _tick(self) -> None:
        self._observe(self.subscriber.receive())
        # the freshest frame, not only a frame that arrived this period: CONFLATE means an
        # empty receive is normal jitter, while real staleness is what the 0.3 s gate reads
        state = self.subscriber.last_state
        now = time.time()   # the gates compare against state.t_wall, the robot's wall clock
        with self._lock:
            waist_q = self._waist_q_locked()
            command = self.controller.tick(
                now, state, self._ik_arm_q, self._ik_ok, self._ik_error_m, waist_q,
                ik_hand_orientation_error_rad=self._ik_orientation_error_rad,
                ik_relative_error_m=self._ik_relative_error_m,
                reference_age_s=(1e9 if self._reference_at is None else time.monotonic() - self._reference_at),
                reference_active=self._reference_active,
            )
            if command is not None:
                self._gains = {
                    group: (float(command.kp[indices[0]]), float(command.kd[indices[0]]))
                    for group, indices in ARM_GROUPS.items()
                }
            if self._writer is not None and state is not None:
                self._writer.writerow(
                    csv_row(
                        now,
                        state,
                        self.controller.mode,
                        self.controller.last_trip,
                        self._ik_arm_q,
                        self.controller.q_cmd if command is None else command.q,
                        np.zeros(JOINT_COUNT) if command is None else command.kp,
                        np.zeros(JOINT_COUNT) if command is None else command.kd,
                        waist_q if self.control.command_waist else None,
                    )
                )
            value = (
                None if state is None else state.q,
                self._ik_configuration,
                self._snapshot_locked(),
            )
        if command is not None:
            self.publisher.send(command)
        self._renderer.submit(value)

    def _observe(self, state) -> None:
        """Count the robot's own frames over a whole second, from its sequence numbers.

        A plain count over a fixed window rather than a smoothed per-tick rate: the tick
        sees two or three frames at a time, and averaging those ratios reads off by ten
        percent either way depending on which end you smooth.
        """
        if state is None:
            return
        now = time.perf_counter()
        if self._state_at_s is None:
            self._state_at_s, self._state_seq = now, state.seq
            return
        elapsed = now - self._state_at_s
        if elapsed >= 1.0:
            self._state_hz = (state.seq - self._state_seq) / elapsed
            self._state_at_s, self._state_seq = now, state.seq

    def _snapshot_locked(self) -> dict:
        state = self.subscriber.last_state
        # the measured tilt is worth showing even with the alignment switched off
        imu = self._imu_quat()
        error = (
            None
            if state is None or self._ik_arm_q is None
            else np.abs(self._ik_arm_q - np.asarray(state.q)[ARM_SDK_INDICES])
        )
        waist_q = self._waist_q_locked()
        waist_error = (
            None
            if state is None or waist_q is None or not self.control.command_waist
            else float(np.abs(waist_q - np.asarray(state.q)[WAIST_SDK_INDICES]).max())
        )
        return {
            "mode": self.controller.mode,
            "last_trip": self.controller.last_trip,
            "joint_target_mode": self._joint_target_mode,
            "robot_mode": None if state is None else state.mode,
            "state_hz": self._state_hz,
            "state_age_s": self.subscriber.age_s(),
            "arm_error_max_rad": None if error is None else float(error.max()),
            "arm_error_mean_rad": None if error is None else float(error.mean()),
            "waist_error_max_rad": waist_error,
            "waist_yaw_target_rad": None if self._waist_target is None else float(self._waist_target[0]),
            "ik_q_arm": None if self._ik_arm_q is None else self._ik_arm_q.tolist(),
            "ik_hand_error_m": self._ik_error_m,
            "ik_hand_orientation_error_rad": self._ik_orientation_error_rad,
            "ik_relative_error_m": self._ik_relative_error_m,
            "ik_collision_free": self._ik_ok,
            "ik_collision_skips": self.controller.collision_skips,
            "branch_guard_rejections": self.branch_guard_rejections,
            "q_cmd_arm": self.controller.q_cmd[ARM_SDK_INDICES].tolist(),
            "slew_rad_s": self.controller.slew_rad_s,
            "gains": dict(self._gains),
            "gravity_align": self.gravity_align,
            "pelvis_tilt_deg": None if imu is None else self._tilt_deg(imu),
            "recording": self._writer is not None,
            "csv_path": None if self.csv_path is None else str(self.csv_path),
            "commands_sent": self.publisher.sent_messages,
            "loop_error": self._loop_error,
            "url": self.url,
        }

    def _render(self, value) -> None:
        q_measured, configuration, snapshot = value
        if q_measured is not None:
            self.pelvis.wxyz, base_z = self._pelvis_wxyz(q_measured)
            if base_z is not None:
                self.base.position = (0.0, 0.0, base_z)
            self.measured.update_cfg(
                urdf_configuration(self.urdf, RobotConfiguration.from_sdk(q_measured))
            )
            if self._torso_frame is not None:
                from scipy.spatial.transform import Rotation
                transform = self.urdf.get_transform('torso', 'base_link')
                self._torso_frame.position = transform[:3, 3]
                self._torso_frame.wxyz = Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]]
        self.ghost.update_cfg(urdf_configuration(self.urdf, configuration))
        self.status.value = f"{snapshot['mode']} | trip={snapshot['last_trip'] or 'none'}"
        hz = snapshot["state_hz"]
        age_s = snapshot["state_age_s"]
        self.stream.value = (
            f"robot={snapshot['robot_mode']}"
            f" | {'--' if hz is None else f'{hz:.1f}'} Hz"
            f" | age={'inf' if not np.isfinite(age_s) else f'{age_s * 1000.0:.0f} ms'}"
            f" | sent={snapshot['commands_sent']}"
        )
        maximum, mean = snapshot["arm_error_max_rad"], snapshot["arm_error_mean_rad"]
        self.error.value = (
            "no IK result"
            if maximum is None
            else (
                f"max={maximum:.4f} rad ({np.degrees(maximum):.2f} deg)"
                f" | mean={mean:.4f} rad ({np.degrees(mean):.2f} deg)"
                f" | hand={snapshot['ik_hand_error_m'] * 1000.0:.1f} mm"
                + (
                    ""
                    if snapshot["waist_error_max_rad"] is None
                    else f" | waist={snapshot['waist_error_max_rad']:.4f} rad"
                )
            )
        )
        tilt = snapshot["pelvis_tilt_deg"]
        self.tilt_text.value = (
            "no IMU"
            if tilt is None
            else f"pitch {tilt[0]:.1f}° roll {tilt[1]:.1f}°"
            + ("" if snapshot["gravity_align"] else " | align off")
        )
        self.gain_text.value = " | ".join(
            f"{group} {kp:.1f}/{kd:.2f}" for group, (kp, kd) in snapshot["gains"].items()
        ) + f" | slew={snapshot['slew_rad_s']:.2f} rad/s"
