"""Fixed-hand, arms-only VR teleoperation through the native SDK bridge.

No mode/torque/hand services. Both grips are the deadman and clutch. Release/repress
recalibrates at the held command, so operators can reposition without unloading a box.
"""
from __future__ import annotations

import math
import time

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.realtime.arm_retarget import ArmRetargeter
from igris_ik.constants import FIXED_SDK_INDICES
from igris_ik.ik import UpperBodyIK
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.retarget import (
    DeltaCalibration, ReferenceJumpChecker, clamp_bimanual_reach,
    SHOULDER_LEFT, SHOULDER_RIGHT, REACH_M,
)
from igris_ik.realtime.robot_control import ControlConfig, VENDOR_SOFT_ARM_GAINS
from igris_ik.realtime.zmq_source import ZmqPoseSubscriber
from igris_ik.realtime.gravity import _matrix

WALK_MODE = "ROBOT_STATE_WALK_LOW"


class Clutch:
    def __init__(self):
        self.ready = self.following = False

    def trip(self):
        self.ready = self.following = False

    def update(self, enable: bool | None, *, stop=False):
        if enable is None or stop:
            self.trip()
        elif not enable:
            self.ready, self.following = True, False
        elif self.ready:
            self.ready, self.following = False, True
            return "start"
        elif self.following:
            return "follow"
        return "hold"


def run_vr_teleop(address: str, port: int, *, state_endpoint: str, cmd_endpoint: str,
                  viser_port=8083, slew_rad_s=.5, delta_scale=.75, gain_scale=1.,
                  orientation_weight=.3, orientation_gate_deg=20., preserve_relative=False,
                  arm_tracking="off", elbow_weight=.5,
                  simulation=False, mujoco_view=False,
                  duration_s: float | None = None, log_dir="~/igris_monitor_logs"):
    from igris_ik.gui.robot_monitor import RobotMonitor

    if arm_tracking not in ("off", "elbow", "arm"):
        raise ValueError("arm_tracking must be off, elbow or arm")
    if not math.isfinite(elbow_weight) or elbow_weight <= 0:
        raise ValueError("elbow_weight must be positive and finite")
    if not math.isfinite(gain_scale) or not 0 < gain_scale <= 4:
        raise ValueError("gain_scale must be in (0, 4]")
    if not math.isfinite(orientation_gate_deg) or not 0 < orientation_gate_deg <= 90:
        raise ValueError("orientation_gate_deg must be in (0, 90]")
    control = ControlConfig(
        slew_rad_s=slew_rad_s,
        arm_gains=None if simulation else {name: (kp * gain_scale, kd * gain_scale)
                   for name, (kp, kd) in VENDOR_SOFT_ARM_GAINS.items()},
        hold_untracked=False, required_robot_mode=WALK_MODE,
        reference_timeout_s=.3, ik_orientation_gate_rad=math.radians(orientation_gate_deg),
        ik_residual_gate_frames=1, ik_relative_gate_m=.02 if preserve_relative else None,
    )
    ik = UpperBodyIK(IKConfig(waist_mode="fixed", neck_mode="fixed", third_keypoint="torso",
                             elbow_position_weight=elbow_weight if arm_tracking != "off" else 0.,
                             hand_axes_weight=(1, 1, 1, orientation_weight, orientation_weight, orientation_weight),
                             recovery_after_frames=0))
    ik.warmup(ik.default_configuration())
    monitor = RobotMonitor(ik, state_endpoint, cmd_endpoint, port=viser_port, control=control,
                           log_dir=log_dir, gravity_align=False, branch_guard_rad=.5,
                           allow_manual_follow=False)
    subscriber = None
    clutch, checker = Clutch(), ReferenceJumpChecker()
    # Operator calibration stays frozen; the robot's floating base remains free.
    # Inferring torso yaw from
    # the hand-pair bearing would confuse rotating the box with turning the operator;
    # subtracting live HMD translation would move both hands when the operator leans.
    calibration = DeltaCalibration(delta_scale=delta_scale, separation_scale=1. if preserve_relative else None, body_relative=False)
    frames = starts = trips = clamped = 0
    started = time.monotonic()
    last_capture = None
    resets = 0
    status_at = started
    locked_q = None
    arm_mapper = arm_origin = filtered_arm = previous_arm = robot_arm = None
    view = None
    last_targets = None
    try:
        monitor.start(wait_for_state_s=3.)
        state = monitor.subscriber.last_state
        if state is None or state.mode != WALK_MODE:
            raise RuntimeError("Set the balanced robot to WALK_LOW before starting VR; no automatic mode change")
        if mujoco_view:
            from igris_ik.gui.mujoco_view import MujocoTeleopView
            view = MujocoTeleopView()
            print("MuJoCo view: measured joints; thin axes = wrists, thick axes = targets", flush=True)
        if simulation:
            print("SIMULATION gains: stiff arms only; balance remains with WALK_LOW", flush=True)
        defaults = ik.forward(ik.default_configuration())
        subscriber = ZmqPoseSubscriber(f"tcp://{address}:{port}", head_default=defaults.head,
                                       torso_default=defaults.torso, recv_timeout_ms=100)
        print(f"VR: {monitor.url}; arm_tracking={arm_tracking}, preserve_relative={preserve_relative}; fixed hands."
              " Release both grips, then hold both to follow. B/Y or release = hold.", flush=True)
        last_frame_at = time.monotonic()
        while duration_s is None or time.monotonic() - started < duration_s:
            state = monitor.subscriber.last_state
            reference = ik.default_configuration() if state is None else RobotConfiguration.from_sdk(state.q)
            sample = subscriber.receive(reference)
            now = time.monotonic()
            state = monitor.subscriber.last_state
            if view is not None and view.is_running() and state is not None:
                view.sync(state.q, last_targets, state.imu_quat)
            if sample is None:
                if now - last_frame_at > .3:
                    monitor.set_reference_active(False)
                    monitor.stop("reference_timeout")
                    clutch.trip()
                continue
            frames += 1
            dt, last_frame_at = min(now - last_frame_at, .3), now
            message = subscriber.last_message
            state = monitor.subscriber.last_state
            if now >= status_at:
                snapshot = monitor.snapshot()
                print(f"{snapshot['mode']} reason={snapshot['last_trip']} frames={frames}"
                      f" clutch={starts} trips={trips}; release/repress both grips to start", flush=True)
                status_at = now + 2.
            if (state is None or state.mode != WALK_MODE or
                    not 0 <= time.time() - state.t_wall <= control.state_timeout_s):
                monitor.set_reference_active(False)
                monitor.disarm()
                clutch.trip()
                continue
            if message.hmd is None:
                monitor.set_reference_active(False)
                monitor.stop("head_missing")
                clutch.trip()
                continue
            if locked_q is not None and np.max(np.abs(reference.q_sdk[FIXED_SDK_INDICES] - locked_q[FIXED_SDK_INDICES])) > .01:
                # WALK_LOW moves the balance joints. Update their FK/collision geometry;
                # they remain excluded from the IK variables and from teleop commands.
                ik.lock_to(reference)
                locked_q = reference.q_sdk.copy()
            fresh_capture = last_capture is None or message.t_capture_s > last_capture
            last_capture = message.t_capture_s
            if subscriber.stream_resets != resets or not fresh_capture:
                resets = subscriber.stream_resets
                monitor.set_reference_active(False)
                monitor.stop("stream_reset")
                clutch.trip()
                continue
            if arm_tracking != "off":
                body = message.arms
                if body is None or (arm_origin is not None and body.origin_id != arm_origin):
                    monitor.set_reference_active(False)
                    monitor.stop("arm_tracking_lost" if body is None else "tracking_origin_changed")
                    clutch.trip()
                    arm_origin = None if body is None else body.origin_id
                    continue
                arm_origin = body.origin_id
            # GUI STOP or a command-thread fault is latched even if the grip stays held.
            if clutch.following and monitor.snapshot()["mode"] != "FOLLOWING":
                clutch.trip()
            action = clutch.update(message.enable, stop=message.stop)
            if action == "hold":
                monitor.set_reference_active(False)
                if message.enable is False or message.stop or monitor.snapshot()["mode"] == "FOLLOWING":
                    monitor.stop("clutch")
                checker.reset()
                continue
            if action == "start":
                if locked_q is None or monitor.snapshot()["mode"] == "DISARMED":
                    ik.lock_to(reference)
                    locked_q = reference.q_sdk.copy()
                if monitor.snapshot()["mode"] == "DISARMED":
                    monitor.sync_ik_to_robot()
                    monitor.arm()
                # Keep the held pressure target across a normal clutch, not a new measured
                # target that would unload the object. A mode loss instead requires re-arm.
                held_q = monitor.controller.q_cmd.copy()
                held_q[FIXED_SDK_INDICES] = reference.q_sdk[FIXED_SDK_INDICES]
                held = RobotConfiguration.from_sdk(held_q)
                calibration.calibrate(sample.targets, ik.forward(held))
                if arm_tracking != "off":
                    robot_arm = ik.arm_landmarks(held)
                    arm_mapper = ArmRetargeter(body.points, robot_arm, yaw=calibration.frame_yaw_rad)
                    filtered_arm = previous_arm = arm_mapper.map(body.points)
                checker.reset()
                starts += 1
            reason = checker.check(sample.targets.left, sample.targets.right)
            if reason is not None:
                monitor.set_reference_active(False)
                monitor.stop("reference_jump")
                clutch.trip()
                trips += 1
                continue
            targets = calibration.map(sample.targets, dt)
            elbow_targets = None
            if arm_tracking != "off":
                mapped_arm = arm_mapper.map(body.points)
                if np.max(np.linalg.norm(mapped_arm - previous_arm, axis=-1)) > .1:
                    monitor.set_reference_active(False)
                    monitor.stop("arm_reference_jump")
                    clutch.trip()
                    trips += 1
                    continue
                previous_arm = mapped_arm
                filtered_arm = filtered_arm + (1. - math.exp(-dt / .08)) * (mapped_arm - filtered_arm)
                elbow_targets = filtered_arm[:, 0]
                if arm_tracking == "arm":
                    delta = filtered_arm[:, 1] - robot_arm[:, 2]
                    common = delta.mean(axis=0)
                    relative_scale = 1. if preserve_relative else delta_scale
                    positions = robot_arm[:, 2] + delta_scale * common + relative_scale * (delta - common)
                    targets = UpperBodyTargets(Pose(positions[0], targets.left.wxyz),
                                               Pose(positions[1], targets.right.wxyz), torso=targets.torso)
            try:
                # Shoulder anchors move with the measured, locked torso; use the difference
                # from the packaged torso to carry the geometric reach spheres with it.
                torso = ik.forward(reference).torso
                default_torso = defaults.torso
                rotation = _matrix(torso.wxyz) @ _matrix(default_torso.wxyz).T
                shoulders = [torso.position + rotation @ (p - default_torso.position)
                             for p in (SHOULDER_LEFT, SHOULDER_RIGHT)]
                left, right, hit = clamp_bimanual_reach(targets.left, targets.right, *shoulders, REACH_M,
                                                          preserve_relative=preserve_relative)
            except ValueError:
                monitor.set_reference_active(False)
                monitor.stop("bimanual_reach" if preserve_relative else "reach")
                clutch.trip()
                trips += 1
                continue
            clamped += int(hit)
            last_targets = UpperBodyTargets(left, right, torso=targets.torso)
            # A fresh held frame refreshes the watchdog before solve, so a stalled solve
            # cannot keep an old reference enabled indefinitely in the command thread.
            monitor.set_reference_active(True)
            result = monitor.set_hand_targets(left, right, targets.torso, elbow_targets=elbow_targets)
            if (not result.collision_free or
                    result.diagnostics.max_hand_position_error_m > control.ik_residual_gate_m or
                    result.diagnostics.max_hand_orientation_error_rad > control.ik_orientation_gate_rad or
                    (control.ik_relative_gate_m is not None and
                     monitor.snapshot()["ik_relative_error_m"] > control.ik_relative_gate_m)):
                monitor.set_reference_active(False)
                monitor.stop("pose_error")
                print(f"pose_error: collision_free={result.collision_free}"
                      f" position={result.diagnostics.max_hand_position_error_m:.3f}m"
                      f" orientation={math.degrees(result.diagnostics.max_hand_orientation_error_rad):.1f}deg", flush=True)
                clutch.trip()
                trips += 1
                continue
            if action == "start":
                monitor.follow()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.set_reference_active(False)
        monitor.stop()
        if subscriber is not None:
            subscriber.close()
        if view is not None:
            view.close()
        monitor.close()
    return dict(vr_frames=frames, starts=starts, trips=trips, reach_clamped=clamped)
