"""Fixed-hand VR hands and HMD-yaw teleoperation through the native SDK bridge.

No mode/torque/hand services. Both grips are the deadman and clutch. Release/repress
recalibrates at the held command, so operators can reposition without unloading a box.
"""
from __future__ import annotations

from dataclasses import replace
import math
import time

import numpy as np

from igris_ik.assets import HAND_TOOL_FRAMES, hand_tool_transforms
from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.realtime.arm_retarget import ArmRetargeter
from igris_ik.realtime.cartesian import track_step
from igris_ik.constants import UPPER_BODY_FIXED_SDK_INDICES
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.retarget import (
    DeltaCalibration, ReferenceJumpChecker, clamp_bimanual_reach,
    REACH_M, hmd_waist_yaw,
)
from igris_ik.realtime.robot_control import ControlConfig, VENDOR_SOFT_ARM_GAINS, VENDOR_REAL_WAIST_GAINS, ARM_GAIN_INIT
from igris_ik.realtime.zmq_source import ZmqPoseSubscriber
from igris_ik.realtime.gravity import _matrix

WALK_MODE = "ROBOT_STATE_WALK_LOW"


def operator_arm_points(points, head):
    from igris_ik.realtime.retarget import _yaw_rad, _yaw_wxyz
    return (np.asarray(points)-head.position) @ _matrix(_yaw_wxyz(-_yaw_rad(head.wxyz))).T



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
                  viser_port=8083, slew_rad_s=.5, delta_scale=1., gain_scale=1.,
                  orientation_weight=None, orientation_gate_deg=20., preserve_relative=False,
                  arm_tracking="off", elbow_weight=.5,
                  simulation=False, mujoco_view=False, hold_waist=False,
                  duration_s: float | None = None, log_dir="~/igris_monitor_logs", target_feedback=None, stop_event=None, wrist_kp=None,
                  ready_event=None, separate_waist=False, feedback_endpoint=None, feedback_guide=None,
                  sim_arm_gains=None, elbow_out_weight=.05, elbow_out_offset_m=.06,
                  ik_backend="curobo", hlik_checkpoint=None):
    from igris_ik.gui.robot_monitor import RobotMonitor

    if feedback_guide is not None and (not simulation or feedback_endpoint is None):
        raise ValueError("native simulator guide requires --sim and a feedback endpoint")
    if ik_backend not in ("hlik", "curobo"):
        raise ValueError("ik_backend must be hlik or curobo")
    if ik_backend == "hlik" and arm_tracking != "off":
        raise ValueError("HL-IK uses the learned elbow prior; select --arm-tracking off")
    if ik_backend != "hlik" and hlik_checkpoint is not None:
        raise ValueError("hlik_checkpoint requires the hlik backend")

    if wrist_kp is not None and (not simulation or wrist_kp not in (30.,60.)):
        raise ValueError("wrist_kp comparison requires simulation and Kp 30 or 60")
    if sim_arm_gains is not None:
        if not simulation or wrist_kp is not None:
            raise ValueError("sim_arm_gains requires simulation and no wrist_kp override")
        sim_arm_gains = ControlConfig(arm_gains=sim_arm_gains).arm_gains
        for kp, kd in sim_arm_gains.values():
            if kp > 400. or kd > 5.:
                raise ValueError("sim_arm_gains exceeds the simulation bridge gain bounds")
    if target_feedback is not None and (not simulation or not callable(target_feedback)):
        raise ValueError("target_feedback requires a simulation callback")
    if delta_scale != 1.0:
        raise ValueError("VR teleoperation uses fixed delta_scale=1.0")
    if arm_tracking not in ("off", "elbow", "arm"):
        raise ValueError("arm_tracking must be off, elbow or arm")
    if orientation_weight is None:
        orientation_weight = .5 if arm_tracking == "off" else .3
    if not math.isfinite(elbow_weight) or elbow_weight <= 0:
        raise ValueError("elbow_weight must be positive and finite")
    if not math.isfinite(gain_scale) or not 0 < gain_scale <= 4:
        raise ValueError("gain_scale must be in (0, 4]")
    if not math.isfinite(orientation_gate_deg) or not 0 < orientation_gate_deg <= 90:
        raise ValueError("orientation_gate_deg must be in (0, 90]")
    arm_gains = None if simulation else {name: (kp * gain_scale, kd * gain_scale)
                                       for name, (kp, kd) in VENDOR_SOFT_ARM_GAINS.items()}
    if wrist_kp is not None:
        arm_gains = {**ARM_GAIN_INIT, "wrist": (float(wrist_kp), 3.)}
    if sim_arm_gains is not None:
        arm_gains = sim_arm_gains
    control = ControlConfig(
        slew_rad_s=slew_rad_s, accel_rad_s2=2., arm_gains=arm_gains,
        waist_gains=None if simulation else VENDOR_REAL_WAIST_GAINS,
        hold_untracked=False, command_waist=True, required_robot_mode=WALK_MODE,
        reference_timeout_s=.3, ik_orientation_gate_rad=math.radians(orientation_gate_deg),
        ik_residual_gate_frames=1, ik_relative_gate_m=.02 if preserve_relative else None,
    )
    print(f'VR startup [1/3]: building {ik_backend} torso arm solver...', flush=True)
    config = IKConfig(waist_mode="fixed", neck_mode="fixed", third_keypoint="torso",
                             # Controller-only replay: free the arms from the home bias;
                             # preserve waist posture and penalize step-bound violations.
                             null_space_weight={"waist_yaw": .1, "waist_pitch": .2, "waist_roll": .2,
                                                "arm": .016, "neck": .05} if arm_tracking == "off" else None,
                             rest_weight=5./64 if arm_tracking == "off" else 5.,
                             local_acceleration_weight=.001/64 if arm_tracking == "off" else .01,
                             local_num_iters=40 if arm_tracking == "off" else 100,
                             local_joint_limit_weight=100000. if arm_tracking == "off" else 10000.,
                             self_collision_cost_margin_m=.001 if arm_tracking == "off" else 0.,
                             torso_axes_weight=(0, 0, 0, 2.5, 2.5, .625) if arm_tracking == "off" else (0, 0, 0, 5, 5, 5),
                             torso_yaw_only=arm_tracking == "off",
                             elbow_position_weight=elbow_weight if arm_tracking != "off" else 0.,
                             elbow_out_weight=elbow_out_weight if arm_tracking == "off" else 0.,
                             elbow_out_offset_m=elbow_out_offset_m,
                             # Jointly prioritize URDF tool position and orientation;
                             # local solves retain the original motion/pose constraints.
                             hand_axes_weight=(1.,) * 3 + (orientation_weight,) * 3,
                             recovery_after_frames=0)
    if ik_backend == "hlik":
        from igris.hl_ik.vr_adapter import HLIKTeleopIK, DEFAULT_CHECKPOINT
        ik = HLIKTeleopIK(config, checkpoint=DEFAULT_CHECKPOINT if hlik_checkpoint is None else hlik_checkpoint)
        print(f'HL-IK prior: {ik.solver.prior.checkpoint}; sha256={ik.solver.prior.sha256}; history=30 Hz', flush=True)
    else:
        from igris_ik.realtime.torso_arms import TorsoArmIK
        ik = TorsoArmIK(config)
    print(f'VR startup [2/3]: warming up {ik_backend}...', flush=True)
    ik.warmup(ik.default_configuration())
    print('VR startup [3/3]: opening monitor and connecting to the robot bridge...', flush=True)
    wrist_offsets = np.array([-t[:3, :3].T @ t[:3, 3] for t in hand_tool_transforms()])
    monitor = RobotMonitor(ik, state_endpoint, cmd_endpoint, port=viser_port, control=control,
                           log_dir=log_dir, gravity_align=False, branch_guard_rad=.1,
                           allow_manual_follow=False, resolve_on_failure=ik_backend != "hlik")
    subscriber = None
    clutch, checker, head_checker = Clutch(), ReferenceJumpChecker(), ReferenceJumpChecker()
    fixed_indices = UPPER_BODY_FIXED_SDK_INDICES
    # Raw stream hands co-rotate with the operator. Remove that body transform
    # once, before torso-frame arm IK; send the same HMD yaw separately to the waist.
    calibration = DeltaCalibration(delta_scale=delta_scale,
        separation_scale=1. if preserve_relative else None, body_relative=True, direct_hmd_yaw=True)
    ik.full_geometry.update(ik.default_configuration().q_sdk)
    shoulders = [ik.full_geometry.urdf.get_transform(f"{side}_shoulder_frame", "torso")[:3, 3].copy()
                 for side in ("l", "r")]
    frames = starts = trips = clamped = 0
    started = time.monotonic()
    last_capture = None
    resets = 0
    status_at = started
    locked_q = None
    observed_offsets = None
    offset_updates = 0
    max_offset_rad = 0.
    arm_mapper = arm_origin = filtered_arm = previous_arm = robot_arm = None
    view = None
    last_targets = None
    cartesian_target = None
    blocked_frames = 0
    accepted_steps = rejected_steps = 0
    vr_feedback = None
    requested_target = None
    progress = dict(state="WAITING_FOR_CLUTCH", reasons=[], reach_clamped=False)
    next_ik_at = last_ik_at = None
    try:
        if feedback_endpoint is not None:
            from igris_ik.gui.vr_feedback import VrFeedback
            vr_feedback = VrFeedback(feedback_endpoint, buffer_m=ik.config.self_collision_buffer_m,
                                     joint_limits=ik.model.full_joint_limits(),
                                     guide_path=feedback_guide, log_path=monitor.log_dir / 'vr_feedback.jsonl', target_frame='torso')
        monitor.start(wait_for_state_s=3.)
        state = monitor.subscriber.last_state
        if state is None or state.mode != WALK_MODE:
            raise RuntimeError("Set the balanced robot to WALK_LOW before starting VR; no automatic mode change")
        if mujoco_view:
            from igris_ik.gui.mujoco_view import MujocoTeleopView
            view = MujocoTeleopView()
            print("MuJoCo view: measured joints; thin axes = URDF end effectors, thick axes = targets", flush=True)
        if simulation:
            print(f"SIMULATION gains: stiff arms; hold_waist={hold_waist}; legs remain with WALK_LOW", flush=True)
        defaults = ik.forward(ik.default_configuration())
        subscriber = ZmqPoseSubscriber(f"tcp://{address}:{port}", head_default=defaults.head,
                                       torso_default=defaults.torso, recv_timeout_ms=100)
        print(f"VR: {monitor.url}; tools={HAND_TOOL_FRAMES}; arm_tracking={arm_tracking}, preserve_relative={preserve_relative};"
              f" frame=torso; waist_tracking={'hold_yaw' if hold_waist else 'hmd_yaw_direct'}; roll/pitch=0; fixed hands."
              " Release both grips, then hold both to follow. B/Y or release = hold.", flush=True)
        last_frame_at = time.monotonic()
        if ready_event is not None:
            ready_event.set()
        while (stop_event is None or not stop_event.is_set()) and (duration_s is None or time.monotonic() - started < duration_s):
            state = monitor.subscriber.last_state
            reference = ik.default_configuration() if state is None else RobotConfiguration.from_sdk(state.q)
            sample = subscriber.receive(reference)
            now = time.monotonic()
            state = monitor.subscriber.last_state
            if vr_feedback is not None:
                vr_feedback.submit(monitor, requested_target, cartesian_target, progress)
            if view is not None and view.is_running() and state is not None:
                physical = state.q if state.joint_offsets is None else state.q + state.joint_offsets
                view.sync(physical, last_targets, state.imu_quat, target_frame="torso")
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
            reference = RobotConfiguration.from_sdk(state.q)
            if observed_offsets is not None or state.joint_offsets is not None:
                if (state.joint_offsets is None or
                        not 0 <= time.time() - state.joint_offsets_t_wall <= .15):
                    monitor.set_reference_active(False)
                    monitor.stop("joint_offsets_stale")
                    clutch.trip()
                    continue
                if observed_offsets is None or np.max(np.abs(state.joint_offsets - observed_offsets)) > 1e-4:
                    # Native q is a motor angle; FK additionally needs the observed
                    # passive output angle. Solver variables/commands stay motor angles.
                    ik.lock_to(reference, preserve_warm_start=True, joint_offsets=state.joint_offsets)
                    locked_q = reference.q_sdk.copy()
                    observed_offsets = state.joint_offsets.copy()
                    offset_updates += 1
                    max_offset_rad = max(max_offset_rad, float(np.max(np.abs(observed_offsets))))
            if ik_backend == "hlik":
                ik.observe(reference, now)
            if message.hmd is None:
                monitor.set_reference_active(False)
                monitor.stop("head_missing")
                clutch.trip()
                continue
            if locked_q is not None and np.max(np.abs(reference.q_sdk[fixed_indices] - locked_q[fixed_indices])) > .01:
                # WALK_LOW moves the balance joints. Update their FK/collision geometry;
                # they remain excluded from the IK variables and from teleop commands.
                ik.lock_to(reference, preserve_warm_start=True)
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
                head_checker.reset()
                continue
            if action == "start":
                if locked_q is None or monitor.snapshot()["mode"] == "DISARMED":
                    ik.lock_to(reference)
                    locked_q = reference.q_sdk.copy()
                if monitor.snapshot()["mode"] == "DISARMED":
                    try:
                        monitor.sync_ik_to_robot()
                        monitor.arm()
                    except ValueError as error:
                        monitor.set_reference_active(False)
                        monitor.stop("arming_rejected")
                        clutch.trip()
                        trips += 1
                        print(f"VR arming refused: {error}; release/repress after restoring a valid pose", flush=True)
                        continue
                    if hold_waist:
                        monitor.set_waist_yaw_target(float(monitor.controller.q_cmd[0]))
                # Keep the held pressure target across a normal clutch, not a new measured
                # target that would unload the object. A mode loss instead requires re-arm.
                held_q = monitor.controller.q_cmd.copy()
                held_q[fixed_indices] = reference.q_sdk[fixed_indices]
                held = RobotConfiguration.from_sdk(held_q)
                held_targets = ik.forward(held)
                origin = monitor.begin_cartesian(held)
                if not origin.success:
                    print(f"VR clutch refused: {origin.reasons}; collision_free={origin.collision_free}"
                          f" feasible={origin.feasible}; held robot pose must be valid before following", flush=True)
                    monitor.stop("held_pose_invalid")
                    clutch.trip()
                    trips += 1
                    continue
                calibration.calibrate(sample.targets, held_targets)
                cartesian_target = UpperBodyTargets(held_targets.left, held_targets.right, torso=held_targets.torso)
                if arm_tracking != "off":
                    robot_arm = ik.arm_landmarks(held)
                    body_points = operator_arm_points(body.points, message.hmd)
                    arm_mapper = ArmRetargeter(body_points, robot_arm, yaw=0.)
                    filtered_arm = previous_arm = arm_mapper.map(body_points)
                checker.reset()
                head_checker.reset()
                starts += 1
            reason = checker.check(sample.targets.left, sample.targets.right)
            if not hold_waist:
                reason = reason or head_checker.check(message.hmd, message.hmd)
            if reason is not None:
                monitor.set_reference_active(False)
                monitor.stop("reference_jump")
                clutch.trip()
                trips += 1
                continue
            if ik_backend == "hlik":
                # Read/validate every VR frame and grip release. Only IK is 30 Hz;
                # the independent command loop and deadman retain their own clocks.
                if action != "start" and next_ik_at is not None and now < next_ik_at:
                    monitor.set_reference_active(True)
                    continue
                if action == "start" or next_ik_at is None:
                    next_ik_at = now + 1./30
                else:
                    next_ik_at += (math.floor((now-next_ik_at)*30)+1)/30
                dt = 1./30 if last_ik_at is None or action == "start" else now-last_ik_at
                last_ik_at = now
            targets = calibration.map(sample.targets, dt)
            anchor_q = reference.q_sdk.copy()
            if not hold_waist:
                anchor_q[:3] = [held_q[0], 0., 0.]
                anchor_q[0] = hmd_waist_yaw(message.hmd, calibration.head_yaw_rad, held_q[0],
                                          np.deg2rad(ik.config.waist_limits_deg["waist_yaw"]))
            else:
                anchor_q[:3] = [held_q[0], 0., 0.]
            monitor.set_waist_yaw_target(float(anchor_q[0]))
            elbow_targets = None
            if arm_tracking != "off":
                mapped_arm = arm_mapper.map(operator_arm_points(body.points, message.hmd))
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
                    # Arm observations locate anatomical wrists; IK tracks the hand tools.
                    positions -= np.array([_matrix(p.wxyz) @ offset for p, offset in
                                           zip((targets.left, targets.right), wrist_offsets)])
                    targets = UpperBodyTargets(Pose(positions[0], targets.left.wxyz),
                                               Pose(positions[1], targets.right.wxyz), torso=targets.torso)
            try:
                left, right, hit = clamp_bimanual_reach(targets.left, targets.right, *shoulders, REACH_M,
                                                          preserve_relative=preserve_relative,
                                                          wrist_offsets=wrist_offsets)
            except ValueError:
                monitor.set_reference_active(False)
                monitor.stop("bimanual_reach" if preserve_relative else "reach")
                clutch.trip()
                trips += 1
                continue
            clamped += int(hit)
            requested_target = targets
            last_targets = UpperBodyTargets(left, right, torso=targets.torso)
            # A fresh held frame refreshes the watchdog before solve, so a stalled solve
            # cannot keep an old reference enabled indefinitely in the command thread.
            monitor.set_reference_active(True)
            if action == "start":
                result, accepted, fraction = origin, cartesian_target, 1.
            else:
                result, accepted, fraction = track_step(monitor, cartesian_target, last_targets,
                                                         max(dt, 1e-6), elbow_targets=elbow_targets)
            progress = dict(state="IK_HOLD" if not result.success else "REACH_LIMIT" if hit else
                            "MOVING" if fraction < 1. else "AT_TARGET",
                            reasons=list(result.reasons), reach_clamped=bool(hit),
                            solve_ms=1000 * result.diagnostics.solve_time_s,
                            ik_error_m=result.diagnostics.max_hand_position_error_m,
                            waist_requested_rad=float(anchor_q[0]))
            if target_feedback is not None:
                # A valid waypoint is not yet success at the requested box/task endpoint.
                feedback = result if fraction == 1. else replace(result, success=False,
                                                                 reasons=(*result.reasons, "cartesian_progress"))
                if hit and feedback.success:
                    original = ik.check_configuration(result.configuration, targets)
                    if not original.success:
                        feedback = replace(original, reasons=(*original.reasons, "reach_clamped"))
                target_feedback(message.seq, feedback)
            if result.success:
                accepted_steps += 1
                cartesian_target = accepted
                blocked_frames = 0
            else:
                rejected_steps += 1
                blocked_frames += 1
                if blocked_frames == 1 or blocked_frames % 60 == 0:
                    print(f"Cartesian hold: {result.reasons}; collision_free={result.collision_free}"
                          f" feasible={result.feasible}", flush=True)
                # No invalid candidate entered the command cache. Stay clutched at its last
                # valid waypoint, but a changed balance posture must not invalidate that hold.
                held_check = monitor.check_cartesian_hold()
                if held_check.feasible:
                    # Retry from FK of the accepted pressure command. The requested
                    # waypoint can retain residual error; measured q would unload contact.
                    held_fk = ik.forward(held_check.configuration)
                    cartesian_target = UpperBodyTargets(held_fk.left, held_fk.right, torso=held_fk.torso)
                    continue
                monitor.set_reference_active(False)
                print(f"VR hold invalid: {held_check.reasons}; collision_free={held_check.collision_free}"
                      f" feasible={held_check.feasible}", flush=True)
                monitor.stop("held_pose_invalid")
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
        try:
            if vr_feedback is not None:
                vr_feedback.close()
        finally:
            monitor.close()
    return dict(ik_backend=ik_backend,
                hlik=None if ik_backend != "hlik" else dict(checkpoint=ik.solver.prior.checkpoint,
                    checkpoint_sha256=ik.solver.prior.sha256, solver="PipelineIK", history_hz=30,
                    history_updates=ik.history_updates, history_resets=ik.history_resets,
                    solve_count=ik.solve_count),
                separate_waist=True, target_frame="torso", active_ik_joints=list(ik.model.active_joint_names),
                joint_offset_updates=offset_updates, max_observed_joint_offset_rad=max_offset_rad,
                tools=list(HAND_TOOL_FRAMES), vr_frames=frames, starts=starts, trips=trips, reach_clamped=clamped,
                coupled_limit_steps=monitor.controller.coupled_limit_steps,
                joint_limits="URDF/config bounds + vendor wrist/waist polygons at 0.95",
                ik_cost=None if ik_backend == "hlik" else dict(rest_weight=ik.config.rest_weight,
                             joint_posture_weight=dict(ik.config.null_space_weight),
                             acceleration_weight=ik.config.local_acceleration_weight,
                             local_num_iters=ik.config.local_num_iters,
                             joint_limit_weight=ik.config.local_joint_limit_weight,
                             self_collision_cost_margin_m=ik.config.self_collision_cost_margin_m,
                             elbow_out_weight=ik.config.elbow_out_weight,
                             elbow_out_offset_m=ik.config.elbow_out_offset_m,
                             torso_orientation_axes_weight=ik.config.torso_axes_weight[3:],
                             torso_yaw_only=ik.config.torso_yaw_only,
                             hand_position_axes_weight=ik.config.hand_axes_weight[0],
                             hand_orientation_axes_weight=orientation_weight),
                branch_guard_rejections=monitor.branch_guard_rejections,
                branch_guard_rad=monitor.branch_guard_rad, command_acceleration_rad_s2=control.accel_rad_s2,
                waist_tracking="hold_yaw" if hold_waist else "hmd_yaw_direct", waist_roll_pitch_rad=[0., 0.],
                cartesian_speed_m_s=.15, cartesian_angular_speed_rad_s=.6,
                cartesian_accepted_steps=accepted_steps, cartesian_rejected_steps=rejected_steps)
