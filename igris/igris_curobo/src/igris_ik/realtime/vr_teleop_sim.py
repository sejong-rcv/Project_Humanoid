"""One command: follow a VR ZMQ pose stream with the IGRIS-C inside ``sim_local``.

Glue only -- the pieces are :class:`~igris_ik.realtime.zmq_source.ZmqPoseSubscriber` (the
headset stream, pelvis frame) and :class:`~igris_ik.gui.robot_monitor.RobotMonitor` (IK ghost,
arm command loop, viser panel). What this module adds is the startup order a live sim run
needs: state before arm, arm before the walk mode, a hold whenever the stream stalls, and a
re-follow once a safety trip's condition has cleared.

Between the arm and the follow it runs a countdown and then a delta calibration
(:mod:`igris_ik.realtime.retarget`), so the operator's frame never has to match the robot's;
every frame after that is jump-checked, mapped and clamped to the robot's own reach, and a
re-follow additionally waits for the goals to sit near the measured hands.

The hands are always measured in the operator's *body* frame; ``--waist`` additionally
commands the waist yaw from the torso-turn signal, outside the IK (which never solves the
waist here) -- see :class:`~igris_ik.realtime.retarget.TorsoYawEstimator`.

**Sim only.** It switches the controller's mode (``ctl.sh mode lowwalk``), which the monitor
deliberately never does -- see README "안전 규칙" 1.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import subprocess
import time

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import ARM_SDK_INDICES, UPPER_BODY_SDK_INDICES, WAIST_SDK_INDICES
from igris_ik.geometry import UpperBodyTargets
from igris_ik.ik import UpperBodyIK
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.retarget import (
    REACH_M,
    SHOULDER_LEFT,
    SHOULDER_RIGHT,
    DeltaCalibration,
    ReferenceJumpChecker,
    StartGate,
    clamp_reach,
)
from igris_ik.realtime.robot_control import ControlConfig
from igris_ik.realtime.zmq_source import ZmqPoseSubscriber
from igris_ik.realtime.zmq_track import RESIDUAL_WINDOW, _percentile

# the sim_local stack next to this package (editable install); a wheel install has neither
# script, and both are only used when they exist
SIM_LOCAL = Path(__file__).resolve().parents[4] / "sim_local"
STATE_ENDPOINT = "tcp://172.17.0.2:5560"
CMD_ENDPOINT = "tcp://172.17.0.2:5561"
# robotstate names arrive as ROBOT_STATE_<NAME>, so both are matched as substrings
STANDING_MODE = "HIGH_MOTION_STANDBY"
WALK_MODE = "WALK_LOW"
# a stream gap longer than this drops the arms back to hold; the bridge keeps republishing
FRAME_GAP_S = 1.0
FIRST_FRAME_TIMEOUT_S = 10.0
# one line per event, not per frame: a stuck stream would otherwise flood the console
GATE_HINT_S = 2.0
# The controller moves the arms itself when it enters WALK_LOW (2026-09-05: ~1 rad, a
# different pose every time), so the hold snapshot taken while standing is stale by the time
# it gets there. These bound the wait for that entry motion to stop.
SETTLE_RAD = 0.005
SETTLE_WINDOW_S = 0.5
SETTLE_TIMEOUT_S = 5.0
# cuRobo's default 100: the closed-loop replay (2026-09-07) gave the same p50 ~9 mm at 100,
# 200 and 300 iterations, so the residual is unreachable frames, not convergence
LOCAL_ITERS = 100
# A global solution farther than this from the measured arm is another IK branch; the
# 2026-09-07 replay showed those cause 3.5 rad swings.
BRANCH_GUARD_RAD = 0.5


def run_vr_teleop_sim(
    address: str,
    port: int,
    *,
    state_endpoint: str = STATE_ENDPOINT,
    cmd_endpoint: str = CMD_ENDPOINT,
    viser_port: int = 8083,
    slew_rad_s: float = 1.0,
    auto_mode_switch: bool = True,
    ctl_script: Path | str | None = SIM_LOCAL / "ctl.sh",
    bridge_script: Path | str | None = SIM_LOCAL / "start_dds_bridge.sh",
    duration_s: float | None = None,
    status_every_s: float = 2.0,
    mujoco_view: bool = False,
    waist: bool = False,
    calibrate_countdown_s: float = 5.0,
    delta_scale: float = 1.0,
) -> dict:
    """Subscribe to ``tcp://address:port``, drive the sim robot, and return a run summary.

    Everything past ``port`` is a sim_local constant the CLI does not expose; the tests move
    the endpoints and the scripts, nothing else. The arms follow the IK on the stiff sim
    gains with the waist locked at the Arm snapshot (vendor structure, not vendor gains).
    ``mujoco_view`` opens a host MuJoCo window next to viser with the measured robot and
    the measured-EE/VR-target frames. ``waist`` commands the waist yaw from the operator's
    torso-turn signal (:class:`~igris_ik.realtime.retarget.TorsoYawEstimator`), outside the
    IK -- which keeps the waist locked either way. The hands are always body-relative.
    ``calibrate_countdown_s`` is how long the operator gets to stand like the robot before
    the frame that zeroes the delta calibration is taken (0 = the next frame).
    ``delta_scale`` shrinks the operator's hand travel on the way to the robot (1.0 = 1:1).
    """
    from igris_ik.gui.robot_monitor import RobotMonitor   # viser is an optional dependency

    endpoint = f"tcp://{address}:{port}"
    ik = UpperBodyIK(
        IKConfig(
            # never IK: the waist follows the operator's torso turn as a joint command, and
            # an IK that also solves it would fight that command with the arms
            waist_mode="fixed",
            neck_mode="fixed",
            third_keypoint="torso",
            # Orientation at 1.0 buys an unreachable wrist angle with position: dropping the
            # three orientation axes to 0.1 cut the 2026-09-07 replay's residual p95 from
            # 286 mm to 89 mm.
            hand_axes_weight=(1.0, 1.0, 1.0, 0.1, 0.1, 0.1),
            recovery_after_frames=0,
            local_num_iters=LOCAL_ITERS,
        )
    )
    ik.warmup(ik.default_configuration())
    defaults = ik.forward(ik.default_configuration())
    monitor = RobotMonitor(
        ik,
        state_endpoint,
        cmd_endpoint,
        port=viser_port,
        # The vendor relay's *structure* (arms only, waist never IK-driven) but not its gains:
        # its kp=kd=0 on the waist and kp 10 on the arms lean on gearbox friction and the
        # real controller, and MuJoCo has neither -- a 2026-09-04 run folded the waist to
        # -71 deg and flipped the robot. So: stiff arm gains, hold gains on everything else.
        # collision_hold: the local solution sits on a self-collision boundary and flickers,
        # which used to trip the arms about once a second (2026-09-07)
        control=ControlConfig(
            slew_rad_s=slew_rad_s,
            command_waist=waist,
            collision_hold=True,
            # A reach-clamped goal sits on the straight-arm singularity, where the IK stops
            # 4-6 cm short by construction (2026-09-07 replay); the 5 cm default tripped
            # ik_residual on every long reach. 10 cm still catches a solve that is not tracking.
            ik_residual_gate_m=0.10,
        ),
        # body-relative like the vendor relay: the targets are read in the robot's own pelvis
        # frame, so the IMU never enters the command path (the 2026-09-04 recording had the
        # walker's tilt moving the IK targets by 8-11 mm median, 35 mm peak, for nothing)
        gravity_align=False,
        # the global re-solve is worth its 12 ms (1-3 mm residual against ~22 mm local-only),
        # but only when it stays on the branch the robot is already on
        resolve_on_failure=True,
        branch_guard_rad=BRANCH_GUARD_RAD,
    )
    print(f"Viser: {monitor.url}", flush=True)
    print(f"waist: {'torso-turn command' if waist else 'locked'}", flush=True)
    view = None
    if mujoco_view:
        from igris_ik.gui.mujoco_view import MujocoTeleopView   # mujoco is optional too

        view = MujocoTeleopView()
        print("MuJoCo view: window open", flush=True)
    subscriber = None
    interrupted = False
    frames = timeouts = holds = resumes = refollows = 0
    reference_jumps = reach_clamped = 0
    entry_arm_delta = None
    calibration_offsets = None
    calibration = DeltaCalibration(delta_scale=delta_scale)
    jump_checker = ReferenceJumpChecker()
    # The IK weights hand rotation at 0.1, so the measured hands sit 50-80 deg off the goals
    # even while tracking well (2026-09-07 live: 48/83 deg with 4 cm of position error). The
    # default 45 deg re-follow gate then never opens after a trip; only the position matters.
    gate = StartGate(ori_deg=120.0)
    sequence = 0
    reached_following = False
    residuals_mm: deque[float] = deque(maxlen=RESIDUAL_WINDOW)
    trips: list[str] = []
    started = time.monotonic()
    try:
        try:
            monitor.start(wait_for_state_s=3.0)
            if monitor.subscriber.last_state is None and _script(bridge_script) is not None:
                print(f"no robot state yet -- starting the bridge: {bridge_script}", flush=True)
                subprocess.run([str(bridge_script)], check=False)
                _wait_for_state(monitor, 5.0)
            if monitor.subscriber.last_state is None:
                raise RuntimeError(
                    f"no robot state on {state_endpoint}: "
                    "sim 스택(up.sh → start_sim → bringup)과 브리지를 먼저 올리세요"
                )
            robot_mode = monitor.subscriber.last_state.mode or ""
            if STANDING_MODE not in robot_mode and WALK_MODE not in robot_mode:
                raise RuntimeError(
                    f"robot mode {robot_mode!r}: 기립({STANDING_MODE}) 또는 {WALK_MODE} 에서만"
                    " 텔레옵한다 -- `SKIP_LOW=1 ./bringup.sh` 로 기립시키세요"
                )

            subscriber = ZmqPoseSubscriber(
                endpoint,
                head_default=defaults.head,
                torso_default=defaults.torso,
                recv_timeout_ms=100,
            )
            print(f"waiting up to {FIRST_FRAME_TIMEOUT_S:g} s for VR frames on {endpoint} ...", flush=True)
            sample = _first_sample(subscriber, monitor, ik)
            if sample is None:
                raise RuntimeError(f"no VR frames from {endpoint}")
            print(f"first VR frame seq={sample.sequence}", flush=True)
            sequence = sample.sequence

            monitor.sync_ik_to_robot()
            monitor.arm()
            if STANDING_MODE in robot_mode and auto_mode_switch:
                print(f"{robot_mode}: {ctl_script} mode lowwalk", flush=True)
                standing = np.asarray(monitor.subscriber.last_state.q)[ARM_SDK_INDICES].copy()
                subprocess.run([str(ctl_script), "mode", "lowwalk"], check=True)
                if not _wait_for_mode(monitor, WALK_MODE, 5.0):
                    print(f"WARNING: {WALK_MODE} 로 안 바뀌었다 -- 팔 명령만 나간다", flush=True)
                # The controller bends the arms on its own at the WALK_LOW entry, which leaves
                # the standing snapshot ~1 rad from the robot: its own SlowStartModule and our
                # tracking-error gate then both wait forever. Let its motion stop, then arm
                # again so the hold command *is* the current pose.
                settled_s = _wait_for_settle(monitor)
                entry_arm_delta = float(
                    np.abs(
                        np.asarray(monitor.subscriber.last_state.q)[ARM_SDK_INDICES] - standing
                    ).max()
                )
                print(
                    f"{WALK_MODE} entry moved the arms {entry_arm_delta:.2f} rad max;"
                    f" settled in {settled_s:.1f} s -- re-arming at the new pose",
                    flush=True,
                )
                monitor.sync_ik_to_robot()
                monitor.arm()
            # Calibrate *after* the re-arm: the WALK_LOW entry pose is the one the operator is
            # asked to copy, and it is the FK of that pose the deltas are measured from.
            sample = _countdown(subscriber, monitor, ik, calibrate_countdown_s)
            if sample is None:
                raise RuntimeError(f"VR frames stopped before the calibration on {endpoint}")
            sequence = sample.sequence
            measured = ik.forward(_reference(monitor, ik))
            calibration.calibrate(sample.targets, measured)
            # the waist the operator's turn is measured from, in SDK sign
            waist_zero_rad = float(np.asarray(monitor.subscriber.last_state.q)[WAIST_SDK_INDICES[0]])
            jump_checker.reset()
            calibration_offsets = gate.distances(sample.targets, measured)
            calibration_offsets["head_yaw_deg"] = math.degrees(calibration.head_yaw_rad)
            print(
                "calibrated: left offset {left_m:.2f} m / {left_deg:.0f} deg,"
                " right {right_m:.2f} m / {right_deg:.0f} deg,"
                " head yaw {head_yaw_deg:.0f} deg".format(**calibration_offsets)
                + f", delta scale {delta_scale:g}"
                + (", body-relative" if calibration.body_frame else ", world-delta"),
                flush=True,
            )
            monitor.follow()
            reached_following = True

            # The stream is the operator's gravity-aligned pelvis frame (VR spec 2026-09-03);
            # with gravity_align off the monitor reads it as the robot's pelvis frame as is.
            started = time.monotonic()
            next_status = started + status_every_s
            last_frame_at = window_started = started
            next_gate_hint = started
            window_frames = 0
            holding = False
            # a jump latches (cyclo's divergence): every later frame is mapped and measured
            # against the robot, but nothing is commanded until the hands are back near it
            diverged = False
            stale_result = False
            last_targets = None
            mapped = None
            result = None
            while duration_s is None or time.monotonic() - started < duration_s:
                sample = subscriber.receive(_reference(monitor, ik))
                now = time.monotonic()
                if sample is not None:
                    frames += 1
                    window_frames += 1
                    sequence = sample.sequence
                    frame_dt = min(now - last_frame_at, FRAME_GAP_S)   # the estimator's clock
                    last_frame_at = now
                    last_targets = sample.targets
                    # while diverged the checker has no memory to compare against: the way
                    # back is the start gate below, not the next "small enough" step
                    reason = (
                        None
                        if diverged
                        else jump_checker.check(sample.targets.left, sample.targets.right)
                    )
                    if reason is not None:
                        # a teleported goal is a tracking glitch, not an operator: hold, and
                        # keep holding until the goals come back to the robot. Rejecting frame
                        # by frame never re-learns (the checker only remembers accepted pairs),
                        # so the arms stayed frozen for the rest of the session (2026-09-07).
                        reference_jumps += 1
                        diverged = True
                        stale_result = True
                        jump_checker.reset()
                        monitor.stop("reference_jump")
                        print(
                            f"reference jump ({reason}): holding until the hands are back"
                            " near the robot's",
                            flush=True,
                        )
                    else:
                        targets = calibration.map(sample.targets, frame_dt)
                        if waist:
                            # SDK waist_yaw positive turns the robot to its own RIGHT, i.e. a
                            # negative world yaw -- hence the minus on the operator's turn
                            monitor.set_waist_yaw_target(
                                waist_zero_rad - calibration.waist_yaw_delta_rad
                            )
                        left, left_hit = clamp_reach(targets.left, SHOULDER_LEFT, REACH_M)
                        right, right_hit = clamp_reach(targets.right, SHOULDER_RIGHT, REACH_M)
                        reach_clamped += int(left_hit or right_hit)
                        mapped = UpperBodyTargets(left=left, right=right, torso=targets.torso)
                        distances = (
                            gate.distances(mapped, ik.forward(_reference(monitor, ik)))
                            if diverged
                            else None
                        )
                        if diverged and not gate.ok(distances):
                            stale_result = True
                            if now >= next_gate_hint:
                                print(_gate_hint(distances), flush=True)
                                next_gate_hint = now + GATE_HINT_S
                        else:
                            if holding:
                                holding = False
                                resumes += 1
                                monitor.follow()
                                print(f"VR frames back after {resumes} gap(s): FOLLOWING", flush=True)
                            result = monitor.set_hand_targets(left, right, targets.torso)
                            stale_result = False
                            if diverged:
                                # this frame is the checker's new reference, and the goals sit
                                # near the hands again, so handing control back is safe
                                jump_checker.check(sample.targets.left, sample.targets.right)
                                diverged = False
                                refollows += 1
                                monitor.follow()
                                print("reference back near the robot: FOLLOWING again", flush=True)
                            residuals_mm.append(monitor.snapshot()["ik_hand_error_m"] * 1000.0)
                else:
                    timeouts += 1
                    if not holding and now - last_frame_at > FRAME_GAP_S:
                        holding = True
                        holds += 1
                        monitor.stop()
                        print(f"no VR frame for {FRAME_GAP_S:g} s: holding", flush=True)
                snapshot = monitor.snapshot()
                state = monitor.subscriber.last_state
                # a closed window only stops the drawing, never the teleop
                if view is not None and view.is_running() and state is not None:
                    view.sync(state.q, last_targets, state.imu_quat)
                trip = snapshot["last_trip"]
                if trip is not None and (not trips or trips[-1] != trip):
                    trips.append(trip)
                # a gate trip is a hold with no resume path of its own -- "manual" is our own
                # stream-gap hold above, which the next frame lifts
                # ``diverged``/``stale_result``: a reference jump has its own way back (above),
                # and a trip must never be cleared on the solve from *before* the dropped
                # frame -- that pair used to re-follow every frame and chatter (2026-09-07).
                if (
                    reached_following
                    and not holding
                    and not diverged
                    and not stale_result
                    and snapshot["mode"] == "ARMED"
                    and trip not in (None, "manual")
                ):
                    distances = (
                        None
                        if mapped is None
                        else gate.distances(mapped, ik.forward(_reference(monitor, ik)))
                    )
                    if _trip_cleared(result, snapshot, monitor.control, distances, gate):
                        monitor.follow()
                        refollows += 1
                        print(f"trip {trip} cleared: FOLLOWING again (#{refollows})", flush=True)
                    elif distances is not None and not gate.ok(distances) and now >= next_gate_hint:
                        print(_gate_hint(distances), flush=True)
                        next_gate_hint = now + GATE_HINT_S
                if now >= next_status:
                    # the rate over the last interval, not since the start: a hold has to read
                    # 0 Hz while it lasts and the stream's real rate right after it resumes
                    print(
                        _status_line(
                            snapshot,
                            frames,
                            sequence,
                            window_frames / max(1e-9, now - window_started),
                            list(residuals_mm),
                            subscriber.stream_resets,
                            calibration.estimator,
                        ),
                        flush=True,
                    )
                    window_frames, window_started = 0, now
                    next_status = now + status_every_s
        except KeyboardInterrupt:
            interrupted = True
        finally:
            monitor.stop()
        elapsed = max(1e-9, time.monotonic() - started)
        snapshot = monitor.snapshot()
        summary = {
            "endpoint": endpoint,
            "elapsed_s": elapsed,
            "interrupted": interrupted,
            "vr_frames": frames,
            "receive_hz": frames / elapsed,
            "receive_timeouts": timeouts,
            "dropped_malformed": 0 if subscriber is None else subscriber.dropped_malformed,
            "dropped_out_of_order": 0 if subscriber is None else subscriber.dropped_out_of_order,
            "stream_resets": 0 if subscriber is None else subscriber.stream_resets,
            "hand_error_mm_p50": _percentile(list(residuals_mm), 50.0),
            "hand_error_mm_p95": _percentile(list(residuals_mm), 95.0),
            "holds": holds,
            "resumes": resumes,
            "refollows": refollows,
            "reference_jumps": reference_jumps,
            "reach_clamped": reach_clamped,
            "calibration": calibration_offsets,
            "delta_scale": delta_scale,
            "entry_arm_delta_rad": entry_arm_delta,
            "reached_following": reached_following,
            "trips": trips,
            "mode": snapshot["mode"],
            "robot_mode": snapshot["robot_mode"],
            "commands_sent": snapshot["commands_sent"],
        }
        print(
            f"VR frames {frames} in {elapsed:.1f} s ({summary['receive_hz']:.1f} Hz)"
            f" | timeouts={timeouts} bad={summary['dropped_malformed']}"
            f" old={summary['dropped_out_of_order']} resets={summary['stream_resets']}\n"
            f"hand error mm p50/p95: {summary['hand_error_mm_p50']:.1f}/"
            f"{summary['hand_error_mm_p95']:.1f}"
            f" | holds/resumes/refollows={holds}/{resumes}/{refollows}"
            f" | jumps={reference_jumps} clamped={reach_clamped}"
            f" | trips={','.join(trips) or 'none'}\n"
            f"{snapshot['mode']} on {snapshot['robot_mode']}, {snapshot['commands_sent']} commands sent"
            " -- 로봇은 마지막 명령을 홀드한다(브리지 워치독)\n"
            "복귀: igris/sim_local/ctl.sh mode home",
            flush=True,
        )
        return summary
    finally:
        if subscriber is not None:
            subscriber.close()
        if view is not None:
            view.close()
        monitor.close()


def _gate_hint(distances: dict) -> str:
    """How far the goals still are from the measured hands, for the operator."""
    return (
        "waiting for hands near the robot's:"
        " left {left_m:.2f} m / {left_deg:.0f} deg,"
        " right {right_m:.2f} m / {right_deg:.0f} deg".format(**distances)
    )


def _trip_cleared(result, snapshot: dict, control, distances, gate: StartGate) -> bool:
    """Is every gate in ``ArmController._check_gates`` happy again on the latest solve?

    Plus cyclo's startup check: the goals have to sit near the measured hands before control
    is handed back, so a re-follow can never start with a long unattended slew.
    """
    return (
        distances is not None
        and gate.ok(distances)
        and result is not None
        and result.collision_free
        and result.diagnostics.max_hand_position_error_m <= control.ik_residual_gate_m
        and snapshot["arm_error_max_rad"] is not None
        and snapshot["arm_error_max_rad"] < control.max_track_error_rad
        and snapshot["state_age_s"] is not None
        and snapshot["state_age_s"] < control.state_timeout_s
    )


def _script(path) -> Path | None:
    """The script if it is there to run, else ``None`` (wheel install, or explicitly off)."""
    if path is None:
        return None
    resolved = Path(path).expanduser()
    return resolved if resolved.exists() else None


def _wait_for_state(monitor, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while monitor.subscriber.last_state is None and time.monotonic() < deadline:
        time.sleep(0.05)
    return monitor.subscriber.last_state is not None


def _wait_for_mode(monitor, mode: str, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = monitor.subscriber.last_state
        if state is not None and state.mode is not None and mode in state.mode:
            return True
        time.sleep(0.05)
    return False


def _wait_for_settle(monitor) -> float:
    """Seconds until no arm/waist axis moved ``SETTLE_RAD`` for ``SETTLE_WINDOW_S``."""
    started = steady_since = time.monotonic()
    reference = None
    while True:
        now = time.monotonic()
        state = monitor.subscriber.last_state
        if state is not None:
            q = np.asarray(state.q, dtype=np.float64)[UPPER_BODY_SDK_INDICES]
            if reference is None or np.abs(q - reference).max() > SETTLE_RAD:
                reference, steady_since = q, now
            elif now - steady_since >= SETTLE_WINDOW_S:
                return now - started
        if now - started >= SETTLE_TIMEOUT_S:
            return now - started
        time.sleep(0.02)


def _reference(monitor, ik: UpperBodyIK) -> RobotConfiguration:
    state = monitor.subscriber.last_state
    return ik.default_configuration() if state is None else RobotConfiguration.from_sdk(state.q)


def _first_sample(subscriber: ZmqPoseSubscriber, monitor, ik: UpperBodyIK):
    deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
    while time.monotonic() < deadline:
        sample = subscriber.receive(_reference(monitor, ik))
        if sample is not None:
            return sample
    return None


def _countdown(subscriber: ZmqPoseSubscriber, monitor, ik: UpperBodyIK, seconds: float):
    """Hold at the measured pose for ``seconds``, then return the calibration frame.

    The stream keeps flowing during the countdown -- the targets are simply kept on the robot
    (``sync_ik_to_robot``) instead of on the operator, so nothing moves while he gets into the
    robot's pose. ``None`` if the stream dies before the frame arrives.
    """
    deadline = time.monotonic() + max(0.0, float(seconds))
    next_line = 0.0
    while True:
        now = time.monotonic()
        if now >= deadline:
            break
        if now >= next_line:
            print(
                f"calibration in {math.ceil(deadline - now):.0f} s"
                " -- stand like the robot: arms relaxed at your sides",
                flush=True,
            )
            next_line = now + 1.0
        if subscriber.receive(_reference(monitor, ik)) is not None:
            monitor.sync_ik_to_robot()
    return _first_sample(subscriber, monitor, ik)


def _status_line(
    snapshot: dict, frames: int, sequence: int, hz: float, residuals_mm, resets: int, torso=None
) -> str:
    tilt = snapshot["pelvis_tilt_deg"]
    arm = snapshot["arm_error_max_rad"]
    waist = snapshot["waist_error_max_rad"]
    # the torso-turn estimator: how far the operator has turned and whether that is committed
    yaw = (
        ""
        if torso is None
        else f" yaw={math.degrees(torso.delta_yaw_rad):+.0f}/{'eng' if torso.engaged else '-'}"
    )
    return (
        f"vr={frames} ({hz:.1f} Hz) seq={sequence} resets={resets}"
        f" | hand={_percentile(residuals_mm, 50.0):.1f} mm"
        f" | collision_free={snapshot['ik_collision_free']}"
        f" col_skips={snapshot['ik_collision_skips']}"
        + ("" if not snapshot["branch_guard_rejections"] else f" guard={snapshot['branch_guard_rejections']}")
        + f" | {snapshot['mode']}/trip={snapshot['last_trip'] or 'none'}"
        f" | arm={'--' if arm is None else f'{arm:.3f}'}"
        f" waist={'--' if waist is None else f'{waist:.3f}'} rad{yaw}"
        f" | tilt={'--' if tilt is None else f'{tilt[0]:.1f}/{tilt[1]:.1f}°'}"
        f" | robot={snapshot['robot_mode']} sent={snapshot['commands_sent']}"
    )
