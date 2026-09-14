"""One command: plan a bimanual arm profile, preview it on the ghost, replay it on the robot.

The offline pieces are Task 8's -- :class:`~igris_ik.robot.BimanualTrajectoryPlanner` solves
every sample before anything moves, :class:`~igris_ik.robot.TrajectoryExecutor` replays it by
wall clock, :class:`~igris_ik.robot.ExperimentRecorder` writes the run down. What this module
adds is the bridge: the plan is handed to :class:`~igris_ik.gui.robot_monitor.RobotMonitor`
through :meth:`~igris_ik.gui.robot_monitor.RobotMonitor.set_arm_joint_targets`, so the arm
command loop, its safety gates and its logging stay exactly the ones the teleop uses.

Preview and execute differ only in the controller's mode: ``ARMED`` sends the hold command
whatever the joint targets say, so the ghost walks the plan and the robot does not move.

``sim=True`` switches the controller's mode (``ctl.sh mode lowwalk``) the way
:mod:`igris_ik.realtime.vr_teleop_sim` does, and is sim-only for the same reason; without it
the run still arms freshly against the measured pose but never touches the mode.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import time

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_ik.ik import UpperBodyIK
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.robot_control import ControlConfig
from igris_ik.realtime.vr_teleop_sim import (
    CMD_ENDPOINT,
    SIM_LOCAL,
    STANDING_MODE,
    STATE_ENDPOINT,
    WALK_MODE,
    _script,
    _wait_for_mode,
    _wait_for_settle,
    _wait_for_state,
)
from igris_ik.robot import (
    ArmJointTrajectory,
    BimanualTrajectoryPlanner,
    ExperimentRecorder,
    ProfileSpec,
    TrajectoryExecutor,
    TrajectoryLimits,
)
from igris_ik.workspace import FixedWaistWorkspace

# the PyRoki GUI's profile dropdown, in its order
PROFILE_NAMES = (
    "symmetric_forward",
    "symmetric_up",
    "outward_inward",
    "opposed_forward",
    "symmetric_roll",
    "symmetric_pitch",
    "symmetric_yaw",
    "opposed_roll",
    "opposed_pitch",
    "opposed_yaw",
    "mirror_circle",
    "phase_opposed_circle",
    "figure_eight",
    "lissajous_6dof",
)
VELOCITY_STAGES_RAD_S = (0.10, 0.20, 0.30)
MAX_TRANSLATION_M = 0.10
MAX_ORIENTATION_DEG = 30.0
# the plan gates the PyRoki GUI ran with
PLAN_ACCELERATION_RAD_S2 = 0.50
PLAN_POSITION_RESIDUAL_M = 0.005
PLAN_ORIENTATION_RESIDUAL_RAD = 0.05
# The plan is sampled at the bridge's own command rate, not the PyRoki GUI's 100 Hz: the
# ArmController ticks at ControlConfig.cmd_hz (50 Hz) and always slews towards the *latest*
# target, so every other sample of a 100 Hz plan is written and never read. Measured
# 2026-09-07 against the fake robot, planning at 100 Hz cost 5-6 skipped samples a run (the
# monitor's 30 Hz render worker stalls the executor for 20-45 ms at a time) for nothing;
# at 50 Hz the same run skips none.
RATE_HZ = 50.0
# One command period of the 50 Hz loop plus its jitter: later than this and the executor is
# no longer replaying at the rate the plan was time-scaled for.
MAX_LATENESS_S = 0.05
RETURN_DURATION_S = 1.0
# The plan's frame 0 is a *global* solve against the capture targets, not an increment from
# the capture posture: nothing anchors it to the pose the controller is holding, and the two
# can sit a null-space branch apart. FOLLOWING would then slew the arms straight at that
# branch (94 mrad on Shoulder_Pitch_R, measured in the 2026-09-07 sim run, 0.12 s in). One
# 50 Hz slew step at ControlConfig.slew_rad_s=1.0 is 20 mrad; 0.05 rad is a step the return
# blend's own velocity limit would allow, and past it the run is refused instead of chased.
MAX_FOLLOW_START_DELTA_RAD = 0.05


def profile_spec(
    name: str,
    *,
    translation_m: float,
    orientation_rad: float,
    duration_s: float,
    cycles: int,
) -> ProfileSpec:
    """One of :data:`PROFILE_NAMES` as a :class:`~igris_ik.robot.ProfileSpec`.

    The amplitude mixes are the PyRoki GUI's (``gui/real_robot.py``): a circle takes half the
    translation as its radius, and the compound profiles scale the secondary axes down.
    """
    if name not in PROFILE_NAMES:
        raise ValueError(f"profile must be one of {PROFILE_NAMES}")
    common = {"duration_s": duration_s, "cycles": cycles}
    if name == "symmetric_forward":
        return ProfileSpec.symmetric_translation(axis="x", amplitude_m=translation_m, **common)
    if name == "symmetric_up":
        return ProfileSpec.symmetric_translation(axis="z", amplitude_m=translation_m, **common)
    if name == "outward_inward":
        return ProfileSpec.outward_inward(amplitude_m=translation_m, **common)
    if name == "opposed_forward":
        return ProfileSpec.opposed_translation(axis="x", amplitude_m=translation_m, **common)
    if name.startswith("symmetric_"):
        return ProfileSpec.symmetric_orientation(
            axis=name.removeprefix("symmetric_"), amplitude_rad=orientation_rad, **common
        )
    if name.startswith("opposed_"):
        return ProfileSpec.opposed_orientation(
            axis=name.removeprefix("opposed_"), amplitude_rad=orientation_rad, **common
        )
    if name == "mirror_circle":
        return ProfileSpec.mirror_circle(radius_m=translation_m / 2.0, **common)
    if name == "phase_opposed_circle":
        return ProfileSpec.phase_opposed_circle(radius_m=translation_m / 2.0, **common)
    if name == "figure_eight":
        return ProfileSpec.figure_eight(
            amplitude_m=(translation_m, translation_m * 0.6),
            orientation_amplitude_rad=orientation_rad,
            **common,
        )
    return ProfileSpec.lissajous_6dof(
        position_amplitude_m=(translation_m, translation_m * 0.6, translation_m * 0.8),
        rpy_amplitude_rad=(orientation_rad, orientation_rad * 0.67, orientation_rad * 0.33),
        **common,
    )


def run_arm_trajectory(
    *,
    profile: str,
    amplitude_m: float,
    orientation_deg: float,
    duration_s: float,
    cycles: int,
    velocity_rad_s: float,
    execute: bool,
    sim: bool,
    state_endpoint: str = STATE_ENDPOINT,
    cmd_endpoint: str = CMD_ENDPOINT,
    viser_port: int = 8084,
    log_dir: Path | str | None = None,
    ctl_script: Path | str | None = SIM_LOCAL / "ctl.sh",
    bridge_script: Path | str | None = SIM_LOCAL / "start_dds_bridge.sh",
) -> dict:
    """Plan ``profile`` from the measured pose, preview it, and return a run summary.

    Without ``execute`` the plan is only previewed on the ghost. With it the arms follow the
    plan and are blended back to the capture pose over :data:`RETURN_DURATION_S`; a controller
    trip or an executor later than :data:`MAX_LATENESS_S` freezes the replay and holds.

    The summary's ``trip`` is that reason -- from the replay *or* from the return blend, which
    can trip on its own and leave the arms frozen part way home -- and ``None`` only when both
    ran to the end. The other keys describe the replay leg alone: ``planned_duration_s``,
    ``time_scale``, ``max_position_residual_m``, ``max_joint_velocity_rad_s``,
    ``follow_start_delta_rad`` (how far the plan's first frame sits from the armed hold pose,
    measured on every run and gated at :data:`MAX_FOLLOW_START_DELTA_RAD` before following),
    ``executed``, ``submitted``, ``skipped``, ``max_lateness_s``, ``tracking_error_rad_p50``
    and ``tracking_error_rad_max``.
    """
    from igris_ik.gui.robot_monitor import RobotMonitor   # viser is an optional dependency
    from igris_ik.hand_ik import BimanualIK, HandIKConfig

    spec = profile_spec(
        profile,
        translation_m=amplitude_m,
        orientation_rad=math.radians(orientation_deg),
        duration_s=duration_s,
        cycles=cycles,
    )
    limits = TrajectoryLimits(
        max_joint_velocity_rad_s=velocity_rad_s,
        max_joint_acceleration_rad_s2=PLAN_ACCELERATION_RAD_S2,
        max_position_residual_m=PLAN_POSITION_RESIDUAL_M,
        max_orientation_residual_rad=PLAN_ORIENTATION_RESIDUAL_RAD,
    )
    ik = UpperBodyIK(IKConfig(waist_mode="fixed", neck_mode="fixed", third_keypoint="torso"))
    ik.warmup(ik.default_configuration())
    monitor = RobotMonitor(
        ik,
        state_endpoint,
        cmd_endpoint,
        port=viser_port,
        # the teleop's control structure: arms only, the waist held at the Arm snapshot, and
        # the targets read in the robot's own pelvis frame (the IK plans there too)
        control=ControlConfig(slew_rad_s=1.0, command_waist=False),
        gravity_align=False,
    )
    print(f"Viser: {monitor.url}", flush=True)
    recorder = None
    errors: list[float] = []
    trip: str | None = None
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
        # arming happens on every run, preview included, and the arm lowcmd only passes in
        # these two modes -- the same gate vr_teleop_sim puts in front of its own arm
        if STANDING_MODE not in robot_mode and WALK_MODE not in robot_mode:
            raise RuntimeError(
                f"robot mode {robot_mode!r}: 기립({STANDING_MODE}) 또는 {WALK_MODE} 에서만"
                " 팔을 움직인다 -- `SKIP_LOW=1 ./bringup.sh` 로 기립시키세요"
            )

        monitor.sync_ik_to_robot()
        monitor.arm()
        if sim and STANDING_MODE in robot_mode:
            print(f"{robot_mode}: {ctl_script} mode lowwalk", flush=True)
            subprocess.run([str(ctl_script), "mode", "lowwalk"], check=True)
            if not _wait_for_mode(monitor, WALK_MODE, 5.0):
                print(f"WARNING: {WALK_MODE} 로 안 바뀌었다 -- 팔 명령만 나간다", flush=True)
            # The controller bends the arms itself at the WALK_LOW entry, so the standing
            # snapshot is a rad off by the time it gets there: let it stop, then arm again.
            settled_s = _wait_for_settle(monitor)
            print(f"{WALK_MODE} entry settled in {settled_s:.1f} s -- re-arming", flush=True)
            monitor.sync_ik_to_robot()
            monitor.arm()

        capture = RobotConfiguration.from_sdk(monitor.subscriber.last_state.q)
        # recovery_after_frames=0: a global (recovery) solve mid-trajectory is a branch jump,
        # and the planner rejects one with solver_recovery.
        plan_ik = BimanualIK(HandIKConfig(recovery_after_frames=0))
        plan_ik.warmup(capture)
        planner = BimanualTrajectoryPlanner(plan_ik, FixedWaistWorkspace.igris_default())
        plan = planner.plan(capture, plan_ik.forward(capture), spec, limits, rate_hz=RATE_HZ)
        # ARMED holds q_cmd frozen, so this is the step FOLLOWING would take on its first tick.
        follow_start_delta_rad = float(
            np.abs(
                plan.command.full_q[0][ARM_SDK_INDICES]
                - monitor.controller.q_cmd[ARM_SDK_INDICES]
            ).max()
        )
        summary = {
            "planned_duration_s": plan.command.duration_s,
            "time_scale": plan.time_scale,
            "max_position_residual_m": plan.max_position_residual_m,
            "max_joint_velocity_rad_s": plan.command.max_joint_velocity_rad_s,
            "follow_start_delta_rad": follow_start_delta_rad,
            "executed": False,
            "submitted": 0,
            "skipped": 0,
            "max_lateness_s": 0.0,
            "tracking_error_rad_p50": None,
            "tracking_error_rad_max": None,
            "trip": None,
        }
        print(
            f"planned {profile}: {plan.command.duration_s:.2f} s"
            f" | time scale {plan.time_scale:.2f}"
            f" | residual {plan.max_position_residual_m * 1000.0:.1f} mm"
            f" | {plan.command.max_joint_velocity_rad_s:.3f} rad/s"
            f" | follow start delta {follow_start_delta_rad * 1000.0:.1f} mrad",
            flush=True,
        )
        if log_dir is not None:
            # assigned only once the run is open: finish() below refuses an inactive recorder
            # and would mask whatever start_run raised
            experiment = ExperimentRecorder(Path(log_dir).expanduser())
            paths = experiment.start_run(
                profile,
                plan,
                metadata={
                    "amplitude_m": float(amplitude_m),
                    "orientation_deg": float(orientation_deg),
                    "cycles": int(cycles),
                    "velocity_rad_s": float(velocity_rad_s),
                    "execute": bool(execute),
                    "sim": bool(sim),
                    "state_endpoint": str(state_endpoint),
                    "cmd_endpoint": str(cmd_endpoint),
                },
            )
            recorder = experiment
            print(f"recording: {paths.directory}", flush=True)

        _preview(monitor, plan.command)
        if execute and follow_start_delta_rad > MAX_FOLLOW_START_DELTA_RAD:
            trip = "follow_start_delta"
            summary["trip"] = trip
            print(
                f"NOT following: the plan starts {follow_start_delta_rad * 1000.0:.1f} mrad"
                f" from the armed pose (limit {MAX_FOLLOW_START_DELTA_RAD * 1000.0:.0f} mrad)"
                " -- holding ARMED",
                flush=True,
            )
            if recorder is not None:
                recorder.record_event(
                    "trip",
                    0.0,
                    {"reason": trip, "follow_start_delta_rad": follow_start_delta_rad},
                )
        elif execute:
            started_s = time.monotonic()
            monitor.set_arm_joint_targets(plan.command.full_q[0][ARM_SDK_INDICES])
            monitor.follow()
            status, trip = _replay(
                monitor, plan.command, errors=errors, recorder=recorder, started_s=started_s
            )
            summary.update(
                executed=status.completed,
                submitted=status.submitted_samples,
                skipped=status.skipped_samples,
                max_lateness_s=status.max_lateness_s,
                trip=trip,
            )
            if errors:
                summary["tracking_error_rad_p50"] = float(np.percentile(errors, 50))
                summary["tracking_error_rad_max"] = float(np.max(errors))
            if trip is None:
                _, trip = _replay(
                    monitor,
                    _return_trajectory(monitor.controller.q_cmd, capture.q_sdk, limits),
                    errors=[],
                    recorder=recorder,
                    started_s=started_s,
                )
                summary["trip"] = trip
            if trip is not None and recorder is not None:
                recorder.record_event(
                    "trip", max(0.0, time.monotonic() - started_s), {"reason": trip}
                )
            monitor.stop(trip or "trajectory_done")
        monitor.set_arm_joint_targets(None)
        print(f"summary: {summary}", flush=True)
        return summary
    except BaseException:
        trip = trip or "aborted"
        monitor.stop("aborted")
        raise
    finally:
        if recorder is not None:
            recorder.finish("passed" if trip is None else "aborted")
        monitor.close()


def _preview(monitor, command: ArmJointTrajectory) -> None:
    """Walk the ghost through the plan; ARMED holds, so nothing but the ghost moves."""
    period_s = 1.0 / command.rate_hz
    next_at = time.monotonic()
    for frame in command.full_q:
        monitor.set_arm_joint_targets(frame[ARM_SDK_INDICES])
        next_at += period_s
        delay = next_at - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)


def _replay(monitor, command: ArmJointTrajectory, *, errors, recorder, started_s):
    """Replay one trajectory through the bridge; return ``(status, trip reason or None)``."""
    executor = TrajectoryExecutor()

    def submit(q_sdk, _index) -> bool:
        monitor.set_arm_joint_targets(q_sdk[ARM_SDK_INDICES])
        state = monitor.subscriber.last_state
        commanded = monitor.controller.q_cmd
        if state is not None:
            measured = np.asarray(state.q, dtype=np.float64)
            errors.append(
                float(np.abs(measured[ARM_SDK_INDICES] - commanded[ARM_SDK_INDICES]).max())
            )
            if recorder is not None:
                recorder.record_sample(
                    max(0.0, time.monotonic() - started_s),
                    commanded,
                    measured,
                    monitor.controller.mode,
                    monitor.controller.last_trip,
                    executor.status(),
                )
        return monitor.controller.mode == "FOLLOWING"

    executor.start(command, submit)
    try:
        trip = _watch(monitor, executor)
    finally:
        # never leave the (non-daemon) executor thread submitting into a closing monitor
        executor.freeze()
        executor.join(timeout=command.duration_s + 5.0)
    return executor.status(), trip


def _watch(monitor, executor) -> str | None:
    """Poll a running replay; return the reason it was stopped, or ``None``."""
    while True:
        status = executor.status()
        if not status.running:
            if not status.aborted:
                return None
            if status.error == "submit_rejected":
                # the executor only saw its submit callback return False; the reason is
                # whichever controller gate left FOLLOWING in the first place
                return monitor.controller.last_trip or "submit_rejected"
            return status.error
        if status.max_lateness_s > MAX_LATENESS_S:
            executor.freeze()
            monitor.stop("executor_lateness")
            return "executor_lateness"
        if monitor.controller.mode != "FOLLOWING":
            reason = monitor.controller.last_trip or "not_following"
            executor.freeze()
            monitor.stop(reason)
            return reason
        time.sleep(0.05)


def _return_trajectory(start_q, capture_q, limits: TrajectoryLimits) -> ArmJointTrajectory:
    """A quintic blend from the last commanded pose back to the capture, inside the limits."""
    duration_s = RETURN_DURATION_S
    start = np.asarray(start_q, dtype=np.float64)
    target = np.asarray(capture_q, dtype=np.float64)
    for _ in range(4):
        intervals = max(1, int(round(duration_s * RATE_HZ)))
        amount = np.linspace(0.0, 1.0, intervals + 1)
        blend = 6.0 * amount**5 - 15.0 * amount**4 + 10.0 * amount**3
        q = start[None, :] + blend[:, None] * (target - start)[None, :]
        q[:, FIXED_SDK_INDICES] = target[FIXED_SDK_INDICES]
        velocities = np.diff(q[:, ARM_SDK_INDICES], axis=0) * RATE_HZ
        accelerations = np.diff(velocities, axis=0) * RATE_HZ
        max_velocity = float(np.max(np.abs(velocities), initial=0.0))
        max_acceleration = float(np.max(np.abs(accelerations), initial=0.0))
        scale = max(
            1.0,
            max_velocity / limits.max_joint_velocity_rad_s,
            math.sqrt(max_acceleration / limits.max_joint_acceleration_rad_s2),
        )
        if scale <= 1.0 + 1e-12:
            return ArmJointTrajectory(
                RATE_HZ, q, intervals / RATE_HZ, max_velocity, max_acceleration
            )
        duration_s *= scale * 1.01
    raise RuntimeError("capture return time scaling failed")


__all__ = ["PROFILE_NAMES", "VELOCITY_STAGES_RAD_S", "profile_spec", "run_arm_trajectory"]
