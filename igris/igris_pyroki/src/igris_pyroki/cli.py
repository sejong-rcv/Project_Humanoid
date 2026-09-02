"""Command-line entry points for trusted GMR replay."""

from __future__ import annotations

import argparse
import math
import time


def live_grasp_viser() -> None:
    """Run the DDS-free live hand-to-object grasp-lock simulation."""

    parser = argparse.ArgumentParser(
        description=(
            "DDS-free Viser simulation for live two-hand approach, explicit "
            "grasp lock, and rigid virtual-object teleoperation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=8080, help="Viser server port")
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the Viser URL"
    )
    parser.add_argument(
        "--box-dimensions-m",
        type=float,
        nargs=3,
        default=(0.30, 0.20, 0.15),
        metavar=("X", "Y", "Z"),
        help="virtual box dimensions in object-frame X/Y/Z",
    )
    args = parser.parse_args()
    if not all(
        math.isfinite(value) and value > 0.0 for value in args.box_dimensions_m
    ):
        parser.error("--box-dimensions-m values must be finite and positive")

    # Parse --help before importing NumPy, JAX/PyRoki, or Viser. This command
    # never constructs a robot transport or command publisher.
    import numpy as np

    from igris_pyroki import (
        GraspApproachController,
        HandPoses,
        LiveGraspTeleopSession,
        PalmContactConfig,
        PalmContactModel,
        Pose,
        VirtualObjectFusion,
        WaistAssistedBimanualIK,
    )
    from igris_pyroki.gui import LiveGraspTeleopViewer
    from igris_pyroki.realtime.transforms import relative_pose

    ik = WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    print("Warming up live grasp-lock IK...", flush=True)
    ik.warmup(q0)

    dimensions = tuple(args.box_dimensions_m)
    wrists = ik.forward(q0)
    initial_object = Pose(
        0.5 * (wrists.left.position + wrists.right.position),
        np.asarray([1.0, 0.0, 0.0, 0.0]),
    )
    nominal_config = PalmContactConfig.for_box(dimensions)
    nominal_palms = PalmContactModel(nominal_config).grasp_palms(initial_object)
    contact = PalmContactModel(
        PalmContactConfig.for_box(
            dimensions,
            wrist_palms=HandPoses(
                relative_pose(wrists.left, nominal_palms.left),
                relative_pose(wrists.right, nominal_palms.right),
            ),
        )
    )
    session = LiveGraspTeleopSession(
        ik,
        contact,
        GraspApproachController(contact),
        VirtualObjectFusion(),
    )
    viewer = LiveGraspTeleopViewer(
        session,
        q0,
        port=args.port,
        box_dimensions_m=dimensions,
    )
    print(f"Viser: {viewer.url}", flush=True)
    if not args.no_browser:
        import webbrowser

        webbrowser.open(viewer.url)
    try:
        while True:
            viewer.update_once()
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("Live grasp-lock Viser stopped.", flush=True)
    finally:
        viewer.close()


def object_teleop_viser() -> None:
    """Run the DDS-free object-centric grasp-lock simulation."""

    parser = argparse.ArgumentParser(
        description=(
            "DDS-free Viser simulation for virtual ArUco object poses, explicit "
            "grasp lock, and atomic waist-assisted bimanual IK."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=8080, help="Viser server port")
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the Viser URL"
    )
    parser.add_argument(
        "--box-dimensions-m",
        type=float,
        nargs=3,
        default=(0.30, 0.20, 0.15),
        metavar=("X", "Y", "Z"),
        help="virtual box dimensions in object-frame X/Y/Z",
    )
    args = parser.parse_args()
    if not all(
        math.isfinite(value) and value > 0.0 for value in args.box_dimensions_m
    ):
        parser.error("--box-dimensions-m values must be finite and positive")

    # Parse --help before importing JAX/PyRoki/Viser. No robot transport is used.
    from igris_pyroki import (
        ObjectCentricBimanualIK,
        Pose,
        RigidBimanualGrasp,
        WaistAssistedBimanualIK,
    )
    from igris_pyroki.gui import ObjectCentricIKViewer

    ik = WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    print("Warming up object-centric IK...", flush=True)
    ik.warmup(q0)
    grasp = RigidBimanualGrasp(
        Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    )
    controller = ObjectCentricBimanualIK(ik, grasp)
    viewer = ObjectCentricIKViewer(
        controller,
        q0,
        port=args.port,
        box_dimensions_m=tuple(args.box_dimensions_m),
    )
    print(f"Viser: {viewer.url}", flush=True)
    if not args.no_browser:
        import webbrowser

        webbrowser.open(viewer.url)
    try:
        while True:
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("Object-centric Viser stopped.", flush=True)
    finally:
        viewer.close()


def waist_assisted_viser() -> None:
    """Run the DDS-free waist-assisted bimanual kinematic preview."""

    parser = argparse.ArgumentParser(
        description=(
            "DDS-free Viser simulation for arm-first bimanual IK with gentle "
            "waist yaw and reach-dependent waist pitch assistance."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=8080, help="Viser server port")
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the Viser URL"
    )
    args = parser.parse_args()

    # Parse --help before importing JAX/PyRoki/Viser. No robot transport is used.
    from igris_pyroki import WaistAssistedBimanualIK
    from igris_pyroki.gui import WaistAssistedIKViewer

    ik = WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    print("Warming up waist-assisted IK...", flush=True)
    ik.warmup(q0)
    viewer = WaistAssistedIKViewer(ik, q0, port=args.port)
    print(f"Viser: {viewer.url}", flush=True)
    if not args.no_browser:
        import webbrowser

        webbrowser.open(viewer.url)
    try:
        while True:
            viewer.tick()
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("Waist-assisted Viser stopped.", flush=True)
    finally:
        viewer.close()


def vr_virtual_bridge() -> None:
    """Publish a trusted GMR trajectory as versioned virtual tracker packets."""

    parser = argparse.ArgumentParser(
        description=(
            "Publish a trusted GMR pickle as read-only virtual VIVE tracker "
            "packets over a latest-only ZMQ boundary."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("trajectory", help="trusted GMR .pkl trajectory")
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    parser.add_argument(
        "--tracker-hz", type=float, default=90.0, help="virtual tracker rate in Hz"
    )
    parser.add_argument("--playback-speed", type=float, default=1.0)
    parser.add_argument("--session-id")
    args = parser.parse_args()
    if not math.isfinite(args.tracker_hz) or args.tracker_hz <= 0.0:
        parser.error("--tracker-hz must be finite and positive")
    if not math.isfinite(args.playback_speed) or args.playback_speed <= 0.0:
        parser.error("--playback-speed must be finite and positive")

    # Keep trusted pickle, PyRoki/JAX, and pyzmq imports after --help parsing.
    from uuid import uuid4

    from igris_pyroki import (
        GmrTrajectory,
        RealtimeBimanualIK,
        RealtimeBimanualSolverConfig,
    )
    from igris_pyroki.realtime.fixed_waist import FixedWaistUpperBodyAdapter
    from igris_pyroki.realtime.virtual_bridge import (
        GmrVirtualTrackerSource,
        run_virtual_tracker_bridge,
    )
    from igris_pyroki.realtime.zmq_transport import ZmqTrackerPublisher

    trajectory = GmrTrajectory.load_pickle(args.trajectory)
    solver = RealtimeBimanualIK(RealtimeBimanualSolverConfig(max_iterations=3))
    adapter = FixedWaistUpperBodyAdapter(solver)
    source = GmrVirtualTrackerSource(
        adapter,
        trajectory,
        tracker_hz=args.tracker_hz,
        session_id=args.session_id or f"gmr-{uuid4()}",
    )
    publisher = ZmqTrackerPublisher(args.endpoint)
    print(
        f"Virtual tracker bridge: {source.sample_count} samples at "
        f"{source.tracker_hz:g} Hz -> {args.endpoint}",
        flush=True,
    )
    try:
        status = run_virtual_tracker_bridge(
            source,
            publisher,
            playback_speed=args.playback_speed,
        )
    except KeyboardInterrupt:
        print("Virtual tracker bridge interrupted.", flush=True)
        return
    finally:
        publisher.close()
    print(
        f"sent={status.sent_samples} scheduled={status.scheduled_samples} "
        f"skipped={status.skipped_samples}",
        flush=True,
    )


def vr_neutral_viser() -> None:
    """Run the read-only robot/VIVE neutral calibration preview."""

    parser = argparse.ArgumentParser(
        description=(
            "Read-only IGRIS-C VIVE neutral calibration and fixed-waist arm "
            "preview. This process never constructs or publishes LowCmd."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    parser.add_argument(
        "--mount-config",
        default="identity",
        help="strict mount JSON path or identity for the GMR virtual bridge",
    )
    parser.add_argument(
        "--robot-source", choices=("nominal", "sdk"), default="nominal"
    )
    parser.add_argument(
        "--domain-id", type=int, default=0, help="CycloneDDS domain for SDK monitoring"
    )
    parser.add_argument(
        "--namespace", default="igris_c_IG17", help="IGRIS-C SDK namespace"
    )
    parser.add_argument(
        "--lowcmd-topic", default="rt/lowcmd", help="monitor-only LowCmd topic"
    )
    parser.add_argument(
        "--lowstate-topic", default="rt/lowstate", help="measured LowState topic"
    )
    parser.add_argument("--tracking-universe", default="standing")
    parser.add_argument("--target-rate-hz", type=float, default=100.0)
    parser.add_argument("--source-stale-ms", type=float, default=50.0)
    parser.add_argument("--source-timeout-ms", type=float, default=150.0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log-dir", default="./igris_vr_experiments")
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the Viser URL"
    )
    args = parser.parse_args()
    if args.target_rate_hz != 100.0:
        parser.error("--target-rate-hz must be 100 for the initial read-only workflow")
    if args.tracking_universe != "standing":
        parser.error("--tracking-universe must be standing")
    if not math.isfinite(args.source_stale_ms) or args.source_stale_ms <= 0.0:
        parser.error("--source-stale-ms must be finite and positive")
    if not math.isfinite(args.source_timeout_ms) or args.source_timeout_ms <= 0.0:
        parser.error("--source-timeout-ms must be finite and positive")
    if args.source_stale_ms >= args.source_timeout_ms:
        parser.error("--source-stale-ms must be below --source-timeout-ms")
    if args.domain_id < 0:
        parser.error("--domain-id must be non-negative")

    # Keep Viser, pyzmq, PyRoki/JAX, and the Python-3.12 SDK after validation.
    from pathlib import Path
    from uuid import uuid4

    from igris_pyroki import RealtimeBimanualIK, RealtimeBimanualSolverConfig
    from igris_pyroki.gui import VRNeutralViewer
    from igris_pyroki.realtime.fixed_waist import FixedWaistUpperBodyAdapter
    from igris_pyroki.realtime.home import SDK_GUI_HOME_Q
    from igris_pyroki.realtime.neutral import MountConfiguration
    from igris_pyroki.realtime.teleop import (
        ReadOnlyVRTeleopSession,
        VRTeleopConfig,
    )
    from igris_pyroki.realtime.teleop_log import VRTeleopRecorder
    from igris_pyroki.realtime.zmq_transport import ZmqTrackerReceiver
    from igris_pyroki.robot.types import LowStateSnapshot

    mounts = (
        MountConfiguration.identity(
            chest_serial="virtual-chest",
            left_serial="virtual-left",
            right_serial="virtual-right",
        )
        if args.mount_config == "identity"
        else MountConfiguration.load_json(args.mount_config)
    )
    solver = RealtimeBimanualIK(RealtimeBimanualSolverConfig(max_iterations=3))
    adapter = FixedWaistUpperBodyAdapter(solver)
    run_id = f"vr-{uuid4()}"
    recorder = VRTeleopRecorder(
        Path(args.log_dir).expanduser().resolve(),
        session_id=run_id,
    )
    session = ReadOnlyVRTeleopSession(
        adapter,
        mounts,
        config=VRTeleopConfig(
            source_stale_ns=int(args.source_stale_ms * 1.0e6),
            source_timeout_ns=int(args.source_timeout_ms * 1.0e6),
            target_rate_hz=args.target_rate_hz,
        ),
        recorder=recorder,
    )
    receiver = ZmqTrackerReceiver(args.endpoint)
    transport = None
    viewer = None
    try:
        session.start()
        if args.robot_source == "nominal":
            for index in range(11):
                session.on_lowstate(
                    LowStateSnapshot(SDK_GUI_HOME_Q, index * 0.1)
                )
            print(
                "Robot source: SIMULATED_HOME — visualization only; this is not "
                "measured robot validation.",
                flush=True,
            )
        else:
            from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

            transport = IgrisSdkTransport(
                args.domain_id,
                args.namespace,
                lowcmd_topic=args.lowcmd_topic,
                lowstate_topic=args.lowstate_topic,
            )
            transport.start(lambda _lowcmd: None, session.on_lowstate)
            print(
                "Robot source: SDK LowState monitor only; LowCmd is subscribed "
                "with a no-op callback and is never published.",
                flush=True,
            )
        receiver.start(session.on_tracker_receive)
        viewer = VRNeutralViewer(solver, session, port=args.port)
        print(f"Viser: {viewer.url}", flush=True)
        print(
            f"Mode: read-only | trackers={args.endpoint} | universe=standing | "
            "waist/legs/neck fixed",
            flush=True,
        )
        if not args.no_browser:
            import webbrowser

            webbrowser.open(viewer.url)
        while not viewer.close_requested:
            started = time.monotonic()
            viewer.tick()
            time.sleep(max(0.0, 1.0 / 30.0 - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        receiver.close()
        if transport is not None:
            transport.close()
        if viewer is not None:
            viewer.close()
        else:
            session.close()


def real_robot_preflight() -> None:
    """Observe robot DDS inputs without constructing any LowCmd publisher."""

    parser = argparse.ArgumentParser(
        description=(
            "Read-only IGRIS-C real-robot DDS preflight. Subscribes to LowCmd and "
            "LowState; never creates or publishes LowCmd."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--domain-id", type=int, default=0)
    parser.add_argument("--namespace", default="igris_c_IG17")
    parser.add_argument("--lowcmd-topic", default="rt/lowcmd")
    parser.add_argument("--lowstate-topic", default="rt/lowstate")
    parser.add_argument("--duration-s", type=float, default=5.0)
    parser.add_argument("--stream-timeout-s", type=float, default=0.10)
    parser.add_argument("--capture-position-tolerance-rad", type=float, default=0.20)
    parser.add_argument(
        "--allow-static-sequence",
        action="store_true",
        help=(
            "accept a writer whose DDS header.seq stays constant; stream "
            "freshness, rate, gap, PJS, and capture-safety checks still apply"
        ),
    )
    args = parser.parse_args()
    if not math.isfinite(args.duration_s) or args.duration_s <= 0.0:
        parser.error("--duration-s must be finite and positive")

    # Parse --help before importing the Python-3.12-only native SDK.
    from igris_pyroki.robot import PreflightConfig, RealRobotPreflight
    from igris_pyroki.robot.sdk_transport import IgrisSdkTransport

    check = RealRobotPreflight(
        PreflightConfig(
            stream_timeout_s=args.stream_timeout_s,
            capture_position_tolerance_rad=args.capture_position_tolerance_rad,
            expected_observation_s=args.duration_s,
            minimum_samples=max(2, math.ceil(args.duration_s * 16.0)),
            require_progressing_sequence=not args.allow_static_sequence,
        )
    )
    transport = IgrisSdkTransport(
        args.domain_id,
        args.namespace,
        lowcmd_topic=args.lowcmd_topic,
        lowstate_topic=args.lowstate_topic,
    )
    interrupted = False
    try:
        transport.start(check.on_lowcmd, check.on_lowstate)
        started = time.monotonic()
        print(
            "Read-only preflight: no LowCmd publisher is constructed. "
            f"Observing domain={args.domain_id}, namespace={args.namespace!r} "
            f"for {args.duration_s:g}s...",
            flush=True,
        )
        while time.monotonic() - started < args.duration_s:
            time.sleep(0.02)
    except KeyboardInterrupt:
        interrupted = True
        print("Preflight observation interrupted.", flush=True)
    finally:
        report = check.finish(now_s=time.monotonic())
        transport.close()

    def metric(value: float | None, unit: str) -> str:
        return "--" if value is None else f"{value:.6f} {unit}"

    reasons = report.reasons + (("observation_interrupted",) if interrupted else ())
    ready = report.ready and not interrupted
    print("PREFLIGHT PASS" if ready else "PREFLIGHT NOT READY")
    print(
        f"samples: LowCmd={report.lowcmd_count}, LowState={report.lowstate_count}, "
        f"sequence_span={report.sequence_span}"
    )
    print(
        "ages: "
        f"LowCmd={metric(report.lowcmd_age_s, 's')}, "
        f"LowState={metric(report.lowstate_age_s, 's')}"
    )
    print(
        "capture: "
        f"q_error={metric(report.max_position_error_rad, 'rad')}, "
        f"max|dq|={metric(report.max_abs_dq, 'rad/s')}, "
        f"max|tau|={metric(report.max_abs_tau, 'Nm')}"
    )
    print(
        "stream: "
        f"LowCmd rate={metric(report.lowcmd_rate_hz, 'Hz')}, "
        f"LowState rate={metric(report.lowstate_rate_hz, 'Hz')}, "
        f"LowCmd max gap={metric(report.max_lowcmd_gap_s, 's')}, "
        f"LowState max gap={metric(report.max_lowstate_gap_s, 's')}"
    )
    print("reasons=" + (",".join(reasons) if reasons else "none"))
    raise SystemExit(0 if ready else 2)


def real_robot_viser() -> None:
    """Run the guarded fixed-waist Viser UI on the existing native SDK."""

    parser = argparse.ArgumentParser(
        description=(
            "Viser fixed-waist arm IK for IGRIS-C. Starts monitor-only; "
            "LowCmd publication requires --enable-lowcmd and explicit GUI activation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--domain-id", type=int, default=0)
    parser.add_argument("--namespace", default="igris_c_IG17")
    parser.add_argument("--lowcmd-topic", default="rt/lowcmd")
    parser.add_argument("--lowstate-topic", default="rt/lowstate")
    parser.add_argument(
        "--imu-mount-rpy-deg",
        type=float,
        nargs=3,
        metavar=("ROLL", "PITCH", "YAW"),
        default=(0.0, 90.0, 0.0),
        help=(
            "torso-to-IMU fixed mount used to recover the pelvis root from "
            "LowState IMU orientation"
        ),
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--rate-hz", type=float, default=100.0,
        help="native LowCmd publish rate; command-enabled mode is validated only at 100 Hz",
    )
    parser.add_argument(
        "--trajectory-rate-hz", type=float, default=100.0,
        help="offline plan and executor sample rate",
    )
    parser.add_argument(
        "--arm-acceleration-limit-rad-s2", type=float, default=0.50
    )
    parser.add_argument("--plan-position-residual-m", type=float, default=0.005)
    parser.add_argument(
        "--plan-orientation-residual-rad", type=float, default=0.05
    )
    parser.add_argument("--return-tolerance-rad", type=float, default=0.01)
    parser.add_argument(
        "--experiment-log-dir", default="./igris_experiments",
        help="directory for atomic JSON/NPZ experiment records",
    )
    parser.add_argument("--lowstate-timeout-s", type=float, default=0.10)
    parser.add_argument("--stream-echo-timeout-s", type=float, default=0.10)
    parser.add_argument("--source-quiet-period-s", type=float, default=0.25)
    parser.add_argument("--publisher-warmup-s", type=float, default=5.0)
    parser.add_argument("--native-command-timeout-s", type=float, default=0.25)
    parser.add_argument("--arm-velocity-limit-rad-s", type=float, default=0.50)
    parser.add_argument("--capture-position-tolerance-rad", type=float, default=0.20)
    parser.add_argument("--fixed-axis-error-limit-rad", type=float, default=0.15)
    parser.add_argument("--arm-error-limit-rad", type=float, default=0.35)
    parser.add_argument("--max-deadline-miss-delta", type=int, default=10)
    parser.add_argument("--deadline-miss-window-s", type=float, default=1.0)
    parser.add_argument(
        "--enable-lowcmd",
        action="store_true",
        help=(
            "permit explicit Activate in the GUI; without this flag the process "
            "is monitor-only and never publishes LowCmd"
        ),
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the Viser URL"
    )
    args = parser.parse_args()
    if args.enable_lowcmd and args.rate_hz != 100.0:
        parser.error(
            "--rate-hz must be 100 in command-enabled trajectory mode; "
            "frequency characterization is deferred until sensor integration"
        )
    if args.trajectory_rate_hz != 100.0:
        parser.error("--trajectory-rate-hz must be 100 for the validated campaign")
    if not 0.0 < args.arm_acceleration_limit_rad_s2 <= 0.50:
        parser.error("--arm-acceleration-limit-rad-s2 must be in (0, 0.50]")
    if not 0.0 < args.plan_position_residual_m <= 0.005:
        parser.error("--plan-position-residual-m must be in (0, 0.005]")
    if not 0.0 < args.plan_orientation_residual_rad <= 0.05:
        parser.error("--plan-orientation-residual-rad must be in (0, 0.05]")
    if not 0.0 < args.return_tolerance_rad <= 0.01:
        parser.error("--return-tolerance-rad must be in (0, 0.01]")
    if not all(math.isfinite(value) for value in args.imu_mount_rpy_deg):
        parser.error("--imu-mount-rpy-deg values must be finite")

    # Parse --help before importing the Python-3.12-only native SDK.
    from igris_pyroki import BimanualIK
    from igris_pyroki.gui import RealRobotViewer
    from pathlib import Path

    from igris_pyroki.robot import (
        BimanualMotionController,
        BimanualTrajectoryPlanner,
        ExperimentRecorder,
        RealRobotSession,
        RobotControlConfig,
    )
    from igris_pyroki.robot.sdk_transport import IgrisSdkTransport
    from igris_pyroki.robot.telemetry import FaultTelemetry
    from igris_pyroki.workspace import FixedWaistWorkspace

    config = RobotControlConfig(
        source_quiet_period_s=args.source_quiet_period_s,
        publisher_warmup_s=args.publisher_warmup_s,
        lowstate_timeout_s=args.lowstate_timeout_s,
        stream_echo_timeout_s=args.stream_echo_timeout_s,
        native_command_timeout_s=args.native_command_timeout_s,
        arm_velocity_limit_rad_s=args.arm_velocity_limit_rad_s,
        smoothing_seconds=0.0,
        capture_position_tolerance_rad=args.capture_position_tolerance_rad,
        fixed_axis_tracking_error_limit_rad=args.fixed_axis_error_limit_rad,
        arm_tracking_error_limit_rad=args.arm_error_limit_rad,
        max_deadline_miss_delta=args.max_deadline_miss_delta,
        deadline_miss_window_s=args.deadline_miss_window_s,
    )
    ik = BimanualIK()
    print("Warming up fixed-waist IK...", flush=True)
    ik.warmup(ik.default_configuration())

    roll, pitch, yaw = (
        math.radians(value) / 2.0 for value in args.imu_mount_rpy_deg
    )
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    imu_mount_wxyz = (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )

    transport = IgrisSdkTransport(
        args.domain_id,
        args.namespace,
        lowcmd_topic=args.lowcmd_topic,
        lowstate_topic=args.lowstate_topic,
        imu_mount_wxyz=imu_mount_wxyz,
        rate_hz=args.rate_hz,
    )
    session = RealRobotSession(
        transport, config=config, enable_lowcmd=args.enable_lowcmd
    )
    planner = BimanualTrajectoryPlanner(ik, FixedWaistWorkspace.igris_default())
    log_directory = Path(args.experiment_log_dir).expanduser().resolve()
    motion = BimanualMotionController(
        session,
        ik,
        planner,
        recorder_factory=lambda: ExperimentRecorder(log_directory),
        trajectory_rate_hz=args.trajectory_rate_hz,
        return_tolerance_rad=args.return_tolerance_rad,
    )
    viewer = None
    telemetry = FaultTelemetry(sample_period_s=0.1, window_s=5.0)
    try:
        session.start()
        viewer = RealRobotViewer(
            ik,
            session,
            motion=motion,
            port=args.port,
            arm_acceleration_limit_rad_s2=args.arm_acceleration_limit_rad_s2,
            plan_position_residual_m=args.plan_position_residual_m,
            plan_orientation_residual_rad=args.plan_orientation_residual_rad,
        )
        print(f"Viser: {viewer.url}", flush=True)
        print(
            "Mode: LOWCMD ENABLED — Capture while the original writer is active, "
            "then stop it before Activate. Physical emergency stop remains required."
            if args.enable_lowcmd
            else "Mode: monitor-only — this process cannot publish LowCmd.",
            flush=True,
        )
        print(
            "Safety config: "
            f"quiet={config.source_quiet_period_s:g}s, "
            f"publisher warmup={config.publisher_warmup_s:g}s, "
            f"LowState timeout={config.lowstate_timeout_s:g}s, "
            f"stream echo timeout={config.stream_echo_timeout_s:g}s, "
            f"native timeout={config.native_command_timeout_s:g}s, "
            f"arm limit={config.arm_velocity_limit_rad_s:g}rad/s, "
            f"capture tolerance={config.capture_position_tolerance_rad:g}rad, "
            f"fixed error limit={config.fixed_axis_tracking_error_limit_rad:g}rad, "
            f"arm error limit={config.arm_tracking_error_limit_rad:g}rad, "
            f"deadline miss delta={config.max_deadline_miss_delta}, "
            f"deadline miss window={config.deadline_miss_window_s:g}s, "
            "native smoothing=off",
            flush=True,
        )
        if not args.no_browser:
            import webbrowser

            webbrowser.open(viewer.url)
        while not viewer.close_requested:
            started = time.monotonic()
            viewer.tick()
            for line in telemetry.observe(time.monotonic(), session.status()):
                print(line, flush=True)
            time.sleep(max(0.0, 1.0 / 30.0 - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
        else:
            session.close()


def vr_realtime_benchmark() -> None:
    from dataclasses import asdict
    import json
    from pathlib import Path

    from igris_pyroki import GmrTrajectory
    from igris_pyroki.realtime import BenchmarkConfig, run_gmr_realtime_benchmark

    parser = argparse.ArgumentParser(
        description="Replay GMR as a latest-only realtime VR tracker IK benchmark"
    )
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    parser.add_argument(
        "--solver",
        choices=("realtime", "quality"),
        default="realtime",
        help="bounded staged solver or the original quality solver",
    )
    parser.add_argument("--tracker-hz", type=float, default=90.0)
    parser.add_argument("--ik-deadline-ms", type=float, default=16.67)
    parser.add_argument("--dropout-probability", type=float, default=0.0)
    parser.add_argument("--jitter-ms", type=float, default=0.0)
    parser.add_argument("--position-noise-mm", type=float, default=0.0)
    parser.add_argument("--orientation-noise-deg", type=float, default=0.0)
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--playback-speed", type=float, default=1.0)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument(
        "--viser",
        action="store_true",
        help="show GMR reference, realtime IK ghost, targets, and diagnostics",
    )
    parser.add_argument("--port", type=int, default=8080, help="Viser server port")
    args = parser.parse_args()
    config = BenchmarkConfig(
        solver_mode=args.solver,
        tracker_hz=args.tracker_hz,
        ik_deadline_ms=args.ik_deadline_ms,
        dropout_probability=args.dropout_probability,
        jitter_ms=args.jitter_ms,
        position_noise_mm=args.position_noise_mm,
        orientation_noise_deg=args.orientation_noise_deg,
        duration_s=args.duration_s,
        playback_speed=args.playback_speed,
        random_seed=args.random_seed,
    )
    trajectory = GmrTrajectory.load_pickle(args.trajectory)
    solver = None
    viewer = None
    if args.viser:
        import webbrowser

        from igris_pyroki import RealtimeUpperBodyIK, UpperBodyIK
        from igris_pyroki.gui import RealtimeBenchmarkViewer

        solver = (
            RealtimeUpperBodyIK()
            if config.solver_mode == "realtime"
            else UpperBodyIK()
        )
        viewer = RealtimeBenchmarkViewer(
            solver,
            trajectory,
            port=args.port,
            deadline_ms=config.ik_deadline_ms,
        )
        print(f"Viser: {viewer.url}", flush=True)
        webbrowser.open(viewer.url)
    print(
        f"Realtime benchmark: solver={config.solver_mode}, {config.tracker_hz:g} Hz, "
        f"{config.playback_speed:g}x, deadline={config.ik_deadline_ms:g} ms",
        flush=True,
    )
    try:
        snapshot = run_gmr_realtime_benchmark(
            trajectory,
            config,
            ik=solver,
            on_processed=None if viewer is None else viewer.submit,
        )
    finally:
        if viewer is not None:
            viewer.close()
    print(
        f"samples scheduled/produced/consumed/published: "
        f"{snapshot.scheduled_samples}/{snapshot.produced_samples}/"
        f"{snapshot.consumed_samples}/{snapshot.published_results}"
    )
    print(
        f"drops source/mailbox: {snapshot.source_dropouts}/"
        f"{snapshot.dropped_samples} | failures={snapshot.failed_solves} | "
        f"deadline_misses={snapshot.deadline_misses}"
    )
    print(
        f"solve ms p50/p95/p99/max: {snapshot.solve_ms_p50:.3f}/"
        f"{snapshot.solve_ms_p95:.3f}/{snapshot.solve_ms_p99:.3f}/"
        f"{snapshot.solve_ms_max:.3f}"
    )
    print(
        f"sample age ms p50/p95/p99/max: {snapshot.sample_age_ms_p50:.3f}/"
        f"{snapshot.sample_age_ms_p95:.3f}/{snapshot.sample_age_ms_p99:.3f}/"
        f"{snapshot.sample_age_ms_max:.3f}"
    )
    if args.json_output is not None:
        output = args.json_output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        payload = {"config": asdict(config), **snapshot.as_dict()}
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(output)
        print(output)


def gmr_viser() -> None:
    from igris_pyroki import GmrTrajectory, GmrUpperBodyReplay, UpperBodyIK
    from igris_pyroki.gui import GmrReplayViewer

    parser = argparse.ArgumentParser(description="Replay GMR reference and upper-body IK in Viser")
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    trajectory = GmrTrajectory.load_pickle(args.trajectory)
    ik = UpperBodyIK()
    ik.warmup(ik.default_configuration())
    print(f"Precomputing {trajectory.frame_count} IK frames...")

    def progress(done: int, total: int) -> None:
        if done == total or done % 100 == 0:
            print(f"  {done}/{total}")

    results = GmrUpperBodyReplay(ik, trajectory).solve_all(progress)
    failed = [index for index, result in enumerate(results) if not result.success]
    print(f"IK precompute complete: success={len(results) - len(failed)}/{len(results)}")
    viewer = GmrReplayViewer(ik, trajectory, port=args.port, results=results)
    print(f"Loaded {trajectory.frame_count} frames at {trajectory.fps:g} Hz")
    try:
        while True:
            if viewer.playing.value:
                started = time.monotonic()
                viewer.advance()
                period = 1.0 / (trajectory.fps * float(viewer.speed.value))
                time.sleep(max(0.0, period - (time.monotonic() - started)))
            else:
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()


def gmr_mujoco() -> None:
    import mujoco.viewer

    from igris_pyroki import GmrTrajectory, GmrUpperBodyReplay, UpperBodyIK
    from igris_pyroki.sim import FixedPelvisGmrSimulator

    parser = argparse.ArgumentParser(description="Track GMR and upper-body IK in fixed-pelvis MuJoCo")
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    args = parser.parse_args()
    trajectory = GmrTrajectory.load_pickle(args.trajectory)
    ik = UpperBodyIK()
    ik.warmup(ik.default_configuration())
    print(f"Precomputing {trajectory.frame_count} IK frames...")

    def progress(done: int, total: int) -> None:
        if done == total or done % 100 == 0:
            print(f"  {done}/{total}")

    results = GmrUpperBodyReplay(ik, trajectory).solve_all(progress)
    simulation = FixedPelvisGmrSimulator(ik, trajectory, results=results)
    with mujoco.viewer.launch_passive(simulation.model, simulation.data) as viewer:
        frame = 0
        while viewer.is_running():
            started = time.monotonic()
            result = simulation.track_frame(frame)
            if not result.success:
                print(f"frame={frame} IK_BLOCKED reasons={','.join(result.reasons)}")
            viewer.sync()
            time.sleep(max(0.0, 1.0 / trajectory.fps - (time.monotonic() - started)))
            frame = (frame + 1) % trajectory.frame_count
            if frame == 0:
                simulation.replay.reset()


def gmr_video() -> None:
    from pathlib import Path

    from igris_pyroki import GmrTrajectory
    from igris_pyroki.sim.video import record_gmr_mujoco_video

    parser = argparse.ArgumentParser(description="Render fixed-pelvis GMR upper-body IK to MP4")
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    trajectory = GmrTrajectory.load_pickle(args.trajectory)

    def progress(done: int, total: int) -> None:
        if done == total or done % 100 == 0:
            phase = "IK" if done <= trajectory.frame_count else "render"
            print(f"{phase}: {done}/{total}", flush=True)

    output = record_gmr_mujoco_video(
        trajectory,
        args.output,
        progress=progress,
        width=args.width,
        height=args.height,
    )
    print(output)


def gmr_comparison_video() -> None:
    from pathlib import Path

    from igris_pyroki import GmrTrajectory
    from igris_pyroki.sim.video import record_gmr_foot_locked_comparison_video

    parser = argparse.ArgumentParser(
        description="Render foot-locked MuJoCo SIM and upper-body IK comparison to MP4"
    )
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    trajectory = GmrTrajectory.load_pickle(args.trajectory)

    def progress(done: int, total: int) -> None:
        if done == total or done % 100 == 0:
            phase = "IK" if done <= trajectory.frame_count else "render"
            print(f"{phase}: {done}/{total}", flush=True)

    output = record_gmr_foot_locked_comparison_video(
        trajectory,
        args.output,
        progress=progress,
        width=args.width,
        height=args.height,
    )
    print(output)


def gmr_reference_video() -> None:
    from pathlib import Path

    from igris_pyroki import GmrTrajectory
    from igris_pyroki.sim.video import record_gmr_reference_vs_ik_video

    parser = argparse.ArgumentParser(
        description="Render raw GMR reference and reconstructed three-pose IK using FK only"
    )
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    trajectory = GmrTrajectory.load_pickle(args.trajectory)

    def progress(done: int, total: int) -> None:
        if done == total or done % 100 == 0:
            phase = "IK" if done <= trajectory.frame_count else "render"
            print(f"{phase}: {done}/{total}", flush=True)

    output = record_gmr_reference_vs_ik_video(
        trajectory,
        args.output,
        progress=progress,
        width=args.width,
        height=args.height,
    )
    print(output)
