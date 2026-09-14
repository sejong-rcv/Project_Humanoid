"""Supported live-grasp, VR, and real-robot command-line entry points."""

from __future__ import annotations

import argparse
import math
import time


def box_skills_viser() -> None:
    """Inspect skills offline or alongside read-only SDK telemetry; no commands."""
    parser = argparse.ArgumentParser(description="Box-skill Viser preview + optional read-only robot (no commands)")
    parser.add_argument("--q-json", help="31-value array or palm snapshot JSON with q_sdk")
    parser.add_argument("--robot-source", choices=("offline", "sdk"), default="offline")
    parser.add_argument("--domain-id", type=int, default=0)
    parser.add_argument("--namespace", default="igris_c_IG17")
    parser.add_argument("--lowcmd-topic", default="rt/lowcmd", help="passive subscription only")
    parser.add_argument("--lowstate-topic", default="rt/lowstate")
    parser.add_argument("--imu-mount-rpy-deg", type=float, nargs=3, default=(0, 90, 0))
    parser.add_argument("--lowstate-timeout-s", type=float, default=0.25)
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in args.imu_mount_rpy_deg):
        parser.error("--imu-mount-rpy-deg must be finite")
    if not math.isfinite(args.lowstate_timeout_s) or args.lowstate_timeout_s <= 0:
        parser.error("--lowstate-timeout-s must be finite and positive")

    import json
    from pathlib import Path
    from igris_pyroki import BimanualIK, RobotConfiguration
    from igris_pyroki.gui.box_skills import BoxSkillsViewer

    ik = BimanualIK()
    configuration = ik.default_configuration()
    return_configuration = configuration
    orientation = (1, 0, 0, 0)
    if args.q_json:
        payload = json.loads(Path(args.q_json).read_text())
        if isinstance(payload, dict):
            configuration = RobotConfiguration(payload["q_sdk"])
            return_configuration = RobotConfiguration(payload.get("return_q_sdk", payload["q_sdk"]))
            orientation = payload.get("imu_wxyz") or orientation
            if "collision_spheres" in payload:
                ik.replace_collision_spheres(payload["collision_spheres"])
        else:
            configuration = return_configuration = RobotConfiguration(payload)
    print("Warming up box-skill IK (planning only; no commands)...", flush=True)
    ik.warmup(configuration)
    monitor = viewer = None
    try:
        if args.robot_source == "sdk":
            from igris_pyroki.robot.sdk_transport import IgrisSdkTransport
            from igris_pyroki.robot.state_monitor import ReadOnlyRobotStateMonitor
            from igris_pyroki._rigid import quaternion_multiply
            roll, pitch, yaw = (math.radians(v) / 2 for v in args.imu_mount_rpy_deg)
            mount = quaternion_multiply(
                quaternion_multiply([math.cos(yaw), 0, 0, math.sin(yaw)],
                                    [math.cos(pitch), 0, math.sin(pitch), 0]),
                [math.cos(roll), math.sin(roll), 0, 0],
            )
            monitor = ReadOnlyRobotStateMonitor(IgrisSdkTransport(
                args.domain_id, args.namespace, lowcmd_topic=args.lowcmd_topic,
                lowstate_topic=args.lowstate_topic, imu_mount_wxyz=mount,
            ))
            monitor.start()
        viewer = BoxSkillsViewer(ik, configuration, return_configuration=return_configuration,
                                 pelvis_wxyz=orientation, port=args.port, monitor=monitor,
                                 lowstate_timeout_s=args.lowstate_timeout_s)
        source = "SDK read-only LowState/IMU" if monitor is not None else "offline / no DDS"
        print(f"Box skills: {viewer.url} | {source} | no LowCmd publisher / no MuJoCo", flush=True)
        if not args.q_json:
            print("Default preview posture. Capture measured posture or import a prepared palm snapshot before planning.", flush=True)
        if not args.no_browser:
            import webbrowser
            webbrowser.open(viewer.url)
        while True:
            viewer.update_once()
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if viewer is not None:
                viewer.close()
        finally:
            if monitor is not None:
                monitor.close()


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
    from igris_pyroki import (
        GraspApproachController,
        LiveGraspTeleopSession,
        PalmContactConfig,
        PalmContactModel,
        rcv_friction_clamp_frames,
        VirtualObjectFusion,
        WaistAssistedBimanualIK,
    )
    from igris_pyroki.gui import LiveGraspTeleopViewer

    ik = WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    print("Warming up live grasp-lock IK...", flush=True)
    ik.warmup(q0)

    dimensions = tuple(args.box_dimensions_m)
    clamp_frames = rcv_friction_clamp_frames(
        ik.robot,
        ik.to_pyroki(q0),
    )
    contact = PalmContactModel(
        PalmContactConfig.for_igris_rcv_box(
            dimensions,
            wrist_palms=clamp_frames.poses,
        )
    )
    session = LiveGraspTeleopSession(
        ik,
        contact,
        GraspApproachController(contact),
        VirtualObjectFusion(advisory_closure=True),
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


def real_palm_align_viser() -> None:
    """Run the read-only ground/facing/approach/rotation palm preview."""

    _real_palm_viser("alignment", default_port=8091)


def real_collision_editor_viser() -> None:
    """Run the collision-envelope editor on its own read-only Viser page."""

    _real_palm_viser("collision_editor", default_port=8092)


def _real_palm_viser(view_mode: str, *, default_port: int) -> None:
    description = (
        "read-only IGRIS-C collision-envelope editor using measured LowState."
        if view_mode == "collision_editor"
        else (
            "read-only IGRIS-C LowState/IMU wrist-only IK preview with hand-root "
            "left -Y/right +Y along the ground normal and +X/+Z parallel "
            "to the ground, followed by inward-facing RCV palms."
            " Includes slider-controlled symmetric approach and mirrored-Y "
            "parallel palm rotation."
        )
    )

    parser = argparse.ArgumentParser(
        description=description,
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
    )
    parser.add_argument("--port", type=int, default=default_port, help="Viser HTTP port")
    parser.add_argument("--approach-backend", choices=("cpu", "hybrid"), default="cpu")
    parser.add_argument("--detour-candidates", type=int, default=16,
                        help="hybrid GPU candidates within the existing 1–8 cm range (2–64)")
    parser.add_argument(
        "--minimum-palm-gap-m",
        type=float,
        default=0.10,
        help="palm-center gap requested by the 100%% approach slider position",
    )
    parser.add_argument(
        "--collision-model",
        help="optional collision-envelope JSON loaded before IK warmup",
    )
    parser.add_argument(
        "--collision-output",
        default="igris_collision_spheres.json",
        help="JSON path used by the Viser Collision Editor Save button",
    )
    parser.add_argument(
        "--approach-precompute-lookahead-percent",
        "--approach-precompute-max-percent",
        dest="approach_precompute_lookahead_percent",
        type=float,
        default=20.0,
        help="forward lookahead window; the full approach remains 0..100%%",
    )
    parser.add_argument(
        "--approach-planning-deadline-s",
        type=float,
        default=2.0,
        help="soft wall-clock deadline for background trajectory expansion",
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not all(math.isfinite(value) for value in args.imu_mount_rpy_deg):
        parser.error("--imu-mount-rpy-deg values must be finite")
    if (
        not math.isfinite(args.minimum_palm_gap_m)
        or args.minimum_palm_gap_m < 0.0
    ):
        parser.error("--minimum-palm-gap-m must be finite and non-negative")
    if (
        not math.isfinite(args.approach_precompute_lookahead_percent)
        or not 0.0 < args.approach_precompute_lookahead_percent <= 100.0
    ):
        parser.error(
            "--approach-precompute-lookahead-percent must be within (0, 100]"
        )
    if (
        not math.isfinite(args.approach_planning_deadline_s)
        or args.approach_planning_deadline_s <= 0.0
    ):
        parser.error(
            "--approach-planning-deadline-s must be finite and positive"
        )

    if not 2 <= args.detour_candidates <= 64:
        parser.error("--detour-candidates must be within [2, 64]")
    # Keep every GUI/CPU worker array on CPU; hybrid explicitly selects GPU.
    if args.approach_backend == "hybrid":
        import jax
        try:
            gpu = jax.devices("gpu")[0]
        except RuntimeError as exc:
            parser.error(f"hybrid requires a CUDA JAX environment: {exc}")
        jax.config.update("jax_default_device", jax.devices("cpu")[0])
        print(f"Hybrid planner: CPU direct, {gpu} detours, {args.detour_candidates} candidates", flush=True)
    # Parse --help before importing JAX/PyRoki, Viser, or the native SDK.
    from igris_pyroki.gui import RealPalmAlignmentViewer
    from igris_pyroki.collision_editor import CollisionEnvelope
    from igris_pyroki.robot.sdk_transport import IgrisSdkTransport
    from igris_pyroki.robot.state_monitor import ReadOnlyRobotStateMonitor
    from igris_pyroki.solver import BimanualIK
    from igris_pyroki.wrist_orientation import (
        WristAxisAlignmentIK,
        WristOrientationIK,
    )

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

    ground_ik = WristAxisAlignmentIK()
    facing_ik = WristOrientationIK()
    approach_ik = BimanualIK()
    collision_envelope = None
    if args.collision_model:
        try:
            collision_envelope = CollisionEnvelope.load_json(args.collision_model)
            approach_ik.replace_collision_spheres(collision_envelope.to_pyroki())
        except ValueError as exc:
            parser.error(str(exc))
        print(
            f"Collision model: {args.collision_model} "
            f"({len(collision_envelope.sphere_ids())} spheres)",
            flush=True,
        )
    q0 = ground_ik.default_configuration()
    if view_mode == "alignment":
        print(
            "Warming up wrist orientation and full-arm approach/rotation IK...",
            flush=True,
        )
        ground_ik.warmup(q0)
        facing_ik.warmup(q0)
        approach_ik.warmup(q0)
    transport = IgrisSdkTransport(
        args.domain_id,
        args.namespace,
        lowcmd_topic=args.lowcmd_topic,
        lowstate_topic=args.lowstate_topic,
        imu_mount_wxyz=imu_mount_wxyz,
    )
    monitor = ReadOnlyRobotStateMonitor(transport)
    viewer = None
    try:
        monitor.start()
        viewer = RealPalmAlignmentViewer(
            ground_ik,
            facing_ik,
            approach_ik,
            monitor,
            port=args.port,
            minimum_palm_gap_m=args.minimum_palm_gap_m,
            collision_output_path=args.collision_output,
            collision_envelope=collision_envelope,
            enable_background_planning=view_mode == "alignment",
            approach_precompute_lookahead_ratio=(
                args.approach_precompute_lookahead_percent / 100.0
            ),
            approach_planning_deadline_s=args.approach_planning_deadline_s,
            approach_backend=args.approach_backend,
            detour_candidate_count=args.detour_candidates,
            view_mode=view_mode,
        )
        print(f"Viser: {viewer.url}", flush=True)
        print(
            f"Mode: read-only {view_mode} — passive LowCmd/LowState "
            "subscribers; no LowCmd publisher.",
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
        if viewer is not None:
            viewer.close()
        else:
            monitor.close()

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
    parser.add_argument("--saved-alignment-dir", default=None,
        help="Use the frozen 2026-09-10 alignment experiment: 25%%, 5 s move + 2 s hold")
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
    saved_capture = saved_result = None
    if args.saved_alignment_dir:
        import json
        from igris_pyroki.collision_editor import CollisionEnvelope
        folder = Path(args.saved_alignment_dir).expanduser().resolve()
        saved_capture = json.loads((folder / "live_capture_1788981091.json").read_text())
        saved_result = json.loads((folder / "live_alignment_1788981091.json").read_text())
        if (saved_capture.get("capture_process_exit_code") != 0
                or saved_result.get("success") is not True
                or saved_result.get("source") != "live_capture_1788981091.json"):
            raise ValueError("saved alignment source is not a successful capture/solve")
        ik.replace_collision_spheres(CollisionEnvelope.load_json(folder / "baseline.json").to_pyroki())
        ik.replace_collision_primitives(json.loads((folder / "minimal_primitives_v2.json").read_text())["links"])
    if saved_capture is None:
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
    if saved_capture is not None:
        from igris_pyroki.robot.saved_alignment import SavedAlignmentPlanner
        planner = SavedAlignmentPlanner(ik, saved_capture["command_q"], saved_result["q_sdk"],
            saved_capture["imu_wxyz"], session.latest_lowstate)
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
        if saved_capture is not None:
            viewer.server.gui.add_markdown(
                "## Saved alignment: 25% / 5 s + 2 s hold\n"
                "Plan rechecks captured start, measured joints, gravity and collision. "
                "No automatic Execute or return. FK residuals are zero by construction, not IK accuracy. "
                "After the 2 s observation, ACTIVE continues holding; this is not release or E-stop.")
            viewer.duration_s.value = 7.0
            viewer.velocity_stage.value = "0.20"
            for control in (viewer.profile, viewer.translation_amplitude_mm,
                    viewer.orientation_amplitude_deg, viewer.duration_s, viewer.cycles,
                    viewer.velocity_stage):
                control.visible = False
            viewer._invalidate_motion_settings()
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
