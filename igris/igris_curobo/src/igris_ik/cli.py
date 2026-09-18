"""Command-line entry points for trusted GMR replay."""

from __future__ import annotations

import argparse
import math
import time


def vr_realtime_benchmark() -> None:
    from dataclasses import asdict
    import json
    from pathlib import Path

    from igris_ik import GmrTrajectory
    from igris_ik.realtime import BenchmarkConfig, run_gmr_realtime_benchmark

    parser = argparse.ArgumentParser(
        description="Replay GMR as a latest-only realtime VR tracker IK benchmark"
    )
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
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

        from igris_ik import IKConfig, UpperBodyIK
        from igris_ik.gui import RealtimeBenchmarkViewer

        solver = UpperBodyIK(IKConfig())
        viewer = RealtimeBenchmarkViewer(
            solver,
            trajectory,
            port=args.port,
            deadline_ms=config.ik_deadline_ms,
        )
        print(f"Viser: {viewer.url}", flush=True)
        webbrowser.open(viewer.url)
    print(
        f"Realtime benchmark: {config.tracker_hz:g} Hz, "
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
    from igris_ik import GmrTrajectory, GmrUpperBodyReplay, UpperBodyIK
    from igris_ik.gui import GmrReplayViewer

    parser = argparse.ArgumentParser(description="Replay GMR reference and upper-body IK in Viser")
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    trajectory = GmrTrajectory.load_pickle(args.trajectory)
    ik = UpperBodyIK()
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

    from igris_ik import GmrTrajectory, GmrUpperBodyReplay, UpperBodyIK
    from igris_ik.sim import FixedPelvisGmrSimulator

    parser = argparse.ArgumentParser(description="Track GMR and upper-body IK in fixed-pelvis MuJoCo")
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    args = parser.parse_args()
    trajectory = GmrTrajectory.load_pickle(args.trajectory)
    ik = UpperBodyIK()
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

    from igris_ik import GmrTrajectory
    from igris_ik.sim.video import record_gmr_mujoco_video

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

    from igris_ik import GmrTrajectory
    from igris_ik.sim.video import record_gmr_foot_locked_comparison_video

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

    from igris_ik import GmrTrajectory
    from igris_ik.sim.video import record_gmr_reference_vs_ik_video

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


def vr_zmq_track() -> None:
    from pathlib import Path

    from igris_ik import IKConfig, Pose
    from igris_ik.realtime.zmq_track import ZmqTrackConfig, run_zmq_tracking

    parser = argparse.ArgumentParser(
        description="Follow a Quest HMD ZMQ pose stream with the upper-body IK"
    )
    parser.add_argument("endpoint", help="HMD PUB endpoint, e.g. tcp://192.168.0.10:5557")
    parser.add_argument(
        "--tcp-offset",
        type=float,
        nargs=7,
        metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
        help="fixed controller TCP -> URDF end-effector transform, applied as T_tcp * offset",
    )
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--neck-mode", choices=("fixed", "ik"), default="fixed")
    parser.add_argument(
        "--keypoint",
        choices=("head", "torso"),
        default="torso",
        help="which link the third keypoint (HMD) drives; 'torso' needs --neck-mode fixed",
    )
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--viser", action="store_true", help="show the IK ghost and targets")
    parser.add_argument("--port", type=int, default=8081, help="Viser server port")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.keypoint == "torso" and args.neck_mode == "ik":
        parser.error("--keypoint torso needs --neck-mode fixed: a solved neck separates head from torso")
    offset = (
        None
        if args.tcp_offset is None
        else Pose(args.tcp_offset[:3], args.tcp_offset[3:])
    )
    run_zmq_tracking(
        ZmqTrackConfig(
            endpoint=args.endpoint,
            tcp_offset=offset,
            control_hz=args.control_hz,
            ik_config=IKConfig(
                control_dt_s=1.0 / args.control_hz,
                neck_mode=args.neck_mode,
                third_keypoint=args.keypoint,
            ),
            duration_s=args.duration_s,
            viser=args.viser,
            port=args.port,
            json_output=args.json_output,
        )
    )


def vr_zmq_fake_publisher() -> None:
    from igris_ik import GmrTrajectory
    from igris_ik.realtime.zmq_fake_publisher import DEFAULT_ENDPOINT, publish_gmr_stream

    parser = argparse.ArgumentParser(
        description="Publish a GMR recording in the HMD's ZMQ pose schema"
    )
    parser.add_argument("trajectory", help="trusted GMR .pkl path")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--include-hmd", action="store_true", help="publish the head FK too")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--frames", type=int, help="publish only the first N frames")
    args = parser.parse_args()
    trajectory = GmrTrajectory.load_pickle(args.trajectory)
    print(f"Publishing {args.endpoint} at {args.hz:g} Hz (Ctrl-C to stop)", flush=True)
    published = publish_gmr_stream(
        trajectory,
        endpoint=args.endpoint,
        hz=args.hz,
        include_hmd=args.include_hmd,
        loop=args.loop,
        frames=args.frames,
    )
    print(f"published {published} messages")


def vr_test_trajectory() -> None:
    from pathlib import Path

    from igris_ik.realtime.zmq_test_trajectory import (
        DEFAULT_ENDPOINT,
        STATE_ENDPOINT,
        SEQUENCES,
        WAIST_YAW_RIGHT_DEG,
        publish_test_trajectory,
    )

    parser = argparse.ArgumentParser(
        description="Publish a scripted 관절공간 테스트 궤적 in the HMD's ZMQ pose schema",
        epilog=(
            "측정 자세 q0 에서 (fwd): 양팔 앞으로 나란히 → 허리 오른쪽 60° → 팔 내림 → 다시 나란히 → 복귀."
            " (box): 허리 오른쪽 50° → 팔 뻗어 박스 파지 → 왼쪽 −30° 까지 운반 → 허리 높이에 내려놓기 → 복귀."
            " 각 구간은 smoothstep 3 s 이동 + 2 s 홀드(총 ≈25 s).\n"
            "헤드셋 대신 이걸 켜고 `igris-vr-teleop-sim --address 127.0.0.1 --port 5557 --waist` 로 받는다."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="PUB bind")
    parser.add_argument(
        "--state-endpoint", default=STATE_ENDPOINT, help="q0 를 읽을 로봇 상태 PUB (3 s 대기)"
    )
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--transition-s", type=float, default=3.0)
    parser.add_argument("--hold-s", type=float, default=2.0)
    parser.add_argument(
        "--waist-yaw-deg",
        type=float,
        default=WAIST_YAW_RIGHT_DEG,
        help="K2 허리 회전, 양수 = 로봇 오른쪽",
    )
    parser.add_argument(
        "--start-file",
        type=Path,
        help="이 파일이 생길 때까지 측정 자세를 홀드하며 기다린다(없으면 1 s 뒤 바로 시작)",
    )
    parser.add_argument("--tail-s", type=float, default=3.0, help="마지막 프레임 유지 시간")
    parser.add_argument("--sequence", choices=sorted(SEQUENCES), default="fwd")
    args = parser.parse_args()
    print(f"Publishing {args.endpoint} at {args.hz:g} Hz (Ctrl-C to stop)", flush=True)
    published = publish_test_trajectory(
        endpoint=args.endpoint,
        state_endpoint=args.state_endpoint,
        hz=args.hz,
        transition_s=args.transition_s,
        hold_s=args.hold_s,
        waist_yaw_deg=args.waist_yaw_deg,
        start_file=args.start_file,
        tail_s=args.tail_s,
        sequence_name=args.sequence,
    )
    print(f"published {published} frames")


def fake_robot() -> None:
    from igris_ik.realtime.robot_io import COMMAND_BIND, STATE_BIND, FakeRobot

    parser = argparse.ArgumentParser(
        description="Serve the robot state/command ZMQ contract from a first-order lag model"
    )
    parser.add_argument("--state-bind", default=STATE_BIND, help="state PUB bind")
    parser.add_argument("--cmd-bind", default=COMMAND_BIND, help="command SUB bind")
    parser.add_argument("--hz", type=float, default=100.0)
    parser.add_argument("--tau-s", type=float, default=0.08, help="first-order lag constant")
    args = parser.parse_args()
    robot = FakeRobot(
        state_bind=args.state_bind,
        cmd_bind=args.cmd_bind,
        hz=args.hz,
        tau_s=args.tau_s,
    )
    robot.start()
    print(
        f"FakeRobot: state {args.state_bind} at {args.hz:g} Hz, "
        f"commands {args.cmd_bind} (Ctrl-C to stop)",
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        robot.stop()


def robot_monitor() -> None:
    from pathlib import Path

    from igris_ik import IKConfig, UpperBodyIK
    from igris_ik.gui import RobotMonitor
    from igris_ik.realtime.robot_control import ControlConfig

    parser = argparse.ArgumentParser(
        description="Overlay the measured robot pose with the IK ghost and command both arms"
    )
    parser.add_argument("--state", required=True, help="robot state PUB endpoint")
    parser.add_argument("--cmd", required=True, help="robot command SUB endpoint")
    parser.add_argument("--port", type=int, default=8083, help="Viser server port")
    parser.add_argument("--neck-mode", choices=("fixed", "ik"), default="fixed")
    parser.add_argument(
        "--keypoint",
        choices=("head", "torso"),
        default="torso",
        help="which link the third gizmo drives; 'torso' needs --neck-mode fixed",
    )
    parser.add_argument("--slew", type=float, default=1.0, help="arm slew limit, rad/s")
    parser.add_argument(
        "--command-waist",
        action="store_true",
        help="also command the three waist axes from the IK solution (default: hold them)",
    )
    parser.add_argument(
        "--no-gravity-align",
        action="store_true",
        help="read the gizmos in the pelvis frame instead of the gravity-aligned one"
        " (the pre-IMU behaviour)",
    )
    parser.add_argument("--log-dir", type=Path, default=Path("~/igris_monitor_logs"))
    args = parser.parse_args()
    if args.keypoint == "torso" and args.neck_mode == "ik":
        parser.error("--keypoint torso needs --neck-mode fixed: a solved neck separates head from torso")
    ik = UpperBodyIK(IKConfig(neck_mode=args.neck_mode, third_keypoint=args.keypoint))
    ik.warmup(ik.default_configuration())
    monitor = RobotMonitor(
        ik,
        args.state,
        args.cmd,
        port=args.port,
        control=ControlConfig(slew_rad_s=args.slew, command_waist=args.command_waist),
        log_dir=args.log_dir,
        gravity_align=not args.no_gravity_align,
    )
    print(f"Viser: {monitor.url}", flush=True)
    try:
        # inside the try: a Ctrl-C during the startup state wait must still reach close(),
        # or the non-daemon render worker keeps the process alive
        monitor.start()
        print(f"state {args.state} | commands {args.cmd} (Ctrl-C to stop)", flush=True)
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        # deliberately no disarm: the bridge keeps republishing the last command (spec 3)
        monitor.close()


def vr_teleop() -> None:
    from igris_ik.realtime.vr_teleop import run_vr_teleop

    parser = argparse.ArgumentParser(description="Torso-frame arm IK + independent HMD waist yaw in WALK_LOW")
    parser.add_argument("--ik-backend", choices=("hlik", "curobo"), default="hlik",
                        help="arm solver (default: learned HL-IK, torso root, 30 Hz)")
    parser.add_argument("--hlik-checkpoint", help="HL-IK checkpoint (default: full/seed_42/best.pt)")
    parser.add_argument("--sim", action="store_true",
                        help="SIMULATION ONLY: stiff arm gains; legs remain with WALK_LOW; use sim bridge endpoints")
    parser.add_argument("--mujoco", action="store_true", help="show measured joints and targets in MuJoCo")
    parser.add_argument("--address", required=True, help="VR pose publisher host IP; use 127.0.0.1 for local Vuer")
    parser.add_argument("--port", type=int, default=5557)
    parser.add_argument("--state", required=True, help="native SDK bridge state endpoint")
    parser.add_argument("--cmd", required=True, help="native SDK bridge command endpoint")
    parser.add_argument("--viser-port", type=int, default=8083)
    parser.add_argument("--vr-feedback", default="tcp://127.0.0.1:5558", help="read-only Vuer feedback PUB endpoint")
    parser.add_argument("--vr-guide", help="exported native simulator contact guide JSON (requires --sim)")
    parser.add_argument("--slew", type=float, default=.5, help="arm joint speed limit, rad/s")
    parser.add_argument("--delta-scale", type=float, choices=(1.0,), default=1.0, help="fixed 1:1 controller displacement")
    parser.add_argument("--gain-scale", type=float, default=1., help="multiplier of masterarm soft gains")
    parser.add_argument("--orientation-weight", type=float, default=None,
                        help="hand orientation axes weight (default: 0.5 for off, 0.3 for body tracking)")
    parser.add_argument("--orientation-gate-deg", type=float, default=20.)
    parser.add_argument("--arm-tracking", choices=("off", "elbow", "arm"), default="off",
                        help="off: controller only; elbow: body elbow assist; arm: limb-direction hand targets")
    parser.add_argument("--hold-waist", action="store_true", help="hold clutched waist yaw; roll/pitch targets remain zero")
    parser.add_argument("--separate-waist", action="store_true", help="legacy flag: torso arm IK and separate yaw are now always enabled")
    parser.add_argument("--elbow-weight", type=float, default=.5, help="optional elbow position cost weight")
    parser.add_argument("--preserve-relative", action=argparse.BooleanOptionalAction, default=False,
                        help="pair reach correction, 1:1 relative travel and 2cm relative IK gate (default: off)")
    parser.add_argument("--log-dir", default="~/igris_monitor_logs")
    args = parser.parse_args()
    run_vr_teleop(args.address, args.port, state_endpoint=args.state, cmd_endpoint=args.cmd,
                  viser_port=args.viser_port, slew_rad_s=args.slew, delta_scale=args.delta_scale,
                  gain_scale=args.gain_scale, orientation_weight=args.orientation_weight,
                  orientation_gate_deg=args.orientation_gate_deg, preserve_relative=args.preserve_relative,
                  arm_tracking=args.arm_tracking, elbow_weight=args.elbow_weight,
                  simulation=args.sim, mujoco_view=args.mujoco, hold_waist=args.hold_waist,
                  separate_waist=args.separate_waist, log_dir=args.log_dir,
                  feedback_endpoint=args.vr_feedback, feedback_guide=args.vr_guide,
                  ik_backend=args.ik_backend, hlik_checkpoint=args.hlik_checkpoint)


def vr_teleop_sim() -> None:
    from igris_ik.realtime.vr_teleop_sim import run_vr_teleop_sim

    parser = argparse.ArgumentParser(
        description="Follow a VR ZMQ pose stream with the IGRIS-C in sim_local (sim only)",
        epilog=(
            "전제: sim 스택(up.sh → start_sim.sh → SKIP_LOW=1 bringup.sh 로 기립)과 "
            "DDS↔ZMQ 브리지가 떠 있을 것. 브리지가 없으면 한 번 띄워 본다.\n"
            "안전: 이 명령은 컨트롤러 모드를 자동으로 'mode lowwalk' 로 바꾸므로 sim 전용이다. "
            "실기에서는 igris-robot-monitor 를 쓰고 모드는 조작자가 준다.\n"
            "종료(Ctrl-C)하면 홀드로 내려놓고 나온다. 완전 복귀는 sim_local/ctl.sh mode home."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--address", required=True, help="VR 퍼블리셔 IP, 예: 192.168.99.29")
    parser.add_argument("--port", required=True, type=int, help="VR 퍼블리셔 PUB 포트, 예: 5557")
    parser.add_argument(
        "--mujoco",
        action="store_true",
        help="호스트 MuJoCo 창에 측정 로봇 + EE/타깃 프레임 표시",
    )
    parser.add_argument(
        "--waist",
        action="store_true",
        help="허리 yaw 를 IK 밖에서 몸통 회전 신호로 명령한다 — 손은 항상 몸 프레임(기본은 잠금)",
    )
    parser.add_argument(
        "--calibrate-countdown-s",
        type=float,
        default=5.0,
        help="재-Arm 뒤 이 시간 뒤의 첫 프레임에서 조작자 자세를 로봇 자세에 맞춰 캘리브레이션한다"
        " (0 = 즉시)",
    )
    parser.add_argument(
        "--delta-scale",
        type=float,
        default=1.0,
        help="조작자 손 이동 델타에 곱하는 배율. 1.0 = 1:1(스펙 기본), 로봇 팔 0.485 m 대 사람 팔"
        " 비율은 ≈0.75",
    )
    args = parser.parse_args()
    run_vr_teleop_sim(
        args.address,
        args.port,
        mujoco_view=args.mujoco,
        waist=args.waist,
        calibrate_countdown_s=args.calibrate_countdown_s,
        delta_scale=args.delta_scale,
    )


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

    # Parse --help before importing NumPy, cuRobo/torch, or Viser. This command never
    # constructs a robot transport or command publisher.
    from igris_ik.assets import load_visual_urdf
    from igris_ik.grasp_approach import GraspApproachController
    from igris_ik.gui import LiveGraspTeleopViewer
    from igris_ik.live_grasp import LiveGraspTeleopSession
    from igris_ik.palm_contact import (
        PalmContactConfig,
        PalmContactModel,
        rcv_friction_clamp_frames,
    )
    from igris_ik.vr_object_fusion import VirtualObjectFusion
    from igris_ik.waist_assist import WaistAssistedBimanualIK

    ik = WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    print("Warming up live grasp-lock IK...", flush=True)
    ik.warmup(q0)

    dimensions = tuple(args.box_dimensions_m)
    clamp_frames = rcv_friction_clamp_frames(load_visual_urdf(), q0)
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

    # Keep trusted pickle, cuRobo/torch, and pyzmq imports after --help parsing.
    from uuid import uuid4

    from igris_ik import GmrTrajectory
    from igris_ik.hand_ik import BimanualIK
    from igris_ik.realtime.fixed_waist import FixedWaistUpperBodyAdapter
    from igris_ik.realtime.virtual_bridge import (
        GmrVirtualTrackerSource,
        run_virtual_tracker_bridge,
    )
    from igris_ik.realtime.zmq_transport import ZmqTrackerPublisher

    trajectory = GmrTrajectory.load_pickle(args.trajectory)
    adapter = FixedWaistUpperBodyAdapter(BimanualIK())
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

    # cheap: numpy plus igris_ik.ik, no zmq/torch/cuRobo (see the lazy imports below)
    from igris_ik.realtime.vr_teleop_sim import STATE_ENDPOINT

    parser = argparse.ArgumentParser(
        description=(
            "Read-only IGRIS-C VIVE neutral calibration and fixed-waist arm "
            "preview. This process never constructs or publishes a robot command."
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
        "--robot-source",
        choices=("nominal", "bridge"),
        default="nominal",
        help="nominal = synthetic home pose; bridge = the robot state stream",
    )
    parser.add_argument(
        "--state",
        default=STATE_ENDPOINT,
        help="robot state PUB endpoint read by --robot-source bridge",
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

    # Keep Viser, pyzmq, and cuRobo/torch after validation.
    from pathlib import Path
    import threading
    from uuid import uuid4

    from igris_ik.gui import VRNeutralViewer
    from igris_ik.hand_ik import BimanualIK
    from igris_ik.realtime.fixed_waist import FixedWaistUpperBodyAdapter
    from igris_ik.realtime.home import LowStateSnapshot, SDK_GUI_HOME_Q
    from igris_ik.realtime.neutral import MountConfiguration
    from igris_ik.realtime.teleop import (
        ReadOnlyVRTeleopSession,
        VRTeleopConfig,
    )
    from igris_ik.realtime.teleop_log import VRTeleopRecorder
    from igris_ik.realtime.zmq_transport import ZmqTrackerReceiver

    mounts = (
        MountConfiguration.identity(
            chest_serial="virtual-chest",
            left_serial="virtual-left",
            right_serial="virtual-right",
        )
        if args.mount_config == "identity"
        else MountConfiguration.load_json(args.mount_config)
    )
    solver = BimanualIK()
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
    subscriber = None
    pump = None
    stop = threading.Event()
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
            from igris_ik.realtime.robot_io import RobotStateSubscriber

            subscriber = RobotStateSubscriber(args.state)

            def _feed_lowstate() -> None:
                while not stop.is_set():
                    state = subscriber.receive()
                    if state is not None:
                        session.on_lowstate(
                            LowStateSnapshot(state.q, time.monotonic())
                        )

            pump = threading.Thread(
                target=_feed_lowstate, name="vr-neutral-lowstate", daemon=True
            )
            pump.start()
            print(
                f"Robot source: bridge LowState monitor only ({args.state}); "
                "no command is ever published.",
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
        stop.set()
        receiver.close()
        if pump is not None:
            pump.join(timeout=1.0)
        if subscriber is not None:
            subscriber.close()
        if viewer is not None:
            viewer.close()
        else:
            session.close()


def real_palm_align_viser() -> None:
    """Run the read-only ground/facing/approach/rotation palm preview."""

    # cheap: numpy plus igris_ik.ik, no zmq/torch/cuRobo (see the lazy imports below)
    from igris_ik.realtime.vr_teleop_sim import STATE_ENDPOINT

    parser = argparse.ArgumentParser(
        description=(
            "read-only IGRIS-C LowState/IMU wrist-only IK preview with hand-root "
            "left -Y/right +Y along the ground normal and +X/+Z parallel "
            "to the ground, followed by inward-facing RCV palms."
            " Includes slider-controlled symmetric approach and mirrored-Y "
            "parallel palm rotation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--state",
        default=STATE_ENDPOINT,
        help="robot state PUB endpoint (the bridge's JSON-over-ZMQ stream)",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--minimum-palm-gap-m",
        type=float,
        default=0.10,
        help="palm-center gap requested by the 100%% approach slider position",
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if (
        not math.isfinite(args.minimum_palm_gap_m)
        or args.minimum_palm_gap_m < 0.0
    ):
        parser.error("--minimum-palm-gap-m must be finite and non-negative")

    # Parse --help before importing cuRobo/torch, Viser, or pyzmq.
    from igris_ik.gui import RealPalmAlignmentViewer
    from igris_ik.hand_ik import BimanualIK, WristAxisAlignmentIK, WristOrientationIK
    from igris_ik.realtime.robot_io import RobotStateSubscriber

    ground_ik = WristAxisAlignmentIK()
    facing_ik = WristOrientationIK()
    approach_ik = BimanualIK()
    q0 = ground_ik.default_configuration()
    print(
        "Warming up wrist orientation and full-arm approach/rotation IK...",
        flush=True,
    )
    ground_ik.warmup(q0)
    facing_ik.warmup(q0)
    approach_ik.warmup(q0)
    state_source = RobotStateSubscriber(args.state)
    viewer = None
    try:
        viewer = RealPalmAlignmentViewer(
            ground_ik,
            facing_ik,
            approach_ik,
            state_source,
            port=args.port,
            minimum_palm_gap_m=args.minimum_palm_gap_m,
        )
        print(f"Viser: {viewer.url}", flush=True)
        print(
            f"Mode: read-only — state subscriber only ({args.state}); "
            "no command is ever published.",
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
            state_source.close()


def arm_trajectory() -> None:
    from pathlib import Path

    from igris_ik.realtime.arm_trajectory import (
        MAX_ORIENTATION_DEG,
        MAX_TRANSLATION_M,
        PROFILE_NAMES,
        VELOCITY_STAGES_RAD_S,
        run_arm_trajectory,
    )
    from igris_ik.realtime.vr_teleop_sim import CMD_ENDPOINT, STATE_ENDPOINT

    parser = argparse.ArgumentParser(
        description="Plan, preview and replay a bimanual arm profile through the robot bridge",
        epilog=(
            "기본은 계획 + ghost 프리뷰까지고, 로봇은 홀드로 서 있는다. "
            "실제로 팔을 움직이려면 --execute 를 준다.\n"
            "--sim 은 sim_local 전용이다: 컨트롤러 모드를 'mode lowwalk' 로 바꾸고 재-Arm 한다. "
            "실기에서는 --sim 없이 쓰고 모드는 조작자가 준다.\n"
            "실행 뒤에는 1 s 5차 블렌드로 캡처 자세로 돌아온 다음 홀드로 내려놓는다."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--profile", choices=PROFILE_NAMES, default="symmetric_forward")
    parser.add_argument(
        "--amplitude-m",
        type=float,
        default=0.02,
        help=f"병진 진폭 (최대 {MAX_TRANSLATION_M:g} m)",
    )
    parser.add_argument(
        "--orientation-deg",
        type=float,
        default=5.0,
        help=f"회전 진폭 (최대 {MAX_ORIENTATION_DEG:g} deg)",
    )
    parser.add_argument("--duration-s", type=float, default=4.0, help="한 프로파일의 공칭 길이")
    parser.add_argument("--cycles", type=int, default=1, help="그 안에서 반복할 왕복 횟수")
    parser.add_argument(
        "--velocity-rad-s",
        type=float,
        choices=VELOCITY_STAGES_RAD_S,
        default=0.10,
        help="관절 속도 상한 단계",
    )
    parser.add_argument("--execute", action="store_true", help="계획을 로봇에 실제로 재생한다")
    parser.add_argument("--sim", action="store_true", help="sim_local 전용: mode lowwalk + 재-Arm")
    parser.add_argument("--state", default=STATE_ENDPOINT, help="robot state PUB endpoint")
    parser.add_argument("--cmd", default=CMD_ENDPOINT, help="robot command SUB endpoint")
    parser.add_argument("--viser-port", type=int, default=8084, help="Viser server port")
    parser.add_argument("--log-dir", type=Path, help="ExperimentRecorder 산출물을 쓸 디렉터리")
    args = parser.parse_args()
    if not 0.0 < args.amplitude_m <= MAX_TRANSLATION_M:
        parser.error(f"--amplitude-m must be in (0, {MAX_TRANSLATION_M:g}] m")
    if not 0.0 < args.orientation_deg <= MAX_ORIENTATION_DEG:
        parser.error(f"--orientation-deg must be in (0, {MAX_ORIENTATION_DEG:g}]")
    if not args.duration_s > 0.0 or args.cycles < 1:
        parser.error("--duration-s must be positive and --cycles at least 1")
    run_arm_trajectory(
        profile=args.profile,
        amplitude_m=args.amplitude_m,
        orientation_deg=args.orientation_deg,
        duration_s=args.duration_s,
        cycles=args.cycles,
        velocity_rad_s=args.velocity_rad_s,
        execute=args.execute,
        sim=args.sim,
        state_endpoint=args.state,
        cmd_endpoint=args.cmd,
        viser_port=args.viser_port,
        log_dir=args.log_dir,
    )
