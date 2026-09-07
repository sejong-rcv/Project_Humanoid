"""Command-line entry points for trusted GMR replay."""

from __future__ import annotations

import argparse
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
        help="fixed controller TCP -> wrist_connector transform, applied as T_tcp * offset",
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
        WAIST_YAW_RIGHT_DEG,
        publish_test_trajectory,
    )

    parser = argparse.ArgumentParser(
        description="Publish a scripted 관절공간 테스트 궤적 in the HMD's ZMQ pose schema",
        epilog=(
            "측정 자세 q0 에서: 양팔 앞으로 나란히 → 허리 오른쪽 60° → 팔 내림 → 다시 나란히 → 복귀."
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
        help="허리 3축도 IK 로 풀어 명령한다 — 스트림 head 방향이 torso 목표(기본은 잠금)",
    )
    parser.add_argument(
        "--calibrate-countdown-s",
        type=float,
        default=5.0,
        help="재-Arm 뒤 이 시간 뒤의 첫 프레임에서 조작자 자세를 로봇 자세에 맞춰 캘리브레이션한다"
        " (0 = 즉시)",
    )
    args = parser.parse_args()
    run_vr_teleop_sim(
        args.address,
        args.port,
        mujoco_view=args.mujoco,
        waist=args.waist,
        calibrate_countdown_s=args.calibrate_countdown_s,
    )
