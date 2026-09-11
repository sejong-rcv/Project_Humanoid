#!/usr/bin/env python3
"""Small, simulator-only LowCmd joint-response probe.

The process streams a captured hold while an external orchestrator changes the
official IGRIS-C MuJoCo controller to low-level walk mode.  Creating ``go-file``
then applies a quintic single-joint offset.  The publisher remains alive after
the result is written until ``stop-file`` appears, so the orchestrator can
return the simulator to walk mode without creating a stale-command gap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np

from igris_pyroki.mujoco_lowcmd import (
    ARM_SLICE,
    build_mujoco_hold_frame,
    evaluate_mujoco_execution_guard,
    next_mujoco_guard_stage_index,
    resolve_mujoco_arm_target,
    run_mujoco_lowcmd_stream,
    sample_mujoco_arm_plan,
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="igris_c_IG18_sim")
    parser.add_argument(
        "--cyclonedds-xml",
        default="/workspace/sim_local/.runtime/validation/cyclonedds_docker.xml",
    )
    parser.add_argument("--joint", type=int, default=15)
    parser.add_argument("--delta-rad", type=float, default=0.02)
    parser.add_argument("--target-arm-file", type=Path)
    parser.add_argument("--rate-hz", type=float, default=100.0)
    parser.add_argument("--blend-seconds", type=float, default=2.0)
    parser.add_argument("--stage-hold-seconds", type=float, default=0.0)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--go-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--stop-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--max-arm-error-rad", type=float, default=0.05)
    parser.add_argument("--lowstate-timeout-seconds", type=float, default=0.25)
    parser.add_argument("--guard-settle-seconds", type=float, default=0.25)
    parser.add_argument("--ready-file", type=Path, default=Path("/tmp/mujoco-probe-ready"))
    parser.add_argument("--go-file", type=Path, default=Path("/tmp/mujoco-probe-go"))
    parser.add_argument("--stop-file", type=Path, default=Path("/tmp/mujoco-probe-stop"))
    parser.add_argument("--result-file", type=Path, default=Path("/tmp/mujoco-probe.json"))
    return parser.parse_args()


def _wait_for(path: Path, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {path}")
        time.sleep(0.02)


def main() -> int:
    args = _arguments()
    if args.target_arm_file is None and args.joint not in range(ARM_SLICE.start, ARM_SLICE.stop):
        raise ValueError("--joint must select one of the 14 arm joints (15..28)")
    if (
        args.blend_seconds <= 0.0
        or args.stage_hold_seconds < 0.0
        or args.settle_seconds <= 0.0
    ):
        raise ValueError("blend and settle durations must be positive")

    for path in (args.ready_file, args.go_file, args.stop_file, args.result_file):
        path.unlink(missing_ok=True)

    import igris_c_sdk as sdk

    xml_text = Path(args.cyclonedds_xml).read_text(encoding="utf-8")
    factory = sdk.ChannelFactory()
    factory.Init(0, args.namespace, xml_text)
    qos = sdk.QosProfile.SensorData()
    lock = threading.Lock()
    latest_q: np.ndarray | None = None
    latest_state_at = 0.0
    motion_history: list[np.ndarray] = []
    collect_motion = False
    echoed = []

    def on_state(message) -> None:
        nonlocal latest_q, latest_state_at
        q = np.asarray([joint.q() for joint in message.joint_state()], dtype=np.float64)
        with lock:
            latest_q = q
            latest_state_at = time.monotonic()
            if collect_motion:
                motion_history.append(q)

    def on_command(message) -> None:
        motors = message.motors()
        with lock:
            echoed.append(
                {
                    "seq": int(message.header().seq()),
                    "q": [float(motor.q()) for motor in motors],
                    "kp": [float(motor.kp()) for motor in motors],
                    "kd": [float(motor.kd()) for motor in motors],
                    "modes": [int(mode) for mode in message.kinematic_modes()],
                }
            )
            if len(echoed) > 100:
                del echoed[:50]

    state_sub = sdk.LowStateSubscriber(factory, "rt/lowstate", qos)
    command_sub = sdk.LowCmdSubscriber(factory, "rt/lowcmd", qos)
    publisher = sdk.LowCmdPublisher(factory, "rt/lowcmd", qos)
    if not state_sub.init(on_state):
        raise RuntimeError("LowState subscriber initialization failed")
    if not command_sub.init(on_command):
        raise RuntimeError("LowCmd subscriber initialization failed")
    if not publisher.init():
        raise RuntimeError("LowCmd publisher initialization failed")

    deadline = time.monotonic() + 10.0
    while True:
        with lock:
            captured = None if latest_q is None else np.array(latest_q, copy=True)
        if captured is not None:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("no LowState received from MuJoCo")
        time.sleep(0.02)

    start_arm = np.array(captured[ARM_SLICE], copy=True)
    absolute_arm = None
    stage_names = []
    if args.target_arm_file is not None:
        payload = json.loads(args.target_arm_file.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("stages"):
            stage_names = [str(stage["name"]) for stage in payload["stages"]]
            stage_targets = [
                resolve_mujoco_arm_target(start_arm, arm_target=stage["arm_q"])
                for stage in payload["stages"]
            ]
            absolute_arm = stage_targets[-1]
        else:
            absolute_arm = payload["arm_q"] if isinstance(payload, dict) else payload
            stage_targets = [
                resolve_mujoco_arm_target(start_arm, arm_target=absolute_arm)
            ]
    else:
        stage_targets = [
            resolve_mujoco_arm_target(
                start_arm, joint_index=args.joint, delta_rad=args.delta_rad
            )
        ]
    target_arm = stage_targets[-1]
    phase_lock = threading.Lock()
    go_at: float | None = None

    def supply_frame():
        with phase_lock:
            started = go_at
        if started is None:
            return build_mujoco_hold_frame(captured)
        arm = sample_mujoco_arm_plan(
            start_arm,
            stage_targets,
            elapsed_s=time.monotonic() - started,
            blend_seconds=args.blend_seconds,
            hold_seconds=args.stage_hold_seconds,
        )
        return build_mujoco_hold_frame(captured, arm_target=arm)

    stream_stop = threading.Event()
    stream_stats = None
    live_stream_stats = None

    def on_stream_progress(stats) -> None:
        nonlocal live_stream_stats
        with lock:
            live_stream_stats = stats

    def stream() -> None:
        nonlocal stream_stats
        stream_stats = run_mujoco_lowcmd_stream(
            publisher,
            sdk,
            supply_frame,
            stream_stop,
            rate_hz=args.rate_hz,
            progress_callback=on_stream_progress,
        )

    stream_thread = threading.Thread(target=stream, daemon=True)
    stream_thread.start()
    time.sleep(0.75)
    args.ready_file.write_text("ready\n", encoding="utf-8")
    _wait_for(args.go_file, args.go_timeout_seconds)

    with lock:
        collect_motion = True
    with phase_lock:
        go_at = time.monotonic()
    motion_started = go_at
    checked_stages = 0
    stage_boundary_errors = []
    abort_reason = ""
    motion_duration = (
        args.blend_seconds + args.stage_hold_seconds
    ) * len(stage_targets)
    motion_deadline = motion_started + motion_duration + args.settle_seconds
    while time.monotonic() < motion_deadline:
        now = time.monotonic()
        elapsed = now - motion_started
        guard_stage_index = next_mujoco_guard_stage_index(
            elapsed_s=elapsed,
            blend_seconds=args.blend_seconds,
            settle_seconds=args.guard_settle_seconds,
            hold_seconds=args.stage_hold_seconds,
            checked_stages=checked_stages,
            stage_count=len(stage_targets),
        )
        check_tracking = guard_stage_index is not None
        target_index = (
            guard_stage_index
            if guard_stage_index is not None
            else max(0, checked_stages - 1)
        )
        with lock:
            current_q = None if latest_q is None else np.array(latest_q, copy=True)
            state_at = latest_state_at
            misses = (
                0 if live_stream_stats is None
                else live_stream_stats.deadline_miss_count
            )
        if current_q is None:
            abort_reason = "lowstate_unavailable"
        else:
            target_for_guard = stage_targets[target_index]
            abort_reason = evaluate_mujoco_execution_guard(
                current_q[ARM_SLICE],
                target_for_guard,
                check_tracking=check_tracking,
                lowstate_age_s=max(0.0, now - state_at),
                deadline_miss_count=misses,
                max_tracking_error_rad=args.max_arm_error_rad,
                lowstate_timeout_s=args.lowstate_timeout_seconds,
            ) or ""
            if check_tracking:
                error = float(
                    np.max(np.abs(current_q[ARM_SLICE] - target_for_guard))
                )
                stage_boundary_errors.append(
                    {
                        "stage_index": target_index,
                        "stage_name": (
                            stage_names[target_index]
                            if target_index < len(stage_names)
                            else str(target_index)
                        ),
                        "max_error_rad": error,
                    }
                )
                checked_stages += 1
        if abort_reason:
            stream_stop.set()
            break
        time.sleep(0.01)

    with lock:
        samples = [np.array(q, copy=True) for q in motion_history]
        last_echo = echoed[-1] if echoed else None
    if not samples:
        raise RuntimeError("no LowState samples received during motion")
    tail = np.asarray(samples[-min(len(samples), 60):], dtype=np.float64)
    final_q = np.median(tail, axis=0)
    target_q = np.array(captured, copy=True)
    target_q[ARM_SLICE] = target_arm
    arm_errors = np.abs(final_q[ARM_SLICE] - target_arm)
    result = {
        "namespace": args.namespace,
        "profile": (
            "multi_stage"
            if len(stage_targets) > 1
            else ("absolute_arm" if absolute_arm is not None else "single_joint")
        ),
        "stage_names": stage_names,
        "joint": None if absolute_arm is not None else args.joint,
        "delta_rad": None if absolute_arm is not None else args.delta_rad,
        "arm_max_error_rad": float(np.max(arm_errors)),
        "arm_rms_error_rad": float(np.sqrt(np.mean(arm_errors**2))),
        "arm_max_delta_rad": float(
            max(
                np.max(np.abs(target - previous))
                for previous, target in zip(
                    [start_arm, *stage_targets[:-1]], stage_targets
                )
            )
        ),
        "initial_arm_q": start_arm.tolist(),
        "target_arm_q": target_arm.tolist(),
        "final_arm_q": final_q[ARM_SLICE].tolist(),
        "lowstate_samples": len(samples),
        "last_echo": last_echo,
        "abort_reason": abort_reason,
        "stage_boundary_errors": stage_boundary_errors,
        "deadline_miss_count_at_result": (
            0 if live_stream_stats is None else live_stream_stats.deadline_miss_count
        ),
    }
    if absolute_arm is None:
        other_arm_indices = [
            index for index in range(ARM_SLICE.start, ARM_SLICE.stop)
            if index != args.joint
        ]
        result.update(
            {
                "initial_joint_q": float(captured[args.joint]),
                "target_joint_q": float(target_q[args.joint]),
                "final_joint_q": float(final_q[args.joint]),
                "joint_error_rad": float(
                    abs(final_q[args.joint] - target_q[args.joint])
                ),
                "joint_response_rad": float(
                    final_q[args.joint] - captured[args.joint]
                ),
                "max_other_arm_drift_rad": float(
                    np.max(
                        np.abs(
                            final_q[other_arm_indices] - captured[other_arm_indices]
                        )
                    )
                ),
            }
        )
    args.result_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)

    try:
        _wait_for(args.stop_file, args.stop_timeout_seconds)
    finally:
        stream_stop.set()
        stream_thread.join(timeout=2.0)
        if stream_stats is not None:
            print(
                json.dumps(
                    {
                        "publish_count": stream_stats.publish_count,
                        "deadline_miss_count": stream_stats.deadline_miss_count,
                        "max_lateness_ms": stream_stats.max_lateness_s * 1000.0,
                    }
                ),
                flush=True,
            )
        command_sub.stop()
        state_sub.stop()
        publisher.stop()
        factory.Release()
    return 2 if abort_reason else 0


if __name__ == "__main__":
    raise SystemExit(main())
