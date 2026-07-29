#!/usr/bin/env python3
"""Record a hand-guided Piper trajectory from raw CAN feedback.

This recorder is intentionally read-only:
  - it only receives high-speed motor feedback frames 0x251..0x256
  - it never calls enable(), disable(), move_j(), move_mit(), or set_target()

Put the arm in your desired free-drive / torque-off state outside this script,
then run:

  python -m rcv_yor.piper_teleop.scripts.freedrive_get_traj \
    --side left --hz 30 --duration 20
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from rcv_yor.piper_teleop.config import ARMS, WHOLEBODY_NO_GRIPPER_URDF, WHOLEBODY_URDF
from rcv_yor.piper_teleop.pin_kinematics import PinocchioArmKinematics
from rcv_yor.piper_teleop.scripts.qpose_read import (
    PIPER_HIGH_SPEED_BASE_ID,
    PIPER_JOINTS,
    _i16_be,
    _i32_be,
    _u16_be,
    validate_can_interface,
)


def default_out_path(side: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("logs/freedrive_traj") / f"freedrive_{side}_{stamp}.json"


def as_json_list(values: list[float | None]) -> list[float | None]:
    return [None if v is None else float(v) for v in values]


def finite_or_none(values: np.ndarray | None) -> list[float] | None:
    if values is None or np.any(~np.isfinite(values)):
        return None
    return [float(v) for v in values]


def fresh_joint_indices(last_rx: list[float | None], now: float, stale_s: float) -> list[int]:
    return [
        i
        for i, stamp in enumerate(last_rx)
        if stamp is not None and (now - stamp) <= stale_s
    ]


def stale_joint_names(last_rx: list[float | None], now: float, stale_s: float) -> list[str]:
    return [
        f"j{i + 1}"
        for i, stamp in enumerate(last_rx)
        if stamp is None or (now - stamp) > stale_s
    ]


def all_values(values: list[float | None]) -> np.ndarray | None:
    if any(v is None for v in values):
        return None
    return np.asarray(values, dtype=float)


def build_metadata(args: argparse.Namespace, out_path: Path) -> dict[str, Any]:
    return {
        "schema": "rcv_yor_freedrive_traj_v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "side": args.side,
        "can": args.can,
        "hz": args.hz,
        "frame": args.frame,
        "ee_frame": args.ee_frame,
        "urdf": str(args.urdf),
        "fk_source": "pinocchio",
        "source": "raw_socketcan_0x251_0x256",
        "out": str(out_path),
        "duration_s": args.duration,
        "stale_ms": args.stale_ms,
        "max_dq_warn": args.max_dq_warn,
        "notes": args.notes,
        "read_only": True,
        "safety": {
            "sends_torque_commands": False,
            "calls_enable": False,
            "calls_disable": False,
            "calls_motion_commands": False,
        },
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def update_feedback(
    msg,
    q: list[float | None],
    dq: list[float | None],
    current: list[float | None],
    last_rx: list[float | None],
    now: float,
) -> None:
    joint = msg.arbitration_id - PIPER_HIGH_SPEED_BASE_ID
    if not (0 <= joint < PIPER_JOINTS and len(msg.data) >= 8):
        return

    data = bytes(msg.data)
    dq[joint] = _i16_be(data, 0) / 1000.0
    current[joint] = _u16_be(data, 2) / 1000.0
    q[joint] = _i32_be(data, 4) / 1000.0
    last_rx[joint] = now


def wait_for_fresh_feedback(bus, stale_s: float, timeout_s: float) -> tuple[
    list[float | None],
    list[float | None],
    list[float | None],
    list[float | None],
]:
    q: list[float | None] = [None] * PIPER_JOINTS
    dq: list[float | None] = [None] * PIPER_JOINTS
    current: list[float | None] = [None] * PIPER_JOINTS
    last_rx: list[float | None] = [None] * PIPER_JOINTS

    deadline = time.monotonic() + timeout_s
    next_status = 0.0
    while time.monotonic() < deadline:
        msg = bus.recv(timeout=0.05)
        now = time.monotonic()
        if msg is not None:
            update_feedback(msg, q, dq, current, last_rx, now)

        fresh = fresh_joint_indices(last_rx, now, stale_s)
        if len(fresh) == PIPER_JOINTS:
            return q, dq, current, last_rx

        if now >= next_status:
            missing = stale_joint_names(last_rx, now, stale_s)
            print(f"[freedrive_get_traj] waiting for feedback: {missing}", flush=True)
            next_status = now + 1.0

    missing = stale_joint_names(last_rx, time.monotonic(), stale_s)
    raise TimeoutError(f"feedback did not become fresh for all joints: {missing}")


def record(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import can
    except ImportError as exc:
        raise SystemExit(
            "python-can is not installed in this environment. "
            "Run this from the rcv_yor environment or install python-can."
        ) from exc

    validate_can_interface(args.can)

    out_path = Path(args.out) if args.out else default_out_path(args.side)
    stale_s = args.stale_ms / 1000.0
    period = 1.0 / args.hz

    print("[freedrive_get_traj] READ-ONLY recorder")
    print("[freedrive_get_traj] no torque, enable, disable, or motion command will be sent")
    print(f"[freedrive_get_traj] side={args.side} can={args.can} hz={args.hz:.1f}")
    print(f"[freedrive_get_traj] out={out_path}")

    kinematics = PinocchioArmKinematics(args.urdf, args.side, args.ee_frame)
    args.ee_frame = kinematics.frame_name
    bus = can.Bus(interface="socketcan", channel=args.can, receive_own_messages=False)
    samples: list[dict[str, Any]] = []
    warnings: list[str] = []
    q, dq, current, last_rx = wait_for_fresh_feedback(
        bus,
        stale_s=stale_s,
        timeout_s=args.feedback_timeout,
    )

    q0 = all_values(q)
    if q0 is None:
        raise RuntimeError("internal error: fresh feedback without full q")
    print(f"[freedrive_get_traj] initial q(rad) = {np.round(q0, 4).tolist()}")
    print(f"[freedrive_get_traj] initial q(deg) = {np.round(np.rad2deg(q0), 2).tolist()}")
    if not args.no_prompt:
        print("Support the arm, verify free-drive/torque-off state, clear the workspace.")
        input("Press Enter to start recording, or Ctrl-C to abort... ")

    t0 = time.monotonic()
    next_sample = t0
    next_print = t0
    stop_at = None if args.duration is None else t0 + args.duration

    try:
        while True:
            now = time.monotonic()
            if stop_at is not None and now >= stop_at:
                break

            msg = bus.recv(timeout=0.01)
            now = time.monotonic()
            if msg is not None:
                update_feedback(msg, q, dq, current, last_rx, now)

            if now < next_sample:
                continue
            sample_t = now - t0
            next_sample += period
            if next_sample < now:
                next_sample = now + period

            stale = stale_joint_names(last_rx, now, stale_s)
            q_arr = all_values(q)
            dq_arr = all_values(dq)
            valid = q_arr is not None and not stale
            ee_pose = finite_or_none(kinematics.pose(q_arr)) if valid else None
            dq_abs_max = None if dq_arr is None else float(np.nanmax(np.abs(dq_arr)))

            if dq_abs_max is not None and dq_abs_max > args.max_dq_warn:
                warning = (
                    f"t={sample_t:.3f}s high dq max={dq_abs_max:.3f} rad/s "
                    f"(limit {args.max_dq_warn:.3f})"
                )
                warnings.append(warning)
                if now >= next_print:
                    print(f"[freedrive_get_traj] WARN {warning}", flush=True)

            samples.append(
                {
                    "i": len(samples),
                    "t": float(sample_t),
                    "wall_time_ns": time.time_ns(),
                    "q_rad": as_json_list(q),
                    "q_deg": [
                        None if value is None else float(math.degrees(value))
                        for value in q
                    ],
                    "dq_rad_s": as_json_list(dq),
                    "current_a": as_json_list(current),
                    "ee_pose": ee_pose,
                    "valid": bool(valid),
                    "stale_joints": stale,
                    "dq_abs_max": dq_abs_max,
                }
            )

            if now >= next_print:
                valid_count = sum(1 for s in samples if s["valid"])
                print(
                    f"[freedrive_get_traj] t={sample_t:7.3f}s "
                    f"samples={len(samples)} valid={valid_count} "
                    f"stale={stale or '-'}",
                    flush=True,
                )
                next_print = now + args.print_period
    except KeyboardInterrupt:
        print("\n[freedrive_get_traj] stopped by user")
    finally:
        bus.shutdown()

    payload = build_metadata(args, out_path)
    payload["sample_count"] = len(samples)
    payload["valid_sample_count"] = sum(1 for s in samples if s["valid"])
    payload["warnings"] = warnings
    payload["samples"] = samples
    write_json_atomic(out_path, payload)
    print(
        f"[freedrive_get_traj] saved {payload['valid_sample_count']}/"
        f"{payload['sample_count']} valid samples -> {out_path}"
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--can", help="SocketCAN channel override")
    parser.add_argument("--hz", type=float, default=30.0, help="recording sample rate")
    parser.add_argument("--duration", type=float, help="recording duration in seconds")
    parser.add_argument("--out", help="output JSON path")
    parser.add_argument("--frame", choices=["pinocchio"], default="pinocchio")
    parser.add_argument("--ee-frame",
                        help="Pinocchio frame to record; default is <side>_tcp")
    parser.add_argument("--urdf", type=Path, default=WHOLEBODY_URDF)
    parser.add_argument("--no-gripper-urdf", action="store_true", default=True,
                        help="use assets/rcv_yor/rcv_yor_no_gripper.urdf (default)")
    parser.add_argument("--with-gripper-urdf", action="store_true",
                        help="use assets/rcv_yor/rcv_yor.urdf instead")
    parser.add_argument("--stale-ms", type=float, default=500.0)
    parser.add_argument("--feedback-timeout", type=float, default=5.0)
    parser.add_argument("--max-dq-warn", type=float, default=1.5)
    parser.add_argument("--print-period", type=float, default=1.0)
    parser.add_argument("--notes", default="")
    parser.add_argument("--no-prompt", action="store_true")
    args = parser.parse_args()

    if args.can is None:
        args.can = ARMS[args.side].channel
    if args.hz <= 0:
        parser.error("--hz must be > 0")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be > 0")
    if args.stale_ms <= 0:
        parser.error("--stale-ms must be > 0")
    if args.feedback_timeout <= 0:
        parser.error("--feedback-timeout must be > 0")
    if args.max_dq_warn <= 0:
        parser.error("--max-dq-warn must be > 0")
    if args.print_period <= 0:
        parser.error("--print-period must be > 0")
    if args.with_gripper_urdf:
        args.no_gripper_urdf = False
    if args.no_gripper_urdf:
        args.urdf = WHOLEBODY_NO_GRIPPER_URDF

    record(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
