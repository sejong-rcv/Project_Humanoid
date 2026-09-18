#!/usr/bin/env python3
"""Always-on hand pose hold in Current-based Position mode (5).

Sleeps ``startup_delay_s``, configures each motor to mode 5, then keeps
rewriting Goal Current / Goal Position in a loop so the pose is held for as
long as this process runs (systemd Restart=always for boot persistence).
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compliance_control.hardware import DynamixelSDKAdapter

COUNTS_PER_REV = 4096
DEG_PER_REV = 360.0


def degrees_to_raw(degrees: float) -> int:
    return int(round(float(degrees) * COUNTS_PER_REV / DEG_PER_REV))


def raw_to_degrees(raw: int) -> float:
    return float(raw) * DEG_PER_REV / COUNTS_PER_REV


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def arm_motors(
    adapter: DynamixelSDKAdapter,
    targets: list[tuple[dict, int]],
    *,
    mode: int,
    goal_current_mA: int,
    profile_velocity: int,
    profile_acceleration: int,
) -> None:
    adapter.set_torque_enabled_for_test(False)
    for joint, goal_raw in targets:
        mid = int(joint["motor_id"])
        status = adapter.inspect(mid)
        if status["hardware_error_status"] != 0:
            raise RuntimeError(
                f"id={mid} hardware_error_status="
                f"{status['hardware_error_status']}"
            )
        if status["torque_enable"] != 0:
            raise RuntimeError(f"id={mid} torque still enabled")
        adapter.set_operating_mode(mode, mid)
        adapter.write_goal_current(goal_current_mA, mid)
        adapter.write_profile(profile_velocity, profile_acceleration, mid)
        adapter.write_goal_position(goal_raw, mid)
        # Keep Bus Watchdog from cutting torque if it was left armed.
        try:
            adapter.set_bus_watchdog_for_test(0, mid)
        except Exception:
            pass
        print(
            f"  armed id={mid} mode={mode} goal_raw={goal_raw} "
            f"goal_current={goal_current_mA}"
        )
    adapter.set_torque_enabled_for_test(True)


def hold_loop(
    adapter: DynamixelSDKAdapter,
    targets: list[tuple[dict, int]],
    *,
    goal_current_mA: int,
    control_dt: float,
    status_every_s: float,
    stop_flag: list[bool],
) -> None:
    next_status = time.monotonic()
    while not stop_flag[0]:
        loop_start = time.monotonic()
        for joint, goal_raw in targets:
            mid = int(joint["motor_id"])
            adapter.write_goal_current(goal_current_mA, mid)
            adapter.write_goal_position(goal_raw, mid)

        now = time.monotonic()
        if now >= next_status:
            states = adapter.read_states()
            parts = []
            for joint, goal_raw in targets:
                mid = int(joint["motor_id"])
                present = states[mid].present_position_raw
                err = present - goal_raw
                parts.append(
                    f"{joint['hand'][0]}{joint['name']}:"
                    f"{raw_to_degrees(present):.1f}"
                    f"(e{raw_to_degrees(err):+.1f})"
                )
            print("  hold " + " ".join(parts), flush=True)
            next_status = now + status_every_s

        remaining = control_dt - (time.monotonic() - loop_start)
        if remaining > 0:
            time.sleep(remaining)


def apply_boot_pose(
    cfg: dict,
    *,
    dry_run: bool = False,
    forever: bool | None = None,
) -> int:
    delay_s = float(cfg.get("startup_delay_s", 5.0))
    mode = int(cfg.get("operating_mode", 5))
    goal_current_mA = int(cfg.get("goal_current_mA", 180))
    profile_velocity = int(cfg.get("profile_velocity", 50))
    profile_acceleration = int(cfg.get("profile_acceleration", 20))
    control_dt = float(cfg.get("control_dt", 0.05))
    status_every_s = float(cfg.get("status_every_s", 5.0))
    if forever is None:
        forever = bool(cfg.get("forever", True))
    joints = list(cfg["joints"])
    motor_ids = [int(j["motor_id"]) for j in joints]

    print(
        f"boot_hand_pose: sleep {delay_s:.1f}s, mode={mode}, "
        f"goal_current={goal_current_mA} mA, forever={forever}, "
        f"motors={motor_ids}"
    )
    if delay_s > 0:
        time.sleep(delay_s)

    targets: list[tuple[dict, int]] = []
    for joint in joints:
        goal_deg = float(joint["goal_deg"])
        goal_raw = degrees_to_raw(goal_deg)
        targets.append((joint, goal_raw))
        print(
            f"  plan {joint['hand']} {joint['name']} "
            f"id={joint['motor_id']}: {goal_deg} deg -> raw {goal_raw}"
        )

    if dry_run:
        print("dry-run: no Dynamixel I/O")
        return 0

    adapter = DynamixelSDKAdapter(
        device=str(cfg.get("device", "/dev/igris_c_hand")),
        baud_rate=int(cfg.get("baud_rate", 2000000)),
        motor_ids=motor_ids,
    )
    stop_flag = [False]

    def _request_stop(signum: int, _frame: object) -> None:
        print(f"signal {signum}: stopping hold loop", flush=True)
        stop_flag[0] = True

    previous_handlers = {
        signal.SIGINT: signal.signal(signal.SIGINT, _request_stop),
        signal.SIGTERM: signal.signal(signal.SIGTERM, _request_stop),
    }
    try:
        arm_motors(
            adapter,
            targets,
            mode=mode,
            goal_current_mA=goal_current_mA,
            profile_velocity=profile_velocity,
            profile_acceleration=profile_acceleration,
        )
        print("torque enabled; entering hold loop" if forever else "torque enabled")
        if forever:
            hold_loop(
                adapter,
                targets,
                goal_current_mA=goal_current_mA,
                control_dt=control_dt,
                status_every_s=status_every_s,
                stop_flag=stop_flag,
            )
        else:
            settle_s = float(cfg.get("settle_s", 2.0))
            if settle_s > 0:
                time.sleep(settle_s)
            states = adapter.read_states()
            for joint, goal_raw in targets:
                mid = int(joint["motor_id"])
                present = states[mid].present_position_raw
                print(
                    f"  present {joint['hand']} {joint['name']} id={mid}: "
                    f"raw={present} ({raw_to_degrees(present):.1f} deg), "
                    f"goal_raw={goal_raw}"
                )
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        try:
            adapter.disable_torque_safely()
            print("torque disabled on exit")
        except Exception as exc:
            print(f"torque disable warning: {exc}", flush=True)
        adapter.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "boot_hand_pose.json",
        help="pose JSON (default: config/boot_hand_pose.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print planned goals without talking to hardware",
    )
    parser.add_argument(
        "--no-delay",
        action="store_true",
        help="skip startup_delay_s (for manual testing)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--forever",
        action="store_true",
        default=None,
        help="keep rewriting goals forever (default from config)",
    )
    mode.add_argument(
        "--once",
        action="store_true",
        help="arm goals once then exit (legacy oneshot)",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.no_delay:
        cfg = {**cfg, "startup_delay_s": 0.0}
    forever: bool | None
    if args.once:
        forever = False
    elif args.forever:
        forever = True
    else:
        forever = None
    return apply_boot_pose(cfg, dry_run=args.dry_run, forever=forever)


if __name__ == "__main__":
    raise SystemExit(main())
