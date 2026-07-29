#!/usr/bin/env python3
"""Joint-space keyboard teleop on the pyAgxArm backend.

Per-joint +/- stepping with software joint limits enabled. Single arm via
--side left/right, or both at once (--side both: '[' selects left, ']'
selects right as the active arm). Ports the old piper_left/right_teleop.py.

  bash scripts/setup_can.sh && python scripts/reset_arms.py   # first
  python -m rcv_yor.piper_teleop.scripts.fk_teleop --side both
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import time

import numpy as np

from rcv_yor.piper_teleop.arm import PiperArm
from rcv_yor.piper_teleop.config import ARMS
from rcv_yor.piper_teleop.keyboard import JOINT_KEYMAP, JOINT_KEYS_HELP, getch
from rcv_yor.piper_teleop.scripts.safety import home_hold_then_disable


# q pose 상태값 출력
def print_state(arm: PiperArm) -> None:
    q = arm.get_joint_angles()
    if q is None:
        print(f"[{arm.name}] no joint feedback")
        return
    print(f"[{arm.name}] pos(deg) = {np.round(np.rad2deg(q), 2).tolist()}")
    print(f"[{arm.name}] pos(rad) = {np.round(q, 4).tolist()}")
    print(f"[{arm.name}] flange   = {np.round(arm.fk(q), 4).tolist()}")


def print_help(bimanual: bool) -> None:
    print("Keys:")
    print(JOINT_KEYS_HELP)
    if bimanual:
        print("  [ : select LEFT active    ] : select RIGHT active")


def teleop_loop(arms: list[PiperArm], step: float) -> None:
    bimanual = len(arms) > 1
    active = 0
    # track the COMMANDED target per arm (the stream thread keeps sending it);
    # stepping the target avoids drift from incrementing the lagging measurement.
    targets = [np.asarray(a.get_target(), dtype=float) for a in arms]
    print_help(bimanual)
    if bimanual:
        print(f"[active] {arms[active].name}")

    while True:
        ch = getch()
        arm = arms[active]

        if ch in JOINT_KEYMAP:
            idx, sign = JOINT_KEYMAP[ch]
            targets[active][idx] += sign * step
            arm.set_target(targets[active])
            print(f"[{arm.name}] j{idx + 1}{'+' if sign > 0 else '-'} -> "
                  f"{np.round(targets[active], 4).tolist()}")
        elif ch == "p":
            print_state(arm)
        elif ch == "0":
            print(f"[{arm.name}] reset_to_home")
            arm.reset_to_home()
            targets[active] = np.asarray(arm.cfg.home, dtype=float)
            time.sleep(1.0)
        elif ch == "9":
            print(f"[{arm.name}] 중력보상 정밀성 test_pose")
            test_pose=[-0.922, 2.146, -2.799, -0.366, 0.135, 0.027]
            arm.set_target(test_pose)
            targets[active] = np.asarray(test_pose, dtype=float)
            time.sleep(1.0)
        # q(rad)=[-2.316, 1.0, -2.488, 0.764, 1.179, 0.021]  q(deg)=[-132.7, 57.3, -142.55, 43.77, 67.55, 1.2]
            
        elif ch == "[" and bimanual:
            active = 0
            print(f"[active] {arms[active].name}")
        elif ch == "]" and bimanual:
            active = 1
            print(f"[active] {arms[active].name}")
        elif ch == "?":
            print_help(bimanual)
        elif ch == "q":
            print("quit")
            break
        else:
            print(f"unknown key: {ch!r}")
        time.sleep(0.02)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["left", "right", "both"], default="both")
    parser.add_argument("--step", type=float, default=0.02, help="joint step (rad)")
    parser.add_argument("--stream-hz", type=float,
                        help="MIT command streaming rate in Hz")
    parser.add_argument("--home-on-start", action="store_true")
    parser.add_argument("--home-settle", type=float, default=3.0,
                        help="settle time after returning home before disable (s)")
    parser.add_argument("--no-home-on-exit", action="store_true",
                        help="do not return to home before waiting to disable")
    parser.add_argument("--no-disable-prompt", action="store_true",
                        help="disable immediately at exit instead of waiting for Enter")
    args = parser.parse_args()
    if args.stream_hz is not None and args.stream_hz <= 0:
        parser.error("--stream-hz must be > 0")
    
    sides = ["left", "right"] if args.side == "both" else [args.side]
    arms = [
        PiperArm(
            replace(ARMS[s], stream_hz=args.stream_hz)
            if args.stream_hz is not None
            else ARMS[s]
        )
        for s in sides
    ]

    for arm in arms:
        arm.connect() # 커넥될 때, 원래 pyagxarm의 디폴트값으로는 000000 init자세로 돌아가려는 goal값 세팅이 되어있음. 이거를 현재 joint 값을 읽어서 현재값 goal세팅으로 바꿔야함.
    # show where the arms are *before* torque; enable() then latches the
    # target to exactly this pose, so they HOLD instead of rushing to zeros.
    for arm in arms:
        print_state(arm)
    print("WARNING: about to enable (torque ON). Arms will HOLD current pose.")
    print("         Keep clear and keep e-stop ready.")
    try:
        input("Press Enter to enable, or Ctrl-C to abort... ")
    except KeyboardInterrupt:
        print("\naborted before enable")
        for arm in arms:
            arm.disconnect()
        return
    enabled_arms: list[PiperArm] = []
    try:
        for arm in arms:
            if not arm.enable():
                raise RuntimeError(f"[{arm.name}] enable() timed out")
            enabled_arms.append(arm)
        print("enabled; holding current pose.")
        if args.home_on_start:
            for arm in arms:
                print(f"[{arm.name}] reset_to_home")
                arm.reset_to_home()
            time.sleep(1.0)

        print(f"Ready. side={args.side} step={args.step} rad")
        teleop_loop(arms, args.step)
    except KeyboardInterrupt:
        pass
    finally:
        if enabled_arms:
            home_hold_then_disable(
                enabled_arms,
                home_settle_s=args.home_settle,
                home_on_exit=not args.no_home_on_exit,
                disable_prompt=not args.no_disable_prompt,
            )
        for arm in arms:
            arm.disconnect()
        print("stopped")


if __name__ == "__main__":
    main()


# [left] pos(rad) = [0.0062, 2.2266, -2.8275, -0.1145, -0.1603, 0.0]

# [-0.0415, 2.3027, -3.0514, -1.0305, -0.1554, 0.7386]
