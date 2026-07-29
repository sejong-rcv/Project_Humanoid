#!/usr/bin/env python3
"""Reset both Piper arms via pyAgxArm (replaces extra/piper_reset.py).

Connects both arms, prints firmware + status, then reset() to bring them
back to a clean STANDBY, and exits. Pass --enable to also power them on
afterwards for a status check, then return home and wait for Enter before
torque-off.

Run after scripts/setup_can.sh, before any teleop.

What reset() actually does (vs the old piper_reset.py)
------------------------------------------------------
pyAgxArm `reset()` sends `ArmMsgMotionCtrl(2)` -- the *resume / clear
emergency-stop* command. That is the SAME CAN message the old
extra/piper_reset.py sent via `MotionCtrl_1(0x02)` ("비상정지 해제/리셋"),
so behavior is equivalent. (The English SDK doc says "power off", but the
underlying frame is the resume/reset-estop control byte.) Its job here is to
kick an arm out of a leftover control mode -- e.g. a previous session left
the right arm in CAN_CTRL / MOVE_MIT -- and return it to STANDBY. On this
firmware (S-V1.8-2 < S-V1.8-5) reset() is also the documented way to leave
follower/MIT mode before normal move_j control.

Why JOINT_COMMUNICATION_ERR(0x5) can flash right after reset
------------------------------------------------------------
Issuing reset() briefly re-inits the joint drivers; with the motors not
enabled, the main controller momentarily reports JOINT_COMMUNICATION_ERR.
It is NOT a real fault -- within ~1-2s it settles to NORMAL(0x0), and it
fully clears once you enable() (motors wake up). That is why we wait 1.5s
before the post-reset snapshot, and why snapshot() annotates the case where
arm_status is comm-err while all joints are disabled.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from rcv_yor.piper_teleop.arms import BimanualPiper
from rcv_yor.piper_teleop.config import LEFT, RIGHT
from rcv_yor.piper_teleop.scripts.safety import home_hold_then_disable


def snapshot(arm) -> None:
    fw = None
    try:
        fw = arm.robot.get_firmware()
    except Exception:
        pass
    status = arm.robot.get_arm_status()
    joints = arm.get_joint_angles()
    try:
        enabled = arm.robot.get_joints_enable_status_list()
    except Exception:
        enabled = None

    sw = fw.msg.get("software_version") if getattr(fw, "msg", None) else fw
    print(f"[{arm.name}] channel={arm.cfg.channel} firmware={sw}")
    if status is not None:
        print(
            f"  arm_status={status.msg.arm_status} "
            f"ctrl_mode={status.msg.ctrl_mode} "
            f"motion_status={status.msg.motion_status}"
        )
    else:
        print("  arm_status=None")
    if joints is not None:
        print(f"  joints(rad)={np.round(joints, 4).tolist()}")
    print(f"  joints_enabled={enabled}")
    # JOINT_COMMUNICATION_ERR while all joints are disabled is the normal
    # powered-off reporting after reset(); it clears on enable().
    if status is not None and "JOINT_COMMUNICATION_ERR" in str(status.msg.arm_status):
        if enabled is not None and not any(enabled):
            print("  note: comm-err here = motors off (expected); clears on enable()")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--enable",
        action="store_true",
        help="enable both arms after reset for a torque-on status check",
    )
    parser.add_argument("--home-settle", type=float, default=3.0,
                        help="settle time after returning home before disable (s)")
    parser.add_argument("--no-home-on-exit", action="store_true",
                        help="do not return to home before waiting to disable")
    parser.add_argument("--no-disable-prompt", action="store_true",
                        help="disable immediately at exit instead of waiting for Enter")
    args = parser.parse_args()

    bm = BimanualPiper(LEFT, RIGHT)
    bm.connect()
    enable_attempted = False
    try:
        print("== before reset ==")
        for arm in bm.arms:
            snapshot(arm)

        print("\n== clear joint errors + reset both ==")
        for arm in bm.arms:
            arm.disable()          # power off before clearing latched faults
        time.sleep(0.2)
        for arm in bm.arms:
            arm.clear_errors()     # clear collision/overcurrent/stall latches
        time.sleep(0.2)
        bm.reset()
        time.sleep(1.5)  # let joint drivers settle (transient comm-err clears)
        for arm in bm.arms:
            snapshot(arm)

        if args.enable:
            print("\n== enable both (torque on, no motion) ==")
            enable_attempted = True
            if not bm.enable():
                raise RuntimeError("enable() timed out")
            time.sleep(0.2)
            for arm in bm.arms:
                snapshot(arm)
    finally:
        if enable_attempted:
            home_hold_then_disable(
                bm.arms,
                home_settle_s=args.home_settle,
                home_on_exit=not args.no_home_on_exit,
                disable_prompt=not args.no_disable_prompt,
            )
        bm.disconnect()


if __name__ == "__main__":
    main()
