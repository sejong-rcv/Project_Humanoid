#!/usr/bin/env python3
"""Read-only status check for both arms (no torque, no motion).

Prints firmware, arm_status, per-joint enable, and any latched joint faults
(collision / overcurrent / stall / driver_error). Safe to run anytime --
useful to confirm a fault is cleared before enabling.

  python -m rcv_yor.piper_teleop.scripts.check_arms
"""
from __future__ import annotations

import time

import numpy as np

from rcv_yor.piper_teleop.arm import PiperArm
from rcv_yor.piper_teleop.config import LEFT, RIGHT


def main() -> None:
    for cfg in (LEFT, RIGHT):
        arm = PiperArm(cfg)
        try:
            arm.connect(feedback_timeout=8.0)
            time.sleep(0.4)
            st = arm.robot.get_arm_status()
            q = arm.get_joint_angles()
            print(f"\n[{arm.name}] channel={cfg.channel} ok={arm.robot.is_ok()}")
            if st is not None:
                print(f"  arm_status={st.msg.arm_status} ctrl_mode={st.msg.ctrl_mode} "
                      f"motion_status={st.msg.motion_status}")
            if q is not None:
                print(f"  joints(rad)={np.round(q, 4).tolist()}")
                print(f"  joints(deg)={np.round(np.rad2deg(q), 2).tolist()}")
            report = arm.fault_report()
            print(report if "FAULT" in report else report + "\n  -> no joint faults")
        finally:
            arm.disconnect()


if __name__ == "__main__":
    main()
