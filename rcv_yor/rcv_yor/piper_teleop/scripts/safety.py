"""Safety helpers for scripts that leave Piper arms torque-enabled."""
from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np

from rcv_yor.piper_teleop.arm import PiperArm


def print_joint_state(arm: PiperArm) -> None:
    q = arm.get_joint_angles()
    if q is None:
        print(f"[{arm.name}] no joint feedback")
        return
    print(f"[{arm.name}] hold q(rad) = {np.round(q, 4).tolist()}")


def home_hold_then_disable(
    arms: Iterable[PiperArm],
    home_settle_s: float = 3.0,
    home_on_exit: bool = True,
    disable_prompt: bool = True,
) -> None:
    """Return enabled arms home, keep torque on, then disable after user OK."""
    arms = list(arms)
    if not arms:
        return

    if home_on_exit:
        for arm in arms:
            print(f"[{arm.name}] returning to home before disable")
            arm.reset_to_home()
        time.sleep(home_settle_s)
        for arm in arms:
            print_joint_state(arm)

    if disable_prompt:
        arm_word = "Arms are" if len(arms) > 1 else "Arm is"
        while True:
            try:
                input(
                    f"{arm_word} still torque ON and holding. "
                    "Support/clear the arm(s), then press Enter to disable... "
                )
                break
            except KeyboardInterrupt:
                print(
                    "\nnot disabling yet; arm(s) are still holding. "
                    "Press Enter when it is safe to torque OFF."
                )

    for arm in arms:
        arm.disable()
