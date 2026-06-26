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


def _exit_pose_for_arm(arm: PiperArm, exit_pose: str) -> np.ndarray:
    if exit_pose == "home":
        return np.asarray(arm.cfg.home, dtype=float)
    if exit_pose == "disable":
        return np.asarray(arm.cfg.disable_pose or arm.cfg.home, dtype=float)
    raise ValueError("exit_pose must be 'home' or 'disable'")


def _set_exit_pose_target(arm: PiperArm, exit_pose: str) -> None:
    if exit_pose == "home":
        arm.reset_to_home()
    elif exit_pose == "disable":
        arm.reset_to_disable_pose()
    else:
        raise ValueError("exit_pose must be 'home' or 'disable'")


def _return_pose_last_joint_first(arms: list[PiperArm], settle_s: float, exit_pose: str) -> None:
    """Move joints to an exit pose in j6 -> j1 order while keeping other joints at feedback."""
    if not arms:
        return

    targets: dict[PiperArm, np.ndarray] = {}
    for arm in arms:
        q_now = arm.get_joint_angles()
        if q_now is None:
            print(f"[{arm.name}] no joint feedback; falling back to direct {exit_pose} target")
            _set_exit_pose_target(arm, exit_pose)
            continue
        q_now = np.asarray(q_now, dtype=float)
        if q_now.shape != (6,):
            print(f"[{arm.name}] invalid joint feedback shape {q_now.shape}; falling back to direct {exit_pose} target")
            _set_exit_pose_target(arm, exit_pose)
            continue
        targets[arm] = q_now.copy()

    if not targets:
        time.sleep(settle_s)
        return

    pose_by_arm = {arm: _exit_pose_for_arm(arm, exit_pose) for arm in targets}
    per_joint_settle_s = settle_s / 6.0 if settle_s > 0.0 else 0.0
    for joint_index in range(5, -1, -1):
        joint_name = f"j{joint_index + 1}"
        for arm, target in targets.items():
            target[joint_index] = pose_by_arm[arm][joint_index]
            arm.set_target(target)
        names = ", ".join(arm.name for arm in targets)
        print(f"[{names}] returning {joint_name} to {exit_pose} pose")
        if per_joint_settle_s > 0.0:
            time.sleep(per_joint_settle_s)


def home_hold_then_disable(
    arms: Iterable[PiperArm],
    home_settle_s: float = 3.0,
    home_on_exit: bool = True,
    disable_prompt: bool = True,
    home_last_joint_first: bool = False,
    exit_pose: str = "home",
) -> None:
    """Return enabled arms to an exit pose, keep torque on, then disable after user OK."""
    arms = list(arms)
    if not arms:
        return

    if home_on_exit:
        if home_last_joint_first:
            _return_pose_last_joint_first(arms, home_settle_s, exit_pose)
        else:
            for arm in arms:
                print(f"[{arm.name}] returning to {exit_pose} pose before disable")
                _set_exit_pose_target(arm, exit_pose)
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
