"""Bimanual (left + right) group control.

Holds two `PiperArm` handles and fans lifecycle / read / command calls out
to both. Used by bimanual teleop and the trajectory tests.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .arm import PiperArm
from .config import LEFT, RIGHT, ArmConfig


class BimanualPiper:
    def __init__(self, left: ArmConfig = LEFT, right: ArmConfig = RIGHT):
        self.left = PiperArm(left)
        self.right = PiperArm(right)
        self.arms: tuple[PiperArm, PiperArm] = (self.left, self.right)

    # ---- lifecycle (fan-out) ----
    def connect(self, feedback_timeout: float = 8.0) -> "BimanualPiper":
        for a in self.arms:
            a.connect(feedback_timeout)
        return self

    def enable(self, timeout: float = 5.0) -> bool:
        return all(a.enable(timeout) for a in self.arms)

    def disable(self) -> None:
        for a in self.arms:
            a.disable()

    def reset(self) -> None:
        for a in self.arms:
            a.reset()

    def disconnect(self) -> None:
        for a in self.arms:
            a.disconnect()

    # ---- state ----
    def get_joint_angles(self) -> dict[str, Optional[np.ndarray]]:
        return {a.name: a.get_joint_angles() for a in self.arms}

    # ---- motion ----
    def move_j(self, left_q, right_q) -> None:
        self.left.move_j(left_q)
        self.right.move_j(right_q)

    def reset_to_home(self) -> None:
        for a in self.arms:
            a.reset_to_home()

    def reset_to_disable_pose(self) -> None:
        for a in self.arms:
            a.reset_to_disable_pose()

    def __enter__(self) -> "BimanualPiper":
        return self.connect()

    def __exit__(self, *exc) -> None:
        try:
            self.disable()
        finally:
            self.disconnect()
