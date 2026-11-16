"""Public-API-only bridge from accepted QP targets to an entered core Motion."""
from __future__ import annotations

import numpy as np

from igris_core import URDF_JOINT_NAMES

from .controller import TeleopState


class CoreMotionBridge:
    def __init__(self, motion, *, duration_s: float = 0.02):
        if not np.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        self.motion = motion
        self.duration_s = float(duration_s)

    def step(self, state: TeleopState):
        if not state.accepted:
            raise RuntimeError("QP target was not accepted: " + state.reason)
        if state.mode == "PAUSED":
            return self.motion.wait(self.duration_s, duration_unit="s")
        targets = {URDF_JOINT_NAMES[0]: float(state.q[0])}
        targets.update({URDF_JOINT_NAMES[index]: float(state.q[index]) for index in range(15, 29)})
        return self.motion.servo(targets, unit="rad", duration=self.duration_s, duration_unit="s")
