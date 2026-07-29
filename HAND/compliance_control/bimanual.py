from __future__ import annotations

from dataclasses import dataclass

from .config import BimanualConfig
from .estimator import clamp


@dataclass(frozen=True)
class BimanualLoad:
    common_load: float
    differential_load: float
    left_balance_offset: float
    right_balance_offset: float


class BimanualBalancer:
    """Optional balance layer using independently calibrated MCP loads."""

    def __init__(self, config: BimanualConfig) -> None:
        self.config = config
        self.left_offset = 0.0
        self.right_offset = 0.0

    def update(self, left_load: float, right_load: float, dt: float) -> BimanualLoad:
        common = 0.5 * (left_load + right_load)
        differential = left_load - right_load
        if self.config.enabled:
            target_left = clamp(
                -self.config.balance_gain_rad_per_Nm * differential,
                -self.config.maximum_balance_offset,
                self.config.maximum_balance_offset,
            )
            max_step = self.config.maximum_balance_velocity * dt
            self.left_offset += clamp(
                target_left - self.left_offset, -max_step, max_step
            )
            self.right_offset = -self.left_offset
        else:
            self.left_offset = self.right_offset = 0.0
        return BimanualLoad(
            common, differential, self.left_offset, self.right_offset
        )

