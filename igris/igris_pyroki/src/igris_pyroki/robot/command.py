"""Compose arm targets without changing the captured frozen-axis command."""

from __future__ import annotations

import math

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES
from igris_pyroki.robot.types import CommandFrame, LowCmdSnapshot


def _monotonic_value(value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError("now_s must be finite and non-negative")
    return result


class CapturedCommandComposer:
    """Condition arm positions while preserving every captured frozen-axis field."""

    def __init__(
        self,
        capture: LowCmdSnapshot,
        *,
        velocity_limit_rad_s: float,
    ) -> None:
        if not isinstance(capture, LowCmdSnapshot):
            raise ValueError("capture must be a LowCmdSnapshot")
        limit = float(velocity_limit_rad_s)
        if not math.isfinite(limit) or limit <= 0.0:
            raise ValueError("velocity_limit_rad_s must be finite and positive")
        self._capture = capture
        self._velocity_limit_rad_s = limit
        self._last = CommandFrame(
            capture.q, capture.dq, capture.tau, capture.kp, capture.kd
        )
        self._last_update_s: float | None = None

    def initial_frame(self, *, now_s: float) -> CommandFrame:
        self._last_update_s = _monotonic_value(now_s)
        self._last = CommandFrame(
            self._capture.q,
            self._capture.dq,
            self._capture.tau,
            self._capture.kp,
            self._capture.kd,
        )
        return self.freeze_arms()

    def condition_arm_configuration(
        self,
        configuration: RobotConfiguration,
        *,
        now_s: float,
    ) -> CommandFrame:
        if not isinstance(configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        current_time = _monotonic_value(now_s)
        if self._last_update_s is None:
            raise RuntimeError("initial_frame() must be called before conditioning")
        if current_time < self._last_update_s:
            raise ValueError("now_s must not move backwards")

        maximum_delta = self._velocity_limit_rad_s * (
            current_time - self._last_update_s
        )
        q = self._last.q.copy()
        arm_delta = (
            configuration.q_sdk[ARM_SDK_INDICES] - q[ARM_SDK_INDICES]
        )
        q[ARM_SDK_INDICES] += np.clip(
            arm_delta, -maximum_delta, maximum_delta
        )
        dq = self._capture.dq.copy()
        tau = self._capture.tau.copy()
        dq[ARM_SDK_INDICES] = 0.0
        tau[ARM_SDK_INDICES] = 0.0
        self._last = CommandFrame(q, dq, tau, self._capture.kp, self._capture.kd)
        self._last_update_s = current_time
        return self.freeze_arms()

    def condition_arm_target(
        self,
        configuration: RobotConfiguration,
        *,
        now_s: float,
    ) -> CommandFrame:
        """Backward-compatible alias for direct configuration conditioning."""
        return self.condition_arm_configuration(configuration, now_s=now_s)

    def freeze_arms(self) -> CommandFrame:
        return CommandFrame(
            self._last.q,
            self._last.dq,
            self._last.tau,
            self._last.kp,
            self._last.kd,
        )

    def heartbeat(self, *, now_s: float) -> CommandFrame:
        """Advance the velocity-limit clock without changing the command."""
        current_time = _monotonic_value(now_s)
        if self._last_update_s is None:
            raise RuntimeError("initial_frame() must be called before heartbeat")
        if current_time < self._last_update_s:
            raise ValueError("now_s must not move backwards")
        self._last_update_s = current_time
        return self.freeze_arms()
