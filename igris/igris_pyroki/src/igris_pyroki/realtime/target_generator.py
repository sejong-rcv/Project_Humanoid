"""Deterministic velocity- and acceleration-limited arm position targets."""

from __future__ import annotations

from dataclasses import dataclass
import math
from threading import Lock

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES


def _positive(value: object, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return result


def _timestamp(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class TargetGeneratorConfig:
    rate_hz: float = 100.0
    max_arm_velocity_rad_s: float = 0.10
    max_arm_acceleration_rad_s2: float = 0.50
    source_stale_s: float = 0.050

    def __post_init__(self) -> None:
        for name in (
            "rate_hz",
            "max_arm_velocity_rad_s",
            "max_arm_acceleration_rad_s2",
            "source_stale_s",
        ):
            object.__setattr__(self, name, _positive(getattr(self, name), name))


@dataclass(frozen=True)
class GeneratedTarget:
    configuration: RobotConfiguration
    velocity_rad_s: np.ndarray
    source_sequence: int | None
    received_at_ns: int | None
    generated_at_ns: int
    holding: bool

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        velocity = np.array(self.velocity_rad_s, dtype=np.float64, copy=True)
        if velocity.shape != (31,) or not np.isfinite(velocity).all():
            raise ValueError("velocity_rad_s must contain 31 finite values")
        velocity.setflags(write=False)
        object.__setattr__(self, "velocity_rad_s", velocity)
        if self.source_sequence is not None:
            _timestamp(self.source_sequence, "source_sequence")
        if self.received_at_ns is not None:
            _timestamp(self.received_at_ns, "received_at_ns")
        _timestamp(self.generated_at_ns, "generated_at_ns")
        if type(self.holding) is not bool:
            raise ValueError("holding must be bool")


@dataclass(frozen=True)
class TargetGeneratorStatus:
    last_sequence: int | None
    holding: bool
    generator_lag_rad: float


class StreamingTargetGenerator:
    """Chase the latest arm goal at exact configured-rate ticks."""

    def __init__(self, config: TargetGeneratorConfig | None = None) -> None:
        self.config = config or TargetGeneratorConfig()
        self._lock = Lock()
        self._neutral: np.ndarray | None = None
        self._q: np.ndarray | None = None
        self._goal: np.ndarray | None = None
        self._velocity = np.zeros(31, dtype=np.float64)
        self._last_tick_ns: int | None = None
        self._goal_received_ns: int | None = None
        self._goal_bridge_age_ns = 0
        self._last_sequence: int | None = None
        self._holding = True

    def reset(self, neutral: RobotConfiguration, *, now_ns: int) -> None:
        if not isinstance(neutral, RobotConfiguration):
            raise ValueError("neutral must be a RobotConfiguration")
        timestamp = _timestamp(now_ns, "now_ns")
        with self._lock:
            self._neutral = neutral.q_sdk.copy()
            self._q = neutral.q_sdk.copy()
            self._goal = neutral.q_sdk.copy()
            self._velocity = np.zeros(31, dtype=np.float64)
            self._last_tick_ns = timestamp
            self._goal_received_ns = None
            self._goal_bridge_age_ns = 0
            self._last_sequence = None
            self._holding = True

    def accept(
        self,
        *,
        sequence: int,
        received_at_ns: int,
        bridge_age_ns: int,
        goal: RobotConfiguration,
        now_ns: int,
    ) -> None:
        sample_sequence = _timestamp(sequence, "sequence")
        received = _timestamp(received_at_ns, "received_at_ns")
        bridge_age = _timestamp(bridge_age_ns, "bridge_age_ns")
        now = _timestamp(now_ns, "now_ns")
        if now < received:
            raise ValueError("now_ns cannot be before received_at_ns")
        if not isinstance(goal, RobotConfiguration):
            raise ValueError("goal must be a RobotConfiguration")
        with self._lock:
            self._require_reset()
            if self._last_sequence is not None and sample_sequence <= self._last_sequence:
                raise ValueError("goal sequence must be strictly increasing")
            self._goal = goal.q_sdk.copy()
            self._goal_received_ns = received
            self._goal_bridge_age_ns = bridge_age
            self._last_sequence = sample_sequence
            age_ns = bridge_age + (now - received)
            self._holding = age_ns > int(self.config.source_stale_s * 1.0e9)

    def _require_reset(self) -> None:
        if self._q is None or self._neutral is None or self._goal is None:
            raise RuntimeError("target generator must be reset first")

    def step(self, *, now_ns: int) -> GeneratedTarget:
        now = _timestamp(now_ns, "now_ns")
        with self._lock:
            self._require_reset()
            assert self._last_tick_ns is not None
            assert self._q is not None
            assert self._goal is not None
            assert self._neutral is not None
            dt = (now - self._last_tick_ns) / 1_000_000_000.0
            expected_dt = 1.0 / self.config.rate_hz
            if not math.isclose(dt, expected_dt, rel_tol=0.0, abs_tol=1.0e-9):
                raise ValueError("target ticks must advance at configured rate")

            if self._goal_received_ns is None:
                stale = True
            else:
                lower_bound_age_ns = self._goal_bridge_age_ns + (
                    now - self._goal_received_ns
                )
                stale = lower_bound_age_ns > int(
                    self.config.source_stale_s * 1.0e9
                )
            error = self._goal[ARM_SDK_INDICES] - self._q[ARM_SDK_INDICES]
            desired = np.clip(
                error / dt,
                -self.config.max_arm_velocity_rad_s,
                self.config.max_arm_velocity_rad_s,
            )
            if stale:
                desired[:] = 0.0
            delta_velocity = self.config.max_arm_acceleration_rad_s2 * dt
            previous_velocity = self._velocity[ARM_SDK_INDICES]
            if not stale:
                acceleration = self.config.max_arm_acceleration_rad_s2
                braking_speed = np.maximum(
                    0.0,
                    -acceleration * dt
                    + np.sqrt(
                        (acceleration * dt) ** 2
                        + 2.0 * acceleration * np.abs(error)
                    ),
                )
                desired = np.sign(error) * np.minimum(
                    np.abs(desired), braking_speed
                )
            arm_velocity = np.clip(
                desired,
                previous_velocity - delta_velocity,
                previous_velocity + delta_velocity,
            )
            arm_step = arm_velocity * dt
            overshoot = np.abs(arm_step) > np.abs(error)
            arm_step = np.where(overshoot, error, arm_step)
            arm_velocity = np.where(overshoot, arm_step / dt, arm_velocity)
            self._q[ARM_SDK_INDICES] += arm_step
            self._q[FIXED_SDK_INDICES] = self._neutral[FIXED_SDK_INDICES]
            self._velocity[:] = 0.0
            self._velocity[ARM_SDK_INDICES] = arm_velocity
            self._last_tick_ns = now
            self._holding = stale
            return self._snapshot(now)

    def _snapshot(self, generated_at_ns: int) -> GeneratedTarget:
        assert self._q is not None
        return GeneratedTarget(
            configuration=RobotConfiguration.from_sdk(self._q),
            velocity_rad_s=self._velocity,
            source_sequence=self._last_sequence,
            received_at_ns=self._goal_received_ns,
            generated_at_ns=generated_at_ns,
            holding=self._holding,
        )

    def status(self) -> TargetGeneratorStatus:
        with self._lock:
            self._require_reset()
            assert self._q is not None
            assert self._goal is not None
            lag = float(
                np.max(
                    np.abs(
                        self._goal[ARM_SDK_INDICES]
                        - self._q[ARM_SDK_INDICES]
                    )
                )
            )
            return TargetGeneratorStatus(
                last_sequence=self._last_sequence,
                holding=self._holding,
                generator_lag_rad=lag,
            )
