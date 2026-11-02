"""Finite-duration joint skills with analytic speed and acceleration bounds."""

from dataclasses import dataclass
import numpy as np


@dataclass
class JointMove:
    start_q: np.ndarray
    target_q: np.ndarray
    started_at: float
    duration: float
    cancelled: bool = False

    @classmethod
    def start(cls, current_command, target, now, minimum_duration=1.0, max_velocity=0.75, max_acceleration=1.5):
        a, b = np.asarray(current_command, dtype=float), np.asarray(target, dtype=float)
        if a.shape != (17,) or b.shape != (17,) or not np.isfinite([a, b]).all():
            raise ValueError("JointMove requires two finite 17D vectors")
        if not np.isfinite([now, max_velocity, max_acceleration, minimum_duration]).all() or max_velocity <= 0 or max_acceleration <= 0 or minimum_duration <= 0:
            raise ValueError("Motion duration and bounds must be positive")
        delta = np.abs(b - a)
        duration = max(minimum_duration, float(np.max(1.875 * delta / max_velocity)),
                       float(np.sqrt(np.max((10 / np.sqrt(3)) * delta / max_acceleration))))
        return cls(a.copy(), b.copy(), float(now), duration)

    def poll(self, now):
        if self.cancelled:
            raise RuntimeError("Cancelled joint skill")
        if not np.isfinite(now):
            raise ValueError("Nonfinite motion timestamp")
        s = np.clip((now - self.started_at) / self.duration, 0, 1)
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        return self.start_q + blend * (self.target_q - self.start_q)

    def done(self, now):
        return now - self.started_at >= self.duration

    def cancel(self):
        self.cancelled = True


class CommandLimiter:
    def __init__(self, limits, max_velocity=1.0, max_acceleration=2.0):
        self.limits = np.asarray(limits, dtype=float)
        if self.limits.shape != (17, 2) or not np.isfinite(self.limits).all() or np.any(self.limits[:, 0] >= self.limits[:, 1]):
            raise ValueError("Expected ordered finite joint limits [17,2]")
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        if not np.isfinite([max_velocity, max_acceleration]).all() or min(max_velocity, max_acceleration) <= 0:
            raise ValueError("Positive finite velocity and acceleration bounds are required")
        self.q = self.velocity = None

    def reset(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (17,) or not np.isfinite(q).all():
            raise ValueError("Invalid initial command")
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            raise ValueError("Initial state is outside the model joint limits")
        self.q = q.copy()
        self.velocity = np.zeros(17)

    def step(self, target, dt):
        target = np.asarray(target, dtype=float)
        if target.shape != (17,) or not np.isfinite(target).all() or not 0 < dt <= 0.25:
            raise ValueError("Invalid target or command interval")
        target = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        # Reserve enough distance for this step and subsequent bounded braking.
        a = self.max_acceleration
        positive = np.sqrt((a * dt)**2 + 2 * a * np.maximum(self.limits[:, 1] - self.q, 0)) - a * dt
        negative = np.sqrt((a * dt)**2 + 2 * a * np.maximum(self.q - self.limits[:, 0], 0)) - a * dt
        lower = np.maximum.reduce([np.full(17, -self.max_velocity), -negative, self.velocity - a * dt])
        upper = np.minimum.reduce([np.full(17, self.max_velocity), positive, self.velocity + a * dt])
        if np.any(lower > upper + 1e-9):
            raise RuntimeError("Joint limiter cannot satisfy position and acceleration bounds")
        velocity = np.clip((target - self.q) / dt, lower, upper)
        proposed = self.q + velocity * dt
        bounded = np.clip(proposed, self.limits[:, 0], self.limits[:, 1])
        self.velocity = (bounded - self.q) / dt
        self.q = bounded
        return bounded.copy()
