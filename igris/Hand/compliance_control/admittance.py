from __future__ import annotations

from dataclasses import dataclass
import math

from .config import AdmittanceConfig, SafetyConfig
from .estimator import clamp


def critical_damping(
    active_stiffness: float, virtual_inertia: float, damping_ratio: float = 1.0
) -> float:
    if active_stiffness <= 0 or virtual_inertia <= 0 or damping_ratio < 0:
        raise ValueError("stiffness/inertia must be positive and damping ratio nonnegative")
    return 2.0 * damping_ratio * math.sqrt(active_stiffness * virtual_inertia)


@dataclass(frozen=True)
class AdmittanceStep:
    reference_position: float
    reference_velocity: float
    reference_acceleration: float


class Admittance1D:
    """Semi-implicit Euler integration of joint-space admittance.

    I_v qdd_r = K_q(q_d-q_r) - D_q qdot_r + tau_close + tau_ext
    """

    def __init__(self, config: AdmittanceConfig, safety: SafetyConfig) -> None:
        self.config = config
        self.safety = safety
        self.reference_position = 0.0
        self.reference_velocity = 0.0
        self.initialized = False

    @property
    def damping(self) -> float:
        if self.config.explicit_damping is not None:
            return self.config.explicit_damping
        return critical_damping(
            self.config.active_stiffness,
            self.config.virtual_inertia,
            self.config.damping_ratio,
        )

    def reset(self, position_rad: float) -> None:
        self.reference_position = position_rad
        self.reference_velocity = 0.0
        self.initialized = True

    def update(
        self, desired_position: float, external_mcp_torque: float, dt: float | None = None
    ) -> AdmittanceStep:
        if not self.initialized:
            self.reset(desired_position)
        step_dt = self.config.control_dt if dt is None else dt
        if step_dt <= 0 or not math.isfinite(step_dt):
            raise ValueError("control dt must be finite and positive")
        acceleration = (
            self.config.active_stiffness
            * (desired_position - self.reference_position)
            - self.damping * self.reference_velocity
            + self.config.closing_torque_bias
            + external_mcp_torque
        ) / self.config.virtual_inertia
        acceleration = clamp(
            acceleration,
            -self.safety.maximum_reference_acceleration,
            self.safety.maximum_reference_acceleration,
        )
        velocity = self.reference_velocity + step_dt * acceleration
        velocity = clamp(
            velocity,
            -self.safety.maximum_reference_velocity,
            self.safety.maximum_reference_velocity,
        )
        position = self.reference_position + step_dt * velocity
        position = clamp(
            position,
            desired_position - self.safety.maximum_compliance_offset,
            desired_position + self.safety.maximum_compliance_offset,
        )
        position = clamp(
            position, self.safety.minimum_position, self.safety.maximum_position
        )
        self.reference_position = position
        self.reference_velocity = velocity
        return AdmittanceStep(position, velocity, acceleration)
