from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import ControllerConfig
from .profile import ComplianceProfile


@dataclass(frozen=True)
class ComplianceLimits:
    external_torque_Nm: float = 0.50
    current_A: float = 0.12
    pwm_raw: int = 90
    temperature_C: float = 40.0

    def validate(self, config: ControllerConfig) -> None:
        if not 0.05 <= self.external_torque_Nm <= config.safety.maximum_external_torque:
            raise ValueError(
                "external_torque_Nm must be between 0.05 and the controller "
                f"safety limit ({config.safety.maximum_external_torque:g})"
            )
        if not 0.0 < self.current_A <= config.safety.maximum_current:
            raise ValueError(
                "current_A must be positive and no greater than the "
                f"controller safety limit ({config.safety.maximum_current:g})"
            )
        maximum_pwm_raw = round(
            config.safety.maximum_pwm / config.units.pwm_ratio_per_count
        )
        if not 1 <= self.pwm_raw <= maximum_pwm_raw:
            raise ValueError(
                f"pwm_raw must be between 1 and {maximum_pwm_raw}"
            )
        if not 0.0 < self.temperature_C <= config.safety.maximum_temperature:
            raise ValueError(
                "temperature_C must be positive and no greater than the "
                f"controller safety limit ({config.safety.maximum_temperature:g})"
            )


@dataclass(frozen=True)
class ComplianceTuning:
    """Runtime admittance tuning without editing the controller JSON."""

    active_stiffness_Nm_per_rad: float = 2.0
    closing_torque_bias_Nm: float = 0.01
    damping_ratio: float = 1.0
    virtual_inertia: float = 0.02
    goal_pwm_raw: int = 80

    def apply(
        self, config: ControllerConfig, limits: ComplianceLimits
    ) -> None:
        if self.active_stiffness_Nm_per_rad <= 0:
            raise ValueError("active_stiffness_Nm_per_rad must be positive")
        if self.virtual_inertia <= 0:
            raise ValueError("virtual_inertia must be positive")
        if self.damping_ratio <= 0:
            raise ValueError("damping_ratio must be positive")
        if abs(self.closing_torque_bias_Nm) >= limits.external_torque_Nm:
            raise ValueError(
                "absolute closing_torque_bias_Nm must remain below the "
                "external torque limit"
            )
        if not 1 <= self.goal_pwm_raw <= limits.pwm_raw:
            raise ValueError(
                "goal_pwm_raw must be positive and no greater than the "
                "PWM safety limit"
            )
        config.admittance.active_stiffness = (
            self.active_stiffness_Nm_per_rad
        )
        config.admittance.closing_torque_bias = (
            self.closing_torque_bias_Nm
        )
        config.admittance.damping_ratio = self.damping_ratio
        config.admittance.virtual_inertia = self.virtual_inertia
        config.admittance.explicit_damping = None
        config.validate()


@dataclass(frozen=True)
class ComplianceTorqueSample:
    timestamp: float
    motor_id: int
    external_mcp_torque_Nm: float
    contact: bool
    controller_state: str
    position_raw: int
    current_A: float
    pwm_raw: int
    temperature_C: float

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "ComplianceTorqueSample":
        return cls(
            timestamp=float(row["timestamp"]),
            motor_id=int(row["motor_id"]),
            external_mcp_torque_Nm=float(row["tau_external_filtered"]),
            contact=bool(row["contact"]),
            controller_state=str(row["controller_state"]),
            position_raw=int(row["present_position_raw"]),
            current_A=float(row["current_A"]),
            pwm_raw=int(row["present_pwm_raw"]),
            temperature_C=float(row["temperature_C"]),
        )


@dataclass(frozen=True)
class ComplianceRunResult:
    completion_reason: str
    output: Path | None
    sample_count: int
    contact_detected: bool
    contact_position_raw: int | None
    final_position_raw: int
    peak_external_torque_Nm: float
    torque_enable_after: int
    bus_watchdog_after: int
    hardware_error_after: int

    @classmethod
    def from_summary(cls, summary: dict[str, object]) -> "ComplianceRunResult":
        contact_position = summary["contact_position_raw"]
        output_value = summary["output"]
        return cls(
            completion_reason=str(summary["completion_reason"]),
            output=None if output_value in (None, "") else Path(str(output_value)),
            sample_count=int(summary["sample_count"]),
            contact_detected=bool(summary["contact_detected"]),
            contact_position_raw=(
                None if contact_position is None else int(contact_position)
            ),
            final_position_raw=int(summary["final_position_raw"]),
            peak_external_torque_Nm=float(
                summary["peak_external_torque_Nm"]
            ),
            torque_enable_after=int(summary["torque_enable_after"]),
            bus_watchdog_after=int(summary["bus_watchdog_after"]),
            hardware_error_after=int(summary["hardware_error_after"]),
        )


TorqueCallback = Callable[[ComplianceTorqueSample], None]


def run_compliance(
    profile: str | Path = "config/gripper_id001_runtime.json",
    *,
    duration_s: float | None = None,
    forever: bool | None = None,
    limits: ComplianceLimits | None = None,
    tuning: ComplianceTuning | None = None,
    output: str | Path | None = None,
    overwrite: bool | None = None,
    on_torque: TorqueCallback | None = None,
) -> ComplianceRunResult:
    """Run one sustained hardware compliance session and return its result.

    ``forever=True`` keeps COMPLIANT_GRASP until interrupt or a safety stop.
    Calibration files are loaded once at start; replace them and restart to
    apply a new calibration.

    When the profile lists multiple joints, ``options.thumb`` / ``options.bimanual``
    select which joints run. A single active joint uses the legacy hardware
    path; two or more use the synchronized multi-joint runtime.

    ``on_torque`` is called synchronously at the control frequency. It should
    return quickly; raising from the callback aborts through the normal
    torque-disable and watchdog cleanup path.
    """

    operation = ComplianceProfile.load(profile)
    active = operation.active_joints()
    run_forever = operation.forever if forever is None else bool(forever)
    if run_forever:
        compliance_duration = 0.0
        total_duration = 0.0
    else:
        compliance_duration = (
            operation.compliance_duration_s
            if duration_s is None
            else float(duration_s)
        )
        total_duration = max(operation.duration_s, compliance_duration + 15.0)
    if output is not None:
        output_path: str | None = str(output)
    elif operation.output is None:
        output_path = None
    else:
        output_path = str(operation.output)

    if len(active) > 1 or operation.joints:
        return _run_multi(
            operation,
            active_count=len(active),
            total_duration=total_duration,
            compliance_duration=compliance_duration,
            run_forever=run_forever,
            limits=limits,
            tuning=tuning,
            output_path=output_path,
            overwrite=overwrite,
            on_torque=on_torque,
        )

    config = ControllerConfig.load(operation.controller_config)
    selected_limits = limits or ComplianceLimits(
        external_torque_Nm=operation.external_torque_limit_Nm,
        current_A=operation.current_limit_A,
        pwm_raw=operation.pwm_limit_raw,
        temperature_C=operation.temperature_limit_C,
    )
    selected_limits.validate(config)
    if tuning is not None:
        tuning.apply(config, selected_limits)
    result_holder: dict[str, object] = {}
    runtime_args = argparse.Namespace(
        hardware=True,
        confirm_hardware="RUN_SOFT_CONTACT_TEST",
        torque_calibration=str(operation.torque_calibration),
        baseline=str(operation.baseline),
        duration=total_duration,
        hold_duration=compliance_duration,
        forever=run_forever,
        maximum_travel_counts=operation.maximum_travel_counts,
        external_torque_limit=selected_limits.external_torque_Nm,
        current_limit=selected_limits.current_A,
        pwm_limit_raw=selected_limits.pwm_raw,
        goal_pwm_raw=(
            operation.goal_pwm_raw
            if tuning is None
            else tuning.goal_pwm_raw
        ),
        temperature_limit=selected_limits.temperature_C,
        maintain_compliance=True,
        output=output_path,
        overwrite=operation.overwrite if overwrite is None else overwrite,
        on_sample=(
            None
            if on_torque is None
            else lambda row: on_torque(ComplianceTorqueSample.from_row(row))
        ),
        result_holder=result_holder,
        quiet=True,
    )

    # Import lazily so the public types remain independent of argparse/CLI
    # startup and existing advanced commands can share the proven hardware loop.
    from .cli import _run_contact_test_acquire

    _run_contact_test_acquire(runtime_args, config)
    return ComplianceRunResult.from_summary(result_holder)


def _run_multi(
    operation: ComplianceProfile,
    *,
    active_count: int,
    total_duration: float,
    compliance_duration: float,
    run_forever: bool,
    limits: ComplianceLimits | None,
    tuning: ComplianceTuning | None,
    output_path: str | None,
    overwrite: bool | None,
    on_torque: TorqueCallback | None,
) -> ComplianceRunResult:
    del active_count
    primary = ControllerConfig.load(operation.active_joints()[0].controller_config)
    selected_limits = limits or ComplianceLimits(
        external_torque_Nm=operation.external_torque_limit_Nm,
        current_A=operation.current_limit_A,
        pwm_raw=operation.pwm_limit_raw,
        temperature_C=operation.temperature_limit_C,
    )
    selected_limits.validate(primary)
    goal_pwm = operation.goal_pwm_raw
    if tuning is not None:
        tuning.apply(primary, selected_limits)
        goal_pwm = tuning.goal_pwm_raw

    from .multi_runtime import run_multi_joint_compliance

    summary = run_multi_joint_compliance(
        operation,
        duration_s=total_duration,
        hold_duration_s=compliance_duration,
        forever=run_forever,
        external_torque_limit_Nm=selected_limits.external_torque_Nm,
        current_limit_A=selected_limits.current_A,
        pwm_limit_raw=selected_limits.pwm_raw,
        goal_pwm_raw=goal_pwm,
        temperature_limit_C=selected_limits.temperature_C,
        maximum_travel_counts=operation.maximum_travel_counts,
        maintain_compliance=True,
        output=output_path,
        overwrite=operation.overwrite if overwrite is None else overwrite,
        on_sample=(
            None
            if on_torque is None
            else lambda row: on_torque(ComplianceTorqueSample.from_row(row))
        ),
        quiet=True,
    )
    return ComplianceRunResult.from_summary(summary)
