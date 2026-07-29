from __future__ import annotations

import math

from .admittance import Admittance1D
from .calibration import (
    BaselineModel,
    CalibrationRequiredError,
    TorqueCalibrationModel,
)
from .config import ControllerConfig
from .estimator import ExternalTorqueEstimator
from .models import (
    ControlRecord,
    ControlResult,
    ControllerState,
    RawMotorState,
)
from .safety import safety_flags
from .state_machine import GraspStateMachine
from .units import raw_to_motor_state


class ComplianceController:
    def __init__(
        self,
        config: ControllerConfig,
        torque_calibration: TorqueCalibrationModel,
        baseline: BaselineModel,
    ) -> None:
        config.validate()
        self.config = config
        self.estimator = ExternalTorqueEstimator(
            torque_calibration, baseline, config.filters, config.signs
        )
        self.admittance = Admittance1D(config.admittance, config.safety)
        self.state_machine = GraspStateMachine()
        self.previous_timestamp: float | None = None
        self.precontact_goal: float | None = None
        self.contact_anchor: float | None = None

    @property
    def calibrated(self) -> bool:
        return (
            self.estimator.torque_calibration.calibrated
            and self.estimator.baseline.calibrated
        )

    def reset_fault(self) -> None:
        self.state_machine.reset_fault()
        self.previous_timestamp = None
        self.contact_anchor = None

    def update(
        self,
        raw: RawMotorState,
        goal_position_original: float,
        command: str = "close",
        now: float | None = None,
        contact_detection_enabled: bool = True,
    ) -> ControlResult:
        state = raw_to_motor_state(raw, self.config)
        control_now = raw.timestamp if now is None else now
        sample_dt = (
            None
            if self.previous_timestamp is None
            else raw.timestamp - self.previous_timestamp
        )
        self.previous_timestamp = raw.timestamp
        flags = safety_flags(raw, state, self.config.safety, control_now, sample_dt)
        if sample_dt is not None and sample_dt <= 0:
            flags.append("NON_MONOTONIC_TIMESTAMP")
        if not math.isfinite(goal_position_original):
            flags.append("NONFINITE_GOAL")
        if not self.calibrated:
            flags.append("CALIBRATION_REQUIRED")

        tau_motor = tau_free = tau_raw = tau_filtered = 0.0
        contact = False
        if not flags:
            try:
                freeze_estimator_direction = self.state_machine.state in (
                    ControllerState.CONTACT_DETECTED,
                    ControllerState.COMPLIANT_GRASP,
                    ControllerState.HOLD,
                )
                estimate = self.estimator.update(
                    state.position_rad,
                    state.velocity_rad_s,
                    state.current_A,
                    state.motion_direction,
                    freeze_direction=freeze_estimator_direction,
                )
                tau_motor = estimate.tau_motor
                tau_free = estimate.tau_free
                tau_raw = estimate.tau_external_raw
                tau_filtered = estimate.tau_external_filtered
                if contact_detection_enabled:
                    contact = estimate.contact
                else:
                    # Startup at rest can differ from a direction-specific
                    # moving baseline. Do not latch contact until the caller
                    # has observed real motion in the intended direction.
                    self.estimator.contact = False
                    contact = False
                if abs(tau_filtered) > self.config.safety.maximum_external_torque:
                    flags.append("EXTERNAL_TORQUE_LIMIT")
            except (CalibrationRequiredError, ValueError):
                flags.append("CALIBRATION_REQUIRED")

        previous_state = self.state_machine.state
        controller_state = self.state_machine.update(command, contact, bool(flags))
        if controller_state is ControllerState.FAULT:
            compliant_goal = state.position_rad
            write_allowed = False
        else:
            dt = self.config.admittance.control_dt if sample_dt is None else sample_dt
            limited_original = self._limited_precontact_goal(
                state.position_rad, goal_position_original, controller_state, dt
            )
            if (
                controller_state is ControllerState.CONTACT_DETECTED
                and previous_state is not ControllerState.CONTACT_DETECTED
            ):
                self.contact_anchor = state.position_rad
                self.admittance.reset(state.position_rad)
            if controller_state in (
                ControllerState.CONTACT_DETECTED,
                ControllerState.COMPLIANT_GRASP,
                ControllerState.HOLD,
            ):
                # Freeze q_d at contact: HOLD never pushes the nominal goal farther
                # into the box.  The bias and generalized MCP load set equilibrium.
                desired = (
                    state.position_rad
                    if self.contact_anchor is None
                    else self.contact_anchor
                )
                compliant_goal = self.admittance.update(
                    desired, tau_filtered, dt
                ).reference_position
            else:
                compliant_goal = limited_original
                self.admittance.reset(compliant_goal)
                if controller_state in (ControllerState.OPEN, ControllerState.RELEASE):
                    self.contact_anchor = None
            write_allowed = True

        record = ControlRecord(
            timestamp=state.timestamp,
            motor_id=state.motor_id,
            present_position_raw=state.present_position_raw,
            position_rad=state.position_rad,
            present_velocity_raw=state.present_velocity_raw,
            velocity_rad_s=state.velocity_rad_s,
            present_current_raw=state.present_current_raw,
            current_A=state.current_A,
            present_pwm_raw=state.present_pwm_raw,
            pwm_ratio=state.pwm_ratio,
            input_voltage_V=state.input_voltage_V,
            temperature_C=state.temperature_C,
            motion_direction=state.motion_direction.value,
            goal_position_original=goal_position_original,
            goal_position_compliant=compliant_goal,
            tau_motor=tau_motor,
            tau_free=tau_free,
            tau_external_raw=tau_raw,
            tau_external_filtered=tau_filtered,
            generalized_grasp_load=tau_filtered,
            internal_position_mode=_operating_mode_name(
                self.config.hardware.operating_mode
            ),
            controller_state=controller_state.value,
            safety_flags=sorted(set(flags)),
            contact=contact,
        )
        return ControlResult(
            None if controller_state is ControllerState.FAULT else compliant_goal,
            record,
            write_allowed,
        )

    def _limited_precontact_goal(
        self,
        measured: float,
        requested: float,
        state: ControllerState,
        dt: float,
    ) -> float:
        if self.precontact_goal is None:
            self.precontact_goal = measured
        if state is ControllerState.APPROACH:
            speed = self.config.state_machine.approach_velocity
        elif state is ControllerState.SLOW_CLOSE:
            speed = self.config.state_machine.slow_close_velocity
        else:
            speed = self.config.state_machine.approach_velocity
        max_step = max(0.0, speed * dt)
        delta = requested - self.precontact_goal
        delta = min(max(delta, -max_step), max_step)
        self.precontact_goal += delta
        self.precontact_goal = min(
            max(self.precontact_goal, self.config.safety.minimum_position),
            self.config.safety.maximum_position,
        )
        return self.precontact_goal


def _operating_mode_name(mode: int | None) -> str:
    return {
        3: "position_control",
        5: "current_based_position_control",
    }.get(mode, "unverified")
