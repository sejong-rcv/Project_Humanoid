import math
import unittest

from compliance_control.config import ControllerConfig
from compliance_control.controller import ComplianceController
from compliance_control.models import ControllerState, RawMotorState
from compliance_control.simulation import synthetic_calibrations
from compliance_control.state_machine import GraspStateMachine
from compliance_control.units import raw_to_motor_state


def raw(timestamp=0.0, **overrides):
    data = dict(
        timestamp=timestamp,
        motor_id=1,
        present_position_raw=100,
        present_velocity_raw=0,
        present_current_raw=20,
        present_pwm_raw=10,
        input_voltage_raw=50,
        temperature_raw=30,
        communication_ok=True,
    )
    data.update(overrides)
    return RawMotorState(**data)


def make_controller():
    cfg = ControllerConfig()
    cfg.filters.ema_alpha = 1.0
    torque, baseline = synthetic_calibrations()
    return ComplianceController(cfg, torque, baseline)


class SafetyStateControllerTests(unittest.TestCase):
    def test_state_transitions_and_fault_latch(self):
        state = GraspStateMachine()
        self.assertIs(state.update("close", False), ControllerState.APPROACH)
        self.assertIs(state.update("close", False), ControllerState.SLOW_CLOSE)
        self.assertIs(state.update("close", True), ControllerState.CONTACT_DETECTED)
        self.assertIs(state.update("close", True), ControllerState.COMPLIANT_GRASP)
        self.assertIs(state.update("hold", True), ControllerState.HOLD)
        self.assertIs(state.update("release", False), ControllerState.RELEASE)
        self.assertIs(
            state.update("close", False, has_fault=True), ControllerState.FAULT
        )
        self.assertIs(state.update("open", False), ControllerState.FAULT)
        self.assertIs(state.reset_fault(), ControllerState.OPEN)

    def test_comply_remains_in_compliant_grasp_after_contact_clears(self):
        state = GraspStateMachine()
        state.update("close", False)
        state.update("close", False)
        self.assertIs(
            state.update("close", True), ControllerState.CONTACT_DETECTED
        )
        self.assertIs(
            state.update("comply", False), ControllerState.COMPLIANT_GRASP
        )
        self.assertIs(
            state.update("comply", False), ControllerState.COMPLIANT_GRASP
        )

    def test_measurement_timeout_stops_goal_updates(self):
        result = make_controller().update(raw(1.0), 0.5, now=1.2)
        self.assertIn("MEASUREMENT_TIMEOUT", result.record.safety_flags)
        self.assertEqual(result.record.controller_state, "FAULT")
        self.assertFalse(result.write_allowed)
        self.assertIsNone(result.goal_position_rad)

    def test_fault_inputs(self):
        cases = [
            ({"temperature_raw": 80}, "TEMPERATURE_LIMIT"),
            ({"present_current_raw": 600}, "CURRENT_LIMIT"),
            ({"present_pwm_raw": 800}, "PWM_LIMIT"),
            ({"communication_ok": False}, "COMMUNICATION_ERROR"),
            ({"present_position_raw": math.nan}, "NONFINITE_MEASUREMENT"),
        ]
        for overrides, expected in cases:
            with self.subTest(expected=expected):
                result = make_controller().update(raw(**overrides), 0.5)
                self.assertIn(expected, result.record.safety_flags)
                self.assertFalse(result.write_allowed)

    def test_control_period_overrun(self):
        control = make_controller()
        self.assertTrue(control.update(raw(0.0), 0.5).write_allowed)
        late = control.update(raw(0.2), 0.5)
        self.assertIn("CONTROL_PERIOD_OVERRUN", late.record.safety_flags)

    def test_missing_calibration_is_a_fault_not_a_placeholder_torque(self):
        from compliance_control.calibration import BaselineModel, TorqueCalibrationModel

        result = ComplianceController(
            ControllerConfig(), TorqueCalibrationModel(), BaselineModel()
        ).update(raw(), 0.5)
        self.assertIn("CALIBRATION_REQUIRED", result.record.safety_flags)
        self.assertFalse(result.write_allowed)

    def test_negative_closing_direction_classifies_motion(self):
        cfg = ControllerConfig()
        cfg.signs.closing_direction = -1
        moving = raw(present_velocity_raw=-10)
        self.assertEqual(
            raw_to_motor_state(moving, cfg).motion_direction.value, "close"
        )

    def test_contact_detection_can_be_gated_during_startup(self):
        control = make_controller()
        control.config.filters.torque_deadzone = 0.0
        control.config.filters.contact_on_threshold = 0.001
        control.config.filters.contact_off_threshold = 0.0005
        first = control.update(
            raw(0.00, present_current_raw=100),
            0.5,
            contact_detection_enabled=False,
        )
        second = control.update(
            raw(0.02, present_current_raw=100),
            0.5,
            contact_detection_enabled=False,
        )
        self.assertFalse(first.record.contact)
        self.assertFalse(second.record.contact)
        self.assertEqual(second.record.controller_state, "SLOW_CLOSE")
        armed = control.update(
            raw(0.04, present_current_raw=100),
            0.5,
            contact_detection_enabled=True,
        )
        self.assertTrue(armed.record.contact)
        self.assertEqual(armed.record.controller_state, "CONTACT_DETECTED")


if __name__ == "__main__":
    unittest.main()
