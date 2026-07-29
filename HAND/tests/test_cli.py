import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from compliance_control.api import (
    ComplianceLimits,
    ComplianceTuning,
    ComplianceTorqueSample,
    run_compliance,
)
from compliance_control.cli import _ensure_position_mode_ready, _parser
from compliance_control.config import ControllerConfig
from compliance_control.hardware import DynamixelSDKAdapter
from compliance_control.profile import ComplianceProfile


class CliTests(unittest.TestCase):
    def test_contact_overwrite_is_explicit_and_opt_in(self):
        base = [
            "contact-test-acquire",
            "--torque-calibration",
            "torque.json",
            "--baseline",
            "baseline.json",
        ]
        self.assertFalse(_parser().parse_args(base).overwrite)
        self.assertTrue(_parser().parse_args([*base, "--overwrite"]).overwrite)

    def test_normal_run_needs_only_profile(self):
        args = _parser().parse_args(["run", "--profile", "runtime.json"])
        self.assertEqual(args.command, "run")
        self.assertEqual(args.profile, "runtime.json")
        self.assertIsNone(args.duration)
        self.assertIsNone(args.output)

    def test_profile_resolves_paths_relative_to_itself(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile_path = root / "runtime.json"
            profile_path.write_text(
                """
                {
                  "controller_config": "controller.json",
                  "torque_calibration": "torque.json",
                  "baseline": "baseline.json"
                }
                """,
                encoding="utf-8",
            )
            profile = ComplianceProfile.load(profile_path)
            self.assertEqual(profile.controller_config, root / "controller.json")
            self.assertEqual(profile.torque_calibration, root / "torque.json")
            self.assertEqual(profile.baseline, root / "baseline.json")

    def test_position_mode_and_expired_watchdog_are_auto_recovered(self):
        class Adapter:
            mode = 16
            watchdog = -1

            def set_position_control_mode(self):
                self.mode = 3

            def set_bus_watchdog_for_test(self, value):
                self.watchdog = value

            def inspect(self):
                return {
                    "id": 1,
                    "torque_enable": 0,
                    "hardware_error_status": 0,
                    "operating_mode": self.mode,
                    "bus_watchdog": self.watchdog,
                }

        cfg = ControllerConfig()
        cfg.hardware.motor_id = 1
        adapter = Adapter()
        status, actions = _ensure_position_mode_ready(
            adapter, adapter.inspect(), cfg
        )
        self.assertEqual(status["operating_mode"], 3)
        self.assertEqual(status["bus_watchdog"], 0)
        self.assertEqual(
            actions, ["operating_mode:16->3", "bus_watchdog:-1->0"]
        )

    def test_torque_disable_recovers_stale_sdk_busy_state(self):
        class Port:
            is_using = True
            clear_count = 0

            def clearPort(self):
                self.clear_count += 1

        adapter = object.__new__(DynamixelSDKAdapter)
        adapter.port = Port()
        attempts = []

        def write(name, value):
            attempts.append((name, value))
            if len(attempts) == 1:
                raise RuntimeError(
                    "comm=-1000, device_error=0"
                )

        adapter._write_unsigned = write
        adapter._read = lambda name: 0
        adapter.disable_torque_safely(retries=2, retry_delay_s=0.0)
        self.assertEqual(len(attempts), 2)
        self.assertFalse(adapter.port.is_using)
        self.assertEqual(adapter.port.clear_count, 2)

    def test_public_api_passes_limits_emits_torque_and_returns_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = ControllerConfig()
            controller.signs.verified = True
            controller.hardware.device = "/dev/null"
            controller.hardware.baud_rate = 57600
            controller.hardware.motor_id = 1
            controller.safety.maximum_external_torque = 0.55
            controller.save(root / "controller.json")
            (root / "torque.json").write_text("{}", encoding="utf-8")
            (root / "baseline.json").write_text("{}", encoding="utf-8")
            profile = root / "runtime.json"
            profile.write_text(
                """
                {
                  "controller_config": "controller.json",
                  "torque_calibration": "torque.json",
                  "baseline": "baseline.json",
                  "external_torque_limit_Nm": 0.5,
                  "output": "out.csv"
                }
                """,
                encoding="utf-8",
            )
            received = []

            def fake_run(args, config):
                self.assertEqual(args.external_torque_limit, 0.4)
                self.assertEqual(args.current_limit, 0.1)
                self.assertEqual(args.pwm_limit_raw, 70)
                self.assertEqual(args.goal_pwm_raw, 65)
                self.assertEqual(args.temperature_limit, 35.0)
                self.assertEqual(config.admittance.active_stiffness, 4.0)
                self.assertEqual(config.admittance.closing_torque_bias, 0.02)
                row = {
                    "timestamp": 1.0,
                    "motor_id": 1,
                    "tau_external_filtered": -0.12,
                    "contact": True,
                    "controller_state": "COMPLIANT_GRASP",
                    "present_position_raw": 2300,
                    "current_A": 0.05,
                    "present_pwm_raw": 30,
                    "temperature_C": 25.0,
                }
                args.on_sample(row)
                args.result_holder.update(
                    {
                        "completion_reason": "compliance_window_complete",
                        "output": str(args.output),
                        "sample_count": 1,
                        "contact_detected": True,
                        "contact_position_raw": 2300,
                        "final_position_raw": 2300,
                        "peak_external_torque_Nm": 0.12,
                        "torque_enable_after": 0,
                        "bus_watchdog_after": 0,
                        "hardware_error_after": 0,
                    }
                )
                return 0

            with patch(
                "compliance_control.cli._run_contact_test_acquire",
                side_effect=fake_run,
            ):
                result = run_compliance(
                    profile,
                    duration_s=10,
                    limits=ComplianceLimits(0.4, 0.1, 70, 35.0),
                    tuning=ComplianceTuning(
                        active_stiffness_Nm_per_rad=4.0,
                        closing_torque_bias_Nm=0.02,
                        goal_pwm_raw=65,
                    ),
                    on_torque=received.append,
                )
            self.assertEqual(result.sample_count, 1)
            self.assertEqual(result.peak_external_torque_Nm, 0.12)
            self.assertEqual(len(received), 1)
            self.assertIsInstance(received[0], ComplianceTorqueSample)
            self.assertEqual(received[0].external_mcp_torque_Nm, -0.12)

    def test_tuning_rejects_nonpositive_stiffness_and_excessive_bias(self):
        config = ControllerConfig()
        limits = ComplianceLimits(external_torque_Nm=0.2)
        with self.assertRaisesRegex(ValueError, "stiffness"):
            ComplianceTuning(
                active_stiffness_Nm_per_rad=0.0
            ).apply(config, limits)
        with self.assertRaisesRegex(ValueError, "bias"):
            ComplianceTuning(
                closing_torque_bias_Nm=0.2
            ).apply(config, limits)
        with self.assertRaisesRegex(ValueError, "goal_pwm_raw"):
            ComplianceTuning(
                goal_pwm_raw=91
            ).apply(config, ComplianceLimits(pwm_raw=90))


if __name__ == "__main__":
    unittest.main()
