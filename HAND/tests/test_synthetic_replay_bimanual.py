import csv
import math
import tempfile
from pathlib import Path
import unittest

from compliance_control.bimanual import BimanualBalancer
from compliance_control.cli import main
from compliance_control.config import BimanualConfig, ControllerConfig
from compliance_control.models import RawMotorState
from compliance_control.simulation import run_synthetic, synthetic_calibrations
from compliance_control.torque_sensor import GeneralizedTorqueSensor


class SyntheticReplayBimanualTests(unittest.TestCase):
    def test_generalized_torque_sensor_exposes_bimanual_input(self):
        config = ControllerConfig()
        config.filters.ema_alpha = 1.0
        config.filters.torque_deadzone = 0.0
        torque, baseline = synthetic_calibrations()
        sensor = GeneralizedTorqueSensor(config, torque, baseline)
        sample = sensor.update(
            RawMotorState(
                timestamp=0.0,
                motor_id=1,
                present_position_raw=0,
                present_velocity_raw=0,
                present_current_raw=100,
                present_pwm_raw=0,
                input_voltage_raw=50,
                temperature_raw=25,
            )
        )
        self.assertEqual(sample.motor_id, 1)
        self.assertTrue(math.isfinite(sample.external_mcp_torque_Nm))

    def test_synthetic_free_space_contact_and_recovery(self):
        config = ControllerConfig()
        profile = [0.0] * 80 + [-0.08] * 120 + [0.0] * 100
        records = run_synthetic(config, steps=300, external_profile=profile)
        self.assertLess(
            max(abs(row.tau_external_filtered) for row in records[:50]), 1e-9
        )
        self.assertTrue(any(row.contact for row in records[100:200]))
        self.assertFalse(records[-1].contact)
        self.assertLessEqual(
            max(abs(row.tau_external_filtered) for row in records), 0.08 + 1e-9
        )
        self.assertTrue(
            all(
                config.safety.minimum_position
                <= row.goal_position_compliant
                <= config.safety.maximum_position
                for row in records
            )
        )

    def test_replay_reproduces_compliant_output(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.csv"
            output = Path(temp) / "replay.csv"
            self.assertEqual(
                main(["dry-run", "--steps", "100", "--output", str(source)]), 0
            )
            self.assertEqual(
                main(
                    [
                        "replay",
                        "--input",
                        str(source),
                        "--output",
                        str(output),
                        "--synthetic-calibration",
                    ]
                ),
                0,
            )
            with source.open() as left_stream, output.open() as right_stream:
                left = list(csv.DictReader(left_stream))
                right = list(csv.DictReader(right_stream))
            self.assertEqual(len(left), len(right))
            errors = [
                abs(
                    float(a["goal_position_compliant"])
                    - float(b["goal_position_compliant"])
                )
                for a, b in zip(left, right)
            ]
            self.assertAlmostEqual(max(errors), 0.0)

    def test_bimanual_common_differential_and_disabled_default(self):
        balancer = BimanualBalancer(BimanualConfig())
        result = balancer.update(0.1, 0.06, 0.02)
        self.assertAlmostEqual(result.common_load, 0.08)
        self.assertAlmostEqual(result.differential_load, 0.04)
        self.assertEqual(result.left_balance_offset, 0.0)
        self.assertEqual(result.right_balance_offset, 0.0)


if __name__ == "__main__":
    unittest.main()
