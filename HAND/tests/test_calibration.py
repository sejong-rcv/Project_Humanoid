import unittest
from pathlib import Path
import tempfile

from compliance_control.calibration import (
    BaselineBranch,
    BaselineModel,
    TorqueCalibrationModel,
)
from compliance_control.cli import main
from compliance_control.models import MotionDirection


class CalibrationTests(unittest.TestCase):
    def test_directional_current_to_torque_and_fit(self):
        model = TorqueCalibrationModel.fit(
            [
                (0.0, 0.01, MotionDirection.CLOSE),
                (0.2, 0.11, MotionDirection.CLOSE),
                (-0.2, -0.12, MotionDirection.OPEN),
                (0.0, -0.02, MotionDirection.OPEN),
            ]
        )
        self.assertAlmostEqual(model.evaluate(0.1, MotionDirection.CLOSE), 0.06)
        self.assertAlmostEqual(model.evaluate(-0.1, MotionDirection.OPEN), -0.07)

    def test_lookup_interpolation_is_linear_and_clamped(self):
        branch = BaselineBranch(
            method="lookup", positions=[0.0, 1.0, 2.0], torques=[0.0, 2.0, 4.0]
        )
        self.assertEqual(branch.evaluate(-1.0), 0.0)
        self.assertAlmostEqual(branch.evaluate(0.25), 0.5)
        self.assertEqual(branch.evaluate(3.0), 4.0)

    def test_baseline_selects_close_open_and_previous_at_rest(self):
        baseline = BaselineModel(
            close=BaselineBranch("lookup", [0.0, 1.0], [1.0, 1.0]),
            open=BaselineBranch("lookup", [0.0, 1.0], [-2.0, -2.0]),
        )
        self.assertEqual(baseline.evaluate(0.5, 0.2, 0.01), 1.0)
        self.assertEqual(baseline.evaluate(0.5, 0.0, 0.01), 1.0)
        self.assertEqual(baseline.evaluate(0.5, -0.2, 0.01), -2.0)
        self.assertEqual(baseline.evaluate(0.5, 0.0, 0.01), -2.0)

    def test_lookup_and_polynomial_baseline_fit(self):
        samples = []
        for direction, offset in (
            (MotionDirection.CLOSE, 0.1),
            (MotionDirection.OPEN, -0.1),
        ):
            for index in range(10):
                position = index / 9
                samples.append((position, 2.0 * position + offset, direction))
        lookup = BaselineModel.fit_lookup(samples, bins=5)
        self.assertTrue(lookup.calibrated)
        polynomial = BaselineModel.fit_polynomial(samples, degree=1)
        self.assertAlmostEqual(polynomial.close.evaluate(0.4), 0.9)
        self.assertAlmostEqual(polynomial.open.evaluate(0.4), 0.7)

    def test_free_calibrate_cli_dispatch(self):
        torque = TorqueCalibrationModel.fit(
            [
                (0.0, 0.0, MotionDirection.CLOSE),
                (0.1, 0.2, MotionDirection.CLOSE),
                (0.0, 0.0, MotionDirection.OPEN),
                (-0.1, -0.2, MotionDirection.OPEN),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torque_path = root / "torque.json"
            input_path = root / "free.csv"
            output_path = root / "baseline.json"
            torque.save(torque_path)
            input_path.write_text(
                "position_rad,current_A,direction\n"
                "0.0,0.01,close\n"
                "1.0,0.02,close\n"
                "0.0,-0.01,open\n"
                "1.0,-0.02,open\n",
                encoding="utf-8",
            )
            self.assertEqual(
                main(
                    [
                        "free-calibrate",
                        "--input",
                        str(input_path),
                        "--torque-calibration",
                        str(torque_path),
                        "--bins",
                        "2",
                        "--output",
                        str(output_path),
                    ]
                ),
                0,
            )
            self.assertTrue(BaselineModel.load(output_path).calibrated)


if __name__ == "__main__":
    unittest.main()
