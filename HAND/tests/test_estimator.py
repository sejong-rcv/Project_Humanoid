import unittest

from compliance_control.calibration import (
    BaselineBranch,
    BaselineModel,
    DirectionalLinearCalibration,
    TorqueCalibrationModel,
)
from compliance_control.config import FilterConfig, SignConfig
from compliance_control.estimator import ExternalTorqueEstimator
from compliance_control.models import MotionDirection


def make_estimator(filters=None, external_sign=-1):
    torque = TorqueCalibrationModel(
        DirectionalLinearCalibration(2.0, 0.01),
        DirectionalLinearCalibration(2.0, -0.01),
    )
    baseline = BaselineModel(
        BaselineBranch("lookup", [-1.0, 1.0], [0.01, 0.01]),
        BaselineBranch("lookup", [-1.0, 1.0], [-0.01, -0.01]),
    )
    return ExternalTorqueEstimator(
        torque,
        baseline,
        filters
        or FilterConfig(
            ema_alpha=1.0,
            torque_deadzone=0.0,
            maximum_external_torque=1.0,
            contact_on_threshold=0.1,
            contact_off_threshold=0.05,
        ),
        SignConfig(external_torque_sign=external_sign),
    )


class EstimatorTests(unittest.TestCase):
    def test_external_torque_sign_is_configurable_and_baseline_removed(self):
        negative = make_estimator(external_sign=-1)
        positive = make_estimator(external_sign=1)
        negative_value = negative.update(
            0.0, 0.2, 0.11, MotionDirection.CLOSE
        ).tau_external_raw
        positive_value = positive.update(
            0.0, 0.2, 0.11, MotionDirection.CLOSE
        ).tau_external_raw
        self.assertAlmostEqual(negative_value, -0.22)
        self.assertAlmostEqual(positive_value, 0.22)

    def test_ema_deadzone_and_contact_hysteresis(self):
        filters = FilterConfig(
            ema_alpha=0.5,
            torque_deadzone=0.02,
            maximum_external_torque=1.0,
            contact_on_threshold=0.10,
            contact_off_threshold=0.04,
        )
        estimate = make_estimator(filters=filters, external_sign=1)
        small = estimate.update(0, 0.2, 0.02, MotionDirection.CLOSE)
        self.assertEqual(small.tau_external_filtered, 0.0)
        self.assertFalse(small.contact)
        on = estimate.update(0, 0.2, 0.11, MotionDirection.CLOSE)
        self.assertGreater(on.tau_external_filtered, 0.1)
        self.assertTrue(on.contact)
        middle = estimate.update(0, 0.2, 0.03, MotionDirection.CLOSE)
        self.assertGreater(middle.tau_external_filtered, 0.04)
        self.assertTrue(middle.contact)
        for _ in range(6):
            off = estimate.update(0, 0.2, 0.0, MotionDirection.CLOSE)
        self.assertEqual(off.tau_external_filtered, 0.0)
        self.assertFalse(off.contact)

    def test_stationary_uses_previous_open_calibration_branch(self):
        estimate = make_estimator(external_sign=1)
        estimate.update(0.0, -0.2, 0.0, MotionDirection.OPEN)
        stationary = estimate.update(0.0, 0.0, 0.0, MotionDirection.STATIONARY)
        # Negative branch bias and free baseline are both -0.01, so residual is 0.
        self.assertAlmostEqual(stationary.tau_external_raw, 0.0)

    def test_contact_relief_can_freeze_approach_direction(self):
        estimate = make_estimator(external_sign=1)
        estimate.torque_calibration.negative.kt_eff_Nm_per_A = 3.0
        estimate.baseline.open.torques = [-0.02, -0.02]
        estimate.update(0.0, 0.2, 0.1, MotionDirection.CLOSE)
        frozen = estimate.update(
            0.0,
            -0.2,
            0.1,
            MotionDirection.OPEN,
            freeze_direction=True,
        )
        self.assertAlmostEqual(frozen.tau_external_raw, 0.2)
        switched = estimate.update(
            0.0,
            -0.2,
            0.1,
            MotionDirection.OPEN,
            freeze_direction=False,
        )
        self.assertAlmostEqual(switched.tau_external_raw, 0.31)


if __name__ == "__main__":
    unittest.main()
