import unittest

from compliance_control.admittance import Admittance1D, critical_damping
from compliance_control.config import AdmittanceConfig, SafetyConfig


def make_admittance():
    config = AdmittanceConfig(
        virtual_inertia=0.1,
        active_stiffness=2.0,
        damping_ratio=1.0,
        control_dt=0.002,
    )
    safety = SafetyConfig(
        minimum_position=-2.0,
        maximum_position=2.0,
        maximum_compliance_offset=1.0,
        maximum_reference_velocity=10.0,
        maximum_reference_acceleration=100.0,
    )
    return Admittance1D(config, safety)


class AdmittanceTests(unittest.TestCase):
    def test_critical_damping(self):
        self.assertAlmostEqual(critical_damping(8.0, 0.5, 1.0), 4.0)
        self.assertAlmostEqual(critical_damping(8.0, 0.5, 0.5), 2.0)

    def test_semi_implicit_equilibrium_recovery_and_opposite_force(self):
        controller = make_admittance()
        controller.reset(0.0)
        for _ in range(5000):
            result = controller.update(0.0, 0.2)
        self.assertAlmostEqual(result.reference_position, 0.1, delta=1e-4)
        for _ in range(5000):
            result = controller.update(0.0, 0.0)
        self.assertAlmostEqual(result.reference_position, 0.0, delta=1e-4)
        for _ in range(5000):
            result = controller.update(0.0, -0.2)
        self.assertAlmostEqual(result.reference_position, -0.1, delta=1e-4)

    def test_acceleration_velocity_offset_and_joint_limits(self):
        config = AdmittanceConfig(
            virtual_inertia=0.01,
            active_stiffness=10.0,
            explicit_damping=0.0,
            control_dt=1.0,
        )
        safety = SafetyConfig(
            minimum_position=-0.2,
            maximum_position=0.2,
            maximum_compliance_offset=0.1,
            maximum_reference_velocity=0.03,
            maximum_reference_acceleration=0.04,
        )
        controller = Admittance1D(config, safety)
        controller.reset(0.0)
        result = controller.update(0.15, 100.0)
        self.assertEqual(result.reference_acceleration, 0.04)
        self.assertEqual(result.reference_velocity, 0.03)
        # Offset saturation is applied after integration, as specified.
        self.assertAlmostEqual(result.reference_position, 0.05)
        for _ in range(10):
            result = controller.update(0.15, 100.0)
        self.assertLessEqual(result.reference_position, 0.2)


if __name__ == "__main__":
    unittest.main()
