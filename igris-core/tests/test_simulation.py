import unittest
import numpy as np
from igris_capture_control.simulation import quintic, SimServiceError


class SimulationTests(unittest.TestCase):
    def test_blend_starts_and_ends_at_rest(self):
        for t, target in ((0., 0.), (2., 1.), (3., 1.)):
            q, dq = quintic(np.zeros(31), np.ones(31), t, 2.)
            np.testing.assert_allclose(q, target)
            np.testing.assert_allclose(dq, 0.)

    def test_blend_velocity_matches_position_derivative(self):
        q, dq = quintic(np.zeros(31), np.ones(31), .7, 2.)
        a, _ = quintic(np.zeros(31), np.ones(31), .7-1e-6, 2.)
        b, _ = quintic(np.zeros(31), np.ones(31), .7+1e-6, 2.)
        np.testing.assert_allclose(dq, (b-a)/2e-6, rtol=1e-7)
        self.assertTrue(np.all((q > 0.) & (q < 1.)))


if __name__ == '__main__': unittest.main()
