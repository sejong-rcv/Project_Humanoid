"""A turning robot's local axes must not be confused with world axes."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from analyze_omni import body_velocity, width


def test_measured_velocity_and_width_follow_robot_heading():
    t = np.linspace(0, 2, 101)
    q = np.tile([2**-.5, 0, 0, 2**-.5], (len(t), 1))
    pos = np.column_stack((-.04*t, .06*t, np.zeros(len(t))))
    np.testing.assert_allclose(body_velocity(t, pos, q), np.tile([.06, .04, 0], (len(t), 1)), atol=1e-10)
    feet = np.zeros((len(t), 2, 3))
    feet[:, 0, 0], feet[:, 1, 0] = -.12, .12
    np.testing.assert_allclose(width(feet, q), .24, atol=1e-10)
