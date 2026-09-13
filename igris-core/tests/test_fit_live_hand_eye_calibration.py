import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.fit_live_hand_eye_calibration import (
    board_points,
    evaluate,
    inv,
    predicted_pixels,
    solve,
    tf,
)


class LiveHandEyeFitTests(unittest.TestCase):
    def test_synthetic_rigid_mounts_are_recovered(self):
        points = board_points()
        k = np.array([[608.0, 0.0, 324.0], [0.0, 607.0, 243.0], [0.0, 0.0, 1.0]])
        x = tf(Rotation.from_euler("xyz", [4.0, -3.0, 2.0], degrees=True).as_matrix(), [.03, -.02, .08])
        y = tf(Rotation.from_euler("xyz", [-8.0, 5.0, 12.0], degrees=True).as_matrix(), [.02, .04, -.03])
        x0 = tf(Rotation.from_euler("xyz", [3.0, -2.0, 1.0], degrees=True).as_matrix(), [.025, -.016, .074])
        y0 = tf(Rotation.from_euler("xyz", [-7.0, 4.0, 11.0], degrees=True).as_matrix(), [.017, .036, -.025])
        samples = []
        for i in range(8):
            z = tf(
                Rotation.from_euler("xyz", [-15 + 4 * i, 10 - 3 * i, -8 + 5 * i], degrees=True).as_matrix(),
                [-.08 + .015 * i, -.07 + .008 * (i % 3), .38 + .012 * i],
            )
            sample = {
                "id": f"s{i}",
                "pose_id": f"p{i}",
                "role": "fit_primary",
                "F": x @ z @ inv(y),
                "ids": np.arange(len(points), dtype=np.int32),
                "pixels": None,
                "K": k,
                "D": np.zeros(5),
                "Z_observed": z,
                "pnp_rms_px": 0.0,
            }
            sample["pixels"] = predicted_pixels(sample, x, y, points)
            samples.append(sample)
        fit = solve(samples, x0, y0, points)
        metrics = evaluate(samples, fit, points)
        self.assertLess(metrics["pixel_rms"], 1e-8)
        self.assertTrue(np.allclose(fit["X"], x, atol=1e-9))
        self.assertTrue(np.allclose(fit["Y"], y, atol=1e-9))


if __name__ == "__main__":
    unittest.main()
