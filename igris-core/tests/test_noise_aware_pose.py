import unittest

import cv2
import numpy as np

from igris_capture_control.noise_aware_pose import (
    NoiseProfile,
    degrade_render,
    robust_set_metrics,
    select_robust_pose_set,
)


class NoiseAwarePoseTests(unittest.TestCase):
    def test_degradation_is_deterministic_for_seed(self):
        image = np.full((48, 64, 3), 180, np.uint8)
        profile = NoiseProfile(pixel_shift_x=3, pixel_shift_y=-2)
        a = degrade_render(image, np.random.default_rng(17), profile)
        b = degrade_render(image, np.random.default_rng(17), profile)
        self.assertEqual(a, b)
        self.assertEqual(cv2.imdecode(np.frombuffer(a, np.uint8), cv2.IMREAD_COLOR).shape, image.shape)

    def test_metrics_count_missing_pose_as_zero_information(self):
        infos = np.zeros((2, 3, 12, 12))
        valid = np.array([[True, False, True], [True, True, True]])
        infos[0, valid[0]] = np.eye(12)
        infos[1, valid[1]] = 2 * np.eye(12)
        metrics = robust_set_metrics(infos, valid, [0, 1], min_required=2)
        self.assertEqual(metrics["valid_pose_count_min"], 1)
        self.assertAlmostEqual(metrics["probability_at_least_required"], 2 / 3)
        self.assertEqual(metrics["full_rank_probability"], 1.0)

    def test_selection_rejects_intermittent_high_information_pose(self):
        infos = np.zeros((3, 4, 12, 12))
        valid = np.array([
            [True, True, True, True],
            [True, False, False, False],
            [True, True, True, True],
        ])
        infos[0] = 2 * np.eye(12)
        infos[1, 0] = 100 * np.eye(12)
        infos[2] = np.eye(12)
        chosen = select_robust_pose_set(infos, valid, budget=1, min_valid_rate=0.75)
        self.assertEqual(chosen, [0])


if __name__ == "__main__":
    unittest.main()
