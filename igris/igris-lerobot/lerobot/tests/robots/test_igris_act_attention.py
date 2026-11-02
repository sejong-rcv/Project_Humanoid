"""Attention diagnostics from the same forward pass; no robot or GPU access."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from lerobot.robots.igris_c import act_runtime


class AttentionTests(unittest.TestCase):
    def test_capture_selects_head_camera_tokens_without_changing_attention_output(self):
        from lerobot.robots.igris_c.act_attention import ImageAttention

        class Backbone(nn.Module):
            def forward(self, x):
                return {"feature_map": x}

        attention = nn.MultiheadAttention(8, 2, dropout=0).eval()
        model = SimpleNamespace(
            config=SimpleNamespace(
                image_features={"observation.images.tactile": None, "observation.images.head_cam": None},
                robot_state_feature=True,
                env_state_feature=None,
            ),
            backbone=Backbone(),
            decoder=SimpleNamespace(layers=[SimpleNamespace(multihead_attn=attention)]),
        )
        torch.manual_seed(21)
        query, key = torch.randn(3, 1, 8), torch.randn(10, 1, 8)
        with torch.inference_mode():
            expected = attention(query, key, key)
            capture = ImageAttention(model, ["head_cam", "tactile"])
            capture.clear()
            model.backbone(torch.zeros(1, 8, 1, 2))  # Tactile tokens before head_cam.
            model.backbone(torch.zeros(1, 8, 2, 3))
            actual = attention(query, key, key)
            maps = capture.read()
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        np.testing.assert_array_equal(maps["head_cam"], expected[1][0, 0, 4:].numpy().reshape(2, 3))
        np.testing.assert_array_equal(maps["tactile"], expected[1][0, 0, 2:4].numpy().reshape(1, 2))
        capture.clear()
        with self.assertRaisesRegex(RuntimeError, "attention"):
            capture.read()

    def test_overlay_is_rgb_and_invalid_maps_fail(self):
        from lerobot.robots.igris_c.act_attention import attention_overlay

        rgb = np.full((12, 16, 3), [50, 100, 150], dtype=np.uint8)
        grid = np.array([[0, 0.1], [0.2, 0.3]], np.float32)
        overlay = attention_overlay(rgb, grid)
        self.assertEqual(overlay.shape, rgb.shape)
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertFalse(np.array_equal(overlay, rgb))
        np.testing.assert_array_equal(attention_overlay(rgb, np.zeros((2, 2))), rgb)
        np.testing.assert_array_equal(rgb[0, 0], [50, 100, 150])
        for bad in (np.array([0.1]), np.array([[np.nan]]), np.array([[-0.1]]), np.ones((2, 2))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                attention_overlay(rgb, bad)

    def test_runtime_accepts_opt_in_without_requiring_attention_for_existing_callers(self):
        import inspect

        self.assertIn("head_cam_attention", inspect.signature(act_runtime.ActInference).parameters)
        self.assertIn("tactile_attention", inspect.signature(act_runtime.ActInference).parameters)

    def test_selection_and_map_validation_preserve_tactile_identity(self):
        from lerobot.robots.igris_c.act_attention import attention_image_names, validate_attention_maps

        images = {"head_cam": None, "tactile_right_heatmap": None, "tactile_left_heatmap": None}
        names = attention_image_names(images, tactile_attention=True)
        self.assertEqual(names, ["tactile_right_heatmap", "tactile_left_heatmap"])
        maps = {names[0]: [[0.1, 0.2]], names[1]: [[0.3, 0.05]]}
        validated = validate_attention_maps(maps, names)
        np.testing.assert_allclose(validated[names[1]], [[0.3, 0.05]])
        for bad in (
            {names[0]: maps[names[0]]},
            maps | {"head_cam": [[0.1]]},
            {names[0]: [[0.8]], names[1]: [[0.8]]},
        ):
            with self.assertRaisesRegex(ValueError, "attention"):
                validate_attention_maps(bad, names)
        with self.assertRaisesRegex(ValueError, "tactile"):
            attention_image_names({"head_cam": None}, tactile_attention=True)


if __name__ == "__main__":
    unittest.main()
