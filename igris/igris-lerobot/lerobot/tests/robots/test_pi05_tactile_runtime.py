"""T5 Pi0.5 image and inference contracts without hardware connections."""

import copy
import json
import tempfile
from pathlib import Path
from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
from draccus.utils import DecodingError
import numpy as np
import torch

from lerobot.robots.igris_c.act_policy import OWNED, PolicyContract
from lerobot.robots.igris_c.act_runtime import ActInference, make_sensors, load_pi05_runtime_config
from lerobot.robots.igris_c.igris_c import joint_names


def schema():
    names = [joint_names()[i] + ".pos" for i in OWNED]
    images = ["head_cam", "left_cam", "right_cam", "tactile_left_heatmap", "tactile_right_heatmap"]
    inputs = {"observation.state": {"type": "STATE", "shape": [17]}}
    features = {key: {"shape": [17], "names": names} for key in ("observation.state", "action")}
    for name in images:
        inputs[f"observation.images.{name}"] = {"type": "VISUAL", "shape": [3, 224, 224]}
        features[f"observation.images.{name}"] = {"shape": [224, 224, 3]}
    config = dict(type="pi05", n_obs_steps=1, n_action_steps=15, chunk_size=50,
                  action_feature_names=names, input_features=inputs,
                  output_features={"action": {"type": "ACTION", "shape": [17]}})
    return config, dict(fps=15, features=features, pi05_tactile_padding=[120, 320])


class TactileContractTest(unittest.TestCase):
    def observation(self, frame):
        contract = PolicyContract(*schema())
        images = {name: (frame if "tactile" in name else np.full((480, 640, 3), 80, np.uint8), 1.0)
                  for name in contract.images}
        return contract.observation(np.arange(31), images, now=1.01, state_at=1.0)

    def test_eight_row_tactile_keeps_all_cells_in_training_canvas(self):
        frame = np.arange(80 * 320 * 3, dtype=np.uint8).reshape(80, 320, 3)
        result = self.observation(frame)
        expected = np.zeros((224, 224, 3), np.uint8)
        padded = np.pad(frame, ((20, 20), (0, 0), (0, 0)))
        expected[70:154] = cv2.resize(padded, (224, 84), interpolation=cv2.INTER_LINEAR)
        for side in ("left", "right"):
            np.testing.assert_array_equal(result[f"observation.images.tactile_{side}_heatmap"], expected)
        np.testing.assert_array_equal(result["observation.state"], OWNED)

    def test_twelve_row_tactile_is_not_cropped_or_padded_twice(self):
        frame = np.full((120, 320, 3), 255, np.uint8)
        result = self.observation(frame)["observation.images.tactile_left_heatmap"]
        self.assertTrue((result[70:154] == 255).all())
        self.assertTrue((result[:70] == 0).all())
        self.assertTrue((result[154:] == 0).all())

    def test_wrong_native_layout_is_rejected(self):
        for shape in ((224, 224, 3), (80, 160, 3), (100, 320, 3)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "tactile layout"):
                self.observation(np.zeros(shape, np.uint8))

    def test_padding_metadata_cannot_silently_change_canvas(self):
        config, info = schema()
        for padding in ([80, 320], [120, 640]):
            with self.subTest(padding=padding), self.assertRaisesRegex(ValueError, "padding"):
                PolicyContract(config, info | {"pi05_tactile_padding": padding})

    def test_sensor_construction_accepts_only_declared_native_layout(self):
        contract = PolicyContract(*schema())
        cameras = {name: {"type": "ros2", "topic": f"/{name}", "width": 640, "height": 480, "fps": 15}
                   for name in ("head_cam", "left_cam", "right_cam")}
        tactile = {name: {"topic": f"/{name}", "rows": 8, "cols": 32}
                   for name in ("tactile_left", "tactile_right")}
        cfg = dict(cameras=cameras, tactile=tactile)
        with patch("lerobot.cameras.utils.make_cameras_from_configs", side_effect=lambda x: {
            key: SimpleNamespace(config=value) for key, value in x.items()
        }), patch("lerobot.robots.igris_c.tactile.make_tactile_sensors", side_effect=lambda x: {
            key: SimpleNamespace(config=value) for key, value in x.items()
        }):
            c, t, bundle = make_sensors(cfg, contract)
            self.assertEqual(len(c), 3)
            self.assertEqual(len(t), 2)
            self.assertIsNone(bundle)
            cfg = copy.deepcopy(cfg)
            cfg["tactile"]["tactile_left"]["cols"] = 16
            with self.assertRaises(DecodingError):
                make_sensors(cfg, contract)


class Pi05ConfigCompatibilityTest(unittest.TestCase):
    def load(self, extra):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokenizer").mkdir()
            cfg, _ = schema()
            cfg.update(text_tokenizer_name="google/paligemma-3b-pt-224", optimizer_fused=True)
            cfg.update(extra)
            (root / "config.json").write_text(json.dumps(cfg))
            result = load_pi05_runtime_config(root)
            self.assertEqual(json.loads((root / "config.json").read_text()), cfg)
            return result

    def test_export_fields_translate_without_editing_checkpoint(self):
        config = self.load({})
        self.assertEqual(config.chunk_size, 50)
        self.assertEqual(config.n_action_steps, 15)
        self.assertEqual(config.input_features["observation.state"].shape, (17,))

    def test_unknown_fields_still_fail_closed(self):
        with self.assertRaises(DecodingError):
            self.load({"new_action_semantics": True})

    def test_different_tokenizer_is_not_silently_replaced(self):
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            self.load({"text_tokenizer_name": "different/tokenizer"})


class Pi05FreshnessTest(unittest.TestCase):
    def test_diagnostics_measure_chunk_generation_and_detect_cached_action(self):
        class Policy:
            config = SimpleNamespace(use_amp=False, n_action_steps=2, chunk_size=50)

            def reset(self):
                self.queue = deque()

            def predict_action_chunk(self, batch):
                return batch["observation.state"][:, None, :].expand(-1, 50, -1)

            def select_action(self, batch):
                if not self.queue:
                    self.queue.extend(self.predict_action_chunk(batch)[:, :2].unbind(1))
                return self.queue.popleft()

        inference = ActInference.__new__(ActInference)
        inference.policy = Policy()
        inference.contract = PolicyContract(*schema())
        inference.device = torch.device("cpu")
        inference.task = "Pick up the stacked boxes with both hands and place them on the left"
        inference.pre = inference.post = lambda value: value
        inference.attention_capture = None
        inference._install_forward_diagnostics()
        inference.reset()
        for value, source, count in ((0.0, "fresh_forward", 1), (0.1, "cached_action_chunk", 1),
                                    (0.2, "fresh_forward", 2)):
            inference({"observation.state": np.full(17, value, np.float32)})
            self.assertEqual(inference.last_diagnostics["output_source"], source)
            self.assertEqual(inference.last_diagnostics["forward_count"], count)


if __name__ == "__main__":
    unittest.main()
