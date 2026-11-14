"""Pi0.5 checkpoint contract and runtime isolation; no robot IO."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lerobot.robots.igris_c.act_policy import OWNED, PolicyContract
from lerobot.robots.igris_c.igris_c import joint_names


def schema():
    names = [joint_names()[i] + ".pos" for i in OWNED]
    features = {k: {"shape": [17], "names": names} for k in ("observation.state", "action")}
    features["observation.images.head_cam"] = {"shape": [224, 224, 3]}
    cfg = {
        "type": "pi05",
        "n_obs_steps": 1,
        "n_action_steps": 15,
        "chunk_size": 50,
        "use_relative_actions": False,
        "action_feature_names": names,
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [17]},
            "observation.images.head_cam": {"type": "VISUAL", "shape": [3, 224, 224]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [17]}},
    }
    return cfg, {"fps": 15, "features": features}


class Pi05Contract(unittest.TestCase):
    def test_catalog_waits_for_owned_model_warmup_without_opening_a_session(self):
        from lerobot.robots.igris_c.act_catalog import ResidentModels

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models = ResidentModels(
                {"pi05": {"config": {"inference_server": str(root / "pending.sock")}}}, root
            )
            models.owned["pi05"] = SimpleNamespace(poll=lambda: None)
            with patch("lerobot.robots.igris_c.act_catalog.RemoteActInference") as connect:
                self.assertEqual(models.ensure("pi05")["status"], "loading")
                connect.assert_not_called()

    def test_loading_failure_never_exposes_a_ready_server_socket(self):
        from lerobot.robots.igris_c import act_server

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            root.chmod(0o700)
            identity = {
                "checkpoint": str(root),
                "device": "cpu",
                "temporal_ensemble_coeff": None,
                "head_cam_attention": False,
                "tactile_attention": False,
            }
            with (
                patch.object(act_server, "model_spec", return_value=(identity, {}, {})),
                patch.object(act_server, "ActInference", side_effect=RuntimeError("bad weights")),
                patch.object(act_server, "Listener") as listener,
                patch("torch.set_num_threads"),
                patch("torch.set_num_interop_threads"),
                self.assertRaisesRegex(RuntimeError, "bad weights"),
            ):
                act_server.serve({"inference_server": str(root / "test.sock")})
            listener.assert_not_called()

    def test_absolute_joint_mapping_and_training_letterbox(self):
        config, info = schema()
        contract = PolicyContract(config, info)
        np.testing.assert_array_equal(contract.action(np.arange(17)), np.arange(17))
        frame = np.full((720, 1280, 3), (255, 80, 20), np.uint8)
        obs = contract.observation(np.arange(31), {"head_cam": (frame, 1.0)}, now=1.01, state_at=1.0)
        image = obs["observation.images.head_cam"]
        self.assertEqual(image.shape, (224, 224, 3))
        self.assertTrue((image[:49] == 0).all())
        self.assertTrue((image[49:175] == (255, 80, 20)).all())
        self.assertTrue((image[175:] == 0).all())
        np.testing.assert_array_equal(obs["observation.state"], OWNED)
        # Saved action horizon remains untouched; runtime chooses a fresh prediction each call.
        self.assertEqual(config["n_action_steps"], 15)

    def test_relative_rtc_memory_and_wrong_axes_are_rejected(self):
        for field, value in (
            ("use_relative_actions", True),
            ("rtc_config", {}),
            ("use_visual_memory", True),
            ("use_proprioceptive_memory", True),
            ("action_feature_names", ["bad"] * 17),
            ("n_action_steps", 0),
            ("chunk_size", 2),
        ):
            with self.subTest(field=field):
                cfg, info = schema()
                cfg[field] = value
                with self.assertRaises(ValueError):
                    PolicyContract(cfg, info)

    def test_freshness_guard_is_unchanged(self):
        contract = PolicyContract(*schema())
        with self.assertRaises(TimeoutError):
            contract.observation(
                np.zeros(31), {"head_cam": (np.zeros((224, 224, 3), np.uint8), 1)}, now=1.16, state_at=1.16
            )

    def test_pi05_identity_requires_task_and_covers_tokenizer(self):
        from lerobot.robots.igris_c.act_server import model_spec

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg, info = schema()
            (root / "config.json").write_text(json.dumps(cfg))
            (root / "info.json").write_text(json.dumps(info))
            (root / "model.safetensors").write_bytes(b"weights")
            (root / "tokenizer").mkdir()
            token = root / "tokenizer/tokenizer.json"
            token.write_text("{}")
            runtime = {"checkpoint": str(root), "dataset_info": str(root / "info.json")}
            with self.assertRaisesRegex(ValueError, "task"):
                model_spec(runtime)
            runtime["dataset_task"] = "Pick up the box"
            first, _, _ = model_spec(runtime)
            self.assertEqual(model_spec(runtime)[0], first)
            token.write_text('{"version": 2}')
            second, _, _ = model_spec(runtime)
            self.assertNotEqual(first, second)
            third, _, _ = model_spec(runtime | {"dataset_task": "Different task"})
            self.assertNotEqual(second, third)
            self.assertIsNone(first["temporal_ensemble_coeff"])

    def test_runtime_loads_strictly_and_recomputes_from_current_observation(self):
        import torch

        from lerobot.policies.pi05 import modeling_pi05
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.robots.igris_c.act_runtime import ActInference

        calls = []

        class TinyPolicy(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
                self.weight = torch.nn.Parameter(torch.empty(1))
                self.model = torch.nn.Module()
                self.model.register_buffer("rotary", torch.tensor([0.123456789]), persistent=False)
                self.model.paligemma_with_expert = SimpleNamespace(
                    to_bfloat16_for_selected_params=lambda _: self.model.to(dtype=torch.bfloat16)
                )

            def reset(self):
                pass

            def select_action(self, batch):
                assert self.config.n_action_steps == 1
                calls.append(batch["task"])
                return batch["observation.state"] + self.weight

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg, info = schema()
            (root / "config.json").write_text(json.dumps(cfg))
            runtime_config = SimpleNamespace(use_amp=False)
            with (
                patch.object(PI05Config, "from_pretrained", return_value=runtime_config),
                patch.object(modeling_pi05, "PI05Policy", TinyPolicy),
                patch("safetensors.torch.load_file", return_value={"weight": torch.tensor([0.1])}),
                patch("safetensors.safe_open") as opened,
                patch(
                    "lerobot.policies.make_pre_post_processors", return_value=(lambda x: x, lambda x: x)
                ) as processors,
            ):
                opened.return_value.__enter__.return_value.metadata.return_value = {}
                inference = ActInference(root, info, "cpu", task="Pick up the box")
                self.assertEqual(inference.policy.model.rotary.dtype, torch.float32)
                self.assertEqual(inference.policy.model.rotary.item(), torch.tensor(0.123456789).item())
                for value in (0.0, 0.4):
                    observation = {"observation.state": np.full(17, value, np.float32)}
                    np.testing.assert_allclose(inference(observation), value + 0.1)
                self.assertEqual(calls, ["Pick up the box", "Pick up the box"])
                self.assertEqual(
                    processors.call_args.kwargs["preprocessor_overrides"]["tokenizer_processor"],
                    {"tokenizer_name": str(root / "tokenizer")},
                )
                with (
                    patch("safetensors.torch.load_file", return_value={"wrong_weight": torch.zeros(1)}),
                    self.assertRaisesRegex(RuntimeError, "state_dict"),
                ):
                    ActInference(root, info, "cpu", task="Pick up the box")


if __name__ == "__main__":
    unittest.main()
