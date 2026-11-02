"""GR00T joint mapping, saved normalization, fresh chunk decoding and sensor contract; no robot IO."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from lerobot.policies.groot.processor_groot import GrootN17ActionDecodeStep, GrootN17PackInputsStep
from lerobot.processor import (
    PolicyProcessorPipeline,
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from lerobot.robots.igris_c.act_policy import OWNED, PolicyContract
from lerobot.robots.igris_c.act_runtime import ActInference, make_sensors
from lerobot.robots.igris_c.groot_runtime import validate_groot_processors

ROOT = Path(__file__).resolve().parents[2]


def schema():
    info = json.loads((ROOT / "examples/igris/groot17_1kg40_dataset_info.json").read_text())
    config = {
        "type": "groot",
        "n_obs_steps": 1,
        "chunk_size": 16,
        "n_action_steps": 16,
        "embodiment_tag": "new_embodiment",
        "use_relative_actions": True,
        "action_decode_transform": None,
        "input_features": {"observation.state": {"type": "STATE", "shape": [17]}},
        "output_features": {"action": {"type": "ACTION", "shape": [17]}},
    }
    config["input_features"].update(
        {
            k: {"type": "VISUAL", "shape": [3, *v["shape"][:2]]}
            for k, v in info["features"].items()
            if k.startswith("observation.images.")
        }
    )
    return config, info


def processors(contract):
    stats = {"min": [-4.0] * 17, "max": [4.0] * 17, "q01": [-2.0] * 17, "q99": [2.0] * 17}
    relative = {
        "min": [[i * 0.1 - 1.0] * 17 for i in range(40)],
        "max": [[i * 0.1 + 3.0] * 17 for i in range(40)],
        "q01": [[99.0] * 17 for _ in range(40)],
        "q99": [[100.0] * 17 for _ in range(40)],
    }
    raw = {
        "state": {"single_arm": stats},
        "action": {"single_arm": stats},
        "relative_action": {"single_arm": relative},
    }
    modalities = {
        "state": {"modality_keys": ["single_arm"]},
        "action": {
            "modality_keys": ["single_arm"],
            "delta_indices": list(range(40)),
            "action_configs": [
                {"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT", "state_key": None}
            ],
        },
    }
    pack = GrootN17PackInputsStep(
        raw_stats=raw,
        modality_config=modalities,
        valid_action_horizon=16,
        use_percentiles=True,
        stats={"observation.state": {"min": stats["q01"], "max": stats["q99"]}},
        video_modality_keys=list(contract.images),
    )
    decode = GrootN17ActionDecodeStep(
        raw_stats=copy.deepcopy(raw),
        modality_config=copy.deepcopy(modalities),
        env_action_dim=17,
        use_percentiles=True,
        use_relative_action=True,
        pack_step=pack,
    )
    pre = PolicyProcessorPipeline([pack], to_transition=batch_to_transition, to_output=transition_to_batch)
    post = PolicyProcessorPipeline(
        [decode], to_transition=policy_action_to_transition, to_output=transition_to_policy_action
    )
    return pre, post, pack, decode


def test_named_axes_full_tactile_and_unresized_head():
    cfg, info = schema()
    contract = PolicyContract(cfg, info)
    assert contract.state_indices == contract.action_indices == OWNED
    frames = {k: (np.full(s, 127, np.uint8), 1.0) for k, s in contract.images.items()}
    obs = contract.observation(np.arange(31), frames, now=1.01, state_at=1.0)
    np.testing.assert_array_equal(obs["observation.state"], OWNED)
    assert obs["observation.images.head_cam"].shape == (720, 1280, 3)
    assert obs["observation.images.usb_tactile_left_heatmap"].shape == (120, 320, 3)
    with pytest.raises(TimeoutError):
        contract.observation(np.arange(31), frames, now=1.16, state_at=1.16)
    frames["usb_tactile_left_heatmap"] = (np.zeros((80, 320, 3), np.uint8), 1.0)
    with pytest.raises(ValueError, match="uncropped"):
        contract.observation(np.arange(31), frames, now=1.0, state_at=1.0)
    info["source_indices"]["action"][0] = 29
    with pytest.raises(ValueError, match="source indices"):
        PolicyContract(cfg, info)
    cfg, info = schema()
    info["fps"] = 30
    with pytest.raises(ValueError, match="15 Hz"):
        PolicyContract(cfg, info)


@pytest.mark.parametrize(
    "key,value",
    [
        ("use_relative_actions", False),
        ("n_action_steps", 1),
        ("embodiment_tag", "libero_sim"),
        ("action_decode_transform", "libero"),
    ],
)
def test_rejects_other_embodiments_or_semantics(key, value):
    cfg, info = schema()
    cfg[key] = value
    with pytest.raises(ValueError, match="GR00T"):
        PolicyContract(cfg, info)


def test_saved_percentile_state_and_per_timestep_minmax_decode():
    contract = PolicyContract(*schema())
    pre, post, pack, decode = processors(contract)
    validate_groot_processors(pre, post, contract)
    batch = pre({"observation.state": torch.ones(1, 17), "task": ["pick up box"]})
    torch.testing.assert_close(batch["state"][0, 0, :17], torch.full((17,), 0.5))
    torch.testing.assert_close(batch["state"][0, 0, 17:], torch.zeros(115))
    normalized = torch.zeros(1, 16, 17)
    normalized[0, 0, 0] = 2.0  # Saved decoder clips normalized outliers.
    absolute = post(normalized)
    expected = torch.arange(16).view(1, 16, 1) * 0.1 + torch.full((1, 16, 17), 2.0)
    expected[0, 0, 0] = 4.0
    torch.testing.assert_close(absolute, expected)
    with pytest.raises(NotImplementedError, match="full action chunk"):
        post(normalized[:, 0])
    decode.pack_step = None
    with pytest.raises(ValueError, match="contract differs"):
        validate_groot_processors(pre, post, contract)
    assert not pack.training


def test_runtime_repredicts_and_decodes_against_current_raw_state(tmp_path):
    cfg, info = schema()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    pre, post, _, _ = processors(PolicyContract(cfg, info))
    calls = []

    class TinyPolicy:
        config = SimpleNamespace(use_amp=False)

        def reset(self):
            calls.append("reset")

        def predict_action_chunk(self, batch):
            calls.append(batch["state"].clone())
            return torch.zeros(1, 16, 17)

        def select_action(self, batch):
            raise AssertionError("Relative actions must never use the step queue")

    with (
        patch("lerobot.robots.igris_c.groot_runtime.load_groot_policy", return_value=TinyPolicy()),
        patch("lerobot.policies.make_pre_post_processors", return_value=(pre, post)) as make,
    ):
        inference = ActInference(tmp_path, info, "cpu", task="pick up box")
        for state in (0.2, 0.6):
            observation = {"observation.state": np.full(17, state, np.float32)}
            np.testing.assert_allclose(inference(observation), state + 1.0)
            inference.reset()
        assert len(calls) == 5
        assert make.call_args.kwargs["preprocessor_overrides"]["groot_n1_7_vlm_encode_v1"] == {
            "model_name": str(tmp_path / "assets/vlm_processor"),
            "device": "cpu",
        }


def test_live_sensor_factory_keeps_all_twelve_rows_without_connecting():
    cfg = yaml.safe_load((ROOT / "examples/igris/act_inference_1kg40_groot17.yaml").read_text())
    contract = PolicyContract(*schema())
    sensors = {k: cfg[k] for k in ("cameras", "tactile", "ros2_bundle")}
    cameras, tactile, bundle = make_sensors(sensors, contract)
    assert len(cameras) == 3 and len(tactile) == 2
    assert [s.config.rows for s in bundle.tactile] == [12, 12]
    sensors["tactile"]["usb_tactile_left"]["rows"] = 8
    with pytest.raises(ValueError, match="tactile sensor layout"):
        make_sensors(sensors, contract)


def test_model_identity_covers_nested_tokenizer_stats_and_task(tmp_path):
    from lerobot.robots.igris_c.act_server import model_spec

    cfg, info = schema()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "info.json").write_text(json.dumps(info))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    assets = tmp_path / "assets/vlm_processor"
    assets.mkdir(parents=True)
    merges = assets / "merges.txt"
    merges.write_text("original")
    runtime = {
        "checkpoint": str(tmp_path),
        "dataset_info": str(tmp_path / "info.json"),
        "dataset_task": "pick up box",
    }
    first, _, _ = model_spec(runtime)
    merges.write_text("changed")
    second, _, _ = model_spec(runtime)
    assert first != second
    assert second != model_spec(runtime | {"dataset_task": "different task"})[0]
    for extra in ({"temporal_ensemble_coeff": 0.01}, {"head_cam_attention": True}, {"dataset_task": ""}):
        with pytest.raises(ValueError):
            model_spec(runtime | extra)


def test_unplugged_checkpoint_does_not_block_the_other_web_policies(monkeypatch, tmp_path):
    import importlib

    monkeypatch.syspath_prepend(str(ROOT / "examples/igris"))
    launcher = importlib.import_module("run_act_web")
    cfg = {
        "checkpoint": "/missing-t5-evo/checkpoint",
        "pregrasp_pose": str(ROOT / "examples/igris/init_pose_8125.json"),
    }
    missing = launcher.policy_descriptor(cfg, "GR00T unavailable")
    assert missing["status"] == "unavailable" and missing["images"] == {}
    assert "missing-t5-evo" in missing["error"]
    policies = launcher.load_catalog(ROOT / "examples/igris/act_web_policies.yaml")
    from lerobot.robots.igris_c.igris_c import joint_names

    model, info = schema()
    names = [joint_names()[axis] + ".pos" for axis in (0, 1, 2, *range(15, 29))]
    for feature in ("observation.state", "action"):
        info["features"][feature]["names"] = names
    model.update(type="act", n_action_steps=1, temporal_ensemble_coeff=0.01)
    (tmp_path / "config.json").write_text(json.dumps(model))
    (tmp_path / "info.json").write_text(json.dumps(info))
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"steps": []}))
    available = policies["ego_wrist"]["config"] | {
        "checkpoint": str(tmp_path), "dataset_info": str(tmp_path / "info.json")
    }
    existing = launcher.policy_descriptor(available, "ACT")
    assert existing["status"] == "unloaded" and len(existing["images"]) == 5, existing


def test_bundle_loader_translates_config_and_rejects_missing_weights(tmp_path):
    from safetensors.torch import save_file

    from lerobot.robots.igris_c.groot_runtime import load_groot_policy

    cfg, info = schema()
    cfg.update(dtype="float32", optimizer_fused=None)
    (tmp_path / "embodiment").mkdir()
    (tmp_path / "embodiment/embodiment_contract.json").write_text(
        json.dumps(
            {
                "joint_names": info["features"]["action"]["names"],
                "fps": 15,
                "state_dim": 17,
                "action_dim": 17,
                "provenance": {"source_indices_zero_based": info["source_indices"]},
            }
        )
    )

    class TinyPolicy(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.weight = torch.nn.Parameter(torch.zeros(1))

    with patch("lerobot.robots.igris_c.groot_runtime.BundledGrootPolicy", TinyPolicy):
        save_file({"weight": torch.tensor([2.0])}, tmp_path / "model.safetensors")
        policy = load_groot_policy(tmp_path, cfg, torch.device("cpu"))
        assert policy.weight.item() == 2 and not policy.weight.requires_grad
        assert policy.config.model_params_fp32
        assert policy.config.base_model_path == str(tmp_path / "assets/architecture")
        save_file({"wrong_key": torch.tensor([2.0])}, tmp_path / "model.safetensors")
        with pytest.raises(RuntimeError, match="Missing key"):
            load_groot_policy(tmp_path, cfg, torch.device("cpu"))
