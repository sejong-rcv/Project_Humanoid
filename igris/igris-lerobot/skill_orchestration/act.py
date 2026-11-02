"""Keep both policies resident; reset inference history at every skill entry."""

from contextlib import nullcontext
from pathlib import Path
import sys
import time

import numpy as np


def use_runtime(path):
    path = Path(path).resolve()
    loaded = sys.modules.get("lerobot")
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(path):
        raise RuntimeError("A different LeRobot runtime is already imported")
    sys.path.insert(0, str(path))


class PolicyBank:
    def __init__(self, checkpoints, runtime, device="cpu", gpu_budget_gib=1.0):
        use_runtime(runtime)
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action

        if set(checkpoints) != {"pick", "place"}:
            raise ValueError("Exactly one pick and one place checkpoint are required")
        self.device = device
        self.policies, self.pre, self.post = {}, {}, {}
        self.active = None
        self.last_action = {}
        self.calls = {key: 0 for key in checkpoints}
        self.resets = {key: 0 for key in checkpoints}
        self.timings = []
        torch.set_num_threads(4)
        if device.startswith("cuda"):
            torch.cuda.init()
            free, total = torch.cuda.mem_get_info()
            if free < (gpu_budget_gib + 1.5) * 1024**3:
                raise MemoryError(f"Free VRAM {free / 1024**3:.3f} GiB cannot fit {gpu_budget_gib} GiB inference plus 1.5 GiB headroom")
            torch.cuda.set_per_process_memory_fraction(gpu_budget_gib * 1024**3 / total)
            torch.backends.cudnn.benchmark = False
        for skill, checkpoint in checkpoints.items():
            checkpoint = Path(checkpoint).resolve(strict=True)
            config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
            config.device = "cpu"
            policy = ACTPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True)
            if tuple(config.input_features["observation.state"].shape) != (17,):
                raise ValueError("Expected 17D state")
            if tuple(config.output_features["action"].shape) != (17,) or len(config.image_features) != 5:
                raise ValueError("Expected 17D action and five cameras")
            self.policies[skill] = policy.to(device).eval()
            self.pre[skill] = PolicyProcessorPipeline.from_pretrained(
                checkpoint, config_filename="policy_preprocessor.json",
                overrides={"device_processor": {"device": device}},
            )
            self.post[skill] = PolicyProcessorPipeline.from_pretrained(
                checkpoint, config_filename="policy_postprocessor.json",
                to_transition=policy_action_to_transition, to_output=transition_to_policy_action,
            )
        self.camera_keys = list(self.policies["pick"].config.image_features)
        if self.camera_keys != list(self.policies["place"].config.image_features):
            raise ValueError("Pick/place sensor contracts differ")

    def activate(self, skill):
        if skill not in self.policies:
            raise ValueError(skill)
        self.policies[skill].reset()
        self.pre[skill].reset()
        self.post[skill].reset()
        self.resets[skill] += 1
        self.active = skill

    def deactivate(self):
        self.active = None

    def act(self, skill, q, images):
        import torch

        if self.active != skill:
            raise RuntimeError("Call activate at ACT skill entry")
        q = np.asarray(q, dtype=np.float32)
        if q.shape != (17,) or not np.isfinite(q).all():
            raise ValueError("Invalid 17D observation")
        if set(images) != set(self.camera_keys):
            raise ValueError("Exactly the five trained camera streams are required")
        inputs = {"observation.state": torch.from_numpy(q.copy()).unsqueeze(0)}
        for key in self.camera_keys:
            value = torch.as_tensor(images[key])
            shape = tuple(self.policies[skill].config.input_features[key].shape)
            if tuple(value.shape) != shape:
                raise ValueError(f"{key}: expected {shape}, received {tuple(value.shape)}")
            if value.dtype == torch.uint8:
                value = value.float().div(255)
            elif not value.is_floating_point() or not torch.isfinite(value).all() or value.min() < 0 or value.max() > 1:
                raise ValueError("Images must be uint8 or finite floats in [0,1]")
            else:
                value = value.float()
            inputs[key] = value.unsqueeze(0)
        start = time.perf_counter()
        autocast = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.device.startswith("cuda") else nullcontext()
        with torch.inference_mode(), autocast:
            normalized = self.policies[skill].select_action(self.pre[skill](inputs))
            action = self.post[skill](normalized.float())[0].detach().cpu().numpy()
        if action.shape != (17,) or not np.isfinite(action).all():
            raise ValueError("ACT produced an invalid joint command")
        self.timings.append(time.perf_counter() - start)
        self.calls[skill] += 1
        self.last_action[skill] = action.copy()
        return action

    def receipt(self):
        import torch
        return {
            "device": self.device, "resident_models": list(self.policies),
            "resident_devices": {k: str(next(v.parameters()).device) for k, v in self.policies.items()},
            "parameter_bytes": sum(p.numel() * p.element_size() for model in self.policies.values() for p in model.parameters()),
            "calls": self.calls, "resets": self.resets,
            "median_inference_seconds": float(np.median(self.timings)) if self.timings else None,
            "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3 if self.device.startswith("cuda") else 0,
            "physical_robot_commands": 0,
        }
