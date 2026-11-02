#!/usr/bin/env python

import argparse
import json
from pathlib import Path

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch, make_dataloaders


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute ACT loss on the held-out UMI split.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--max-samples", type=int, default=512)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    cfg = TrainPipelineConfig.from_pretrained(checkpoint / "train_config.json")
    cfg.policy = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.policy.pretrained_path = checkpoint
    cfg.num_workers = 4
    cfg.max_eval_samples = args.max_samples

    train_dataset, eval_dataset = make_train_eval_datasets(cfg)
    if eval_dataset is None:
        raise ValueError("Checkpoint config has no held-out split.")

    class _SingleProcessDims:
        device_type = "cuda"
        dp_world_size = 1
        dp_rank = 0

    _, eval_dataloader = make_dataloaders(
        cfg, train_dataset, eval_dataset, step=0, parallel_dims=_SingleProcessDims()
    )
    assert eval_dataloader is not None

    policy = make_policy(cfg.policy, ds_meta=train_dataset.meta).eval()
    preprocessor, _ = make_pre_post_processors(
        cfg.policy,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )

    losses = []
    samples = 0
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for batch in eval_dataloader:
            samples += len(batch["index"])
            batch = _preprocess_dataset_batch(
                batch, train_dataset.meta.camera_keys, cfg.rename_map, preprocessor
            )
            loss, _ = policy(batch)
            losses.append(loss.item())

    print(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "eval_samples": samples,
                "eval_batches": len(losses),
                "eval_loss": sum(losses) / len(losses),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
