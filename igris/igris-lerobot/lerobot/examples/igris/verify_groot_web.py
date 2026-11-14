"""Offline GR00T bundle check; writes synthetic observations/results, never opens robot I/O."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from lerobot.robots.igris_c.act_runtime import ActInference
from lerobot.robots.igris_c.groot_runtime import GrootN17PackInputsStep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("examples/igris/act_inference_1kg40_groot17.yaml")
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/groot17_1kg40_18220"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cfg = yaml.safe_load(args.config.read_text())
    checkpoint = Path(cfg["checkpoint"])
    info = json.loads(Path(cfg["dataset_info"]).read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    print("Loading local FP32 weights strictly; no sensors or DDS", flush=True)
    inference = ActInference(checkpoint, info, args.device, task=cfg["dataset_task"])
    loaded = time.monotonic()
    pack = next(s for s in inference.pre.steps if isinstance(s, GrootN17PackInputsStep))
    state = np.asarray(pack.raw_stats["state"]["single_arm"]["mean"], dtype=np.float32)
    rng = np.random.default_rng(17)
    obs = {"observation.state": state}
    obs.update(
        {
            "observation.images." + k: rng.integers(0, 256, size=s, dtype=np.uint8)
            for k, s in inference.contract.images.items()
        }
    )
    np.savez_compressed(args.output / "synthetic_sample.npz", **obs)
    print("Checking actual model prediction and full-chunk inverse normalization", flush=True)
    chunks = []
    original_post = inference.post

    def checked_post(normalized):
        absolute = original_post(normalized)
        stats = pack.raw_stats["relative_action"]["single_arm"]
        low, high = (np.asarray(stats[k], np.float32)[:16] for k in ("min", "max"))
        raw = normalized.float().cpu().numpy()
        expected = (np.clip(raw, -1, 1) + 1) * 0.5 * (high - low) + low + state
        np.testing.assert_allclose(absolute.float().cpu().numpy(), expected, atol=2e-6, rtol=1e-5)
        chunks.append(absolute.float().cpu().numpy())
        return absolute

    inference.post = checked_post
    torch.manual_seed(42)
    action = inference(obs)
    finished = time.monotonic()
    assert action.shape == (17,) and np.isfinite(action).all()
    np.testing.assert_array_equal(action, chunks[0][0, 0])
    assert chunks[0].shape == (1, 16, 17)
    np.savez_compressed(args.output / "prediction.npz", action=action, absolute_chunk=chunks[0])
    print("Checking checkpoint manifest", flush=True)
    manifest = json.loads((checkpoint / "SHA256SUMS.json").read_text())
    verified = {}
    for name, expected in manifest.items():
        with (checkpoint / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == expected["sha256"], f"Bundle checksum mismatch: {name}"
        verified[name] = digest
    report = {
        "checkpoint": str(checkpoint),
        "device": args.device,
        "synthetic_input": True,
        "source_step": 18220,
        "target_steps": 20000,
        "training_finished": False,
        "strict_weight_loading": "passed",
        "full_chunk_decode_equation": "passed",
        "output_shape": list(chunks[0].shape),
        "selected_action": "first decoded absolute target",
        "load_seconds": loaded - started,
        "inference_seconds": finished - loaded,
        "verified_files": verified,
        "hardware_executed": False,
        "dds_writes": 0,
    }
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "verified_files"}), flush=True)


if __name__ == "__main__":
    main()
