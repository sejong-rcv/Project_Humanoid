"""Move to the verified first training observation, then run/record direct ACT.

All run_act_direct.py flags/YAML settings are forwarded unchanged to rollout.
The preparatory move uses the same controller settings, with recording/display off.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import move_to_saved_pose as move
import numpy as np
import run_act_direct as sender


def first_training_pose(cfg, contract, axes):
    if not cfg.get("sample"):
        raise ValueError("sample must point to the exported first training frame")
    sample = Path(cfg["sample"])
    receipt = json.loads(sample.with_name("source_receipt.json").read_text())
    training_path = Path(cfg["checkpoint"]) / "train_config.json"
    files = (
        (sample, receipt["sample"]["sha256"]),
        (Path(cfg["dataset_info"]), receipt["dataset_info_sha256"]),
        (training_path, receipt["checkpoint_sha256"]["train_config.json"]),
    )
    for path, expected in files:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"first-frame provenance hash mismatch: {path}")
    training = json.loads(training_path.read_text())["dataset"]
    episodes = training.get("episodes")
    first = episodes[0] if episodes else 0
    if receipt["sample"]["episode"] != first or receipt["sample"]["frame"] != 0:
        raise ValueError("sample must be frame 0 of the first training episode")
    if not set(axes) <= set(contract.state_indices):
        raise ValueError("first-frame state does not contain every selected command joint")
    with np.load(sample, allow_pickle=False) as archive:
        state = np.asarray(archive["observation.state"], dtype=float)
    if state.shape != (len(contract.state_indices),) or not np.isfinite(state).all():
        raise ValueError("first-frame observation.state must contain finite PJS joint positions")
    pose = np.zeros(31)
    pose[list(contract.state_indices)] = state
    return {
        "unit": "rad",
        "joint_names": move.joint_names(),
        "joint_q": pose.tolist(),
        "valid_axes": list(contract.state_indices),
        "moved_axes": list(axes),
        "unobserved_axes": "placeholders only; approach preserves current unowned joints",
        "source": {
            "feature": "observation.state",
            "dataset": training["repo_id"],
            "episode": first,
            "frame": 0,
            "sample": str(sample.resolve()),
            "sample_sha256": receipt["sample"]["sha256"],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--move-seconds", type=float, default=8)
    parser.add_argument("--hold-seconds", type=float, default=3)
    parser.add_argument(
        "--initial-state", type=Path, help="saved start pose for offline shadow validation only"
    )
    args, forwarded = parser.parse_known_args(argv)
    for name in ("move_seconds", "hold_seconds"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be positive and finite")
    cfg = sender.arguments(forwarded)
    if args.initial_state:
        if cfg["input_mode"] != "sample" or cfg["output_mode"] != "shadow":
            parser.error("initial-state is only for sample + shadow; live motion requires fresh feedback")
    elif cfg["input_mode"] != "live":
        parser.error("use live input, or sample + shadow with an explicit offline initial-state")
    contract, axes, _, _ = sender.load_contract(cfg)
    pose = first_training_pose(cfg, contract, axes)
    output = Path(cfg["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    pose_file = output / "first_training_pose.json"
    pose_file.write_text(json.dumps(pose, indent=2) + "\n")
    print(f"Moving to training episode {pose['source']['episode']}, frame 0 observation.state", flush=True)
    approach_dir = output / "approach"
    move.main(
        [
            *forwarded,
            "--pose-file",
            str(pose_file),
            "--move-seconds",
            str(args.move_seconds),
            "--hold-seconds",
            str(args.hold_seconds),
            "--no-record-dataset",
            "--no-display-data",
            "--episode-file",
            str(approach_dir / "approach.json"),
            "--output-dir",
            str(approach_dir),
            *(["--initial-state", str(args.initial_state)] if args.initial_state else []),
        ]
    )
    # move.main checks final measured arrival and propagates interruption before returning.
    print("Start pose reached; starting ACT rollout and configured recording", flush=True)
    return sender.main([*forwarded, "--output-dir", str(output / "rollout")])


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        raise SystemExit(130) from None
