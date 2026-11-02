"""Run the real dispatcher and ACT pair against held-out recorded observations.

This is shadow execution: the command does not cause the next recorded image.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from skill_orchestration.act import PolicyBank
from skill_orchestration.progress import ProgressModel
from skill_orchestration.runtime import Observation, Phase, SkillExecutor


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def evaluation_splits(index, model_size, partition):
    groups = [name for name, ids in partition.items() if isinstance(ids, list) and index in ids]
    if len(groups) != 1:
        raise ValueError(f"Episode {index} is absent from a unique whole-source partition")
    act_split = "external_unseen" if index >= model_size else "validation" if index % 10 == 4 else "training"
    return {"progress_split": groups[0], "act_split": act_split}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+")
    parser.add_argument("--allow-training-episodes", action="store_true")
    parser.add_argument("--model-size", choices=[60, 200], type=int, default=60)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--gpu-budget-gib", type=float, default=0.6)
    args = parser.parse_args()
    partition = json.loads((args.analysis / "partition.json").read_text())
    if args.episodes is None:
        args.episodes = [4, 60] if args.model_size == 60 else [4, 14]
    splits = {index: evaluation_splits(index, args.model_size, partition) for index in args.episodes}
    if not args.allow_training_episodes and any(v["act_split"] == "training" for v in splits.values()):
        parser.error("Requested episodes include ACT training sources; explicitly opt in with --allow-training-episodes")
    args.output.mkdir(parents=True, exist_ok=False)
    progress = ProgressModel.load(args.progress)
    anchors = json.loads((args.analysis / "anchors_train48.json").read_text())
    limits = [item["range_rad"] for item in json.loads(args.limits.read_text())]
    checkpoints = {s: args.training / f"runs/{s}_{args.model_size}/checkpoints/best/pretrained_model" for s in ("pick", "place")}
    bank = PolicyBank(checkpoints, args.training / "runtime_src", args.device, args.gpu_budget_gib)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    receipt = {
        "scope": "Causal dispatcher and actual ACT inference on recorded observations; no closed-loop object validation",
        "device": args.device, "model_size": args.model_size,
        "checkpoints": {s: str(p.resolve()) for s, p in checkpoints.items()},
        "checkpoint_sha256": {s: hashlib.sha256((p / "model.safetensors").read_bytes()).hexdigest() for s, p in checkpoints.items()},
        "progress_sha256": hashlib.sha256(args.progress.read_bytes()).hexdigest(),
        "contact_confirmation": "Explicitly bypassed only for this offline replay: successful/failed contact labels are unavailable",
        "macro_boundaries_used_for_dispatch": False, "recorded_actions_used_for_dispatch": False,
        "physical_robot_commands": 0, "episodes": [],
    }
    for index in args.episodes:
        start = time.monotonic()
        archive = np.load(args.analysis / "episodes" / f"episode_{index:03d}.npz")
        timestamps, q = archive["timestamp"], archive["q"]
        data = LeRobotDataset("local/original200", root=args.training / "prepared_source_200",
                              episodes=[index], video_backend="torchcodec", return_uint8=True)
        executor = SkillExecutor(bank, progress, anchors, limits, require_contact=False)
        commands, phases, reasons, errors, raw_errors = [], [], [], [], []
        call_start = dict(bank.calls)
        for frame, stamp in enumerate(timestamps):
            images = {}
            if executor.phase in (Phase.PICK, Phase.PLACE):
                row = data[frame]
                if not np.array_equal(row["observation.state"].numpy(), q[frame]):
                    raise AssertionError("Prepared video observation/state alignment mismatch")
                images = {key: row[key] for key in bank.camera_keys}
            previous_calls = sum(bank.calls.values())
            active_skill = bank.active
            result = executor.tick(Observation(float(stamp), q[frame], images))
            commands.append(result.joints)
            phases.append(result.phase)
            reasons.append(result.reason)
            if sum(bank.calls.values()) > previous_calls:
                errors.append(float(np.mean(np.abs(result.joints[3:] - archive["action"][frame, 3:]))))
                raw_errors.append(float(np.mean(np.abs(bank.last_action[active_skill][3:] - archive["action"][frame, 3:]))))
            if frame % 150 == 0:
                print(json.dumps({"episode": index, "frame": frame, "frames": len(q), "phase": result.phase}), flush=True)
        commands = np.asarray(commands)
        trajectory = args.output / f"episode_{index:03d}.npz"
        np.savez_compressed(trajectory, q_command=commands, q_reference=q, skill=np.asarray(phases, dtype=str),
                            time=timestamps, reason=np.asarray(reasons, dtype=str))
        velocity = np.diff(commands, axis=0) / np.diff(timestamps)[:, None]
        acceleration = np.diff(velocity, axis=0) / np.diff(timestamps)[1:, None]
        # HOLD/cancellation is a command hold, not a certified physical braking trajectory.
        normal = np.asarray(phases[2:]) != Phase.HOLD
        events = executor.events
        summary = {
            "source_episode_index": index, "frames": len(q), "final_phase": executor.phase,
            **splits[index],
            "completed_return_cycles": executor.completed_cycles,
            "events": events, "act_calls": {s: bank.calls[s] - call_start[s] for s in bank.calls},
            "act_phase_limited_command_arm_mae_rad": float(np.mean(errors)) if errors else None,
            "actual_act_raw_arm_mae_rad": float(np.mean(raw_errors)) if raw_errors else None,
            "max_command_velocity_rad_s": float(np.max(np.abs(velocity))),
            "max_nonhold_command_acceleration_rad_s2": float(np.max(np.abs(acceleration[normal]))) if normal.any() else None,
            "within_joint_limits": bool(np.all(commands >= np.asarray(limits)[:, 0] - 1e-8) and np.all(commands <= np.asarray(limits)[:, 1] + 1e-8)),
            "trajectory": str(trajectory), "elapsed_seconds": time.monotonic() - start,
        }
        write(args.output / f"episode_{index:03d}.json", summary)
        receipt["episodes"].append(summary)
        receipt["policy_bank"] = bank.receipt()
        write(args.output / "evaluation.json", receipt)
        print(json.dumps(summary), flush=True)
    receipt["status"] = "completed_shadow_evaluation"
    write(args.output / "evaluation.json", receipt)


if __name__ == "__main__":
    main()
