"""Sparse cold-start ACT evaluation on unseen original recording episodes.

Samples are fixed at 25/50/75 percent of each merged pick/place interval before
looking at errors. Resetting before each sample measures independent inference,
not temporal-ensemble deployment or closed-loop manipulation success.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

try:
    from .act import PolicyBank
except ImportError:
    from act import PolicyBank


FRACTIONS = (0.25, 0.50, 0.75)
SKILLS = ("pick", "place")


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def error_summary(errors: np.ndarray) -> dict:
    values = np.asarray(errors, dtype=float)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected finite nonnegative sample-by-joint absolute errors")
    return {
        "samples": len(values), "joints": values.shape[1],
        "mae_rad": float(values.mean()),
        "absolute_error_p50_rad": float(np.percentile(values, 50)),
        "absolute_error_p90_rad": float(np.percentile(values, 90)),
        "absolute_error_p95_rad": float(np.percentile(values, 95)),
        "absolute_error_max_rad": float(values.max()),
        "sample_mae_p50_rad": float(np.percentile(values.mean(axis=1), 50)),
        "sample_mae_p95_rad": float(np.percentile(values.mean(axis=1), 95)),
        "per_joint_mae_rad": values.mean(axis=0).tolist(),
    }


def summarize(rows: list[dict]) -> dict:
    result = {}
    for group in ("all", *SKILLS):
        chosen = rows if group == "all" else [row for row in rows if row["skill"] == group]
        if not chosen:
            continue
        actual = np.asarray([[row[f"act_abs_error_j{i:02d}_rad"] for i in range(17)] for row in chosen])
        hold = np.asarray([[row[f"hold_abs_error_j{i:02d}_rad"] for i in range(17)] for row in chosen])
        values = {"source_episodes": len({row["source_episode_index"] for row in chosen}), "samples": len(chosen)}
        for name, index in (("full17", slice(None)), ("arms14", slice(3, None))):
            a, h = actual[:, index], hold[:, index]
            values[name] = {
                "act": error_summary(a), "hold_current_measured_state": error_summary(h),
                "fraction_of_samples_act_mae_better_than_hold": float(np.mean(a.mean(axis=1) < h.mean(axis=1))),
                "mae_reduction_rad": float(h.mean() - a.mean()),
                "relative_mae_reduction": float(1 - a.mean() / h.mean()) if h.mean() > 0 else None,
            }
        result[group] = values
    return result


def sample_plan(analysis: Path, ids: list[int], partition: dict) -> list[dict]:
    plan = []
    for eid in ids:
        with np.load(analysis / "episodes" / f"episode_{eid:03d}.npz", allow_pickle=False) as episode:
            boundaries = episode["boundaries"]
            length = len(episode["q"])
        if not 0 <= boundaries[0] < boundaries[1] < boundaries[2] < boundaries[3] <= length:
            raise ValueError(f"Source {eid} has no complete pick/place intervals")
        cohort = "external" if eid in partition["external"] else "validation"
        for offset, skill in ((0, "pick"), (2, "place")):
            start, end = map(int, boundaries[offset:offset + 2])
            for fraction in FRACTIONS:
                frame = start + int(np.floor(fraction * (end - start - 1)))
                plan.append({"source_episode_index": eid, "cohort": cohort, "skill": skill,
                             "interval_fraction": fraction, "frame_index": frame})
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", help="Default: all 139 external source episodes")
    parser.add_argument("--model-size", type=int, choices=[60], default=60,
                        help="This untouched-external evaluation is explicitly for the 60-source ACT pair")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--gpu-budget-gib", type=float, default=0.6)
    args = parser.parse_args()
    partition = json.loads((args.analysis / "partition.json").read_text())
    ids = list(partition["external"] if args.episodes is None else args.episodes)
    eligible = set(partition["external"]) | set(partition["validation"])
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= eligible:
        raise ValueError("Use unique nonempty validation/external source IDs; ACT training and neutral-only episodes are excluded")
    if not all(eid >= 60 or eid % 10 == 4 for eid in ids):
        raise ValueError("Evaluation contains a source used by the 60-source ACT training split")
    if not np.isfinite(args.gpu_budget_gib) or args.gpu_budget_gib <= 0:
        raise ValueError("GPU budget must be positive and finite")
    plan = sample_plan(args.analysis, ids, partition)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "sample_plan.json", {"fractions": FRACTIONS, "samples": plan})
    checkpoints = {skill: args.training / f"runs/{skill}_{args.model_size}/checkpoints/best/pretrained_model" for skill in SKILLS}
    receipt = {
        "status": "started", "model_size": args.model_size, "device": args.device,
        "scope": "Independent cold-start action prediction on recorded observations, not closed-loop task success",
        "sampling": "Three predeclared frames per skill at 25/50/75 percent of merged interval; all samples retained",
        "reset_before_every_sample": True,
        "temporal_ensemble_history": "Empty at each sample; this is not the continuous deployment metric",
        "all_sources_excluded_from_60_act_training": True,
        "validation_sources_also_used_for_act_best_selection": [eid for eid in ids if eid < 60],
        "external_sources_unseen_by_60_act_training_or_best_selection": [eid for eid in ids if eid >= 60],
        "ground_truth_action_used_as_input": False,
        "macro_boundaries_used_only_for_prespecified_sample_selection": True,
        "physical_robot_commands": 0,
        "checkpoints": {skill: str(path.resolve()) for skill, path in checkpoints.items()},
        "checkpoint_sha256": {skill: file_sha256(path / "model.safetensors") for skill, path in checkpoints.items()},
        "sample_plan_sha256": file_sha256(args.output / "sample_plan.json"),
        "script_sha256": file_sha256(Path(__file__)),
        "source_episode_ids": ids, "expected_samples": len(plan), "completed_samples": 0,
        "started_at": time.time(),
    }
    write_json(args.output / "evaluation.json", receipt)
    bank = PolicyBank(checkpoints, args.training / "runtime_src", args.device, args.gpu_budget_gib)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import pyarrow.parquet as pq

    prepared = args.training / "prepared_source_200"
    dataset = LeRobotDataset("local/original200", root=prepared, video_backend="torchcodec", return_uint8=True)
    offsets = {}
    for path in sorted((prepared / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(path, columns=["episode_index", "dataset_from_index"]).to_pylist():
            offsets[int(row["episode_index"])] = int(row["dataset_from_index"])
    joint_names = json.loads((prepared / "meta/info.json").read_text())["features"]["action"]["names"]
    receipt["joint_names"] = joint_names
    rows, last_eid, archive, writer = [], None, None, None
    with (args.output / "per_frame_errors.csv").open("w", newline="") as stream:
        for number, sample in enumerate(plan):
            eid, frame, skill = sample["source_episode_index"], sample["frame_index"], sample["skill"]
            if eid != last_eid:
                if archive is not None:
                    archive.close()
                archive = np.load(args.analysis / "episodes" / f"episode_{eid:03d}.npz", allow_pickle=False)
                last_eid = eid
            item = dataset[offsets[eid] + frame]
            q, target = archive["q"][frame], archive["action"][frame]
            if int(item["episode_index"]) != eid or int(item["frame_index"]) != frame:
                raise AssertionError("Native reader episode/frame alignment differs from sample plan")
            if not np.array_equal(item["observation.state"].numpy(), q) or not np.array_equal(item["action"].numpy(), target):
                raise AssertionError("Original numeric observation/action and native prepared reader differ")
            # Pass only the current observed q and five current decoded images.
            images = {key: item[key] for key in bank.camera_keys}
            bank.activate(skill)
            predicted = bank.act(skill, q, images)
            act_error = np.abs(predicted.astype(float) - target)
            hold_error = np.abs(q.astype(float) - target)
            row = {**sample, "timestamp_s": float(archive["timestamp"][frame]),
                   "act_mae_full17_rad": float(act_error.mean()), "hold_mae_full17_rad": float(hold_error.mean()),
                   "act_mae_arms14_rad": float(act_error[3:].mean()), "hold_mae_arms14_rad": float(hold_error[3:].mean())}
            row.update({f"act_abs_error_j{i:02d}_rad": float(value) for i, value in enumerate(act_error)})
            row.update({f"hold_abs_error_j{i:02d}_rad": float(value) for i, value in enumerate(hold_error)})
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if (number + 1) % 30 == 0 or number + 1 == len(plan):
                stream.flush()
                receipt.update(completed_samples=number + 1, policy_bank=bank.receipt(), updated_at=time.time())
                write_json(args.output / "evaluation.json", receipt)
                print(json.dumps({"samples": number + 1, "total": len(plan), "source": eid, "skill": skill}), flush=True)
    if archive is not None:
        archive.close()
    if len(rows) != len(plan):
        raise AssertionError("Not all prespecified samples were evaluated")
    receipt.update(status="completed_independent_action_evaluation", completed_samples=len(rows),
                   summary=summarize(rows),
                   cohorts={cohort: summarize([row for row in rows if row["cohort"] == cohort])
                            for cohort in ("validation", "external") if any(row["cohort"] == cohort for row in rows)},
                   policy_bank=bank.receipt(), completed_at=time.time(),
                   limitations=["Recorded observations are not produced by predicted commands.",
                                "Sparse cold-start samples do not measure temporal-ensemble continuity or handoff behavior.",
                                "Absolute joint-command agreement and a hold-state baseline do not measure grasp/release success."])
    write_json(args.output / "evaluation.json", receipt)
    print(json.dumps(receipt["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
