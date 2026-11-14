"""Fit observed entry/terminal envelopes and bridge profiles on the 48 training sources only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FPS = 15


def summary(rows):
    x = np.asarray(rows, dtype=np.float64)
    return {
        "samples": len(x),
        "median": np.median(x, axis=0).tolist(),
        "mean": x.mean(axis=0).tolist(),
        "std": x.std(axis=0).tolist(),
        "minimum": x.min(axis=0).tolist(),
        "maximum": x.max(axis=0).tolist(),
        "p01": np.percentile(x, 1, axis=0).tolist(),
        "p99": np.percentile(x, 99, axis=0).tolist(),
    }


def fit_anchors(data: Path, source: Path, source_verification: Path):
    partition = json.loads((data / "partition.json").read_text())
    expected_train = [i for i in range(60) if i % 10 not in (4, 9)]
    if partition["train"] != expected_train:
        raise ValueError("Anchor fitting requires the declared 48-source training partition")
    expected = json.loads(source_verification.read_text())
    checks = []
    for entry in expected["files"]:
        if entry["path"].startswith("data/") or entry["path"].startswith("meta/"):
            path = source / entry["path"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"Source SHA-256 mismatch: {path}")
            checks.append({"path": entry["path"], "sha256": digest, "bytes": path.stat().st_size})
    entries = {
        name: {"observation": [], "command": []}
        for name in [
            "neutral_start",
            "pick_entry",
            "pick_terminal",
            "place_entry",
            "place_terminal",
            "neutral_return",
        ]
    }
    bridges = {
        name: {"normalized_yaw_profiles": [], "durations_s": [], "non_yaw_range_rad": []}
        for name in ["initial", "transfer", "return"]
    }
    carry = []
    initial = []
    home = []
    for i in partition["train"]:
        with np.load(data / "episodes" / f"episode_{i:03d}.npz") as d:
            q = d["q"]
            a = d["action"]
            ps, pe, ls, le = d["boundaries"]
            n = len(q)
        ranges = {
            "neutral_start": (0, 3),
            "pick_entry": (ps, ps + 3),
            "pick_terminal": (pe - 3, pe),
            "place_entry": (ls, ls + 3),
            "place_terminal": (le - 3, le),
            "neutral_return": (n - 3, n),
        }
        for name, (lo, hi) in ranges.items():
            entries[name]["observation"].extend(q[lo:hi])
            entries[name]["command"].extend(a[lo:hi])
        for name, lo, hi in [("initial", 0, ps), ("transfer", pe, ls), ("return", le, n)]:
            target = bridges[name]
            y = a[lo:hi, 0]
            target["normalized_yaw_profiles"].append(
                np.interp(np.linspace(0, 1, 101), np.linspace(0, 1, len(y)), (y - y[0]) / (y[-1] - y[0]))
            )
            target["durations_s"].append(len(y) / FPS)
            target["non_yaw_range_rad"].append(np.ptp(a[lo:hi, 1:], axis=0).max())
        carry.append(a[pe, 3:])
        initial.append(a[ps, 3:])
        home.append(a[le - 1, 3:])
    assert len(np.unique(np.asarray(carry), axis=0)) == 1
    anchors = {
        "fit_source_episode_indices": partition["train"],
        "no_validation_calibration_external_samples_used_for_fit": True,
        "joint_order": json.loads((source / "meta/info.json").read_text())["features"]["action"]["names"],
        "fps": FPS,
        "entry_terminal_envelopes": {
            name: {key: summary(value) for key, value in v.items()} for name, v in entries.items()
        },
        "carry_arm_command_rad": np.asarray(carry)[0].tolist(),
        "carry_arm_command_is_exactly_identical_across_train_episodes": True,
        "pick_entry_arm_command_median_rad": np.median(initial, axis=0).tolist(),
        "home_arm_command_median_rad": np.median(home, axis=0).tolist(),
        "waist_yaw_command_rad": {"neutral": 0.0, "pick": 0.843999981880188, "place": -1.2660000324249268},
        "bridges": {
            name: {
                "normalized_yaw_grid": np.linspace(0, 1, 101).tolist(),
                "normalized_yaw_median": np.median(v["normalized_yaw_profiles"], axis=0).tolist(),
                "duration_s_median": float(np.median(v["durations_s"])),
                "duration_s_min": float(np.min(v["durations_s"])),
                "duration_s_max": float(np.max(v["durations_s"])),
                "max_non_yaw_command_range_rad": float(np.max(v["non_yaw_range_rad"])),
            }
            for name, v in bridges.items()
        },
        "interpretation": [
            "Observed-state envelopes describe recorded load compliance; do not require state equal command, especially carrying arms.",
            "Waist roll/pitch vary between source recordings. Carry commands only specify14arm axes; preserve the selected posture for other torso axes.",
            "Initial/return bridge profiles are demonstrations only; runtime needs position/velocity/acceleration continuity and tracking gates.",
            "Recorded return is place yaw to neutral0.0, followed by a separate next-cycle initial neutral to pick yaw; direct place to pick yaw lacks source evidence.",
        ],
    }
    (data / "anchors_train48.json").write_text(json.dumps(anchors, indent=2) + "\n")
    incomplete_returns = {}
    total_frames = 0
    active_sources = set().union(
        *(set(partition[key]) for key in ("train", "calibration", "validation", "external"))
    )
    for path in sorted((data / "episodes").glob("episode_*.npz")):
        with np.load(path) as episode:
            total_frames += len(episode["q"])
            source_id = int(episode["source_episode_index"])
            if source_id in active_sources and abs(float(episode["q"][-1, 0])) > 0.1:
                incomplete_returns[source_id] = {
                    "frames": len(episode["q"]),
                    "place_end_exclusive": int(episode["boundaries"][3]),
                    "last_observed_yaw_rad": round(float(episode["q"][-1, 0]), 3),
                    "last_command_yaw_rad": round(float(episode["action"][-1, 0]), 3),
                }
    if list(incomplete_returns) != [92] or partition["neutral_negative"] != [119]:
        raise ValueError("Source anomalies differ from the audited dataset")
    anomaly = {
        "neutral_only_source_episode_index": partition["neutral_negative"][0],
        "truncated_return_source_episode_index": next(iter(incomplete_returns)),
        "truncated_return_details": next(iter(incomplete_returns.values())),
        "completed_pick_place_pairs": len(active_sources),
        "completed_returns": len(active_sources) - len(incomplete_returns),
        "external_pick_place_pairs": len(partition["external"]),
        "external_completed_returns": len(set(partition["external"]) - incomplete_returns.keys()),
    }
    (data / "anomalies.json").write_text(json.dumps(anomaly, indent=2) + "\n")
    receipt = {
        "source_repo_id": expected["repo_id"],
        "source_revision": expected["revision"],
        "numeric_and_metadata_files_reverified": checks,
        "output_episode_count": len(list((data / "episodes").glob("episode_*.npz"))),
        "frames": total_frames,
        "partition_counts": {k: len(v) for k, v in partition.items() if isinstance(v, list)},
        "fit_anchors_uses_only_partition_train": True,
        "original_recordings_modified": False,
    }
    (data / "extraction_verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "files_reverified": len(checks),
                "frames": receipt["frames"],
                "episodes": receipt["output_episode_count"],
                "partition_counts": receipt["partition_counts"],
                "carry_arm_command_rad": anchors["carry_arm_command_rad"],
                "bridge_duration_s_median": {
                    k: v["duration_s_median"] for k, v in anchors["bridges"].items()
                },
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Export from analyze_data.py")
    parser.add_argument(
        "--source", type=Path, required=True, help="Original full-episode LeRobot dataset root"
    )
    parser.add_argument(
        "--source-verification",
        type=Path,
        required=True,
        help="Source SHA-256 receipt from the segmented dataset",
    )
    args = parser.parse_args()
    fit_anchors(args.data.resolve(), args.source.resolve(), args.source_verification.resolve())


if __name__ == "__main__":
    main()
