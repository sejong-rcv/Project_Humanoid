"""Export whole-episode skill supervision without altering the source recordings."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 15


def percentiles(x):
    x = np.asarray(x)
    return {str(p): np.percentile(x, p, axis=0).tolist() for p in (0, 10, 50, 90, 100)}


def analyze(source: Path, split: Path, output: Path):
    info = json.loads((source / "meta/info.json").read_text())
    if info["fps"] != FPS or info["total_episodes"] != 200:
        raise ValueError("Expected the original 200-episode, 15 FPS source")
    output.mkdir(parents=True, exist_ok=False)
    raw = pa.concat_tables([pq.read_table(p) for p in sorted((source / "data").rglob("*.parquet"))]).sort_by(
        "index"
    )
    eps = (
        pa.concat_tables([pq.read_table(p) for p in sorted((source / "meta/episodes").rglob("*.parquet"))])
        .sort_by("episode_index")
        .to_pylist()
    )
    seg = json.loads((split / "segmentation.json").read_text())["segments"]
    q = np.asarray(raw["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(raw["action"].to_pylist(), dtype=np.float32)
    tau = np.asarray(raw["observation.joint_tau_est_Nm"].to_pylist(), dtype=np.float32)
    eid = raw["episode_index"].to_numpy()
    if q.shape != (info["total_frames"], 17) or action.shape != q.shape or tau.shape != q.shape:
        raise ValueError("Source numeric arrays do not match the declared 17D dataset")
    np.testing.assert_array_equal(raw["index"].to_numpy(), np.arange(len(q)))
    if [e["episode_index"] for e in eps] != list(range(200)):
        raise ValueError("Expected source episodes 0 through 199 exactly once")
    boundaries = []
    repeats = Counter()
    gaps = {"pick": [], "place": []}
    durations = {s: [] for s in ["initial", "pick", "transfer", "place", "return"]}
    endpoints = {
        stage: {kind: [] for kind in ["entry_state", "entry_action", "exit_state", "exit_action"]}
        for stage in ["pick", "place"]
    }
    bridges = {name: [] for name in ["initial", "transfer", "return"]}
    macro = np.zeros(len(q), dtype=np.int8)
    episode_summaries = []
    for e in eps:
        i = e["episode_index"]
        lo = e["dataset_from_index"]
        hi = e["dataset_to_index"]
        n = hi - lo
        if n != e["length"] or not np.all(eid[lo:hi] == i):
            raise ValueError(f"Source episode {i} has inconsistent frame boundaries")
        sub = [s for s in seg if s["source_episode_index"] == i]
        pick_parts = [s for s in sub if s["stage"] == "pick"]
        place_parts = [s for s in sub if s["stage"] == "place"]
        if not pick_parts or not place_parts:
            episode_summaries.append(
                {
                    "episode": i,
                    "frames": n,
                    "cycle": False,
                    "yaw_min": float(q[lo:hi, 0].min()),
                    "yaw_max": float(q[lo:hi, 0].max()),
                }
            )
            continue
        ps, pe = pick_parts[0]["start_frame"], pick_parts[-1]["end_frame"]
        ls, le = place_parts[0]["start_frame"], place_parts[-1]["end_frame"]
        assert 0 < ps < pe < ls < le < n, (i, ps, pe, ls, le, n)
        boundaries.append(
            dict(
                source_episode_index=i,
                length=n,
                pick_start=ps,
                pick_end=pe,
                place_start=ls,
                place_end=le,
                split=(
                    "external"
                    if i >= 60
                    else "validation"
                    if i % 10 == 4
                    else "calibration"
                    if i % 10 == 9
                    else "train"
                ),
            )
        )
        for stage, parts in [("pick", pick_parts), ("place", place_parts)]:
            repeats[stage + "_" + str(len(parts))] += 1
            for x, y in zip(parts[:-1], parts[1:]):
                a, b = x["end_frame"], y["start_frame"]
                gaps[stage].append(
                    {
                        "episode": i,
                        "start": a,
                        "end": b,
                        "frames": b - a,
                        "yaw_range": float(np.ptp(q[lo + a : lo + b, 0])),
                        "yaw_min": float(q[lo + a : lo + b, 0].min()),
                        "yaw_max": float(q[lo + a : lo + b, 0].max()),
                    }
                )
        for st, a, b, code in [
            ("initial", 0, ps, 0),
            ("pick", ps, pe, 1),
            ("transfer", pe, ls, 2),
            ("place", ls, le, 3),
            ("return", le, n, 4),
        ]:
            durations[st].append((b - a) / FPS)
            macro[lo + a : lo + b] = code
            if st in endpoints:
                for key, arr, t in [
                    ("entry_state", q, a),
                    ("entry_action", action, a),
                    ("exit_state", q, b - 1),
                    ("exit_action", action, b - 1),
                ]:
                    endpoints[st][key].append(arr[lo + t])
            else:
                aseq = action[lo + a : lo + b]
                bridges[st].append(
                    {
                        "episode": i,
                        "duration_s": (b - a) / FPS,
                        "arm_max_axis_range_rad": float(np.ptp(aseq[:, 3:], axis=0).max()),
                        "arm_rms_change_rad": float(np.linalg.norm(aseq[-1, 3:] - aseq[0, 3:]) / np.sqrt(14)),
                        "yaw_range": float(np.ptp(aseq[:, 0])),
                        "max_joint_speed_rad_s": float(np.abs(np.diff(aseq, axis=0) * FPS).max()),
                    }
                )
        episode_summaries.append(
            {
                "episode": i,
                "frames": n,
                "cycle": True,
                "pick_segments": len(pick_parts),
                "place_segments": len(place_parts),
                "duration_s": n / FPS,
            }
        )
    report = {
        "source": str(source),
        "frames": len(q),
        "source_episodes": len(eps),
        "fps": FPS,
        "joint_names": info["features"]["action"]["names"],
        "macro_label_names": ["initial", "pick", "transfer", "place", "return"],
        "completed_cycles": len(boundaries),
        "split_fragment_counts": dict(repeats),
        "duration_seconds": {s: percentiles(v) for s, v in durations.items()},
        "gaps": {
            s: {
                "count": len(v),
                "frames": percentiles([x["frames"] for x in v]),
                "max_yaw_range": max(x["yaw_range"] for x in v),
            }
            for s, v in gaps.items()
        },
        "endpoints": {
            s: {
                k: {
                    "median": np.median(v, axis=0).tolist(),
                    "std": np.std(v, axis=0).tolist(),
                    "p10": np.percentile(v, 10, axis=0).tolist(),
                    "p90": np.percentile(v, 90, axis=0).tolist(),
                }
                for k, v in e.items()
            }
            for s, e in endpoints.items()
        },
        "bridges": {
            s: {
                k: percentiles([x[k] for x in v])
                for k in [
                    "duration_s",
                    "arm_max_axis_range_rad",
                    "arm_rms_change_rad",
                    "yaw_range",
                    "max_joint_speed_rad_s",
                ]
            }
            for s, v in bridges.items()
        },
        "numeric_fields": {
            k: {
                "finite_fraction": float(np.isfinite(np.asarray(raw[k].to_pylist())).mean()),
                "min": float(np.nanmin(np.asarray(raw[k].to_pylist()))),
                "max": float(np.nanmax(np.asarray(raw[k].to_pylist()))),
            }
            for k in [
                "observation.joint_tau_est_Nm",
                "observation.motor_tau_est_Nm",
                "observation.lowstate_age_s",
            ]
        },
        "heldout_episodes": [e["source_episode_index"] for e in boundaries if e["split"] == "validation"],
        "external_episodes": [e["source_episode_index"] for e in boundaries if e["split"] == "external"],
        "calibration_episodes": [
            e["source_episode_index"] for e in boundaries if e["split"] == "calibration"
        ],
        "train_episodes": [e["source_episode_index"] for e in boundaries if e["split"] == "train"],
        "neutral_only_episode": [e for e in episode_summaries if not e["cycle"]],
    }
    for name, values in [
        ("macro_boundaries", boundaries),
        ("episode_summary", episode_summaries),
        ("pick_gaps", gaps["pick"]),
        ("place_gaps", gaps["place"]),
    ]:
        keys = sorted(set().union(*(set(x) for x in values)))
        with (output / (name + ".csv")).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(values)
    timestamp = raw["timestamp"].to_numpy()
    np.savez_compressed(
        output / "numeric.npz",
        q=q,
        action=action,
        joint_tau=tau,
        episode_index=eid,
        timestamp=timestamp,
        macro=macro,
    )
    (output / "episodes").mkdir(exist_ok=True)
    boundary_by_id = {row["source_episode_index"]: row for row in boundaries}
    for ep in eps:
        i = ep["episode_index"]
        lo = ep["dataset_from_index"]
        hi = ep["dataset_to_index"]
        row = boundary_by_id.get(i)
        np.savez_compressed(
            output / "episodes" / f"episode_{i:03d}.npz",
            q=q[lo:hi],
            action=action[lo:hi],
            joint_tau=tau[lo:hi],
            timestamp=timestamp[lo:hi],
            macro=macro[lo:hi],
            boundaries=np.asarray(
                [row[k] for k in ["pick_start", "pick_end", "place_start", "place_end"]] if row else [-1] * 4
            ),
            source_episode_index=i,
        )
    partition = {
        key: [row["source_episode_index"] for row in boundaries if row["split"] == key]
        for key in ["train", "calibration", "validation", "external"]
    }
    partition["neutral_negative"] = [e["episode"] for e in episode_summaries if not e["cycle"]]
    expected_counts = {"train": 48, "calibration": 6, "validation": 6, "external": 139, "neutral_negative": 1}
    if {key: len(value) for key, value in partition.items()} != expected_counts:
        raise ValueError("Source does not match the declared episode partitions")
    if partition["neutral_negative"] != [119]:
        raise ValueError("Expected the audited neutral-only source episode 119")
    partition["rule"] = (
        "train: source<60 and id%10 not in(4,9); calibration: source<60 and id%10==9; validation: source<60 and id%10==4; external: >=60 with complete cycle; neutral119 separate negative"
    )
    partition["labels"] = (
        "macro intervals merge all same-side stationary fragments within the unique one-way cycle; frame labels use offline future information for targets only, never runtime input"
    )
    (output / "partition.json").write_text(json.dumps(partition, indent=2) + "\n")
    (output / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in [
                    "joint_names",
                    "endpoints",
                    "numeric_fields",
                    "train_episodes",
                    "calibration_episodes",
                    "heldout_episodes",
                    "source",
                ]
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Original full-episode LeRobot dataset root"
    )
    parser.add_argument(
        "--split", type=Path, required=True, help="Segmented dataset root containing segmentation.json"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory; existing directories are rejected"
    )
    args = parser.parse_args()
    analyze(args.source.resolve(), args.split.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
