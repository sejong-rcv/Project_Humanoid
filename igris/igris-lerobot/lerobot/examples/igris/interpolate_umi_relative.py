"""Interpolate bounded repeated-pose runs in a copied relative UMI dataset.

Cartesian position uses host-time linear interpolation; orientation uses SLERP.
Repeated samples and an optional startup span are replaced; outer endpoints are preserved.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds

from lerobot.datasets.compute_stats import compute_episode_stats
from lerobot.utils.rotation import Rotation
from make_umi_relative import ROLES, pose_matrices, write_pose_dataset


def interpolate_repeats(poses, times, startup_span_s=0):
    pose_matrices(poses)  # Validate finite Cartesian values and unit quaternions.
    times = np.asarray(times, dtype=float)
    if times.shape != (len(poses),) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected one increasing host timestamp per pose")
    repaired = np.array(poses, dtype=np.float32, copy=True)
    repeated = np.all(poses[1:] == poses[:-1], axis=1)
    edges = np.diff(np.r_[False, repeated, False].astype(int))
    bounds = [(int(left), int(last + 1)) for left, last in
              zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    if not np.isfinite(startup_span_s) or startup_span_s < 0:
        raise ValueError("startup_span_s must be finite and nonnegative")
    if startup_span_s:
        bounds.append((0, int(np.searchsorted(times, times[0] + startup_span_s))))
    merged = []
    for left, right in sorted(bounds):
        if right >= len(poses):
            raise ValueError(f"Poses at {left}:{right} have no right endpoint; cannot interpolate")
        if merged and left < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    mask = np.zeros(len(poses), dtype=bool)
    runs = []
    for left, right in merged:
        alpha = (times[left + 1:right] - times[left]) / (times[right] - times[left])
        repaired[left + 1:right, :3] = poses[left, :3] + alpha[:, None] * (poses[right, :3] - poses[left, :3])
        rotation = Rotation.from_quat(poses[left, 3:])
        delta = (rotation.inv() * Rotation.from_quat(poses[right, 3:])).as_rotvec()
        repaired[left + 1:right, 3:] = [(rotation * Rotation.from_rotvec(a * delta)).as_quat() for a in alpha]
        mask[left + 1:right] = True
        runs.append({"left_anchor_frame": int(left), "right_anchor_frame": int(right),
                     "interpolated_frames": int(right - left - 1),
                     "anchor_span_s": float(times[right] - times[left])})
    return repaired, mask, runs


def pose_metrics(poses, times):
    delta = np.linalg.norm(np.diff(poses[:, :3].astype(float), axis=0), axis=1)
    quats = poses[:, 3:].astype(float)
    quats /= np.linalg.norm(quats, axis=1)[:, None]
    degrees = np.rad2deg(2 * np.arccos(np.clip(np.abs(np.sum(quats[1:] * quats[:-1], axis=1)), 0, 1)))
    return {"max_step_m": float(delta.max()), "max_speed_m_s": float((delta / np.diff(times)).max()),
            "steps_over_10cm": int((delta > .1).sum()), "max_rotation_step_deg": float(degrees.max()),
            "repeated_transitions": int(np.all(poses[1:] == poses[:-1], axis=1).sum())}


def repair(root, output, repo_id, startup_span_s=0):
    root, output = root.resolve(), output.resolve()
    if output.exists() or root in output.parents:
        raise ValueError("Output must be a new directory outside the source dataset")
    metadata = json.loads((root / "meta/relative_pose.json").read_text())
    if metadata["representation"] != "per_hand_episode_start_se3":
        raise ValueError("Expected an episode-start relative UMI dataset")
    info = json.loads((root / "meta/info.json").read_text())
    rows = ds.dataset(root / "data", format="parquet").to_table().to_pandas().sort_values("index").reset_index(drop=True)
    replacements, stats, report, masks = {}, {}, {}, {role: np.zeros(len(rows), dtype=bool) for role in ROLES}
    host_elapsed = np.zeros(len(rows))
    for episode, group in rows.groupby("episode_index", sort=True):
        group = group.sort_values("frame_index")
        if not np.array_equal(group.frame_index, np.arange(len(group))):
            raise ValueError("Expected consecutive frame indices within each episode")
        times = np.stack(group["observation.sensor_bundle_time_s"]).ravel().astype(float)
        host_elapsed[group.index] = times - times[0]
        original = {role: np.stack(group[f"observation.{role}"]) for role in ROLES}
        if not np.array_equal(np.stack(group.action), np.concatenate(list(original.values()), axis=1)):
            raise ValueError("Expected action(t) to equal the two current observation poses")
        transformed, details = {}, {}
        for role, poses in original.items():
            values, mask, runs = interpolate_repeats(poses, times, startup_span_s)
            transformed[f"observation.{role}"] = values
            masks[role][group.index] = mask
            details[role] = {"changed_frames": int(mask.sum()), "runs": runs,
                             "before": pose_metrics(poses, times), "after": pose_metrics(values, times)}
        transformed["action"] = np.concatenate(list(transformed.values()), axis=1)
        for key, values in transformed.items():
            replacements.setdefault(key, {}).update(zip(group["index"].tolist(), values.tolist()))
        stats[str(episode)] = compute_episode_stats({k: v.astype(np.float64) for k, v in transformed.items()},
                                                   info["features"])
        report[str(episode)] = details
    write_pose_dataset(root, output, replacements, stats)
    provenance = {"source_root": str(root), "source_repo_id": metadata["repo_id"], "repo_id": repo_id,
                  "method": "Cartesian linear position + quaternion SLERP, weighted by host timestamps",
                  "selection": "Every bounded exact-pose repeat plus the optional startup span; outer endpoints unchanged",
                  "startup_span_s": startup_span_s,
                  "mask_meaning": "interpolated/synthetic sample, not original tracker validity",
                  "source_parquet_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in sorted((root / "data").rglob("*.parquet"))},
                  "episodes": report}
    (output / "meta/interpolation.json").write_text(json.dumps(provenance, indent=2) + "\n")
    metadata["repo_id"] = repo_id
    metadata["interpolation"] = "meta/interpolation.json"
    metadata["validation_scope"] = "Original reconstruction validation predates interpolation; see interpolation.json for changed frames"
    metadata["limitations"] = ["interpolated samples are estimates, not recovered measurements",
                               "not a validated joint trajectory; IK calibration/collision/timing checks still required"]
    (output / "meta/relative_pose.json").write_text(json.dumps(metadata, indent=2) + "\n")
    arrays = {role: np.array([replacements[f"observation.{role}"][i] for i in rows["index"]], dtype=np.float32)
              for role in ROLES}
    np.savez_compressed(output / "relative_targets.npz", **{f"{role}_xyzw": v for role, v in arrays.items()},
                        **{f"{role}_interpolated": v for role, v in masks.items()},
                        action=np.concatenate(list(arrays.values()), axis=1), host_elapsed_s=host_elapsed,
                        dataset_timestamp_s=rows.timestamp.to_numpy(), episode_index=rows.episode_index.to_numpy(),
                        frame_index=rows.frame_index.to_numpy())
    (output / "README.md").write_text(f"""# Cartesian-interpolated relative UMI dataset

Dataset ID: `{repo_id}` (local output; not uploaded).
Source: `{root}`. The source dataset was preserved.

Repeated pose samples were replaced by Cartesian linear position interpolation and
quaternion SLERP between their unchanged surrounding poses, using actual host time.
Startup interpolation span: {startup_span_s} seconds (zero disables it); the first sample
at or after that time is the unchanged right anchor. Overlapping ranges are merged.
Both observations and current action were updated together; videos, tactile and
timestamps are unchanged. Episode/global pose statistics and the target NPZ were updated.

The pose representation remains per-hand episode-start SE(3):
`D(t) = inverse(W_T_tracker(0)) @ W_T_tracker(t)`, xyzw, metres.
Interpolated values estimate missing motion; they are not recovered measurements.
All changed ranges, counts and before/after metrics are in `meta/interpolation.json`.
NPZ `left_ee_interpolated` / `right_ee_interpolated` mark synthetic samples, not tracking validity.

For robot IK, use the existing `export_umi_targets.py` with this folder and measured
start/mount anchors: `B_T_E(t) = B_T_E(0) @ inverse(S_T_E) @ D(t) @ S_T_E`.
Calibration, IK feasibility, collisions and joint timing have not been validated.
Linear interpolation ensures position continuity, not acceleration continuity.
No future action shift was applied. Original anchor metadata remains in `meta/relative_pose.json`.
""")
    print(json.dumps({ep: {role: {k: v for k, v in d.items() if k != "runs"} for role, d in hands.items()}
                      for ep, hands in report.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--startup-span-s", type=float, default=0,
                        help="Optional startup jump interpolation from frame zero to this host elapsed time")
    args = parser.parse_args()
    repair(args.root, args.output, args.repo_id, args.startup_span_s)
