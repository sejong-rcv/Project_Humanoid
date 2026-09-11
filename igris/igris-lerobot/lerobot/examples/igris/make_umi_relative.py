"""Copy a LeRobot UMI dataset into per-hand, episode-start SE(3) coordinates.

Run with uv run --no-sync python examples/igris/make_umi_relative.py --help.
No interpolation, future action shift, robot control, or Hub upload is performed.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
from lerobot.datasets.io_utils import load_stats, write_stats
from lerobot.utils.rotation import Rotation

ROLES = ("left_ee", "right_ee")


def pose_matrices(poses):
    """[x,y,z,qx,qy,qz,qw] -> homogeneous transforms, metres, column vectors."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7 or not np.isfinite(poses).all():
        raise ValueError("Expected finite poses of shape (N, 7)")
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-3):
        raise ValueError("Expected unit xyzw quaternions")
    transforms = np.tile(np.eye(4), (len(poses), 1, 1))
    transforms[:, :3, 3] = poses[:, :3]
    transforms[:, :3, :3] = [Rotation.from_quat(q).as_matrix() for q in poses[:, 3:]]
    return transforms


def matrix_poses(transforms):
    """Return float32 poses with a continuous quaternion sign along the sequence."""
    quats = np.array([Rotation.from_matrix(t[:3, :3]).as_quat() for t in transforms])
    for i in range(1, len(quats)):
        if quats[i - 1] @ quats[i] < 0:
            quats[i] *= -1
    return np.column_stack((transforms[:, :3, 3], quats)).astype(np.float32)


def reanchor_poses(relative, robot_start_pose, tracker_to_ee_pose):
    """Base-frame IK targets: B_T_E0 @ inv(S_T_E) @ D_S(t) @ S_T_E.

    S_T_E maps points in the chosen robot EE/tool frame into tracker coordinates.
    Supply it explicitly: identity is only valid for coincident, aligned frames.
    This also requires appropriate initial bimanual/object alignment at robot_start.
    """
    start = pose_matrices(np.asarray(robot_start_pose)[None])[0]
    mount = pose_matrices(np.asarray(tracker_to_ee_pose)[None])[0]
    return matrix_poses(start @ np.linalg.inv(mount) @ pose_matrices(relative) @ mount)


def write_pose_dataset(root, output, replacements, stats_by_episode):
    """Copy a dataset and update pose columns plus their per-episode/global statistics."""
    if output.exists() or root in output.parents:
        raise ValueError("Output must be a new directory outside the source dataset")
    # Independent copies prevent any later dataset edits from modifying source files.
    shutil.copytree(root, output)
    for path in sorted((output / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        indices = table["index"].to_pylist()
        for key, by_index in replacements.items():
            field = table.schema.field(key)
            table = table.set_column(table.schema.get_field_index(key), field,
                                     pa.array([by_index[i] for i in indices], type=field.type))
        pq.write_table(table, path)

    for path in sorted((output / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        indices = table["episode_index"].to_pylist()
        for key, values in next(iter(stats_by_episode.values())).items():
            for stat in values:
                name = f"stats/{key}/{stat}"
                field = table.schema.field(name)
                data = [stats_by_episode[str(i)][key][stat].tolist() for i in indices]
                table = table.set_column(table.schema.get_field_index(name), field, pa.array(data, type=field.type))
        pq.write_table(table, path)
    stats = load_stats(root)
    stats.update(aggregate_stats(list(stats_by_episode.values())))
    write_stats(stats, output)


def convert(root: Path, output: Path, source_repo: str, repo_id: str):
    root, output = root.resolve(), output.resolve()
    if output.exists() or root in output.parents:
        raise ValueError("Output must be a new directory outside the source dataset")
    info = json.loads((root / "meta/info.json").read_text())
    rows = ds.dataset(root / "data", format="parquet").to_table().to_pandas().sort_values("index")
    replacements, anchors, episode_stats, checks = {}, {}, {}, {}
    for episode, group in rows.groupby("episode_index", sort=True):
        group = group.sort_values("frame_index")
        transformed, anchor = {}, {}
        original = {role: np.stack(group[f"observation.{role}"]) for role in ROLES}
        if not np.array_equal(np.stack(group.action), np.concatenate(list(original.values()), axis=1)):
            raise ValueError("Expected action(t) to equal both observation poses(t); do not double-shift actions")
        for role, absolute in original.items():
            transforms = pose_matrices(absolute)
            relative = matrix_poses(np.linalg.inv(transforms[0]) @ transforms)
            relative[0] = [0, 0, 0, 0, 0, 0, 1]
            transformed[f"observation.{role}"] = relative
            anchor[role] = absolute[0].tolist()
            restored = transforms[0] @ pose_matrices(relative)
            error = float(np.max(np.abs(restored - transforms)))
            if error > 1e-6:
                raise AssertionError(f"SE(3) reconstruction failed: {error}")
            checks[f"episode_{episode}/{role}/max_matrix_error"] = error
        transformed["action"] = np.concatenate(list(transformed.values()), axis=1)
        for key, values in transformed.items():
            replacements.setdefault(key, {}).update(zip(group["index"].tolist(), values.tolist()))
        anchors[str(episode)] = anchor
        episode_stats[str(episode)] = compute_episode_stats(transformed, info["features"])
    write_pose_dataset(root, output, replacements, episode_stats)
    metadata = {
        "schema_version": 1, "repo_id": repo_id, "source_repo_id": source_repo,
        "source_root": str(root), "representation": "per_hand_episode_start_se3",
        "pose_order": ["x", "y", "z", "qx", "qy", "qz", "qw"], "position_unit": "metre",
        "formula": "D_hand(t) = inverse(W_T_tracker_hand(0)) @ W_T_tracker_hand(t)",
        "action_semantics": "concat(left relative pose(t), right relative pose(t)); no future shift",
        "quaternion_sign": "continuous within each hand and episode; initial xyzw=[0,0,0,1]",
        "source_anchors_xyzw": anchors,
        "replay_formula": "B_T_E(t) = B_T_E(0) @ inverse(S_T_E) @ D_hand(t) @ S_T_E",
        "replay_requirements": ["robot base-frame start EE poses from FK", "tracker-to-EE mount transforms",
                                "appropriate bimanual/object initial alignment", "IK feasibility and joint time limits"],
        "limitations": ["not a joint trajectory", "tracking holds/jumps retained; no invented validity labels",
                        "not yet current-observation-relative future action chunks", "no robot execution validated"],
        "validation": checks,
        "source_parquet_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted((root / "data").rglob("*.parquet"))},
    }
    (output / "meta/relative_pose.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"output": str(output), "frames": len(rows), "episodes": len(anchors),
                      "validation": checks}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()
    convert(args.root, args.output, args.source_repo, args.repo_id)
