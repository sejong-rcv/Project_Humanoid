"""Audit, filter, and merge logical UMI episodes 1-150 for ACT training."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets import LeRobotDataset, merge_datasets, split_dataset
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
from lerobot.datasets.io_utils import (
    load_stats,
    write_stats,
    write_table_one_row_group_per_episode,
)

SOURCE_PARTS = (
    (1, "Box_palletizing_UMI_ep_0_50_20260918_011217", None),
    (19, "Box_palletizing_UMI_ep_19_30_20260918_014202", None),
    (31, "Box_palletizing_UMI_ep_31_50_20260918_020307", None),
    (51, "Box_palletizing_UMI_ep_51_70_20260918_133038", None),
    (71, "Box_palletizing_UMI_ep_71_90_20260918_135942", None),
    (81, "Box_palletizing_UMI_ep_81_90_20260918_141722", None),
    (101, "Box_palletizing_UMI_ep_101_120_20260918_144543", None),
    (121, "Box_palletizing_UMI_ep_121_140_20260918_160405", None),
    (122, "Box_palletizing_UMI_ep_121_140_20260918_160552", None),
    (123, "Box_palletizing_UMI_ep_121_140_20260918_160709", None),
    (134, "Box_palletizing_UMI_ep_133_140_20260918_162659", None),
    (136, "Box_palletizing_UMI_ep_136_140_20260918_163226", None),
    (141, "Box_palletizing_UMI_ep_141_160_20260918_171356", None),
    (143, "Box_palletizing_UMI_ep_143_170_20260918_193822", 8),
)

STATE_NAMES = (
    "left_ee.x",
    "left_ee.y",
    "left_ee.z",
    "left_ee.qx",
    "left_ee.qy",
    "left_ee.qz",
    "left_ee.qw",
    "right_ee.x",
    "right_ee.y",
    "right_ee.z",
    "right_ee.qx",
    "right_ee.qy",
    "right_ee.qz",
    "right_ee.qw",
    "head.yaw",
)


def source_parts(base: Path) -> list[tuple[int, Path, int | None]]:
    return [(start, base / name, take) for start, name, take in SOURCE_PARTS]


def _episode_metadata(root: Path) -> pd.DataFrame:
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode metadata under {root}")
    return pd.concat((pd.read_parquet(path) for path in files), ignore_index=True).sort_values(
        "episode_index"
    )


def build_episode_table(
    parts: list[tuple[int, Path, int | None]], expected_last: int = 150
) -> pd.DataFrame:
    rows: list[dict] = []
    for logical_start, root, take in parts:
        metadata = _episode_metadata(root)
        if take is not None:
            if len(metadata) < take:
                raise ValueError(f"{root} has {len(metadata)} episodes; expected at least {take}")
            metadata = metadata.head(take)
        for offset, row in enumerate(metadata.itertuples(index=False)):
            tasks = row.tasks
            task = str(tasks[0]) if len(tasks) else ""
            rows.append(
                {
                    "logical_episode": logical_start + offset,
                    "source_root": str(root),
                    "source_name": root.name,
                    "local_episode": int(row.episode_index),
                    "frames": int(row.length),
                    "seconds": float(row.length) / 30.0,
                    "task": task,
                }
            )

    table = pd.DataFrame(rows).sort_values("logical_episode").reset_index(drop=True)
    expected = list(range(1, expected_last + 1))
    actual = table["logical_episode"].tolist()
    if actual != expected:
        raise ValueError(f"Logical episode coverage mismatch: expected 1..{expected_last}, got {actual}")
    return table


def tukey_lower_fence(values: np.ndarray) -> float:
    q1, q3 = np.quantile(np.asarray(values, dtype=np.float64), (0.25, 0.75))
    return float(q1 - 1.5 * (q3 - q1))


def canonicalize_quaternion_signs(
    state: np.ndarray, action: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    state = np.asarray(state, dtype=np.float32).copy()
    action = np.asarray(action, dtype=np.float32).copy()
    if state.ndim != 2 or state.shape[1] != 15 or action.shape != state.shape:
        raise ValueError("Expected matching state/action arrays of shape (N, 15)")
    if not np.array_equal(state, action):
        raise ValueError("Expected UMI action(t) to equal observation.state(t)")

    flips = {"left": 0, "right": 0}
    for side, quaternion_slice in (("left", slice(3, 7)), ("right", slice(10, 14))):
        for index in range(1, len(state)):
            if state[index - 1, quaternion_slice] @ state[index, quaternion_slice] < 0:
                state[index, quaternion_slice] *= -1
                action[index, quaternion_slice] *= -1
                flips[side] += 1
    return state, action, flips


def _fixed_list(array) -> np.ndarray:
    if pa.types.is_fixed_size_list(array.type):
        return array.values.to_numpy(zero_copy_only=False).reshape(len(array), array.type.list_size)
    values = array.to_pylist()
    widths = {len(value) for value in values}
    if len(widths) != 1:
        raise ValueError(f"Expected uniform list width, got {sorted(widths)}")
    return np.asarray(values)


def _summary(values: list[np.ndarray] | np.ndarray) -> dict[str, float]:
    array = np.concatenate(values) if isinstance(values, list) else np.asarray(values)
    percentiles = np.quantile(array, (0.01, 0.05, 0.5, 0.95, 0.99))
    return {
        "min": float(array.min()),
        "q01": float(percentiles[0]),
        "q05": float(percentiles[1]),
        "median": float(percentiles[2]),
        "q95": float(percentiles[3]),
        "q99": float(percentiles[4]),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std()),
    }


def analyze_frames(table: pd.DataFrame, fps: int = 30) -> dict:
    selected = table[~table["excluded"]]
    states: list[np.ndarray] = []
    linear_speeds = {"left": [], "right": []}
    angular_speeds = {"left": [], "right": []}
    yaw_rates: list[np.ndarray] = []
    frame_intervals: list[np.ndarray] = []
    tactile_max = {"left": [], "right": []}
    tactile_mean = {"left": [], "right": []}
    tactile_active_taxels = {"left": [], "right": []}
    tactile_active = {"left": 0, "right": 0}
    timing_offsets: dict[str, list[np.ndarray]] = {
        name: [] for name in ("head_cam", "left_cam", "right_cam", "tactile_left", "tactile_right")
    }
    previous: dict[tuple[str, int], tuple[np.ndarray, float]] = {}
    max_state_action_error = 0.0
    nonfinite_rows = 0
    quaternion_sign_flips = {"left": 0, "right": 0}
    quaternion_norm_errors = {"left": [], "right": []}
    total_rows = 0

    columns = [
        "episode_index",
        "timestamp",
        "observation.state",
        "action",
        "observation.tactile_left_raw",
        "observation.tactile_right_raw",
        "observation.sensor_bundle_time_s",
        "observation.head_cam_receive_time_s",
        "observation.left_cam_receive_time_s",
        "observation.right_cam_receive_time_s",
        "observation.tactile_left_receive_time_s",
        "observation.tactile_right_receive_time_s",
    ]
    receive_columns = {
        "head_cam": "observation.head_cam_receive_time_s",
        "left_cam": "observation.left_cam_receive_time_s",
        "right_cam": "observation.right_cam_receive_time_s",
        "tactile_left": "observation.tactile_left_receive_time_s",
        "tactile_right": "observation.tactile_right_receive_time_s",
    }

    for root_name, root_rows in selected.groupby("source_root", sort=False):
        root = Path(root_name)
        wanted = set(root_rows["local_episode"])
        for path in sorted((root / "data").rglob("*.parquet")):
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=4096, columns=columns):
                arrays = {name: batch.column(name) for name in columns}
                episode_indices = arrays["episode_index"].to_numpy(zero_copy_only=False)
                mask = np.isin(episode_indices, list(wanted))
                if not mask.any():
                    continue
                state = _fixed_list(arrays["observation.state"])[mask]
                action = _fixed_list(arrays["action"])[mask]
                timestamps = arrays["timestamp"].to_numpy(zero_copy_only=False)[mask].astype(np.float64)
                episodes = episode_indices[mask]
                total_rows += len(state)
                nonfinite_rows += int((~np.isfinite(state).all(axis=1) | ~np.isfinite(action).all(axis=1)).sum())
                max_state_action_error = max(
                    max_state_action_error, float(np.max(np.abs(state - action), initial=0.0))
                )
                states.append(state)

                bundle_time = arrays["observation.sensor_bundle_time_s"].to_numpy(
                    zero_copy_only=False
                )[mask].astype(np.float64)
                for name, column in receive_columns.items():
                    receive_time = arrays[column].to_numpy(zero_copy_only=False)[mask].astype(np.float64)
                    timing_offsets[name].append((receive_time - bundle_time) * 1000.0)

                for side in ("left", "right"):
                    tactile = _fixed_list(arrays[f"observation.tactile_{side}_raw"])[mask]
                    maxima = tactile.max(axis=1)
                    tactile_max[side].append(maxima)
                    tactile_mean[side].append(tactile.mean(axis=1))
                    tactile_active_taxels[side].append((tactile > 0.05).mean(axis=1))
                    tactile_active[side] += int((maxima > 0.05).sum())

                for local_episode in np.unique(episodes):
                    row_mask = episodes == local_episode
                    episode_state = state[row_mask]
                    episode_time = timestamps[row_mask]
                    key = (root_name, int(local_episode))
                    if key in previous:
                        last_state, last_time = previous[key]
                        episode_state = np.vstack((last_state, episode_state))
                        episode_time = np.concatenate(([last_time], episode_time))
                    previous[key] = (episode_state[-1].copy(), float(episode_time[-1]))
                    if len(episode_state) < 2:
                        continue

                    dt = np.diff(episode_time)
                    valid_dt = dt > 0
                    frame_intervals.append(dt[valid_dt])
                    for side, pos_slice, quat_slice in (
                        ("left", slice(0, 3), slice(3, 7)),
                        ("right", slice(7, 10), slice(10, 14)),
                    ):
                        q = episode_state[:, quat_slice]
                        norms = np.linalg.norm(q, axis=1)
                        quaternion_norm_errors[side].append(np.abs(norms - 1.0))
                        q = q / np.maximum(norms[:, None], 1e-12)
                        dots = np.sum(q[:-1] * q[1:], axis=1)
                        quaternion_sign_flips[side] += int((dots < 0).sum())
                        if valid_dt.any():
                            linear = np.linalg.norm(np.diff(episode_state[:, pos_slice], axis=0), axis=1)
                            angular = 2.0 * np.arccos(np.clip(np.abs(dots), 0.0, 1.0))
                            linear_speeds[side].append(linear[valid_dt] / dt[valid_dt])
                            angular_speeds[side].append(angular[valid_dt] / dt[valid_dt])
                    yaw_rates.append(np.abs(np.diff(episode_state[:, 14]))[valid_dt] / dt[valid_dt])

    state = np.concatenate(states)
    if total_rows != int(selected["frames"].sum()):
        raise ValueError(f"Scanned {total_rows} retained rows, expected {int(selected['frames'].sum())}")
    component_stats = {}
    for index, name in enumerate(STATE_NAMES):
        component_stats[name] = _summary(state[:, index])

    return {
        "rows": total_rows,
        "nonfinite_state_or_action_rows": nonfinite_rows,
        "max_abs_state_action_error": max_state_action_error,
        "state": component_stats,
        "quaternion": {
            side: {
                "norm_error": _summary(quaternion_norm_errors[side]),
                "adjacent_sign_flips": quaternion_sign_flips[side],
            }
            for side in ("left", "right")
        },
        "motion": {
            "linear_speed_m_s": {side: _summary(linear_speeds[side]) for side in ("left", "right")},
            "angular_speed_rad_s": {
                side: _summary(angular_speeds[side]) for side in ("left", "right")
            },
            "head_yaw_rate_rad_s": _summary(yaw_rates),
            "frame_interval_s": _summary(frame_intervals),
            "effective_fps_median": float(1.0 / np.median(np.concatenate(frame_intervals))),
        },
        "tactile": {
            side: {
                "frame_max": _summary(tactile_max[side]),
                "frame_mean": _summary(tactile_mean[side]),
                "active_taxel_fraction_at_0.05": _summary(tactile_active_taxels[side]),
                "contact_frame_fraction_at_0.05": tactile_active[side] / total_rows,
            }
            for side in ("left", "right")
        },
        "receive_minus_bundle_ms": {name: _summary(values) for name, values in timing_offsets.items()},
        "configured_fps": fps,
    }


def write_reports(table: pd.DataFrame, report_dir: Path, frame_analysis: dict) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    table_path = report_dir / "episodes.csv"
    table.to_csv(table_path, index=False)
    kept = table[~table["excluded"]]
    length_values = table["frames"].to_numpy()
    analysis = {
        "input": {
            "episodes": int(len(table)),
            "frames": int(table["frames"].sum()),
            "duration_minutes": float(table["seconds"].sum() / 60.0),
        },
        "episode_length_frames": _summary(length_values),
        "filter": {
            "method": "Tukey lower fence: Q1 - 1.5 * IQR",
            "lower_fence_frames": float(table["short_threshold_frames"].iloc[0]),
            "excluded_logical_episodes": table.loc[table["excluded"], "logical_episode"].tolist(),
            "excluded_frames": table.loc[table["excluded"], "frames"].tolist(),
        },
        "retained": {
            "episodes": int(len(kept)),
            "frames": int(kept["frames"].sum()),
            "duration_minutes": float(kept["seconds"].sum() / 60.0),
        },
        "frame_distribution": frame_analysis,
        "act_configuration": {
            "action_offset_frames": 1,
            "chunk_size": 60,
            "chunk_seconds": 2.0,
            "n_action_steps": 15,
            "replan_seconds": 0.5,
            "eval_split": 0.1,
            "image_resize": [224, 224],
            "mixed_precision": "bf16",
        },
    }
    analysis_path = report_dir / "analysis.json"
    analysis_path.write_text(json.dumps(analysis, indent=2) + "\n")
    return table_path, analysis_path


def canonicalize_merged_dataset(root: Path) -> dict[str, int]:
    info = json.loads((root / "meta" / "info.json").read_text())
    episode_stats: dict[str, dict] = {}
    total_flips = {"left": 0, "right": 0}
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        state = _fixed_list(table["observation.state"].combine_chunks())
        action = _fixed_list(table["action"].combine_chunks())
        episodes = table["episode_index"].to_numpy(zero_copy_only=False)
        frames = table["frame_index"].to_numpy(zero_copy_only=False)
        for episode in np.unique(episodes):
            indices = np.flatnonzero(episodes == episode)
            indices = indices[np.argsort(frames[indices])]
            state[indices], action[indices], flips = canonicalize_quaternion_signs(
                state[indices], action[indices]
            )
            for side in total_flips:
                total_flips[side] += flips[side]
            episode_stats[str(int(episode))] = compute_episode_stats(
                {"observation.state": state[indices], "action": action[indices]}, info["features"]
            )

        for key, values in (("observation.state", state), ("action", action)):
            field_index = table.schema.get_field_index(key)
            field = table.schema.field(field_index)
            table = table.set_column(field_index, field, pa.array(values.tolist(), type=field.type))
        temporary = path.with_suffix(".tmp.parquet")
        write_table_one_row_group_per_episode(table, temporary)
        temporary.replace(path)

    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        episode_indices = table["episode_index"].to_pylist()
        for key in ("observation.state", "action"):
            for stat in episode_stats[str(episode_indices[0])][key]:
                name = f"stats/{key}/{stat}"
                field_index = table.schema.get_field_index(name)
                field = table.schema.field(field_index)
                values = [episode_stats[str(index)][key][stat].tolist() for index in episode_indices]
                table = table.set_column(field_index, field, pa.array(values, type=field.type))
        temporary = path.with_suffix(".tmp.parquet")
        pq.write_table(table, temporary, compression="snappy")
        temporary.replace(path)

    stats = load_stats(root)
    stats.update(aggregate_stats(list(episode_stats.values())))
    write_stats(stats, root)
    continuity = {
        "left_quaternion_rows_flipped": total_flips["left"],
        "right_quaternion_rows_flipped": total_flips["right"],
    }
    (root / "meta" / "quaternion_continuity.json").write_text(
        json.dumps(continuity, indent=2) + "\n"
    )
    return continuity


def finish_merged_dataset(
    table: pd.DataFrame,
    output_root: Path,
    output_repo_id: str,
    report_dir: Path,
    keep_temp: bool,
) -> LeRobotDataset:
    continuity = canonicalize_merged_dataset(output_root)
    source_manifest = []
    output_episode = 0
    for row in table.itertuples(index=False):
        source_manifest.append(
            {
                "logical_episode": int(row.logical_episode),
                "source_root": row.source_root,
                "source_episode": int(row.local_episode),
                "frames": int(row.frames),
                "excluded": bool(row.excluded),
                "output_episode": None if row.excluded else output_episode,
            }
        )
        if not row.excluded:
            output_episode += 1
    manifest_path = report_dir / "source_manifest.json"
    manifest_path.write_text(json.dumps(source_manifest, indent=2) + "\n")
    shutil.copy2(manifest_path, output_root / "meta" / "source_manifest.json")
    (report_dir / "quaternion_continuity.json").write_text(
        json.dumps(continuity, indent=2) + "\n"
    )
    temp_root = output_root.parent / f".{output_root.name}_parts"
    if not keep_temp and temp_root.exists():
        shutil.rmtree(temp_root)
    return LeRobotDataset(repo_id=output_repo_id, root=output_root)


def merge_retained(
    table: pd.DataFrame,
    output_root: Path,
    output_repo_id: str,
    report_dir: Path,
    keep_temp: bool,
) -> LeRobotDataset:
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_root}")
    temp_root = output_root.parent / f".{output_root.name}_parts"
    if temp_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing temporary data: {temp_root}")

    prepared: list[LeRobotDataset] = []
    for source_root, source_rows in table.groupby("source_root", sort=False):
        root = Path(source_root)
        kept_rows = source_rows[~source_rows["excluded"]]
        if kept_rows.empty:
            continue

        repo_id = f"kimyg119/{root.name}"
        dataset = LeRobotDataset(repo_id=repo_id, root=root)
        keep_indices = kept_rows["local_episode"].astype(int).tolist()
        selected_all = keep_indices == list(range(dataset.meta.total_episodes))
        if selected_all:
            prepared.append(dataset)
            continue

        split_root = temp_root / root.name
        selected = split_dataset(dataset, {"selected": keep_indices}, output_dir=split_root)["selected"]
        prepared.append(selected)

    merge_datasets(
        prepared,
        output_repo_id=output_repo_id,
        output_dir=output_root,
        concatenate_videos=False,
        concatenate_data=False,
    )
    return finish_merged_dataset(
        table, output_root, output_repo_id, report_dir, keep_temp
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-base", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument(
        "--output-repo-id", default="kimyg119/Box_palletizing_UMI_ep_1_150_filtered_20260919"
    )
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--resume-postprocess", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    table = build_episode_table(source_parts(args.source_base))
    threshold = tukey_lower_fence(table["frames"].to_numpy())
    table["short_threshold_frames"] = threshold
    table["excluded"] = table["frames"] < threshold
    table["exclusion_reason"] = np.where(table["excluded"], "duration_below_tukey_lower_fence", "")
    frame_analysis = analyze_frames(table)
    table_path, analysis_path = write_reports(table, args.report_dir, frame_analysis)
    result = {
        "input_episodes": len(table),
        "excluded_logical_episodes": table.loc[table["excluded"], "logical_episode"].tolist(),
        "retained_episodes": int((~table["excluded"]).sum()),
        "retained_frames": int(table.loc[~table["excluded"], "frames"].sum()),
        "episodes_csv": str(table_path),
        "analysis_json": str(analysis_path),
    }
    if not args.analyze_only:
        if args.resume_postprocess:
            if not args.output_root.exists():
                raise FileNotFoundError(f"Merged output does not exist: {args.output_root}")
            merged = finish_merged_dataset(
                table, args.output_root, args.output_repo_id, args.report_dir, args.keep_temp
            )
        else:
            merged = merge_retained(
                table, args.output_root, args.output_repo_id, args.report_dir, args.keep_temp
            )
        result["merged_root"] = str(merged.root)
        result["merged_episodes"] = merged.meta.total_episodes
        result["merged_frames"] = merged.meta.total_frames
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
