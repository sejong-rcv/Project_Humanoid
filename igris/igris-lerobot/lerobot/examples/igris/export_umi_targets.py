"""Export base-frame pose targets for an IK process, without commanding a robot.

Anchor JSON requires left_ee/right_ee entries, each containing robot_start_xyzw
and tracker_to_ee_xyzw (seven values, metres). See the relative dataset README.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds

from make_umi_relative import ROLES, reanchor_poses


def export(root, anchors, output, episode=0):
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((root / "meta/relative_pose.json").read_text())
    if metadata["representation"] != "per_hand_episode_start_se3":
        raise ValueError("Expected per-hand episode-start relative poses")
    rows = ds.dataset(root / "data", format="parquet").to_table().to_pandas()
    rows = rows[rows.episode_index == episode].sort_values("frame_index")
    if len(rows) < 2:
        raise ValueError("Episode must contain at least two frames")
    times = np.stack(rows["observation.sensor_bundle_time_s"]).ravel().astype(float)
    times -= times[0]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected increasing host elapsed time")
    arrays = {"host_elapsed_s": times, "dataset_timestamp_s": rows.timestamp.to_numpy(),
              "frame_index": rows.frame_index.to_numpy(),
              "coordinate_frame": np.array("robot_base"), "joint_trajectory_validated": np.array(False)}
    for role in ROLES:
        relative = np.stack(rows[f"observation.{role}"])
        poses = reanchor_poses(relative, anchors[role]["robot_start_xyzw"],
                               anchors[role]["tracker_to_ee_xyzw"])
        arrays[f"{role}_position_m"] = poses[:, :3]
        arrays[f"{role}_quaternion_wxyz"] = poses[:, [6, 3, 4, 5]]
    with output.open("xb") as f:
        np.savez_compressed(f, **arrays)
    print(f"Wrote {len(rows)} base-frame pose targets to {output}; IK/joint timing still require validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    export(args.root, json.loads(args.anchors.read_text()), args.output, args.episode)
