#!/usr/bin/env python3
"""Download a LeRobot dataset and visualize one episode with Rerun."""

import argparse
import os
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(TOOL_DIR / ".cache" / "huggingface"))

from huggingface_hub import snapshot_download
from lerobot.datasets import LeRobotDataset


def visualize_dataset(dataset: LeRobotDataset, episode: int, view: bool, output_dir: Path) -> Path | None:
    import rerun as rr
    import torch
    from tqdm import tqdm

    recording_name = f"{dataset.repo_id}/episode_{episode}"
    rr.init(recording_name, spawn=view)
    rr.log("robot", rr.ViewCoordinates.FLU, static=True)
    rr.log(
        "robot/reference_axes",
        rr.Arrows3D(
            origins=[[0.0, 0.0, 0.0]] * 3,
            vectors=[[0.35, 0.0, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.35]],
            colors=[[255, 0, 0], [0, 255, 0], [0, 128, 255]],
            labels=["+X FORWARD", "+Y LEFT", "+Z UP"],
            show_labels=True,
        ),
        static=True,
    )

    image_names = [
        name
        for name in ("head", "cam0", "cam1", "cam2", "cam3")
        if f"observation.images.{name}" in dataset.features
    ]
    state_names = dataset.features["observation.state"].get("names") or []
    has_head_pose = "head.x" in state_names
    pose_layout = [(0, "left_ee", 8), (8, "right_ee", 8)]
    if has_head_pose:
        pose_layout.append((16, "head", 7))

    for side in ("left_ee", "right_ee", "head"):
        if side == "head" and not has_head_pose:
            continue
        rr.log(
            f"robot/{side}/axes",
            rr.Arrows3D(
                origins=[[0.0, 0.0, 0.0]] * 3,
                vectors=[[0.10, 0.0, 0.0], [0.0, 0.10, 0.0], [0.0, 0.0, 0.10]],
                colors=[[255, 0, 0], [0, 255, 0], [0, 128, 255]],
            ),
            static=True,
        )

    first_index = None
    for frame in tqdm(dataset, desc="Logging frames"):
        index = int(frame["index"])
        if first_index is None:
            first_index = index
        rr.set_time("frame_index", sequence=index - first_index)
        rr.set_time("timestamp", timestamp=float(frame["timestamp"]))

        for image_name in image_names:
            image = (frame[f"observation.images.{image_name}"] * 255).clamp(0, 255)
            image = image.to(dtype=torch.uint8).permute(1, 2, 0).numpy()
            rr.log(f"observation/images/{image_name}", rr.Image(image))

        state = frame["observation.state"].numpy()
        action = frame["action"].numpy()
        for offset, side, dimension_count in pose_layout:
            rr.log(
                f"robot/{side}",
                rr.Transform3D(
                    translation=state[offset : offset + 3],
                    quaternion=rr.Quaternion(xyzw=state[offset + 3 : offset + 7]),
                ),
            )
            for dimension in range(dimension_count):
                rr.log(f"state/{side}/{dimension}", rr.Scalars(float(state[offset + dimension])))
                rr.log(f"action/{side}/{dimension}", rr.Scalars(float(action[offset + dimension])))

    if view:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset.repo_id.replace('/', '_')}_episode_{episode}_ee_axes.rrd"
    rr.save(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id", help="Hugging Face dataset repo, e.g. user/dataset")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--view", action="store_true", help="Open Rerun instead of saving an .rrd file")
    args = parser.parse_args()

    dataset_root = TOOL_DIR / "data" / args.repo_id.rsplit("/", 1)[-1]
    output_dir = TOOL_DIR / "output"

    print(f"Downloading {args.repo_id} to {dataset_root}")
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=dataset_root,
    )

    dataset = LeRobotDataset(
        args.repo_id,
        root=dataset_root,
        episodes=[args.episode],
    )
    result = visualize_dataset(dataset, args.episode, args.view, output_dir)
    if result is not None:
        print(f"Saved visualization: {result}")


if __name__ == "__main__":
    main()
