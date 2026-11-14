"""Freeze four ACT snapshots and exact training first-frame assets for a web host.

No policy is loaded and no GPU or robot interface is used. The complete numeric
training views are included, but videos remain at their recorded source paths;
only each model's first training segment gets five lossless images in this bundle.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


MODELS = ("pick_60", "place_60", "pick_200", "place_200")
DEFAULT_EXPERIMENT = Path("/DATA/ykkim/lerobot/experiments/act_pick_place_60_200_20261031")
DEFAULT_OUTPUT = Path("/DATA/ykkim/lerobot/experiments/act_web_4090_20261102/bundle")


def digest(path):
    """Hash a file without loading model weights into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    """Read a local JSON artifact."""
    return json.loads(Path(path).read_text())


def write_json(path, value):
    """Atomically publish metadata so an interrupted export remains identifiable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def verified_copy(source, target):
    """Copy one immutable snapshot file and verify the transferred content."""
    source, target = Path(source), Path(target)
    expected = digest(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if digest(target) != expected:
        raise RuntimeError(f"Copy verification failed: {source}")
    return expected


def snapshot_models(experiment, output):
    """Resolve best once, then preserve all checkpoint files before further work."""
    models = {}
    for model_id in MODELS:
        run = experiment / "runs" / model_id
        source = (run / "checkpoints/best/pretrained_model").resolve(strict=True)
        checkpoint_state = read_json(source.parent / "experiment_state.json")
        status = read_json(run / "status.json")
        target = output / "models" / model_id / "pretrained_model"
        files = sorted(source.iterdir(), key=lambda p: (p.name == "model.safetensors", p.name))
        file_hashes = {}
        for path in files:
            if not path.is_file():
                raise ValueError(f"Unexpected directory in pretrained model: {path}")
            file_hashes[path.name] = verified_copy(path, target / path.name)
        write_json(target.parent / "checkpoint_state.json", checkpoint_state)
        write_json(target.parent / "training_status_at_snapshot.json", status)
        manifest = experiment / "manifests" / f"{model_id}.json"
        verified_copy(manifest, output / "manifests" / manifest.name)
        config = read_json(target / "config.json")
        if config["input_features"]["observation.state"]["shape"] != [17] or config["output_features"]["action"]["shape"] != [17]:
            raise ValueError(f"Unexpected joint contract in {model_id}")
        images = {key: value["shape"] for key, value in config["input_features"].items()
                  if key.startswith("observation.images.")}
        if len(images) != 5:
            raise ValueError(f"Expected five images for {model_id}")
        complete = status.get("phase") == "complete" and status.get("epochs") == 200
        models[model_id] = {
            "id": model_id, "skill": model_id.split("_")[0],
            "source_count_label": int(model_id.split("_")[1]),
            "checkpoint": str(target.relative_to(output)), "checkpoint_epoch": checkpoint_state["epoch"],
            "training_complete": complete, "provisional": not complete,
            "training_status_at_snapshot": status,
            "source_checkpoint_resolved": str(source), "checkpoint_files_sha256": file_hashes,
            "manifest": f"manifests/{model_id}.json", "camera_shapes_chw": images,
            "chunk_size": config["chunk_size"], "n_action_steps": config["n_action_steps"],
            "temporal_ensemble_coeff": config.get("temporal_ensemble_coeff"),
        }
        print(json.dumps({"event": "checkpoint_frozen", "model": model_id,
                          "epoch": checkpoint_state["epoch"], "provisional": not complete,
                          "target": str(target)}), flush=True)
        write_json(output / "snapshot_progress.json", {"models": models, "complete": False})
    return models


def export_catalog(experiment, output, model_id, model):
    """Extract only actual training segment starts, retaining observed and commanded q."""
    import numpy as np
    import pyarrow.parquet as pq

    manifest = read_json(output / model["manifest"])
    root = experiment / "datasets" / model_id
    info = read_json(root / "meta/info.json")
    episodes = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    by_episode = {row["episode_index"]: row for row in episodes}
    training = manifest["train_episodes"]
    camera_keys = list(model["camera_shapes_chw"])
    bank_episodes = pq.read_table(experiment / "prepared_source_200/meta/episodes/chunk-000/file-000.parquet").to_pylist()
    source_rows = {row["episode_index"]: row for row in bank_episodes}
    frames = []
    for episode_index in training:
        metadata = by_episode[episode_index]
        numeric_path = root / info["data_path"].format(
            chunk_index=metadata["data/chunk_index"], file_index=metadata["data/file_index"])
        selected = pq.read_table(numeric_path, columns=["index", "episode_index", "frame_index", "timestamp", "observation.state", "action"],
                                 filters=[("episode_index", "=", episode_index), ("frame_index", "=", 0)]).to_pylist()
        if len(selected) != 1:
            raise ValueError(f"Expected one first frame in {model_id}/{episode_index}")
        row = selected[0]
        q, action = np.asarray(row["observation.state"]), np.asarray(row["action"])
        if q.shape != (17,) or action.shape != (17,) or not np.isfinite([q, action]).all():
            raise ValueError("Malformed recorded joint vector")
        source_index = manifest["original_source_episode_by_segment"][str(episode_index)]
        video = {}
        for key in camera_keys:
            prefix = f"videos/{key}"
            relative = info["video_path"].format(video_key=key, chunk_index=metadata[f"{prefix}/chunk_index"],
                                                file_index=metadata[f"{prefix}/file_index"])
            video[key] = {"source_path": str((root / relative).resolve()),
                          "from_timestamp": metadata[f"{prefix}/from_timestamp"],
                          "to_timestamp": metadata[f"{prefix}/to_timestamp"]}
        first_key = camera_keys[0]
        source_frame = round((video[first_key]["from_timestamp"] - source_rows[source_index][f"videos/{first_key}/from_timestamp"]) * info["fps"])
        frames.append({
            "model_id": model_id, "episode_index": episode_index, "segment_id": episode_index,
            "source_episode_index": source_index, "source_frame_index": source_frame,
            "split": "train", "frame_index": 0, "dataset_index": row["index"],
            "timestamp": row["timestamp"], "length_frames": metadata["length"], "fps": info["fps"],
            "q_observation17": q.tolist(), "action17": action.tolist(),
            "source_numeric_path": str(numeric_path), "source_numeric_sha256": digest(numeric_path),
            "source_video": video, "images_available": False, "images": {}, "npz": None,
        })
    for folder in ("data", "meta"):
        for source in sorted((root / folder).rglob("*")):
            if source.is_file():
                verified_copy(source, output / "datasets" / model_id / source.relative_to(root))
    model["first_frames_catalog"] = f"first_frames/{model_id}/catalog.json"
    model["training_segments"] = len(frames)
    model["default_episode_index"] = frames[0]["episode_index"]
    model["numeric_dataset"] = f"datasets/{model_id}"
    model["joint_names"] = manifest["joint_names"]
    return frames


def export_default_images(experiment, output, model_id, model, frames):
    """Decode the exact frozen-runtime first sample and store lossless RGB assets."""
    import numpy as np
    from PIL import Image
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    torch.set_num_threads(2)
    manifest = read_json(output / model["manifest"])
    frame = frames[0]
    dataset = LeRobotDataset(manifest["repo_id"], root=experiment / "datasets" / model_id,
                             episodes=[frame["episode_index"]], video_backend="torchcodec", return_uint8=True)
    sample = dataset[0]
    np.testing.assert_array_equal(sample["observation.state"].numpy(), np.asarray(frame["q_observation17"], dtype=np.float32))
    np.testing.assert_array_equal(sample["action"].numpy(), np.asarray(frame["action17"], dtype=np.float32))
    directory = output / "first_frames" / model_id / f"episode_{frame['episode_index']:03d}"
    directory.mkdir(parents=True, exist_ok=False)
    arrays = {"q": sample["observation.state"].numpy(), "observation.state": sample["observation.state"].numpy(),
              "action": sample["action"].numpy()}
    for key, expected_shape in model["camera_shapes_chw"].items():
        chw = sample[key].numpy()
        if chw.dtype != np.uint8 or list(chw.shape) != expected_shape:
            raise ValueError(f"Wrong decoded image shape for {model_id}/{key}")
        rgb = chw.transpose(1, 2, 0)
        path = directory / (key.removeprefix("observation.images.") + ".png")
        Image.fromarray(rgb).save(path)
        np.testing.assert_array_equal(np.asarray(Image.open(path)), rgb)
        arrays[key] = rgb
        frame["images"][key] = {"path": str(path.relative_to(output)), "shape_chw": expected_shape,
                                "sha256": digest(path), "rgb_pixels_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}
    npz_path = directory / "sample.npz"
    np.savez_compressed(npz_path, **arrays)
    frame["npz"] = str(npz_path.relative_to(output))
    frame["npz_sha256"] = digest(npz_path)
    frame["images_available"] = True
    write_json(directory / "frame.json", frame)
    model["default_first_frame"] = str((directory / "frame.json").relative_to(output))
    model["default_first_frame_npz"] = frame["npz"]
    model["sample_image_layout"] = "HWC uint8; PolicyContract converts to trained CHW"
    export_source_receipt(experiment, output, model_id, model, frame)


def export_source_receipt(experiment, output, model_id, model, frame):
    """Provide the existing ACT runner's exact first-sample integrity contract."""
    info_path = output / "models" / model_id / "dataset_info.json"
    info_hash = verified_copy(experiment / "datasets" / model_id / "meta/info.json", info_path)
    receipt_path = output / "models" / model_id / "source_receipt.json"
    receipt = {
        "sample": {"path": frame["npz"], "sha256": frame["npz_sha256"],
                   "episode": frame["episode_index"], "frame": 0,
                   "source_episode": frame["source_episode_index"], "source_frame": frame["source_frame_index"]},
        "dataset_info_sha256": info_hash,
        "checkpoint_sha256": model["checkpoint_files_sha256"],
        "source_experiment": str(experiment), "model_id": model_id,
        "checkpoint_epoch": model["checkpoint_epoch"], "training_complete": model["training_complete"],
        "sample_image_layout": "HWC uint8", "source_video": frame["source_video"],
    }
    write_json(receipt_path, receipt)
    model["dataset_info"] = str(info_path.relative_to(output))
    model["source_receipt"] = str(receipt_path.relative_to(output))


def main():
    """Build a new portable bundle without modifying recordings or training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    experiment, output = args.experiment.resolve(strict=True), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    models = snapshot_models(experiment, output)
    runtime_hashes = read_json(experiment / "frozen_runtime_sha256.json")
    for relative, expected in runtime_hashes.items():
        actual = verified_copy(experiment / "runtime_src" / relative, output / "runtime_src" / relative)
        if actual != expected:
            raise RuntimeError(f"Frozen runtime source hash changed: {relative}")
    write_json(output / "frozen_runtime_sha256.json", runtime_hashes)
    sys.path.insert(0, str(output / "runtime_src"))
    for model_id, model in models.items():
        frames = export_catalog(experiment, output, model_id, model)
        export_default_images(experiment, output, model_id, model, frames)
        write_json(output / model["first_frames_catalog"], {"schema": "act_training_first_frames_v1", "model_id": model_id,
                   "joint_names": model["joint_names"], "frame_count": len(frames), "frames": frames})
        print(json.dumps({"event": "first_frames_exported", "model": model_id,
                          "training_segments": len(frames), "image_sets": 1}), flush=True)
    receipt = {
        "schema": "act_web_bundle_v1", "status": "ready", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_experiment": str(experiment), "runtime": "runtime_src", "models": models,
        "model_order": list(MODELS), "hardware_commands": 0, "gpu_policy_loads": 0,
        "dataset_video_files_included": False, "default_frames_only_have_images": True,
        "sample_image_layout": "HWC uint8; model input features remain CHW",
        "posture_contract": {"observation.state": "measured first-frame posture; not the recorded servo command",
                             "action": "recorded first-frame absolute joint command in radians"},
        "builder_sha256": digest(__file__),
    }
    write_json(output / "bundle.json", receipt)
    files = {str(path.relative_to(output)): {"sha256": digest(path), "bytes": path.stat().st_size}
             for path in sorted(output.rglob("*")) if path.is_file() and path.name != "snapshot_progress.json"}
    write_json(output / "files_sha256.json", files)
    write_json(output / "snapshot_progress.json", {"complete": True, "bundle": "bundle.json"})
    print(json.dumps({"event": "bundle_ready", "path": str(output / "bundle.json"),
                      "models": len(models), "training_first_frames": sum(m["training_segments"] for m in models.values()),
                      "verified_files": len(files), "bytes": sum(m["bytes"] for m in files.values())}), flush=True)


if __name__ == "__main__":
    main()
