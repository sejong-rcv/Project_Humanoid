"""Create a separate four-policy catalog from verified portable training assets."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure(bundle, base_config, output):
    bundle, base_config, output = bundle.resolve(), base_config.resolve(), output.resolve()
    manifest = json.loads((bundle / "bundle.json").read_text())
    base = yaml.safe_load(base_config.read_text())
    output.mkdir(parents=True, exist_ok=False)
    (output / "models").mkdir()
    (output / "poses").mkdir()
    (output / "samples").mkdir()
    base.update(init_pose_on_start=True, display_data=False, record_dataset=False,
                head_cam_attention=False, tactile_attention=False,
                input_mode="live", output_mode="dds", seconds=3600,
                max_velocity=0.5, max_acceleration=1.0,
                tracking_error_gate=True, sender_gap_gate=True,
                pjs_provenance_confirmed=True, waist_yaw_step_gate=True,
                stop_file=str(output.parent / "STOP"))
    control = output / "control.yaml"
    control.write_text(yaml.safe_dump(base, allow_unicode=True, sort_keys=False))
    catalog = {"control_config": str(control), "policies": {}}
    receipt = {"bundle": str(bundle), "base_config": str(base_config),
               "base_config_sha256": digest(base_config), "hardware_commands": 0, "models": {}}
    for key in manifest["model_order"]:
        model = manifest["models"][key]
        checkpoint = bundle / model["checkpoint"]
        for name, expected in model["checkpoint_files_sha256"].items():
            if digest(checkpoint / name) != expected:
                raise ValueError(f"Checkpoint hash mismatch: {key}/{name}")
        frame = json.loads((bundle / model["default_first_frame"]).read_text())
        train = json.loads((checkpoint / "train_config.json").read_text())["dataset"]
        train_episodes = train.get("episodes")
        first_train = train_episodes[0] if train_episodes else 0
        source_sample = bundle / model["default_first_frame_npz"]
        with np.load(source_sample, allow_pickle=False) as data:
            q = np.asarray(data["observation.state"], dtype=float)
            if q.shape != (17,) or not np.isfinite(q).all():
                raise ValueError(f"Invalid first-frame state: {key}")
            if not np.array_equal(q, np.asarray(frame["q_observation17"])):
                raise ValueError(f"Frame metadata/observation mismatch: {key}")
            action = np.asarray(data["action"], dtype=float)
            if action.shape != (17,) or not np.isfinite(action).all():
                raise ValueError(f"Invalid first-frame action: {key}")
            if not np.array_equal(action, np.asarray(frame["action17"])):
                raise ValueError(f"Frame metadata/action mismatch: {key}")
            observation = {name: data[name].copy() for name in data.files
                           if name == "observation.state" or name.startswith("observation.images.")}
            if len(observation) != 6:
                raise ValueError(f"Expected exact six observation features: {key}")
        if frame["episode_index"] != first_train or frame["frame_index"] != 0 or frame["split"] != "train":
            raise ValueError(f"Not the first training episode/frame: {key}")
        names = [n.removesuffix(".pos").replace("left_", "l_").replace("right_", "r_")
                 for n in model["joint_names"]]
        sample_dir = output / "samples" / key
        sample_dir.mkdir()
        sample = sample_dir / "sample.npz"
        np.savez_compressed(sample, **observation)
        sample_receipt = copy.deepcopy(json.loads((bundle / model["source_receipt"]).read_text()))
        sample_receipt["original_bundle_sample_sha256"] = digest(source_sample)
        sample_receipt["sample"].update(path=str(sample), sha256=digest(sample))
        sample_receipt["derivation"] = "Exact observation features only; state and image arrays unchanged"
        (sample_dir / "source_receipt.json").write_text(json.dumps(sample_receipt, ensure_ascii=False, indent=2) + "\n")
        pose = {"schema": "igris-init-pose-v1", "coordinate_space": "joint", "unit": "rad",
                "joint_names": names, "positions": action.tolist(),
                "name": f"{key} · 학습 ep{first_train} frame0 action 자세",
                "dataset_source": {"feature": "action", "episode_index": first_train,
                                   "frame_index": 0, "source_episode_index": frame["source_episode_index"],
                                   "source_frame_index": frame["source_frame_index"],
                                   "sample": str(sample), "sample_sha256": digest(sample),
                                   "original_sample": str(source_sample),
                                   "original_sample_sha256": digest(source_sample),
                                   "dataset_info_sha256": digest(bundle / model["dataset_info"]),
                                   "train_config_sha256": digest(checkpoint / "train_config.json"),
                                   "recorded_action17": frame["action17"],
                                   "observation_yaw_rad": q[0], "recorded_action_yaw_rad": frame["action17"][0]}}
        pose_path = output / "poses" / f"{key}.json"
        pose_path.write_text(json.dumps(pose, ensure_ascii=False, indent=2) + "\n")
        cfg = {"checkpoint": str(checkpoint), "dataset_info": str(bundle / model["dataset_info"]),
               "sample": str(sample), "pregrasp_pose": str(pose_path),
               "temporal_ensemble_coeff": model["temporal_ensemble_coeff"],
               "dataset_repo_id": f"rcv/rollout_{key}_20261102", "dataset_task": train.get("task") or "Box palletizing",
               "waist_yaw_step_gate": True}
        cfg.update({name: copy.deepcopy(base[name]) for name in ("cameras", "tactile", "ros2_bundle")})
        config_path = output / "models" / f"{key}.yaml"
        config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        status = "학습 중 스냅샷" if model["provisional"] else "200 epochs 완료"
        catalog["policies"][key] = {"name": f"{key} · best e{model['checkpoint_epoch']} · {status}",
                                    "config": str(config_path)}
        receipt["models"][key] = {"checkpoint_epoch": model["checkpoint_epoch"],
                                  "provisional": model["provisional"], "pose": str(pose_path),
                                  "pose_sha256": digest(pose_path), "sample_sha256": digest(sample),
                                  "dataset_first_action_exact": True}
    catalog_path = output / "catalog.yaml"
    catalog_path.write_text(yaml.safe_dump(catalog, allow_unicode=True, sort_keys=False))
    receipt["catalog"] = str(catalog_path)
    (output / "setup_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure(args.bundle, args.base_config, args.output)


if __name__ == "__main__":
    main()
