"""Copy an existing ACT catalog with verified first-frame action pose targets."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml

from entry import load_entry_profile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_actions(catalog_path, output):
    catalog_path = catalog_path.resolve(strict=True)
    output = output.resolve()
    catalog = yaml.safe_load(catalog_path.read_text())
    control_path = Path(catalog["control_config"])
    control = yaml.safe_load(control_path.read_text())
    verified = []
    for key, descriptor in catalog["policies"].items():
        config_path = Path(descriptor["config"])
        config = yaml.safe_load(config_path.read_text())
        profile = load_entry_profile({**control, **config})
        pose_path = Path(config["pregrasp_pose"])
        pose = json.loads(pose_path.read_text())
        verified.append((key, config_path, config, pose_path, pose, profile))

    output.mkdir(parents=True, exist_ok=False)
    (output / "models").mkdir()
    (output / "poses").mkdir()
    (output / "control.yaml").write_bytes(control_path.read_bytes())
    result = copy.deepcopy(catalog)
    result["control_config"] = str(output / "control.yaml")
    receipt = {"source_catalog": str(catalog_path), "source_catalog_sha256": digest(catalog_path),
               "control_unchanged": True, "hardware_commands": 0, "models": {}}
    for key, config_path, config, pose_path, pose, profile in verified:
        action = profile["action0"]
        source = pose["dataset_source"]
        pose["positions"] = action.tolist()
        pose["name"] = f"{key} · 학습 ep{source['episode_index']} frame0 action 자세"
        source.update(feature="action", observation_yaw_rad=float(profile["q0"][0]),
                      recorded_action_yaw_rad=float(action[0]))
        new_pose = output / "poses" / f"{key}.json"
        new_pose.write_text(json.dumps(pose, ensure_ascii=False, indent=2) + "\n")
        config["pregrasp_pose"] = str(new_pose)
        new_config = output / "models" / f"{key}.yaml"
        new_config.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        result["policies"][key]["config"] = str(new_config)
        checked = load_entry_profile({**control, **config})
        assert checked["feature"] == "action"
        receipt["models"][key] = {
            "source_config": str(config_path), "source_config_sha256": digest(config_path),
            "source_pose": str(pose_path), "source_pose_sha256": digest(pose_path),
            "pose": str(new_pose), "pose_sha256": digest(new_pose),
            "feature": "action", "episode_index": source["episode_index"], "frame_index": 0,
            "action17": action.tolist(), "action_exact": True,
            "max_change_from_state_rad": float(abs(action - profile["q0"]).max()),
        }
    (output / "catalog.yaml").write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False))
    (output / "action_pose_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(configure_actions(args.catalog, args.output), ensure_ascii=False, indent=2))
