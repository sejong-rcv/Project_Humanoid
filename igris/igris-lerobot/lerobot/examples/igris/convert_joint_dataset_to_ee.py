"""Derive waist + torso-frame wrist poses from a LeRobot IGRIS PJS dataset.

Run with uv run --no-sync --with scipy python examples/igris/convert_joint_dataset_to_ee.py --help.
The source is read-only; this script neither uploads data nor controls hardware.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import shlex
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from lerobot.datasets.compute_stats import compute_episode_stats
from lerobot.datasets.feature_utils import get_hf_features_from_features
from lerobot.datasets.io_utils import load_stats, write_stats, write_table_one_row_group_per_episode

WAIST_NAMES = ("waist_yaw", "waist_roll", "waist_pitch")
LEG_NAMES = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
ARM_NAMES = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow_pitch",
    "wrist_yaw",
    "wrist_roll",
    "wrist_pitch",
)
JOINT_NAMES = (
    *WAIST_NAMES,
    *(f"{side}_{joint}" for side in ("left", "right") for joint in LEG_NAMES),
    *(f"{side}_{joint}" for side in ("left", "right") for joint in ARM_NAMES),
    "neck_yaw",
    "neck_pitch",
)
POSE_NAMES = ("x", "y", "z", "qx", "qy", "qz", "qw")
OUTPUT_NAMES = [
    *(f"{joint}.pos" for joint in WAIST_NAMES),
    *(f"{side}_wrist.{axis}" for side in ("left", "right") for axis in POSE_NAMES),
]
KEYS = ("observation.state", "action")
URDF_RELATIVE = Path("igris/igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf")
FK_RELATIVE = Path("igris/retargeting/phi/new_codec_v3/any2any-igris-codec/any2any_codec/fk.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".cache" not in path.relative_to(root).parts
    }


def load_tree(urdf: Path, fk_helper: Path):
    name = f"_igris_dataset_fk_{sha256(fk_helper)}"
    spec = importlib.util.spec_from_file_location(name, fk_helper)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load FK helper: {fk_helper}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.load_urdf(urdf)


def joint_mapping(feature: dict, tree) -> tuple[list[str], list[int]]:
    names = feature.get("names", [])
    if feature["dtype"] != "float32" or list(feature["shape"]) != [31]:
        raise ValueError("Expected float32 31D joint positions")
    if len(names) != 31 or len(set(names)) != 31 or any(not name.endswith(".pos") for name in names):
        raise ValueError("Expected 31 unique named .pos joints")
    joints = [name.removesuffix(".pos") for name in names]
    if set(joints) != set(JOINT_NAMES):
        raise ValueError(f"Unexpected recorded joint names: {joints}")
    mapped = [
        "l_" + joint[5:]
        if joint.startswith("left_")
        else "r_" + joint[6:]
        if joint.startswith("right_")
        else joint
        for joint in joints
    ]
    if not set(mapped).issubset(tree.joint_names):
        raise ValueError("Recorded joints are absent from the URDF")
    for link in ("torso", "l_wrist_connector", "r_wrist_connector"):
        body = tree.body_index(link)
        while body >= 0:
            joint = tree.bodies[body].joint
            if joint is not None and joint not in mapped:
                raise ValueError(f"Unrecorded joint {joint} is an ancestor of {link}")
            body = tree.bodies[body].parent
    return mapped, [tree.joint_names.index(name) for name in mapped]


def wrist_features(values: np.ndarray, feature: dict, tree) -> np.ndarray:
    """Compute one ordered episode; output waist radians and torso-relative XYZW poses."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 31 or not np.isfinite(values).all():
        raise ValueError("Expected finite joint positions with shape (N, 31)")
    _, indices = joint_mapping(feature, tree)
    dof = np.zeros((len(values), len(tree.joint_names)), dtype=np.float64)
    dof[:, indices] = values
    position, rotation = tree.fk(dof)
    torso = tree.body_index("torso")
    inverse_rotation = rotation[:, torso].transpose(0, 2, 1)
    result = [values[:, [feature["names"].index(f"{name}.pos") for name in WAIST_NAMES]]]
    for link in ("l_wrist_connector", "r_wrist_connector"):
        wrist = tree.body_index(link)
        xyz = np.einsum("nij,nj->ni", inverse_rotation, position[:, wrist] - position[:, torso])
        quaternion = Rotation.from_matrix(inverse_rotation @ rotation[:, wrist]).as_quat()
        for index in range(1, len(quaternion)):
            if quaternion[index - 1] @ quaternion[index] < 0:
                quaternion[index] *= -1
        result.extend((xyz, quaternion))
    return np.concatenate(result, axis=1).astype(np.float32)


def _replace_column(table: pa.Table, name: str, values: pa.Array) -> pa.Table:
    index = table.schema.get_field_index(name)
    return table.append_column(name, values) if index < 0 else table.set_column(index, name, values)


def convert(
    root: Path,
    output: Path,
    source_repo: str,
    repo_id: str,
    source_revision: str,
    urdf: Path,
    fk_helper: Path,
    *,
    pjs_confirmed: bool = False,
) -> dict:
    root, output, urdf, fk_helper = (path.resolve() for path in (root, output, urdf, fk_helper))
    if not pjs_confirmed:
        raise ValueError("Explicit --pjs-confirmed is required for waist and wrist action semantics")
    if output.exists() or root == output or root in output.parents or output in root.parents:
        raise ValueError("Output must be a new directory outside the source dataset")
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("Expected a LeRobot v3.0 dataset")
    reserved = ("meta/ee_transform.json", "meta/fk_assets", "meta/source_README.md")
    if any((root / path).exists() for path in reserved):
        raise ValueError("Source already contains derived conversion assets")
    if any(f"source.{key}" in info["features"] for key in KEYS):
        raise ValueError("Source archival feature names already exist")
    tree = load_tree(urdf, fk_helper)
    mapping = {}
    for key in KEYS:
        mapped, _ = joint_mapping(info["features"][key], tree)
        mapping[key] = dict(zip(info["features"][key]["names"], mapped, strict=True))

    paths = sorted((root / "data").rglob("*.parquet"))
    columns = [*KEYS, "index", "episode_index", "frame_index"]
    rows = pa.concat_tables([pq.read_table(path, columns=columns) for path in paths])
    indices = rows["index"].to_numpy()
    episodes, frames = rows["episode_index"].to_numpy(), rows["frame_index"].to_numpy()
    if len(rows) != info["total_frames"] or not np.array_equal(indices, np.arange(len(rows))):
        raise ValueError("Data must contain every consecutive index in shard order")
    if not np.array_equal(np.unique(episodes), np.arange(info["total_episodes"])):
        raise ValueError("Episode coverage differs from metadata")
    originals = {key: np.asarray(rows[key].to_pylist(), dtype=np.float32) for key in KEYS}
    converted = {key: np.empty((len(rows), 17), dtype=np.float32) for key in KEYS}
    new_features = copy.deepcopy(info["features"])
    for key in KEYS:
        new_features[f"source.{key}"] = copy.deepcopy(info["features"][key])
        new_features[key] = {"dtype": "float32", "shape": [17], "names": OUTPUT_NAMES.copy()}
    episode_stats = {}
    for episode in range(info["total_episodes"]):
        selected = np.flatnonzero(episodes == episode)
        selected = selected[np.argsort(frames[selected])]
        if not np.array_equal(frames[selected], np.arange(len(selected))):
            raise ValueError(f"Non-consecutive frames in episode {episode}")
        transformed = {}
        for key in KEYS:
            converted[key][selected] = wrist_features(originals[key][selected], info["features"][key], tree)
            transformed[key] = converted[key][selected]
            transformed[f"source.{key}"] = originals[key][selected]
        episode_stats[episode] = compute_episode_stats(
            {key: values.astype(np.float64) for key, values in transformed.items()}, new_features
        )

    hashes = source_files(root)
    shutil.copytree(root, output, ignore=shutil.ignore_patterns(".cache", ".git"))
    for source_path in paths:
        table = pq.read_table(source_path)
        selected = table["index"].to_numpy()
        for key in KEYS:
            table = table.append_column(f"source.{key}", table[key])
            table = _replace_column(
                table, key, pa.array(converted[key][selected].tolist(), type=pa.list_(pa.float32(), 17))
            )
        # Keep embedded image bytes and every unchanged Arrow column exactly as stored.
        metadata = dict(table.schema.metadata or {})
        metadata.pop(b"pandas", None)
        hf_features = get_hf_features_from_features(
            {key: {**feature, "shape": tuple(feature["shape"])} for key, feature in new_features.items()}
        )
        metadata[b"huggingface"] = hf_features.arrow_schema.metadata[b"huggingface"]
        table = table.replace_schema_metadata(metadata)
        write_table_one_row_group_per_episode(table, output / source_path.relative_to(root))

    episode_paths = sorted((root / "meta/episodes").rglob("*.parquet"))
    seen = []
    for source_path in episode_paths:
        table = pq.read_table(source_path)
        episode_indices = table["episode_index"].to_pylist()
        seen.extend(episode_indices)
        for key in KEYS:
            for name in list(table.column_names):
                if name.startswith(f"stats/{key}/"):
                    table = table.append_column(
                        name.replace(f"stats/{key}/", f"stats/source.{key}/"), table[name]
                    )
            for stat in episode_stats[episode_indices[0]][key]:
                values = [episode_stats[index][key][stat].tolist() for index in episode_indices]
                table = _replace_column(table, f"stats/{key}/{stat}", pa.array(values))
            for stat in episode_stats[episode_indices[0]][f"source.{key}"]:
                name = f"stats/source.{key}/{stat}"
                if name not in table.column_names:
                    values = [
                        episode_stats[index][f"source.{key}"][stat].tolist() for index in episode_indices
                    ]
                    table = table.append_column(name, pa.array(values))
        # Episode statistics have no image features; infer their new variable-length schema.
        table = table.replace_schema_metadata(None)
        pq.write_table(table, output / source_path.relative_to(root), compression="snappy")
    if sorted(seen) != list(range(info["total_episodes"])):
        raise ValueError("Episode metadata does not cover every episode exactly once")
    stats = load_stats(root) or {}
    original_stats = copy.deepcopy(stats)
    stats.update(
        compute_episode_stats(
            {key: values.astype(np.float64) for key, values in converted.items()}, new_features
        )
    )
    for key in KEYS:
        if key in original_stats:
            stats[f"source.{key}"] = original_stats[key]
    write_stats(stats, output)
    info["features"] = new_features
    (output / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")

    assets = output / "meta/fk_assets"
    assets.mkdir()
    for source, filename in (
        (urdf, "robot.urdf"),
        (fk_helper, "fk.py"),
        (Path(__file__), Path(__file__).name),
    ):
        shutil.copy2(source, assets / filename)
    if (root / "README.md").exists():
        shutil.copy2(root / "README.md", output / "meta/source_README.md")
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_repo_id": source_repo,
        "source_revision": source_revision,
        "repo_id": repo_id,
        "source_root": str(root),
        "total_frames": len(rows),
        "total_episodes": info["total_episodes"],
        "source_files_sha256": hashes,
        "urdf": str(urdf),
        "urdf_sha256": sha256(urdf),
        "fk_helper": str(fk_helper),
        "fk_helper_sha256": sha256(fk_helper),
        "converter_sha256": sha256(Path(__file__)),
        "joint_mapping": mapping,
        "reference_frame": "torso",
        "wrist_links": ["l_wrist_connector", "r_wrist_connector"],
        "formula": "T_torso_wrist = inverse(T_root_torso(q)) @ T_root_wrist(q)",
        "feature_names": OUTPUT_NAMES,
        "position_unit": "metre",
        "joint_unit": "radian",
        "quaternion_order": "xyzw",
        "quaternion_sign": "continuous per episode, side, and feature",
        "action_semantics": "User confirmed recorded waist and wrist actions are PJS; FK(action) at same row",
        "action_semantics_confirmation": "모두 PJS로 기록함",
        "action_semantics_evidence": (
            "Explicit user confirmation is required because action control mode is not stored "
            "in the source per-frame schema."
        ),
        "pjs_confirmed": True,
        "future_shift_frames": 0,
        "joint_sign_changes": False,
        "unrecorded_urdf_joints": "zero; none is an ancestor of the torso or wrist target links",
        "original_features": {key: f"source.{key}" for key in KEYS},
        "hardware_executed": False,
        "video_storage": "independent byte-for-byte copies",
        "versions": {
            "python": platform.python_version(),
            **{
                name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "pyarrow", "datasets", "lerobot")
            },
        },
        "assets_sha256": {path.name: sha256(path) for path in sorted(assets.iterdir())},
    }
    (output / "meta/ee_transform.json").write_text(json.dumps(manifest, indent=2) + "\n")
    reproduction = " \\\n  ".join(
        [
            f"uv run --no-sync --with scipy=={manifest['versions']['scipy']} python "
            + shlex.quote(str(assets / Path(__file__).name)),
            "--root " + shlex.quote(str(root)),
            "--output " + shlex.quote(str(output.with_name(output.name + "_reproduced"))),
            "--source-repo " + shlex.quote(source_repo),
            "--repo-id " + shlex.quote(repo_id + "_reproduced"),
            "--source-revision " + shlex.quote(source_revision),
            "--urdf " + shlex.quote(str(assets / "robot.urdf")),
            "--fk-helper " + shlex.quote(str(assets / "fk.py")),
            "--pjs-confirmed",
        ]
    )
    (output / "README.md").write_text(
        f"# {repo_id}\n\nDerived from `{source_repo}` at `{source_revision}`.\n\n"
        f"All {len(rows)} frames and {info['total_episodes']} episodes are retained at {info['fps']} Hz.\n"
        "`observation.state` and `action` are 17D: waist yaw/roll/pitch in radians, then left and right "
        "wrist xyz in metres and quaternion xyzw, relative to the URDF torso frame.\n"
        "The wrist frames are l_wrist_connector and r_wrist_connector; these are not calibrated tool tips.\n"
        "Each recorded PJS action is converted with FK at its own timestamp, without a future shift.\n"
        "Exact 31D originals remain in `source.observation.state` and `source.action`.\n"
        "Images, tactile, other recorded fields, episode references, and timing are preserved.\n\n"
        "See `meta/ee_transform.json` for mappings, hashes, units, and software versions; "
        "`meta/fk_assets/` contains the URDF, FK helper, and converter. "
        "From the LeRobot environment, rerun using the original source and saved assets:\n\n"
        f"```bash\n{reproduction}\n```\n\n"
        "The original dataset description, when present, is `meta/source_README.md`.\n"
        "This is offline kinematic data conversion; no hardware execution or IK feasibility is established.\n"
    )
    if source_files(root) != hashes:
        raise RuntimeError("Source files changed during conversion")
    return manifest


def main():
    project = next(
        (path for path in Path(__file__).resolve().parents if (path / URDF_RELATIVE).is_file()), None
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--urdf", type=Path, default=project / URDF_RELATIVE if project else None)
    parser.add_argument("--fk-helper", type=Path, default=project / FK_RELATIVE if project else None)
    parser.add_argument("--pjs-confirmed", action="store_true", required=True)
    args = parser.parse_args()
    if args.urdf is None or args.fk_helper is None:
        parser.error("--urdf and --fk-helper are required outside the original repository")
    manifest = convert(**vars(args))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "frames": manifest["total_frames"],
                "episodes": manifest["total_episodes"],
                "hardware_executed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
