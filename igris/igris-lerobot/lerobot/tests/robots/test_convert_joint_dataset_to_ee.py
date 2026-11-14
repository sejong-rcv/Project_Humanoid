"""Standalone focused check: uv run --no-sync --with scipy python tests/robots/test_convert_joint_dataset_to_ee.py."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/igris"))
from convert_joint_dataset_to_ee import (
    ARM_NAMES,
    FK_RELATIVE,
    JOINT_NAMES,
    KEYS,
    LEG_NAMES,
    OUTPUT_NAMES,
    convert,
    joint_mapping,
    load_tree,
    source_files,
    wrist_features,
)

from lerobot.datasets import LeRobotDataset
from lerobot.utils.feature_utils import dataset_to_policy_features


def synthetic_urdf(path):
    robot = ET.Element("robot", name="analytic")
    ET.SubElement(robot, "link", name="root")

    def add(name, parent, child, xyz="0 0 0", axis="0 0 1"):
        ET.SubElement(robot, "link", name=child)
        joint = ET.SubElement(robot, "joint", name=name, type="fixed" if axis is None else "continuous")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "origin", xyz=xyz)
        if axis is not None:
            ET.SubElement(joint, "axis", xyz=axis)

    add("waist_yaw", "root", "yaw")
    add("waist_roll", "yaw", "roll", axis="1 0 0")
    add("waist_pitch", "roll", "torso", xyz="0 0 1", axis="0 1 0")
    for side, y in (("l", 1), ("r", -1)):
        previous = "torso"
        for index, name in enumerate(ARM_NAMES):
            joint = f"{side}_{name}"
            add(joint, previous, joint, f"1 {y} 2" if index == 0 else "0 0 0")
            previous = joint
        add(f"{side}_connector", previous, f"{side}_wrist_connector", "0 0 -0.5", axis=None)
        previous = "root"
        for name in LEG_NAMES:
            joint = f"{side}_{name}"
            add(joint, previous, joint)
            previous = joint
    add("neck_yaw", "torso", "neck_yaw")
    add("neck_pitch", "neck_yaw", "head")
    ET.ElementTree(robot).write(path)


def check():
    project = Path(__file__).resolve().parents[5]
    helper = project / FK_RELATIVE
    feature = {"dtype": "float32", "shape": (31,), "names": [f"{name}.pos" for name in reversed(JOINT_NAMES)]}
    with TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        urdf = tmp / "analytic.urdf"
        synthetic_urdf(urdf)
        tree = load_tree(urdf, helper)
        zero = np.zeros((1, 31), dtype=np.float32)
        expected_zero = [[0, 0, 0, 1, 1, 1.5, 0, 0, 0, 1, 1, -1, 1.5, 0, 0, 0, 1]]
        np.testing.assert_allclose(wrist_features(zero, feature, tree), expected_zero, atol=1e-7)
        moving_waist = np.repeat(zero, 2, axis=0)
        for name, value in (("waist_yaw", 0.7), ("waist_roll", -0.4), ("waist_pitch", 0.2)):
            moving_waist[1, feature["names"].index(f"{name}.pos")] = value
        moved = wrist_features(moving_waist, feature, tree)
        np.testing.assert_allclose(moved[0, 3:], moved[1, 3:], atol=1e-7)
        np.testing.assert_allclose(moved[1, :3], [0.7, -0.4, 0.2], atol=1e-7)
        malformed = dict(feature, names=feature["names"][:-1] + [feature["names"][0]])
        try:
            joint_mapping(malformed, tree)
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate joint names accepted")

        root, output = tmp / "source", tmp / "derived"
        writer = LeRobotDataset.create(
            "local/source",
            fps=15,
            root=root,
            features=dict.fromkeys(KEYS, feature)
            | {"observation.tactile_left_raw": {"dtype": "float32", "shape": (2,)}},
            robot_type="igris_c",
            use_videos=False,
        )
        states, actions = [], []
        for count in (3, 2):
            for index in range(count):
                state = moving_waist[index % 2].copy()
                state[feature["names"].index("left_shoulder_pitch.pos")] = [0, 2.5, 3.5][index]
                action = state.copy()
                action[feature["names"].index("right_shoulder_yaw.pos")] = -0.5
                states.append(state)
                actions.append(action)
                writer.add_frame(
                    {
                        "observation.state": state,
                        "action": action,
                        "observation.tactile_left_raw": np.array([index, count], dtype=np.float32),
                        "task": "analytic wrist poses",
                    }
                )
            writer.save_episode()
        writer.finalize()
        source_path = next((root / "data").rglob("*.parquet"))
        source_table = pq.read_table(source_path)
        pq.write_table(source_table.slice(0, 2), source_path)
        pq.write_table(source_table.slice(2), source_path.with_name("file-001.parquet"))
        (root / "README.md").write_text("original source description\n")
        (root / "videos").mkdir()
        (root / "videos/untouched.bin").write_bytes(b"immutable media bytes")
        before = source_files(root)
        kwargs = {
            "root": root,
            "output": output,
            "source_repo": "local/source",
            "repo_id": "local/derived",
            "source_revision": "fixture-revision",
            "urdf": urdf,
            "fk_helper": helper,
        }
        try:
            convert(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing PJS confirmation accepted")
        assert not output.exists()
        manifest = convert(**kwargs, pjs_confirmed=True)
        assert source_files(root) == before
        reader = LeRobotDataset("local/derived", root=output, video_backend="pyav")
        assert len(reader) == 5
        assert reader.meta.features["action"]["names"] == OUTPUT_NAMES
        assert reader.meta.features["action"]["shape"] == (17,)
        policy_features = dataset_to_policy_features(reader.meta.features)
        assert "source.action" not in policy_features and "source.observation.state" not in policy_features
        actual = {key: np.stack([reader[index][key].numpy() for index in range(5)]) for key in KEYS}
        for key, source in (("observation.state", states), ("action", actions)):
            restored = np.stack([reader[index][f"source.{key}"].numpy() for index in range(5)])
            np.testing.assert_array_equal(restored, source)
            np.testing.assert_allclose(reader.meta.stats[key]["mean"], actual[key].mean(axis=0), atol=1e-6)
            for start, stop in ((0, 3), (3, 5)):
                for quaternion in (slice(6, 10), slice(13, 17)):
                    quats = actual[key][start:stop, quaternion]
                    assert np.all(np.sum(quats[1:] * quats[:-1], axis=1) >= 0)
            angle = np.asarray(source)[:, feature["names"].index("left_shoulder_pitch.pos")]
            expected_q = np.column_stack((np.zeros((5, 2)), np.sin(angle / 2), np.cos(angle / 2)))
            np.testing.assert_allclose(actual[key][:, 6:10], expected_q, atol=1e-6)
        assert not np.array_equal(actual["observation.state"], actual["action"])
        episode_table = pq.read_table(next((output / "meta/episodes").rglob("*.parquet")))
        original_episode_table = pq.read_table(next((root / "meta/episodes").rglob("*.parquet")))
        original_stats = json.loads((root / "meta/stats.json").read_text())
        output_stats = json.loads((output / "meta/stats.json").read_text())
        for key in KEYS:
            assert output_stats[f"source.{key}"] == original_stats[key]
            for stat in original_stats[key]:
                assert episode_table[f"stats/source.{key}/{stat}"].equals(
                    original_episode_table[f"stats/{key}/{stat}"]
                )
        for key in original_stats.keys() - set(KEYS):
            assert output_stats[key] == original_stats[key]
        for index, (start, stop) in enumerate(((0, 3), (3, 5))):
            np.testing.assert_allclose(
                episode_table["stats/action/mean"][index].as_py(),
                actual["action"][start:stop].mean(axis=0),
                atol=1e-6,
            )
        for name in source_table.column_names:
            if name not in KEYS:
                out = reader.hf_dataset.with_format("arrow")[:][name]
                assert out.equals(source_table[name])
        assert (output / "meta/source_README.md").read_bytes() == (root / "README.md").read_bytes()
        media = output / "videos/untouched.bin"
        assert media.read_bytes() == (root / "videos/untouched.bin").read_bytes()
        assert media.stat().st_ino != (root / "videos/untouched.bin").stat().st_ino
        assert manifest["source_files_sha256"] == before
        assert manifest["hardware_executed"] is False
        assert json.loads((output / "meta/ee_transform.json").read_text()) == manifest
        plain_hf = Dataset.from_parquet([str(path) for path in sorted((output / "data").rglob("*.parquet"))])
        assert plain_hf[0]["index"] == 0 and len(plain_hf[0]["action"]) == 17
        assets = output / "meta/fk_assets"
        subprocess.run(
            [
                sys.executable,
                str(assets / "convert_joint_dataset_to_ee.py"),
                "--root",
                str(root),
                "--output",
                str(tmp / "reproduced"),
                "--source-repo",
                "local/source",
                "--repo-id",
                "local/reproduced",
                "--source-revision",
                "fixture-revision",
                "--urdf",
                str(assets / "robot.urdf"),
                "--fk-helper",
                str(assets / "fk.py"),
                "--pjs-confirmed",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        reproduced = pq.read_table(tmp / "reproduced" / source_path.relative_to(root))
        assert reproduced.equals(pq.read_table(output / source_path.relative_to(root)))
        try:
            convert(**kwargs, pjs_confirmed=True)
        except ValueError:
            pass
        else:
            raise AssertionError("Existing output accepted")
    print(
        "Analytic FK, waist invariance, named mapping, cross-shard continuity/stats, archive, reload, and source preservation passed"
    )


def test_convert_joint_dataset_to_ee():
    check()


if __name__ == "__main__":
    check()
