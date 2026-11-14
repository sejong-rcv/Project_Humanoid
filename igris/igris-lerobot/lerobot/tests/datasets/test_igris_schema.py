import copy
import hashlib
import json

import datasets
import numpy as np
import pyarrow.parquet as pq
import pytest

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.igris_schema import (
    MOTOR_NAMES,
    POSITION_KEYS,
    POSITION_NAMES,
    PROJECTED_KEYS,
    SDK_MOTOR_NAMES,
    SDK_TORQUE_NAMES,
    TORQUE_KEYS,
    TORQUE_NAMES,
    project_dataset,
    project_features,
    validate_features,
)
from lerobot.datasets.io_utils import load_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def source_features():
    leg_names = [
        f"{side}_{joint}.pos"
        for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
    ]
    names = (
        list(POSITION_NAMES[:3]) + leg_names + list(POSITION_NAMES[3:]) + ["neck_yaw.pos", "neck_pitch.pos"]
    )
    features = {
        "observation.state": {"dtype": "float32", "shape": (31,), "names": names[3:] + names[:3]},
        "action": {"dtype": "float32", "shape": (31,), "names": list(reversed(names))},
        **{key: {"dtype": "float32", "shape": (31,), "names": None} for key in TORQUE_KEYS},
        "observation.motor_current_A": {"dtype": "float32", "shape": (31,), "names": None},
        "observation.lowstate_age_s": {"dtype": "float32", "shape": (1,), "names": None},
        "observation.tactile_left_raw": {"dtype": "float32", "shape": (256,), "names": None},
        "observation.usb_tactile_right_raw": {"dtype": "float32", "shape": (256,), "names": None},
    }
    for camera in ("head_cam", "tactile_left_heatmap"):
        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": (16, 16, 3),
            "names": ["height", "width", "channels"],
        }
    return features


@pytest.fixture(params=("legacy31", "named31", "named17"))
def source(tmp_path, request):
    features = source_features()
    if request.param != "legacy31":
        names_by_key = {
            TORQUE_KEYS[0]: SDK_TORQUE_NAMES if request.param == "named31" else TORQUE_NAMES,
            TORQUE_KEYS[1]: SDK_MOTOR_NAMES if request.param == "named31" else MOTOR_NAMES,
        }
        for key, names in names_by_key.items():
            features[key]["shape"] = (len(names),)
            features[key]["names"] = list(reversed(names))
    ds = LeRobotDataset.create(
        "test/schema",
        root=tmp_path / "source",
        fps=15,
        features=features,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
    )
    for episode in range(2):
        for index in range(3):
            values = {
                key: np.arange(feature["shape"][0], dtype=np.float32) + index + episode * 10
                for key, feature in features.items()
                if feature["dtype"] != "video"
            }
            values.update(
                {
                    key: np.full((16, 16, 3), index * 40 + episode * 10, dtype=np.uint8)
                    for key, feature in features.items()
                    if feature["dtype"] == "video"
                }
            )
            ds.add_frame({**values, "task": f"task-{episode}"})
        ds.save_episode()
    ds.finalize()
    return ds.root


def hashes(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_feature_projection_is_named_independent_and_preserves_telemetry():
    features = source_features()
    before = copy.deepcopy(features)
    projected = project_features(features)

    validate_features(projected)
    assert features == before
    expected_names = {
        **dict.fromkeys(POSITION_KEYS, POSITION_NAMES),
        TORQUE_KEYS[0]: TORQUE_NAMES,
        TORQUE_KEYS[1]: MOTOR_NAMES,
    }
    for key in PROJECTED_KEYS:
        assert projected[key]["shape"] == (17,)
        assert tuple(projected[key]["names"]) == expected_names[key]
    assert set(features) - set(projected) == {
        "observation.tactile_left_raw",
        "observation.usb_tactile_right_raw",
    }
    for key in set(projected) - set(PROJECTED_KEYS):
        assert projected[key] == before[key]
    projected["observation.motor_current_A"]["shape"] = (1,)
    assert features["observation.motor_current_A"]["shape"] == (31,)


@pytest.mark.parametrize(
    "invalid",
    [
        "missing_joint",
        "duplicate_joint",
        "missing_torque",
        "short_torque",
        "unknown_torque",
        "wrong_motor_names",
    ],
)
def test_invalid_feature_contract_fails_closed(invalid):
    features = source_features()
    if invalid == "missing_joint":
        features["action"]["names"][0] = "unknown.pos"
        features["action"]["names"][10] = "not_a_wrist.pos"
    elif invalid == "duplicate_joint":
        features["action"]["names"][0] = features["action"]["names"][1]
    elif invalid == "missing_torque":
        del features[TORQUE_KEYS[0]]
    elif invalid == "unknown_torque":
        features[TORQUE_KEYS[0]]["names"] = list(SDK_TORQUE_NAMES)
        features[TORQUE_KEYS[0]]["names"][20] = "unknown_wrist"
    elif invalid == "wrong_motor_names":
        features[TORQUE_KEYS[1]]["names"] = list(SDK_TORQUE_NAMES)
    else:
        features[TORQUE_KEYS[0]]["shape"] = (17,)
    with pytest.raises(ValueError):
        project_features(features)


def test_motor_labels_preserve_coupled_actuator_semantics():
    assert tuple(name.removesuffix(".pos") for name in POSITION_NAMES) == TORQUE_NAMES
    assert TORQUE_NAMES[1:3] == ("waist_roll", "waist_pitch")
    assert MOTOR_NAMES[1:3] == ("waist_left_motor", "waist_right_motor")
    assert TORQUE_NAMES[8:10] == ("left_wrist_roll", "left_wrist_pitch")
    assert MOTOR_NAMES[8:10] == ("left_wrist_front_motor", "left_wrist_back_motor")
    assert TORQUE_NAMES[15:17] == ("right_wrist_roll", "right_wrist_pitch")
    assert MOTOR_NAMES[15:17] == ("right_wrist_front_motor", "right_wrist_back_motor")


def test_validator_rejects_noncanonical_torque_order():
    features = project_features(source_features())
    features[TORQUE_KEYS[0]]["names"] = list(reversed(TORQUE_NAMES))
    with pytest.raises(ValueError, match="canonical 17D"):
        validate_features(features)


def test_dataset_projection_preserves_every_unrelated_value_stat_and_video(source, tmp_path):
    before_hashes = hashes(source)
    target = tmp_path / "canonical"
    project_dataset(source, target)
    assert hashes(source) == before_hashes
    old_info = json.loads((source / "meta/info.json").read_text())
    info = json.loads((target / "meta/info.json").read_text())
    validate_features(info["features"])
    assert info["total_frames"] == old_info["total_frames"] == 6
    assert info["total_episodes"] == old_info["total_episodes"] == 2
    mapping = {
        key: [old_info["features"][key]["names"].index(name) for name in POSITION_NAMES]
        for key in POSITION_KEYS
    }
    for key, names in zip(TORQUE_KEYS, (TORQUE_NAMES, MOTOR_NAMES), strict=True):
        source_names = old_info["features"][key].get("names")
        mapping[key] = (
            [source_names.index(name) for name in names]
            if source_names is not None
            else [0, 1, 2, *range(15, 29)]
        )
        assert info["features"][key]["shape"] == [17]
        assert info["features"][key]["names"] == list(names)

    for source_path in (source / "data").rglob("*.parquet"):
        path = target / source_path.relative_to(source)
        original, actual = pq.read_table(source_path), pq.read_table(path)
        assert not any("tactile" in key and key.endswith("_raw") for key in actual.column_names)
        assert b"tactile_left_raw" not in actual.schema.metadata[b"huggingface"]
        for key in actual.column_names:
            if key in PROJECTED_KEYS:
                np.testing.assert_array_equal(
                    actual[key].to_pylist(), np.asarray(original[key].to_pylist())[:, mapping[key]]
                )
            else:
                assert actual[key].equals(original[key]), key
        loaded = datasets.Dataset.from_parquet(str(path))
        assert len(loaded[0]["observation.state"]) == 17
        assert all(len(loaded[0][key]) == 17 for key in TORQUE_KEYS)
        assert len(loaded[0]["observation.motor_current_A"]) == 31

    original_stats, actual_stats = load_stats(source), load_stats(target)
    assert not any("tactile" in key and key.endswith("_raw") for key in actual_stats)
    for key, stats in actual_stats.items():
        for name, value in stats.items():
            expected = original_stats[key][name]
            if key in PROJECTED_KEYS and name != "count":
                expected = expected[mapping[key]]
            np.testing.assert_array_equal(value, expected)

    for source_path in (source / "meta/episodes").rglob("*.parquet"):
        original = pq.read_table(source_path)
        actual = pq.read_table(target / source_path.relative_to(source))
        assert not any("tactile" in key and "_raw/" in key for key in actual.column_names)
        for column in actual.column_names:
            matched = next((key for key in PROJECTED_KEYS if column.startswith(f"stats/{key}/")), None)
            if matched and not column.endswith("/count"):
                expected = np.asarray(original[column].to_pylist())[:, mapping[matched]]
                np.testing.assert_array_equal(actual[column].to_pylist(), expected)
            else:
                assert actual[column].equals(original[column]), column

    assert (target / "meta/tasks.parquet").read_bytes() == (source / "meta/tasks.parquet").read_bytes()
    videos = list((source / "videos").rglob("*.mp4"))
    assert videos
    for path in videos:
        assert (target / path.relative_to(source)).read_bytes() == path.read_bytes()

    repeated = tmp_path / "canonical_again"
    project_dataset(target, repeated)
    assert hashes(repeated) == hashes(target)


def test_projection_refuses_existing_target_without_overwrite(source, tmp_path):
    target = tmp_path / "existing"
    target.mkdir()
    marker = target / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="new directory"):
        project_dataset(source, target)
    assert marker.read_text() == "keep"
