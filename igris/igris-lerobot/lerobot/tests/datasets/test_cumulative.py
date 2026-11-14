import hashlib
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lerobot.datasets import cumulative
from lerobot.datasets.igris_schema import MOTOR_NAMES, POSITION_NAMES, TORQUE_KEYS, TORQUE_NAMES
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.record_phases import PHASE_FEATURE, PHASE_KEY

REPO_ID = "test/cumulative"


class FakeHub:
    """A local commit store; aggregation and file verification remain real."""

    def __init__(self, root):
        self.root = root
        self.head = "initial"
        self.revisions = {self.head: root / self.head}
        self.revisions[self.head].mkdir(parents=True)
        self.uploads = []
        self.failure = None

    def create_repo(self, **kwargs):
        assert kwargs["repo_id"] == REPO_ID

    def dataset_info(self, repo_id, revision="main", files_metadata=False):
        assert repo_id == REPO_ID
        revision = self.head if revision == "main" else revision
        siblings = []
        for path in sorted(self.revisions[revision].rglob("*")):
            if not path.is_file():
                continue
            data = path.read_bytes()
            use_lfs = path.suffix == ".parquet"
            siblings.append(
                SimpleNamespace(
                    rfilename=path.relative_to(self.revisions[revision]).as_posix(),
                    size=len(data),
                    lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if use_lfs else None,
                    blob_id=hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(),
                )
            )
        return SimpleNamespace(sha=revision, siblings=siblings, private=True)

    def snapshot(self, repo_id, repo_type, revision):
        assert repo_id == REPO_ID
        assert repo_type == "dataset"
        return str(self.revisions[revision])

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs)
        failure, self.failure = self.failure, None
        if failure == "before":
            raise ConnectionError("upload failed before commit")
        if failure == "conflict":
            self.revisions["concurrent"] = self.root / "concurrent"
            shutil.copytree(self.revisions[self.head], self.revisions["concurrent"])
            self.head = "concurrent"
        if kwargs["parent_commit"] != self.head:
            raise RuntimeError("parent commit conflict")
        revision = f"commit-{len(self.uploads)}"
        destination = self.root / revision
        shutil.copytree(kwargs["folder_path"], destination)
        self.revisions[revision] = destination
        self.head = revision
        if failure == "after":
            raise ConnectionError("response lost after commit")
        return SimpleNamespace(oid=revision)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    hub = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(cumulative, "HfApi", lambda: hub)
    monkeypatch.setattr(cumulative, "snapshot_download", hub.snapshot)
    return hub


def make_session(tmp_path, name, tasks=("pick",), *, fps=15, width=17, named_tau=False, phases=None):
    dataset = LeRobotDataset.create(
        repo_id=f"test/{name}",
        root=tmp_path / name,
        fps=fps,
        features={
            **({PHASE_KEY: PHASE_FEATURE} if phases else {}),
            "observation.state": {
                "dtype": "float32",
                "shape": (width,),
                "names": list(POSITION_NAMES[:width]),
            },
            "action": {"dtype": "float32", "shape": (width,), "names": list(POSITION_NAMES[:width])},
            **{
                key: {
                    "dtype": "float32",
                    "shape": (17,) if named_tau else (31,),
                    "names": list(names) if named_tau else None,
                }
                for key, names in zip(TORQUE_KEYS, (TORQUE_NAMES, MOTOR_NAMES), strict=True)
            },
        },
    )
    for episode, task in enumerate(tasks):
        for index in range(3):
            values = np.full(width, episode * 10 + index, dtype=np.float32)
            dataset.add_frame(
                {
                    "observation.state": values,
                    "action": values + 1,
                    "task": task,
                    **({PHASE_KEY: np.array([phases[index]], dtype=np.int64)} if phases else {}),
                    **{
                        key: np.arange(31, dtype=np.float32)[[0, 1, 2, *range(15, 29)]]
                        if named_tau
                        else np.arange(31, dtype=np.float32)
                        for key in TORQUE_KEYS
                    },
                }
            )
        dataset.save_episode()
    dataset.finalize()
    return dataset.root


def read_frames(root):
    return pd.concat([pd.read_parquet(path) for path in sorted((root / "data").rglob("*.parquet"))])


def append(roots, tmp_path):
    return cumulative.append_datasets(roots, REPO_ID, cache_dir=tmp_path / "cache")


def test_append_preserves_original_data_and_task_labels(tmp_path, hub):
    first = make_session(tmp_path, "first", ("pick", "place"))
    second = make_session(tmp_path, "second", ("place", "stack"), named_tau=True)
    original = {root: cumulative.file_hashes(root) for root in (first, second)}

    initial = append([first], tmp_path)
    result = append([second], tmp_path)
    root = hub.revisions[result["revision"]]
    info = cumulative.validate_dataset(root)

    assert info["total_episodes"] == result["total_episodes"] == 4
    assert info["total_frames"] == result["total_frames"] == 12
    assert hub.uploads[-1]["parent_commit"] == initial["revision"]
    expected = pd.concat([read_frames(first), read_frames(second)], ignore_index=True)
    actual = read_frames(root)
    for key in ("observation.state", "action"):
        np.testing.assert_array_equal(np.stack(actual[key]), np.stack(expected[key]))
    for key, names in zip(TORQUE_KEYS, (TORQUE_NAMES, MOTOR_NAMES), strict=True):
        np.testing.assert_array_equal(np.stack(actual[key]), np.tile([0, 1, 2, *range(15, 29)], (12, 1)))
        assert info["features"][key]["names"] == list(names)
        assert info["features"][key]["shape"] == [17]
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    assert set(tasks.index) == {"pick", "place", "stack"}
    ledger = json.loads((root / cumulative.LEDGER).read_text())
    assert ledger["schema"] == cumulative.PROJECTION
    assert all(entry["projection"] == cumulative.PROJECTION for entry in ledger["sources"])
    assert [(entry["episode_from"], entry["episode_to"]) for entry in ledger["sources"]] == [(0, 2), (2, 4)]
    assert {root: cumulative.file_hashes(root) for root in original} == original
    stats = cumulative.load_stats(root)
    assert stats["index"]["max"].item() == 11
    assert stats["episode_index"]["max"].item() == 3


def test_replay_is_deduplicated_even_after_source_is_moved(tmp_path, hub):
    source = make_session(tmp_path, "session")
    first = append([source, source], tmp_path)
    relocated = tmp_path / "relocated"
    shutil.copytree(source, relocated)

    result = append([relocated], tmp_path)

    assert result["already_present"] is True
    assert result["revision"] == first["revision"]
    assert result["total_episodes"] == 1
    assert len(hub.uploads) == 1


def test_phase_annotations_append_to_legacy_without_changing_sources(tmp_path, hub):
    first = make_session(tmp_path, "legacy")
    second = make_session(tmp_path, "annotated", phases=[1, 4, 6])
    third = make_session(tmp_path, "later_legacy", tasks=("stack",))
    original = {root: cumulative.file_hashes(root) for root in (first, second, third)}
    initial = append([first], tmp_path)
    baseline = hub.revisions[initial["revision"]]
    baseline_hashes = cumulative.file_hashes(baseline)
    result = append([second], tmp_path)
    assert read_frames(hub.revisions[result["revision"]])[PHASE_KEY].tolist() == [0, 0, 0, 1, 4, 6]
    result = append([third], tmp_path)
    root = hub.revisions[result["revision"]]
    cumulative.validate_dataset(root)
    assert read_frames(root)[PHASE_KEY].tolist() == [0, 0, 0, 1, 4, 6, 0, 0, 0]
    assert cumulative.file_hashes(baseline) == baseline_hashes
    assert {root: cumulative.file_hashes(root) for root in original} == original
    assert append([second], tmp_path)["already_present"]
    dataset = LeRobotDataset(REPO_ID, root=root)
    assert dataset[3][PHASE_KEY].item() == 1
    assert dataset[0][PHASE_KEY].item() == 0
    assert dataset.meta.stats[PHASE_KEY]["count"].item() == 9
    episode_stats = pd.concat([pd.read_parquet(p) for p in (root / "meta/episodes").rglob("*.parquet")])
    assert [int(v[0]) for v in episode_stats[f"stats/{PHASE_KEY}/count"]] == [3, 3, 3]
    assert [int(v[0]) for v in episode_stats[f"stats/{PHASE_KEY}/max"]] == [0, 6, 0]


def test_invalid_phase_never_publishes(tmp_path, hub):
    invalid = make_session(tmp_path, "invalid_phase", phases=[1, 4, 7])
    with pytest.raises(ValueError, match="Invalid recording phase values"):
        append([invalid], tmp_path)
    assert not hub.uploads


@pytest.mark.parametrize("change", [{"fps": 30}, {"width": 3}])
def test_incompatible_session_does_not_publish(tmp_path, hub, change):
    initial = append([make_session(tmp_path, "first")], tmp_path)
    incompatible = make_session(tmp_path, "different", **change)

    with pytest.raises(ValueError, match="Same (fps|features)|17D or 31D"):
        append([incompatible], tmp_path)

    assert hub.head == initial["revision"]
    assert len(hub.uploads) == 1


@pytest.mark.parametrize("failure", ["before", "after"])
def test_failed_upload_retry_never_duplicates_session(tmp_path, hub, failure):
    source = make_session(tmp_path, "session")
    original = cumulative.file_hashes(source)
    hub.failure = failure

    with pytest.raises(ConnectionError):
        append([source], tmp_path)
    result = append([source], tmp_path)

    assert result["total_episodes"] == 1
    assert result["total_frames"] == 3
    assert result["already_present"] == (failure == "after")
    assert len(hub.uploads) == (1 if failure == "after" else 2)
    assert cumulative.file_hashes(source) == original


def test_conflicting_parent_is_rejected_and_retry_uses_new_head(tmp_path, hub):
    first = append([make_session(tmp_path, "first")], tmp_path)
    second = make_session(tmp_path, "second", ("stack",))
    hub.failure = "conflict"

    with pytest.raises(RuntimeError, match="parent commit conflict"):
        append([second], tmp_path)
    assert hub.uploads[-1]["parent_commit"] == first["revision"]
    assert cumulative.validate_dataset(hub.revisions[hub.head])["total_episodes"] == 1

    result = append([second], tmp_path)
    assert hub.uploads[-1]["parent_commit"] == "concurrent"
    assert result["total_episodes"] == 2


def test_reusing_published_session_name_with_changed_content_is_rejected(tmp_path, hub):
    source = make_session(tmp_path, "session")
    first = append([source], tmp_path)
    stats_path = source / "meta/stats.json"
    stats_path.write_text(stats_path.read_text() + "\n")

    with pytest.raises(ValueError, match="(?i)(changed|already|name)"):
        append([source], tmp_path)

    assert hub.head == first["revision"]
    assert len(hub.uploads) == 1


def test_cumulative_dataset_cannot_be_reingested_as_a_session(tmp_path, hub):
    result = append([make_session(tmp_path, "session")], tmp_path)

    with pytest.raises(ValueError, match="(?i)(cumulative|ledger)"):
        append([hub.revisions[result["revision"]]], tmp_path)

    assert len(hub.uploads) == 1


def test_retry_after_failed_verification_rechecks_remote_and_saves_receipt(tmp_path, hub, monkeypatch):
    source = make_session(tmp_path, "session")
    verify_remote = cumulative._verify_remote
    verified_revisions = []

    def fail_first_verification(api, repo_id, revision, root):
        verified_revisions.append(revision)
        if len(verified_revisions) == 1:
            raise ConnectionError("remote verification temporarily unavailable")
        verify_remote(api, repo_id, revision, root)

    monkeypatch.setattr(cumulative, "_verify_remote", fail_first_verification)
    with pytest.raises(ConnectionError, match="verification"):
        append([source], tmp_path)
    assert not (tmp_path / "cache/last_commit.json").exists()

    result = append([source], tmp_path)

    assert result["already_present"] is True
    assert verified_revisions == [result["revision"], result["revision"]]
    assert len(hub.uploads) == 1
    assert json.loads((tmp_path / "cache/last_commit.json").read_text()) == result


def test_validation_rejects_frames_outside_episode_metadata(tmp_path):
    source = make_session(tmp_path, "session")
    path = next((source / "meta/episodes").rglob("*.parquet"))
    metadata = pd.read_parquet(path)
    metadata.loc[0, "length"] = 2
    metadata.loc[0, "dataset_to_index"] = 2
    metadata.to_parquet(path, index=False)

    with pytest.raises(ValueError, match="(?i)(range|coverage|length|frame)"):
        cumulative.validate_dataset(source)
