from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import venv

import pytest


AGENT_ROOT = Path(__file__).resolve().parents[1]
TOOLS = AGENT_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
SPEC = importlib.util.spec_from_file_location("run_hf_dataset", TOOLS / "run_hf_dataset.py")
pipeline = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(pipeline)


def _frozen(root: Path, counts=(1, 1, 1)) -> None:
    reports = (
        "logistics_cycle_v5/report.json",
        "tactile_visual_fusion_v3/report.json",
        "zone_tactile_v2/report.json",
    )
    for relative, count in zip(reports, counts):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = [{"frame": index * 3, "video_seconds": index / 10} for index in range(count)]
        path.write_text(json.dumps({"dataset": "owner/data", "revision": "a" * 40, "frames": frames}), encoding="utf-8")
    (root / "tactile_visual_fusion_v3/preview.mp4").write_bytes(b"fixture")


def test_detect_and_validate_replay_in_path_with_spaces(tmp_path):
    root = tmp_path / "dataset snapshot"
    _frozen(root)
    assert pipeline.detect_mode(root) == "replay"
    assert pipeline.validate_replay(root)["frame_count"] == 1


def test_replay_rejects_mismatched_frame_counts(tmp_path):
    _frozen(tmp_path, counts=(1, 2, 1))
    with pytest.raises(pipeline.PipelineInputError, match="frame counts"):
        pipeline.validate_replay(tmp_path)


def test_replay_rejects_missing_dataset_or_revision(tmp_path):
    _frozen(tmp_path)
    path = tmp_path / "zone_tactile_v2/report.json"
    report = json.loads(path.read_text())
    report.pop("revision")
    path.write_text(json.dumps(report))
    with pytest.raises(pipeline.PipelineInputError, match="non-empty dataset and revision"):
        pipeline.validate_replay(tmp_path)


def test_replay_rejects_mismatched_dataset_identity(tmp_path):
    _frozen(tmp_path)
    output = tmp_path / "output"
    exit_code = pipeline.main([
        "different/data", "--local-dataset", str(tmp_path), "--check-only", "--out", str(output)
    ])
    assert exit_code == 2
    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "FAILED"
    assert "does not match requested dataset" in report["error"]["message"]


def test_raw_validation_requires_declared_assets_and_preserves_local_provenance(tmp_path, monkeypatch):
    root = tmp_path / "raw snapshot"
    parquet = root / "data/chunk-000/file-000.parquet"
    parquet.parent.mkdir(parents=True)
    parquet.write_bytes(b"fixture")
    meta = root / "meta/info.json"
    meta.parent.mkdir()
    meta.write_text("{}")
    for relative in pipeline.RAW_VIDEOS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"video")
    assets = {}
    for key in ("dart_dir", "tapnet_dir"):
        path = tmp_path / key
        path.mkdir()
        assets[key] = str(path)
    for key in ("sam3_checkpoint", "bootstap_checkpoint"):
        path = tmp_path / f"{key}.pt"
        path.write_bytes(b"weights")
        assets[key] = str(path)
    config = {
        "schema_version": 1,
        "dataset_id": "owner/data",
        "dataset_revision_sha": "a" * 40,
        "source": {"fps": 30, "width": 640, "height": 480, "episode_index": 0, "parquet": "data/chunk-000/file-000.parquet", "head_video": pipeline.RAW_VIDEOS[0]},
        "tactile": {"calibration_end": 30},
        "references": [
            {"zone": "PALLET", "frame": 3, "box_pixel": [10, 10]},
            {"zone": "ROLLTAINER", "frame": 6, "box_pixel": [20, 20]},
        ],
        "assets": assets,
    }
    parquet_values = {"missing_columns": [], "episode_indices": [0], "frame_index_contiguous": True,
                      "tactile_shapes": {"left": [384], "right": [384]}}
    monkeypatch.setattr(pipeline, "_parquet_contract", lambda _: (pipeline.RAW_COLUMNS, 100, parquet_values))
    monkeypatch.setattr(
        pipeline,
        "_video_metadata",
        lambda path: {"frames": 100, "fps": 30.0, "width": 640, "height": 480}
        if "head_cam" in str(path)
        else {"frames": 100, "fps": 30.0, "width": 320, "height": 120},
    )
    result = pipeline.validate_raw(
        root,
        config,
        "owner/data",
        {"resolved_sha": None, "remote_provenance": False},
    )
    assert result["kind"] == "raw_umi_tactile"
    assert result["local_snapshot_provenance_unverified"] is True


def test_raw_validation_rejects_unknown_remote_revision(tmp_path, monkeypatch):
    config = {
        "source": {"fps": 30, "width": 640, "height": 480},
        "tactile": {},
        "dataset_id": "owner/data",
        "dataset_revision_sha": "a" * 40,
    }
    with pytest.raises(pipeline.PipelineInputError, match="immutable revision"):
        pipeline.validate_raw(tmp_path, config, "owner/data", {"resolved_sha": "b" * 40})


def test_failed_stage_records_exit_code_and_log(tmp_path):
    logs = tmp_path / "logs with spaces"
    logs.mkdir()
    result = pipeline.run_stage(
        "fake_failure",
        [sys.executable, "-c", "import sys; print('stage failed'); sys.exit(7)"],
        None,
        logs,
    )
    assert result["status"] == "FAILED"
    assert result["exit_code"] == 7
    assert "stage failed" in Path(result["log"]).read_text()


def test_raw_source_adapter_uses_configured_calibration_and_actual_duration(tmp_path):
    source = tmp_path / "source"
    config = pipeline.load_config(pipeline.DEFAULT_CONFIG)
    pipeline.copy_sources(source)
    pipeline.configure_raw_sources(
        source, config, config["dataset_id"], config["dataset_revision_sha"]
    )
    tactile = (source / "tactile_probe.py").read_text()
    assert "axis.axvspan(0, CALIBRATION_END / 30" in tactile
    assert "{len(rows) / 30:.2f} s video" in tactile
    assert "full 96.97 s video" not in tactile


def test_shell_check_only_accepts_dataset_name_and_paths_with_spaces(tmp_path):
    snapshot = tmp_path / "frozen dataset"
    output = tmp_path / "output run"
    _frozen(snapshot)
    command = [
        "sh", str(AGENT_ROOT / "run_dataset.sh"), "owner/data",
        "--local-dataset", str(snapshot), "--mode", "auto",
        "--check-only", "--out", str(output),
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=False,
                               env={**dict(__import__("os").environ), "ROBOT_AGENT_PYTHON": sys.executable})
    assert completed.returncode == 0, completed.stderr
    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "CHECKED"
    assert report["mode"] == "replay"
    assert report["validation"]["frame_count"] == 1


def test_shell_help_and_syntax():
    syntax = subprocess.run(["sh", "-n", str(AGENT_ROOT / "run_dataset.sh")], check=False)
    assert syntax.returncode == 0
    help_result = subprocess.run(
        ["sh", str(AGENT_ROOT / "run_dataset.sh"), "--help"],
        text=True, capture_output=True, check=False,
        env={**dict(__import__("os").environ), "ROBOT_AGENT_PYTHON": sys.executable},
    )
    assert help_result.returncode == 0
    assert "--check-only" in help_result.stdout


def test_selected_virtualenv_python_keeps_venv_prefix_and_command_path(tmp_path):
    environment = tmp_path / "isolated environment"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    selected = environment / "bin/python"
    assert selected.is_symlink()

    snapshot = tmp_path / "frozen dataset"
    output = tmp_path / "checked run"
    _frozen(snapshot)
    exit_code = pipeline.main([
        "owner/data", "--local-dataset", str(snapshot), "--mode", "replay",
        "--check-only", "--python", str(selected), "--out", str(output),
    ])
    assert exit_code == 0
    report = json.loads((output / "run.json").read_text())
    assert report["python"] == str(selected.absolute())
    command, _ = pipeline.replay_command(report["python"], tmp_path, snapshot, tmp_path / "stages")
    assert command[0] == str(selected.absolute())

    child = subprocess.run(
        [report["python"], "-c", "import sys; print(sys.prefix)"],
        text=True, capture_output=True, check=True,
    )
    assert Path(child.stdout.strip()) == environment
