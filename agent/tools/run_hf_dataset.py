#!/usr/bin/env python3
"""Materialize a Hugging Face dataset and run the frozen or raw logistics pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

from hf_dataset import DatasetInputError, materialize_dataset, normalize_dataset_id


AGENT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_SOURCE = AGENT_ROOT / "experiments" / "rolltainer_view"
DEFAULT_CONFIG = AGENT_ROOT / "configs" / "hf_umi_tactile.json"
FROZEN_INPUTS = (
    "logistics_cycle_v5/report.json",
    "tactile_visual_fusion_v3/report.json",
    "tactile_visual_fusion_v3/preview.mp4",
    "zone_tactile_v2/report.json",
)
RAW_COLUMNS = (
    "episode_index",
    "frame_index",
    "observation.tactile_left_raw",
    "observation.tactile_right_raw",
    "observation.tactile_left_receive_time_s",
    "observation.tactile_right_receive_time_s",
    "observation.sensor_bundle_time_s",
    "observation.head_cam_receive_time_s",
    "observation.left_ee",
    "observation.right_ee",
)
RAW_VIDEOS = (
    "videos/observation.images.head_cam/chunk-000/file-000.mp4",
    "videos/observation.images.tactile_left_heatmap/chunk-000/file-000.mp4",
    "videos/observation.images.tactile_right_heatmap/chunk-000/file-000.mp4",
)
RAW_VIDEO_GEOMETRY = {
    RAW_VIDEOS[0]: (640, 480),
    RAW_VIDEOS[1]: (320, 120),
    RAW_VIDEOS[2]: (320, 120),
}


class PipelineInputError(ValueError):
    """The supplied dataset, settings, or assets cannot run this pipeline."""


def _json_write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def default_output(repo_id: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", repo_id).strip("-")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return AGENT_ROOT / "artifacts" / "hf" / slug / f"{stamp}-{uuid4().hex[:8]}"


def load_config(path: Path) -> dict:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineInputError(f"cannot read config {path}: {exc}") from exc
    if config.get("schema_version") != 1:
        raise PipelineInputError("config schema_version must be 1")
    return config


def detect_mode(root: Path) -> str:
    if all((root / relative).is_file() for relative in FROZEN_INPUTS):
        return "replay"
    return "raw"


def validate_replay(root: Path) -> dict:
    missing = [relative for relative in FROZEN_INPUTS if not (root / relative).is_file()]
    if missing:
        raise PipelineInputError("missing frozen replay inputs: " + ", ".join(missing))
    reports = {}
    lengths = []
    identities = []
    frame_sequences = []
    for relative in (FROZEN_INPUTS[0], FROZEN_INPUTS[1], FROZEN_INPUTS[3]):
        try:
            report = json.loads((root / relative).read_text(encoding="utf-8"))
            count = len(report["frames"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise PipelineInputError(f"invalid replay report {relative}: {exc}") from exc
        reports[relative] = count
        lengths.append(count)
        identity = (report.get("dataset"), report.get("revision"))
        if not all(isinstance(value, str) and value.strip() for value in identity):
            raise PipelineInputError(f"replay report requires non-empty dataset and revision: {relative}")
        identities.append(identity)
        frames = report["frames"]
        try:
            frame_ids = [int(row["frame"]) for row in frames]
            seconds = [float(row["video_seconds"]) for row in frames]
        except (KeyError, TypeError, ValueError) as exc:
            raise PipelineInputError(f"replay report lacks valid frame/timestamp fields: {relative}") from exc
        if any(not math.isfinite(value) for value in seconds):
            raise PipelineInputError(f"replay report has non-finite timestamps: {relative}")
        if any(after <= before for before, after in zip(frame_ids, frame_ids[1:])):
            raise PipelineInputError(f"replay frame IDs are not strictly increasing: {relative}")
        if any(after <= before for before, after in zip(seconds, seconds[1:])):
            raise PipelineInputError(f"replay timestamps are not strictly increasing: {relative}")
        frame_sequences.append(frame_ids)
    if len(set(lengths)) != 1 or not lengths[0]:
        raise PipelineInputError(f"replay frame counts must be equal and nonzero: {reports}")
    if any(sequence != frame_sequences[0] for sequence in frame_sequences[1:]):
        raise PipelineInputError("replay reports do not contain the same ordered frame IDs")
    if any(identity != identities[0] for identity in identities[1:]):
        raise PipelineInputError(f"replay dataset/revision metadata disagree: {identities}")
    return {"kind": "frozen_replay", "frame_count": lengths[0], "reports": reports,
            "dataset_identity": identities[0]}


def _parquet_contract(path: Path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise PipelineInputError("pyarrow is required to validate a raw dataset") from exc
    try:
        parquet = pq.ParquetFile(path)
        names = parquet.schema_arrow.names
        missing = [name for name in RAW_COLUMNS if name not in names]
        if missing:
            return names, parquet.metadata.num_rows, {"missing_columns": missing}
        table = parquet.read(columns=list(RAW_COLUMNS))
    except Exception as exc:
        raise PipelineInputError(f"cannot read parquet metadata {path}: {exc}") from exc
    def scalar(value):
        return value[0] if isinstance(value, list) and len(value) == 1 else value
    episodes = [scalar(value) for value in table["episode_index"].to_pylist()]
    frame_indices = [scalar(value) for value in table["frame_index"].to_pylist()]
    tactile_shapes = {}
    for side in ("left", "right"):
        column = f"observation.tactile_{side}_raw"
        tactile_shapes[side] = sorted({len(value) if isinstance(value, list) else -1 for value in table[column].to_pylist()})
    return names, parquet.metadata.num_rows, {
        "missing_columns": [],
        "episode_indices": sorted(set(episodes)),
        "frame_index_contiguous": frame_indices == list(range(parquet.metadata.num_rows)),
        "tactile_shapes": tactile_shapes,
    }


def _video_metadata(path: Path) -> dict:
    try:
        import cv2
    except ImportError as exc:
        raise PipelineInputError("opencv-python is required to validate raw videos") from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise PipelineInputError(f"cannot open raw video: {path}")
    metadata = {
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    capture.release()
    return metadata


def validate_raw(root: Path, config: dict, repo_id: str, materialization: dict) -> dict:
    source = config.get("source") or {}
    tactile = config.get("tactile") or {}
    if config.get("dataset_id") != repo_id:
        raise PipelineInputError("raw config dataset_id does not match the requested dataset")
    expected_sha = config.get("dataset_revision_sha")
    resolved_sha = materialization.get("resolved_sha")
    if resolved_sha and expected_sha != resolved_sha:
        raise PipelineInputError("raw config dataset_revision_sha does not match the resolved immutable revision")
    if source.get("fps") != 30 or source.get("width") != 640 or source.get("height") != 480:
        raise PipelineInputError("raw prototype only supports 640x480 video at 30 fps")
    if source.get("episode_index") != 0:
        raise PipelineInputError("raw prototype only supports episode_index 0")
    if source.get("parquet") != "data/chunk-000/file-000.parquet":
        raise PipelineInputError("raw prototype currently requires source.parquet=data/chunk-000/file-000.parquet")
    if source.get("head_video") != RAW_VIDEOS[0]:
        raise PipelineInputError(f"raw prototype currently requires source.head_video={RAW_VIDEOS[0]}")
    calibration_end = tactile.get("calibration_end")
    if not isinstance(calibration_end, int) or calibration_end < 30:
        raise PipelineInputError("tactile.calibration_end must be an integer of at least 30 frames")
    parquet_relative = source.get("parquet")
    if not isinstance(parquet_relative, str) or Path(parquet_relative).is_absolute():
        raise PipelineInputError("source.parquet must be a relative dataset path")
    parquet = root / parquet_relative
    if not parquet.is_file():
        raise PipelineInputError(f"missing raw parquet: {parquet_relative}")
    names, rows, parquet_values = _parquet_contract(parquet)
    missing_columns = parquet_values["missing_columns"]
    if missing_columns:
        raise PipelineInputError("raw parquet is missing columns: " + ", ".join(missing_columns))
    if rows <= calibration_end:
        raise PipelineInputError("raw parquet has too few rows for the configured calibration window")
    if parquet_values["episode_indices"] != [0]:
        raise PipelineInputError(f"raw parquet must contain only episode_index 0: {parquet_values['episode_indices']}")
    if not parquet_values["frame_index_contiguous"]:
        raise PipelineInputError("raw parquet frame_index must be contiguous from zero")
    if parquet_values["tactile_shapes"] != {"left": [384], "right": [384]}:
        raise PipelineInputError(f"raw tactile vectors must have 384 channels: {parquet_values['tactile_shapes']}")
    if not (root / "meta/info.json").is_file():
        raise PipelineInputError("missing raw metadata: meta/info.json")
    missing_videos = [relative for relative in RAW_VIDEOS if not (root / relative).is_file()]
    if missing_videos:
        raise PipelineInputError("missing raw videos: " + ", ".join(missing_videos))
    video_metadata = {}
    for relative in RAW_VIDEOS:
        metadata = _video_metadata(root / relative)
        video_metadata[relative] = metadata
        if metadata["frames"] != rows:
            raise PipelineInputError(f"raw video frame count differs from parquet rows: {relative}={metadata['frames']} rows={rows}")
        expected_width, expected_height = RAW_VIDEO_GEOMETRY[relative]
        if metadata["width"] != expected_width or metadata["height"] != expected_height or abs(metadata["fps"] - 30) > 0.01:
            raise PipelineInputError(
                f"raw video must be {expected_width}x{expected_height} at 30 fps: {relative}={metadata}"
            )
    references = config.get("references")
    if not isinstance(references, list) or len(references) != 2:
        raise PipelineInputError("raw config requires exactly PALLET and ROLLTAINER references")
    if [item.get("zone") for item in references if isinstance(item, dict)] != ["PALLET", "ROLLTAINER"]:
        raise PipelineInputError("references must be ordered PALLET then ROLLTAINER")
    by_zone = {item.get("zone"): item for item in references if isinstance(item, dict)}
    if set(by_zone) != {"PALLET", "ROLLTAINER"}:
        raise PipelineInputError("references must contain PALLET and ROLLTAINER exactly once")
    for zone, item in by_zone.items():
        frame = item.get("frame")
        pixel = item.get("box_pixel")
        if not isinstance(frame, int) or not 0 <= frame < rows:
            raise PipelineInputError(f"{zone} reference frame is outside the dataset")
        if frame % 3:
            raise PipelineInputError(f"{zone} reference frame must align with the 10 Hz stride (frame % 3 == 0)")
        if not (isinstance(pixel, list) and len(pixel) == 2 and all(isinstance(v, int) for v in pixel)):
            raise PipelineInputError(f"{zone} box_pixel must be [x, y] integers")
        if not (0 <= pixel[0] < 640 and 0 <= pixel[1] < 480):
            raise PipelineInputError(f"{zone} box_pixel is outside the image")
    assets = config.get("assets") or {}
    checked_assets = {}
    for key in ("dart_dir", "sam3_checkpoint", "tapnet_dir", "bootstap_checkpoint"):
        value = assets.get(key)
        if not isinstance(value, str) or not value.strip():
            raise PipelineInputError(f"raw config assets.{key} must be set; assets are never downloaded implicitly")
        path = Path(value).expanduser().resolve()
        expected_directory = key.endswith("_dir")
        if (expected_directory and not path.is_dir()) or (not expected_directory and not path.is_file()):
            raise PipelineInputError(f"raw asset does not exist: {key}={path}")
        checked_assets[key] = str(path)
    input_files = [parquet, root / "meta/info.json", *(root / relative for relative in RAW_VIDEOS)]
    return {
        "kind": "raw_umi_tactile",
        "rows": rows,
        "calibration_end": calibration_end,
        "references": references,
        "assets": checked_assets,
        "parquet_contract": parquet_values,
        "video_metadata": video_metadata,
        "input_files": [{"path": str(path.relative_to(root)), "sha256": _sha256(path)} for path in input_files],
        "remote_revision_verified": bool(resolved_sha),
        "local_snapshot_provenance_unverified": not bool(materialization.get("remote_provenance")),
    }


def copy_sources(destination: Path) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=False)
    manifest = []
    for source in sorted(EXPERIMENT_SOURCE.glob("*.py")):
        target = destination / source.name
        shutil.copy2(source, target)
        manifest.append({"path": source.name, "sha256": _sha256(target)})
    return manifest


def source_manifest(source_dir: Path) -> list[dict]:
    return [{"path": path.name, "sha256": _sha256(path)} for path in sorted(source_dir.glob("*.py"))]


def _replace_once(path: Path, old: str, new: str) -> None:
    content = path.read_text(encoding="utf-8")
    count = content.count(old)
    if count != 1:
        raise PipelineInputError(f"expected exactly one adapter target in {path.name}; found {count}")
    path.write_text(content.replace(old, new), encoding="utf-8")


def configure_raw_sources(source_dir: Path, config: dict, repo_id: str, revision: str) -> None:
    tactile = source_dir / "tactile_probe.py"
    _replace_once(tactile, "REPO = 'kimyg119/UMI_test_v1_20260910_173715'", f"REPO = {repo_id!r}")
    _replace_once(tactile, "REVISION = 'a93878fbd7f3f4ca2c7028da88be51a10b49ffba'", f"REVISION = {revision!r}")
    _replace_once(tactile, "CALIBRATION_END = 120", f"CALIBRATION_END = {config['tactile']['calibration_end']}")
    _replace_once(
        tactile,
        "Assistant inspected RGB samples at 0, 2, 4 s: hands visibly away from boxes. Not sensor ground truth.",
        "Configured initial window; not automatically verified as no-contact.",
    )
    _replace_once(
        tactile,
        "axis.axvspan(0, 4, color='gray', alpha=.15)",
        "axis.axvspan(0, CALIBRATION_END / 30, color='gray', alpha=.15)",
    )
    _replace_once(
        tactile,
        "fig.suptitle(REPO + ' | episode 0 | full 96.97 s video | UNREVIEWED', fontsize=10)",
        "fig.suptitle(f'{REPO} | episode 0 | {len(rows) / 30:.2f} s video | UNREVIEWED', fontsize=10)",
    )
    dart = source_dir / "dart_tactile_recording.py"
    original_checkpoint = "CHECKPOINT = Path('/home/tjkim/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt')"
    _replace_once(dart, original_checkpoint, "CHECKPOINT = ROOT / 'sam3_checkpoint.pt'")
    _replace_once(
        dart,
        "dataset_revision='a93878fbd7f3f4ca2c7028da88be51a10b49ffba'",
        f"dataset_revision={revision!r}",
    )
    zone = source_dir / "zone_tactile_probe.py"
    old_refs = "REFERENCES=[dict(zone='PALLET',frame=210,box_pixel=[360,210]),\n            dict(zone='ROLLTAINER',frame=510,box_pixel=[315,245])]"
    refs = config["references"]
    new_refs = "REFERENCES=" + repr(refs)
    _replace_once(zone, old_refs, new_refs)


def _link(link: Path, target: Path) -> None:
    link.symlink_to(target.resolve(), target_is_directory=target.is_dir())


def prepare_raw_workspace(source_dir: Path, snapshot: Path, stage_root: Path, config: dict) -> dict[str, Path]:
    assets = {key: Path(value) for key, value in config["assets"].items()}
    _link(source_dir / "umi_tactile_dataset", snapshot)
    _link(source_dir / "DART", assets["dart_dir"])
    _link(source_dir / "sam3_checkpoint.pt", assets["sam3_checkpoint"])
    _link(source_dir / "tapnet", assets["tapnet_dir"])
    _link(source_dir / "causal_bootstapir_checkpoint.pt", assets["bootstap_checkpoint"])
    outputs = {
        "tactile_probe": stage_root / "tactile_probe_v2",
        "dart_tactile_recording": stage_root / "dart_tactile_recording_v1",
        "tactile_visual_replay": stage_root / "tactile_visual_fusion_v3",
        "zone_body": source_dir / "zone_tactile_body_v1",
        "zone_tracking": stage_root / "zone_tactile_v2",
        "logistics_cycle": stage_root / "logistics_cycle_v5",
        "render": stage_root / "final",
    }
    for name in ("tactile_probe_v2", "dart_tactile_recording_v1", "tactile_visual_fusion_v3", "zone_tactile_v2", "logistics_cycle_v5"):
        key = {
            "tactile_probe_v2": "tactile_probe",
            "dart_tactile_recording_v1": "dart_tactile_recording",
            "tactile_visual_fusion_v3": "tactile_visual_replay",
            "zone_tactile_v2": "zone_tracking",
            "logistics_cycle_v5": "logistics_cycle",
        }[name]
        _link(source_dir / name, outputs[key])
    return outputs


def stage_commands(python: str, source_dir: Path, outputs: dict[str, Path]) -> list[tuple[str, list[str], Path | None]]:
    return [
        ("tactile_probe", [python, str(source_dir / "tactile_probe.py"), "--out", str(outputs["tactile_probe"])], outputs["tactile_probe"] / "report.json"),
        ("dart_tactile_recording", [python, str(source_dir / "dart_tactile_recording.py"), "--out", str(outputs["dart_tactile_recording"])], outputs["dart_tactile_recording"] / "report.json"),
        ("tactile_visual_replay", [python, str(source_dir / "tactile_visual_replay.py"), "--out", str(outputs["tactile_visual_replay"])], outputs["tactile_visual_replay"] / "report.json"),
        ("zone_tactile_prepare_body", [python, str(source_dir / "zone_tactile_probe.py"), "--prepare-body"], outputs["zone_body"] / "report.json"),
        ("zone_tactile_tracking", [python, str(source_dir / "zone_tactile_probe.py"), "--out", str(outputs["zone_tracking"])], outputs["zone_tracking"] / "report.json"),
        ("logistics_cycle_replay", [python, str(source_dir / "logistics_cycle_replay.py"), "--out", str(outputs["logistics_cycle"]), "--zone-report", str(outputs["zone_tracking"] / "report.json")], outputs["logistics_cycle"] / "report.json"),
        ("render_cycle_sequence", [python, str(source_dir / "render_cycle_sequence_video.py"), "--data-root", str(source_dir), "--out", str(outputs["render"])], outputs["render"] / "execution-report.json"),
    ]


def run_stage(name: str, command: list[str], expected: Path | None, logs: Path) -> dict:
    started = time.monotonic()
    log_path = logs / f"{name}.log"
    with log_path.open("xb") as stream:
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    result = {
        "name": name,
        "status": "DONE" if completed.returncode == 0 else "FAILED",
        "command": command,
        "exit_code": completed.returncode,
        "duration_seconds": round(time.monotonic() - started, 3),
        "log": str(log_path),
    }
    if completed.returncode == 0 and expected is not None and not expected.is_file():
        result.update(status="FAILED", error=f"stage did not create expected artifact: {expected}")
    result["artifact"] = str(expected) if result["status"] == "DONE" and expected else None
    return result


def replay_command(python: str, source_dir: Path, snapshot: Path, stage_root: Path) -> tuple[list[str], Path]:
    final = stage_root / "final"
    command = [python, str(source_dir / "render_cycle_sequence_video.py"), "--data-root", str(snapshot), "--out", str(final)]
    return command, final / "execution-report.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="owner/name or https://huggingface.co/datasets/owner/name")
    parser.add_argument("--revision", default="main", help="branch, tag, or immutable commit (default: main)")
    parser.add_argument("--out", type=Path, help="new run directory; default is an isolated timestamped artifacts path")
    parser.add_argument("--local-dataset", type=Path, help="existing offline snapshot; remote provenance remains unverified")
    parser.add_argument("--mode", choices=("auto", "raw", "replay"), default="auto")
    parser.add_argument("--config", type=Path, help="raw UMI tactile settings and local model asset paths")
    parser.add_argument("--check-only", action="store_true", help="validate materialized input/settings without running stages")
    parser.add_argument("--allow-gpu", action="store_true", help="explicitly allow raw CUDA model stages")
    parser.add_argument("--python", default=sys.executable, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        repo_id = normalize_dataset_id(args.dataset)
    except DatasetInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    python_path = shutil.which(args.python)
    if python_path is None:
        print(f"ERROR: Python executable not found: {args.python}", file=sys.stderr)
        return 2
    # Keep a virtual environment's interpreter path intact. Resolving its symlink
    # to the base interpreter changes Python's prefix and can hide venv packages.
    python_executable = os.path.abspath(python_path)
    output = (args.out or default_output(repo_id)).expanduser().resolve()
    if output.exists():
        print(f"ERROR: output directory already exists: {output}", file=sys.stderr)
        return 2
    output.mkdir(parents=True, exist_ok=False)
    run = {
        "status": "RUNNING",
        "dataset_input": args.dataset,
        "repo_id": repo_id,
        "requested_revision": args.revision,
        "mode_requested": args.mode,
        "check_only": args.check_only,
        "allow_gpu": args.allow_gpu,
        "python": python_executable,
        "output_dir": str(output),
        "stages": [],
        "limitations": ["Local snapshots have no verified remote Hugging Face provenance.", "Outputs are observation-only and grant no robot-control or task-success authority."],
    }
    run_path = output / "run.json"
    _json_write(run_path, run)
    try:
        materialization = materialize_dataset(
            repo_id,
            args.revision,
            output / "dataset-materialization",
            local_dataset=args.local_dataset,
        )
        run["materialization"] = materialization
        snapshot = Path(materialization["snapshot_path"])
        mode = detect_mode(snapshot) if args.mode == "auto" else args.mode
        run["mode"] = mode
        config = None
        if mode == "replay":
            validation = validate_replay(snapshot)
            identity = validation.get("dataset_identity")
            if identity and identity[0] != repo_id:
                raise PipelineInputError(
                    f"replay report dataset {identity[0]} does not match requested dataset {repo_id}"
                )
            if identity and materialization.get("resolved_sha") and identity[1] != materialization["resolved_sha"]:
                raise PipelineInputError("replay report revision does not match the resolved immutable dataset revision")
            planned = ["render_cycle_sequence"]
        else:
            config_path = args.config.resolve() if args.config else DEFAULT_CONFIG
            config = load_config(config_path)
            run["config"] = {"path": str(config_path), "sha256": _sha256(config_path), "effective": config}
            validation = validate_raw(snapshot, config, repo_id, materialization)
            planned = [
                "tactile_probe", "dart_tactile_recording", "tactile_visual_replay",
                "zone_tactile_prepare_body", "zone_tactile_tracking",
                "logistics_cycle_replay", "render_cycle_sequence",
            ]
        run["validation"] = validation
        run["planned_stages"] = planned
        run["stages"] = [{"name": name, "status": "NOT_RUN"} for name in planned]
        _json_write(run_path, run)
        if args.check_only:
            run.update(status="CHECKED", final_output=None)
            _json_write(run_path, run)
            print(json.dumps(run, ensure_ascii=False, indent=2))
            return 0
        if mode == "raw" and not args.allow_gpu:
            raise PipelineInputError("raw execution requires --allow-gpu; use --check-only for CPU validation")
        work = output / "work"
        source_dir = work / "source"
        manifest = copy_sources(source_dir)
        run["source_manifest_original"] = manifest
        logs = output / "logs"
        stages = output / "stages"
        logs.mkdir()
        stages.mkdir()
        if mode == "replay":
            command, expected = replay_command(python_executable, source_dir, snapshot, stages)
            result = run_stage("render_cycle_sequence", command, expected, logs)
            run["stages"][0] = result
            _json_write(run_path, run)
            if result["status"] == "FAILED":
                raise RuntimeError(f"stage failed: {result['name']} (exit {result['exit_code']})")
        else:
            revision = materialization.get("resolved_sha") or config["dataset_revision_sha"]
            configure_raw_sources(source_dir, config, repo_id, revision)
            run["source_manifest_effective"] = source_manifest(source_dir)
            effective_config = json.loads(json.dumps(config))
            effective_config["assets"] = validation["assets"]
            run["config"]["effective"] = effective_config
            outputs = prepare_raw_workspace(source_dir, snapshot, stages, effective_config)
            for index, (name, command, expected) in enumerate(stage_commands(python_executable, source_dir, outputs)):
                result = run_stage(name, command, expected, logs)
                run["stages"][index] = result
                _json_write(run_path, run)
                if result["status"] == "FAILED":
                    raise RuntimeError(f"stage failed: {name} (exit {result['exit_code']})")
        execution_report = json.loads(expected.read_text(encoding="utf-8"))
        run.update(status="DONE", final_output=str(expected), outputs=execution_report.get("outputs"))
        _json_write(run_path, run)
        print(json.dumps(run, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        run.update(status="FAILED", error={"type": type(exc).__name__, "message": str(exc)})
        _json_write(run_path, run)
        print(json.dumps(run, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
