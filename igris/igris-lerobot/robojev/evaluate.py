"""Reproducible, offline-dataset RoboJev evaluation; never connects to a robot."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_ID = "kimyg119/Box_Pickup_pallete_261020"
DATASET_REVISION = "9c104516e5c4a408849f5b1fb6f99b44a56dabba"
MODEL_ID = "josefchen/RoboJev-27B"
MODEL_REVISION = "e089a9b69a365744b80765057d86583647af95a9"
MAIN_CAMERA = "observation.images.head_cam"
OTHER_CAMERAS = ["observation.images.left_cam", "observation.images.right_cam"]
FRAME_COUNT = 10


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sample_episodes(ids, count, seed):
    if len(ids) != len(set(ids)) or not 1 <= count <= len(ids):
        raise ValueError("Episode IDs must be unique and count must be in [1, available episodes]")
    return random.Random(seed).sample(sorted(ids), count)


def uniform_indices(length, count):
    if length < count or count < 2:
        raise ValueError("Need at least two frames and enough episode frames for unique samples")
    return [round(i * (length - 1) / (count - 1)) for i in range(count)]


def episode_window(row, camera, fps):
    start_time = float(row[f"videos/{camera}/from_timestamp"])
    end_time = float(row[f"videos/{camera}/to_timestamp"])
    if not all(math.isfinite(v) for v in (start_time, end_time, fps)) or fps <= 0:
        raise ValueError("Invalid episode boundary or FPS")
    start, end = round(start_time * fps), round(end_time * fps)
    if (start < 0 or end - start != row["length"]
            or not math.isclose(start_time * fps, start, abs_tol=1e-5)
            or not math.isclose(end_time * fps, end, abs_tol=1e-5)):
        raise ValueError("Episode video boundary disagrees with its frame count")
    return start, end


def validate_probability(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Model probability must be finite and within [0, 1], got {value!r}")
    return value


def validate_response(response, token_ids):
    try:
        top = response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        logprobs = {int(item["token"].split(":")[1]): float(item["logprob"]) for item in top}
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("Malformed model decision logprobs") from exc
    for token_id in token_ids:
        if token_id not in logprobs:
            raise ValueError(f"Missing decision token {token_id} in model logprobs")
        if not math.isfinite(logprobs[token_id]):
            raise ValueError(f"Decision token {token_id} logprob is not finite")
    return logprobs


def summarize(results, selected_count, threshold):
    complete = [row for row in results if row["status"] == "ok"]
    errors = sum(row["status"] == "error" for row in results)
    successes = sum(validate_probability(row["probability"]) >= threshold for row in complete)
    return {
        "selected_count": selected_count,
        "completed_count": len(complete),
        "error_count": errors,
        "pending_count": selected_count - len(complete) - errors,
        "threshold": threshold,
        "predicted_success_count": successes,
        "predicted_failure_count": len(complete) - successes,
        "predicted_success_rate": successes / len(complete) if complete else None,
        "accuracy": None,
        "accuracy_unavailable_reason": "Dataset contains no task success ground-truth labels.",
    }


def extract_frame(container, frame_index, fps):
    stream = container.streams.video[0]
    target_time = frame_index / fps
    target_pts = round(target_time / float(stream.time_base))
    container.seek(target_pts, stream=stream, backward=True, any_frame=False)
    for frame in container.decode(stream):
        timestamp = float(frame.pts * stream.time_base)
        index = round(timestamp * fps)
        if index < frame_index:
            continue
        if index != frame_index or not math.isclose(timestamp, target_time, abs_tol=1e-5):
            raise ValueError(f"Video skipped target frame {frame_index}; decoded {index} at {timestamp}")
        return frame.to_image().convert("RGB"), timestamp
    raise ValueError(f"Video ended before frame {frame_index}")


def contact_sheet(output, episode):
    from PIL import Image, ImageDraw, ImageOps

    sheet = Image.new("RGB", (1280, 3 * 206 + 54), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), f"Episode {episode['episode_index']:03d} | {episode['task']}", fill="black")
    draw.text((10, 28), "Head camera: chronological frames; left/right cameras: final frame", fill="black")
    for index, frame in enumerate(episode["frames"]):
        x, y = index % 4 * 320, index // 4 * 206 + 54
        with Image.open(output / frame["path"]) as source:
            image = ImageOps.contain(source, (320, 180))
        sheet.paste(image, (x + (320 - image.width) // 2, y))
        label = f"{frame['camera'].split('.')[-1]} f={frame['episode_frame']} t={frame['episode_timestamp']:.2f}s"
        draw.text((x + 5, y + 185), label, fill="black")
    path = Path(f"episode_{episode['episode_index']:03d}") / "contact.jpg"
    sheet.save(output / path, quality=93)
    return {"path": str(path), "sha256": sha256(output / path)}


def prepare(args):
    import av
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as parquet

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    hub = HfApi().dataset_info(DATASET_ID, revision=DATASET_REVISION)
    source_paths = {}

    def download(name):
        if name not in source_paths:
            source_paths[name] = Path(hf_hub_download(
                DATASET_ID, name, repo_type="dataset", revision=DATASET_REVISION,
                local_dir=args.dataset_dir,
            ))
        return source_paths[name]

    info = json.loads(download("meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("This evaluator requires LeRobot v3.0 metadata")
    tasks = parquet.read_table(download("meta/tasks.parquet")).to_pylist()
    rows = []
    for file in sorted(hub.siblings, key=lambda item: item.rfilename):
        if file.rfilename.startswith("meta/episodes/") and file.rfilename.endswith(".parquet"):
            rows.extend(parquet.read_table(download(file.rfilename)).to_pylist())
    episodes = {row["episode_index"]: row for row in rows}
    if len(episodes) != len(rows) or len(rows) != info["total_episodes"]:
        raise ValueError("Episode metadata IDs/count disagree with dataset info")
    selected = sample_episodes(list(episodes), args.count, args.seed)
    fps = info["fps"]
    manifest = {
        "schema_version": 1, "prepared_at": now(),
        "dataset": {"repo_id": DATASET_ID, "revision": DATASET_REVISION,
                    "format": info["codebase_version"], "fps": fps,
                    "total_episodes": len(rows), "tasks": tasks,
                    "ground_truth_success_labels": False},
        "sampling": {"unit": "episode", "seed": args.seed, "count": args.count,
                     "algorithm": "random.Random(seed).sample(sorted(episode_ids), count)",
                     "episode_indices": selected},
        "inputs": {"main_camera": MAIN_CAMERA, "main_frame_count": FRAME_COUNT,
                   "additional_final_cameras": OTHER_CAMERAS,
                   "sampling": "round(i * (length - 1) / 9), i=0..9; actual final frame included"},
        "episodes": [], "source_files": [],
    }
    containers = {}
    try:
        for episode_id in selected:
            row = episodes[episode_id]
            if len(row["tasks"]) != 1:
                raise ValueError(f"Episode {episode_id} has ambiguous task instructions")
            episode = {"episode_index": episode_id, "length": row["length"],
                       "duration_seconds": row["length"] / fps, "task": row["tasks"][0],
                       "frames": [], "video_windows": {}}
            episode_folder = output / f"episode_{episode_id:03d}"
            episode_folder.mkdir()
            for camera in [MAIN_CAMERA, *OTHER_CAMERAS]:
                prefix = f"videos/{camera}"
                start, end = episode_window(row, camera, fps)
                source = info["video_path"].format(video_key=camera,
                    chunk_index=row[f"{prefix}/chunk_index"], file_index=row[f"{prefix}/file_index"])
                source_path = download(source)
                if source not in containers:
                    containers[source] = av.open(str(source_path))
                stream = containers[source].streams.video[0]
                if float(stream.average_rate) != fps or stream.start_time != 0:
                    raise ValueError(f"Unexpected video FPS or nonzero start timestamp: {source}")
                episode["video_windows"][camera] = {
                    "source": source, "from_timestamp": row[f"{prefix}/from_timestamp"],
                    "to_timestamp_exclusive": row[f"{prefix}/to_timestamp"],
                    "start_frame": start, "end_frame_exclusive": end,
                }
                indices = uniform_indices(row["length"], FRAME_COUNT) if camera == MAIN_CAMERA else [row["length"] - 1]
                for position, index in enumerate(indices):
                    image, actual_time = extract_frame(containers[source], start + index, fps)
                    image_path = episode_folder / f"{camera.split('.')[-1]}_{position:02d}.png"
                    image.save(image_path)
                    episode["frames"].append({
                        "camera": camera, "role": "main" if camera == MAIN_CAMERA else "final_view",
                        "episode_frame": index, "episode_timestamp": index / fps,
                        "source_frame": start + index, "source_timestamp": actual_time,
                        "path": str(image_path.relative_to(output)), "sha256": sha256(image_path),
                    })
            episode["contact_sheet"] = contact_sheet(output, episode)
            manifest["episodes"].append(episode)
            print(f"Prepared episode {episode_id}: {row['length']} frames, {row['length'] / fps:.2f}s", flush=True)
    finally:
        for container in containers.values():
            container.close()
    for name, path in sorted(source_paths.items()):
        manifest["source_files"].append({"hub_path": name, "local_path": str(path.resolve()),
                                         "bytes": path.stat().st_size, "sha256": sha256(path)})
    write_json(output / "manifest.json", manifest)
    return manifest


def load_manifest(output):
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["dataset"]["revision"] != DATASET_REVISION:
        raise ValueError("Prepared manifest uses a different dataset revision")
    for episode in manifest["episodes"]:
        for frame in episode["frames"]:
            if sha256(output / frame["path"]) != frame["sha256"]:
                raise ValueError(f"Prepared frame changed: {frame['path']}")
    return manifest


def resume_evaluation(previous, current):
    if previous:
        keys = ["model_repo", "model_revision", "client_sha256", "decision_sha256",
                "evaluator_sha256", "threshold", "server", "served_model_name"]
        for key in keys:
            if previous[key] != current[key]:
                raise ValueError(f"Cannot resume with changed {key}; use a new output directory")
        current["resumed_at"] = current["started_at"]
        current["started_at"] = previous["started_at"]
    return current


def evaluate(args, manifest):
    import requests

    marker = json.loads((args.model_dir / "download_revision.json").read_text())
    if marker != {"model_id": MODEL_ID, "revision": args.model_revision}:
        raise ValueError("Downloaded model revision marker does not match the requested model")
    client_path = args.model_dir / "robojev.py"
    decision_path = args.model_dir / "decision.json"
    spec = importlib.util.spec_from_file_location("official_robojev", client_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    decision = json.loads(decision_path.read_text())
    if decision.get("frames") != FRAME_COUNT:
        raise ValueError(f"Expected the {FRAME_COUNT}-frame RoboJev release")
    token_ids = [decision["tokens"]["false"], decision["tokens"]["true"]]
    current_raw_path = None

    def recorded_post(*positional, **keyword):
        response = requests.post(*positional, **keyword)
        try:
            body = response.json()
        except ValueError:
            body = {"unparsed_response": response.text}
        write_json(current_raw_path, {"received_at": now(), "http_status": response.status_code, "body": body})
        response.raise_for_status()
        validate_response(body, token_ids)
        return response

    module.requests = SimpleNamespace(post=recorded_post)
    judge = module.RoboJev(args.server, model=args.served_model_name, decision=decision_path)
    evaluation = {
        "started_at": now(), "server": args.server, "served_model_name": args.served_model_name,
        "model_repo": MODEL_ID, "model_revision": args.model_revision,
        "model_dir": str(args.model_dir), "threshold": args.threshold,
        "client_sha256": sha256(client_path), "decision_sha256": sha256(decision_path),
        "python_version": sys.version, "evaluator_sha256": sha256(__file__),
    }
    manifest["evaluation"] = resume_evaluation(manifest.get("evaluation"), evaluation)
    write_json(args.output / "manifest.json", manifest)
    results_path = args.output / "results.json"
    existing = json.loads(results_path.read_text()) if args.resume and results_path.exists() else []
    selected = [episode["episode_index"] for episode in manifest["episodes"]]
    completed = {row["episode_index"]: row for row in existing if row["status"] == "ok"}
    if not set(completed) <= set(selected):
        raise ValueError("Existing results contain episodes outside the prepared manifest")
    results = [completed[index] for index in selected if index in completed]
    for episode in manifest["episodes"]:
        index = episode["episode_index"]
        if index in completed:
            continue
        record = {"episode_index": index, "task": episode["task"],
                  "duration_seconds": episode["duration_seconds"], "ground_truth_success": None,
                  "probability": None, "predicted_success": None, "started_at": now()}
        current_raw_path = args.output / f"episode_{index:03d}" / f"response_{time.time_ns()}.json"
        start = time.monotonic()
        try:
            main = [args.output / f["path"] for f in episode["frames"] if f["role"] == "main"]
            views = {f["camera"]: args.output / f["path"] for f in episode["frames"] if f["role"] == "final_view"}
            probability = validate_probability(judge.done(episode["task"], main, views=views, camera=MAIN_CAMERA))
            record.update(status="ok", probability=probability, predicted_success=probability >= args.threshold)
            print(f"Episode {index}: P(done)={probability:.6f}", flush=True)
        except Exception as exc:
            record.update(status="error", error_type=type(exc).__name__, error=str(exc))
            print(f"Episode {index}: ERROR {type(exc).__name__}: {exc}", flush=True)
        record["elapsed_seconds"] = time.monotonic() - start
        record["finished_at"] = now()
        record["response_path"] = str(current_raw_path.relative_to(args.output)) if current_raw_path.exists() else None
        with (args.output / "attempts.jsonl").open("a") as attempts:
            attempts.write(json.dumps(record, allow_nan=False) + "\n")
        results.append(record)
        results.sort(key=lambda row: selected.index(row["episode_index"]))
        write_results(args.output, results, len(manifest["episodes"]), args.threshold)
    summary = write_results(args.output, results, len(manifest["episodes"]), args.threshold)
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if summary["error_count"] else 0


def write_results(output, results, count, threshold):
    write_json(output / "results.json", results)
    columns = ["episode_index", "task", "status", "probability", "predicted_success",
               "ground_truth_success", "duration_seconds", "elapsed_seconds", "error"]
    with (output / "results.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    summary = summarize(results, count, threshold)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing only with --resume")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--served-model-name", default="robojev")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / ".local/robojev/model")
    parser.add_argument("--model-revision", default=MODEL_REVISION, help="Pinned model commit used by the serving process")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / ".local/robojev/dataset")
    parser.add_argument("--threshold", type=float, default=0.5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--resume", action="store_true", help="Use existing prepared frames and retry errored/missing episodes")
    args = parser.parse_args()
    validate_probability(args.threshold)
    args.output = args.output.resolve()
    args.model_dir = args.model_dir.resolve()
    args.dataset_dir = args.dataset_dir.resolve()
    if not args.server.startswith(("http://localhost:", "http://127.0.0.1:")):
        parser.error("Use a local server; these private dataset images must remain on this machine")
    manifest = load_manifest(args.output) if args.resume else prepare(args)
    if args.prepare_only:
        print(f"Prepared {len(manifest['episodes'])} episodes: {args.output / 'manifest.json'}")
        return 0
    return evaluate(args, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
