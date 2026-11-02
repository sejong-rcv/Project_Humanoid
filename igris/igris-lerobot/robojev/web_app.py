"""Local RoboJev review and inference UI; no model or robot is loaded here."""

from __future__ import annotations

import asyncio
from bisect import bisect_left
from contextlib import asynccontextmanager
import csv
import hashlib
import importlib.util
from io import BytesIO, StringIO
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import time
from types import SimpleNamespace
from urllib.parse import urlparse
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import av
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import httpx
from PIL import Image, UnidentifiedImageError
from starlette.datastructures import UploadFile

try:
    from .evaluate import (FRAME_COUNT, MAIN_CAMERA, MODEL_ID, MODEL_REVISION, OTHER_CAMERAS,
                           PROJECT_ROOT, now, sha256, validate_probability, validate_response, write_json)
    from .timeline import MAX_TIMELINE_POINTS, completion_summary, prepare_timeline
except ImportError:
    from evaluate import (FRAME_COUNT, MAIN_CAMERA, MODEL_ID, MODEL_REVISION, OTHER_CAMERAS,
                          PROJECT_ROOT, now, sha256, validate_probability, validate_response, write_json)
    from timeline import MAX_TIMELINE_POINTS, completion_summary, prepare_timeline


DEFAULT_RUN = "box-pickup-20261028-seed20261028"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 24_000_000
MODEL_IMAGE_SHORT_SIDE = 288
MAX_MODEL_IMAGE_LONG_SIDE = 2048
MAX_VIDEO_FRAMES = 54_000
MAX_VIDEO_PIXELS = 8_000_000_000
MAX_VIDEO_SECONDS = 600
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
LOG = logging.getLogger(__name__)


class UploadLimitMiddleware:
    """Stop oversized request bodies before multipart can spool them to disk."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        limit = MAX_UPLOAD_BYTES + 65536 if scope["path"] == "/api/jobs" else 16384
        headers = dict(scope["headers"])
        if headers.get(b"x-robojev-request") != b"1":
            return await JSONResponse({"detail": "Missing application request header"}, status_code=403)(scope, receive, send)
        try:
            content_length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await JSONResponse({"detail": "Invalid content length"}, status_code=400)(scope, receive, send)
        if content_length > limit:
            return await JSONResponse({"detail": "Upload exceeds the size limit"}, status_code=413)(scope, receive, send)
        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "Upload exceeds the size limit")
            return message

        await self.app(scope, bounded_receive, send)


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Media file is missing or outside its permitted directory")
    return path


def task_text(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 2000:
        raise HTTPException(422, "Task must contain 1–2000 characters")
    return value.strip()


def analysis_options(analysis="single", sampling="frame"):
    if not isinstance(analysis, str) or analysis not in {"single", "timeline"}:
        raise HTTPException(422, "analysis must be single or timeline")
    if not isinstance(sampling, str) or sampling not in {"frame", "0.5s"}:
        raise HTTPException(422, "timeline_step must be frame or 0.5s")
    if analysis == "single" and sampling != "frame":
        raise HTTPException(422, "timeline_step is only supported for timeline analysis")
    return analysis, sampling


def frame_record(path, camera, role, timestamp):
    return {"path": path.name, "sha256": sha256(path), "camera": camera,
            "role": role, "episode_timestamp": timestamp}


def validate_image_dimensions(width, height):
    if width * height > MAX_PIXELS or max(width, height) > 8192 or min(width, height) < 8:
        raise ValueError("Image dimensions must be 8–8192 pixels and at most 24 megapixels")
    scaled_long_side = round(max(width, height) * (MODEL_IMAGE_SHORT_SIDE / min(width, height)))
    if scaled_long_side > MAX_MODEL_IMAGE_LONG_SIDE:
        raise ValueError("Image aspect ratio is too extreme; the model's resized long side must be at most 2048 pixels")


def normalized_image(source, destination):
    try:
        with Image.open(source) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Images must be JPEG, PNG, or WebP")
            validate_image_dimensions(image.width, image.height)
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Upload a still image, not an animated image")
            image.load()
            image.convert("RGB").save(destination, "PNG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot decode uploaded image") from exc


def video_format(source):
    with Path(source).open("rb") as stream:
        header = stream.read(256)
        file_size = os.fstat(stream.fileno()).st_size
    if len(header) >= 8 and header[4:8] in {b"ftyp", b"free", b"wide", b"skip", b"moov", b"mdat", b"pnot"}:
        atom_size = int.from_bytes(header[:4], "big")
        header_size = 8
        if atom_size == 1:
            header_size = 16
            atom_size = int.from_bytes(header[8:16], "big") if len(header) >= 16 else 0
        elif atom_size == 0:
            atom_size = file_size
        if header_size <= atom_size <= file_size:
            suffix = ".mp4" if header[4:8] == b"ftyp" and header[8:12] != b"qt  " else ".mov"
            return "mov", suffix
    if header.startswith(b"\x1aE\xdf\xa3"):
        return "matroska", ".webm" if b"webm" in header else ".mkv"
    if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return "avi", ".avi"
    raise ValueError("Video must be an MP4, MOV, WebM, MKV, or AVI file")


def extract_video_frames(source, output):
    """Two bounded decoding passes sample presentation timestamps, including both endpoints."""
    format_name, _ = video_format(source)
    timestamps = []
    started = time.monotonic()
    pixel_count = 0
    options = {"protocol_whitelist": "pipe", "enable_drefs": "0"}
    with Path(source).open("rb") as file, av.open(file, format=format_name, options=options) as container:
        if not container.streams.video:
            raise ValueError("The uploaded file contains no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 2
        validate_image_dimensions(stream.width, stream.height)
        for frame in container.decode(stream):
            validate_image_dimensions(frame.width, frame.height)
            if frame.time is None or not math.isfinite(frame.time):
                raise ValueError("Video frames need valid presentation timestamps")
            timestamp = float(frame.time)
            if timestamps and timestamp <= timestamps[-1]:
                raise ValueError("Video timestamps must increase")
            timestamps.append(timestamp)
            pixel_count += frame.width * frame.height
            if (len(timestamps) > MAX_VIDEO_FRAMES or pixel_count > MAX_VIDEO_PIXELS
                    or timestamp - timestamps[0] > MAX_VIDEO_SECONDS or time.monotonic() - started > 45):
                raise ValueError("Video exceeds the 10-minute or bounded decoding limit; upload a shorter clip")
    if len(timestamps) < FRAME_COUNT:
        raise ValueError("Video must contain at least 10 frames")
    chosen = [0]
    for position in range(1, FRAME_COUNT - 1):
        target = timestamps[0] + position * (timestamps[-1] - timestamps[0]) / (FRAME_COUNT - 1)
        candidate = bisect_left(timestamps, target)
        if candidate and abs(timestamps[candidate - 1] - target) <= abs(timestamps[candidate] - target):
            candidate -= 1
        chosen.append(max(chosen[-1] + 1, min(candidate, len(timestamps) - FRAME_COUNT + position)))
    chosen.append(len(timestamps) - 1)
    frames = []
    with Path(source).open("rb") as file, av.open(file, format=format_name, options=options) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        wanted = set(chosen)
        for index, frame in enumerate(container.decode(stream)):
            if time.monotonic() - started > 90:
                raise ValueError("Video decoding took too long; upload a shorter clip")
            if index in wanted:
                validate_image_dimensions(frame.width, frame.height)
                path = Path(output) / f"main_{len(frames):02d}.png"
                frame.to_image().convert("RGB").save(path)
                frames.append(frame_record(path, MAIN_CAMERA, "main", timestamps[index] - timestamps[0]))
            if index == chosen[-1]:
                break
    if len(frames) != FRAME_COUNT:
        raise ValueError("Video did not decode consistently")
    return frames


def official_inference(task, frames, folder, runtime_dir, endpoint):
    """Load a fresh official client and replace only its requests reference."""
    import requests

    model_dir = runtime_dir / "model"
    client_path, decision_path = model_dir / "robojev.py", model_dir / "decision.json"
    marker = json.loads((model_dir / "download_revision.json").read_text())
    if marker != {"model_id": MODEL_ID, "revision": MODEL_REVISION}:
        raise ValueError("Model revision marker does not match the pinned RoboJev release")
    decision = json.loads(decision_path.read_text())
    if decision.get("frames") != FRAME_COUNT:
        raise ValueError("This UI requires the official 10-frame release")
    if decision.get("image_short_side") != MODEL_IMAGE_SHORT_SIDE:
        raise ValueError("The model image size differs from the pinned 288-pixel calibration")
    token_ids = [decision["tokens"]["false"], decision["tokens"]["true"]]
    spec = importlib.util.spec_from_file_location(f"robojev_job_{uuid4().hex}", client_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def recorded_post(*args, **kwargs):
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(*args, **kwargs)
        try:
            body = response.json()
        except ValueError:
            body = {"unparsed_response": response.text}
        write_json(folder / f"response_{time.time_ns()}.json", {
            "received_at": now(), "http_status": response.status_code, "body": body})
        response.raise_for_status()
        validate_response(body, token_ids)
        return response

    module.requests = SimpleNamespace(post=recorded_post)
    write_json(folder / "inference.json", {
        "model_repo": MODEL_ID, "model_revision": MODEL_REVISION,
        "client_sha256": sha256(client_path), "decision_sha256": sha256(decision_path),
        "web_app_sha256": sha256(__file__), "decision": decision,
        "served_model_name": "robojev", "endpoint": endpoint, "started_at": now()})
    judge = module.RoboJev(endpoint, model="robojev", decision=decision_path)
    main = [folder / frame["path"] for frame in frames if frame["role"] == "main"]
    views = {frame["camera"]: folder / frame["path"] for frame in frames if frame["role"] == "final_view"}
    return validate_probability(judge.done(task, main, views=views, camera=MAIN_CAMERA))


class Jobs:
    def __init__(self, runtime, evaluation_dir, endpoint, runner, queue_size):
        self.runtime, self.evaluation_dir, self.endpoint = runtime, evaluation_dir, endpoint
        self.folder = runtime / "web" / "jobs"
        self.folder.mkdir(parents=True, exist_ok=True)
        if evaluation_dir is None:
            self.manifest = {"dataset": {"repo_id": None}, "sampling": {"seed": None},
                             "evaluation": {"threshold": 0.5}, "episodes": []}
            self.results = []
            self.summary = {"selected_count": 0, "completed_count": 0, "error_count": 0,
                            "predicted_success_count": 0, "accuracy": None}
        else:
            self.manifest = json.loads((evaluation_dir / "manifest.json").read_text())
            self.results = json.loads((evaluation_dir / "results.json").read_text())
            self.summary = json.loads((evaluation_dir / "summary.json").read_text())
        self.threshold = validate_probability(self.manifest["evaluation"]["threshold"])
        self.episodes = {episode["episode_index"]: episode for episode in self.manifest["episodes"]}
        self.queue = asyncio.Queue(maxsize=queue_size)
        self.records = {}
        self.sources = {}
        self.timeline_media_files = {}
        self.runner = runner or official_inference
        self.active_id = None
        self.accepting = True
        for path in self.folder.glob("*/job.json"):
            if not JOB_ID.fullmatch(path.parent.name):
                continue
            try:
                record = json.loads(safe_path(self.folder, path.relative_to(self.folder)).read_text())
                if record["id"] != path.parent.name:
                    continue
                record.setdefault("analysis", "single")
                if record["status"] not in {"complete", "error"}:
                    record.update(status="error", message="Interrupted by a server restart",
                                  error="The previous server stopped before this job completed")
                    write_json(path, record)
                self.records[record["id"]] = record
            except (KeyError, ValueError, OSError):
                LOG.warning("Could not restore job %s", path.parent.name)

    def update(self, record, **changes):
        record.update(changes)
        write_json(self.folder / record["id"] / "job.json", record)

    def available(self):
        if not self.accepting:
            raise HTTPException(503, "The server is shutting down")
        if self.queue.full():
            raise HTTPException(429, "The inference queue is full; try again when a job finishes")

    def create(self, task, source, episode_index=None, *, analysis="single", sampling="frame"):
        self.available()
        record = {"id": uuid4().hex, "status": "queued", "message": "Waiting for the inference worker",
                  "task": task, "created_at": now(), "source": source, "episode_index": episode_index,
                  "analysis": analysis, "timeline_step": sampling,
                  "progress": {"completed": 0, "total": None if analysis == "timeline" else 1,
                               "analyzed_until": None}, "result": None, "error": None}
        (self.folder / record["id"]).mkdir()
        return record

    def enqueue(self, record, source):
        self.available()
        self.records[record["id"]] = record
        self.sources[record["id"]] = source
        self.update(record)
        self.queue.put_nowait(record["id"])

    def prepare(self, record, source):
        if record["analysis"] == "timeline":
            return self.prepare_timeline(record, source)
        folder = self.folder / record["id"]
        inputs = {"task": record["task"], "source": record["source"], "frames": [], "files": [], "video": None}
        if record["source"] == "episode":
            episode = self.episodes[record["episode_index"]]
            for index, frame in enumerate(episode["frames"]):
                original = safe_path(self.evaluation_dir, frame["path"])
                if sha256(original) != frame["sha256"]:
                    raise ValueError("Original prepared frame hash changed; refusing to reuse it")
                destination = folder / f"frame_{index:02d}{original.suffix}"
                shutil.copyfile(original, destination)
                inputs["frames"].append({**frame, "path": destination.name})
            inputs["original_run"] = self.evaluation_dir.name
            inputs["episode_index"] = record["episode_index"]
        else:
            for name in source["files"]:
                path = safe_path(folder, name)
                inputs["files"].append({"path": name, "sha256": sha256(path), "bytes": path.stat().st_size})
            if source["video"]:
                original = safe_path(folder, source["video"])
                inputs["frames"] = extract_video_frames(original, folder)
                _, suffix = video_format(original)
                video = folder / f"video{suffix}"
                original.rename(video)
                next(item for item in inputs["files"] if item["path"] == source["video"])["path"] = video.name
                inputs["video"] = video.name
            else:
                for index, name in enumerate(source["frames"]):
                    path = folder / f"main_{index:02d}.png"
                    normalized_image(safe_path(folder, name), path)
                    inputs["frames"].append(frame_record(path, MAIN_CAMERA, "main", None))
            for camera, name in source["views"].items():
                path = folder / f"{camera.split('.')[-1]}.png"
                normalized_image(safe_path(folder, name), path)
                timestamp = inputs["frames"][-1]["episode_timestamp"]
                inputs["frames"].append(frame_record(path, camera, "final_view", timestamp))
        if sum(frame["role"] == "main" for frame in inputs["frames"]) != FRAME_COUNT:
            raise ValueError("Exactly 10 main-camera frames are required")
        write_json(folder / "inputs.json", inputs)
        return inputs

    def verified_episode_video(self, episode_index):
        video_root = self.runtime / "web" / "evaluation-media"
        manifest_path = safe_path(video_root, "media-manifest.json")
        media_manifest = json.loads(manifest_path.read_text())
        if media_manifest.get("evaluation_manifest_sha256") != sha256(self.evaluation_dir / "manifest.json"):
            raise ValueError("Episode preview provenance does not match the original evaluation")
        entry = next((item for item in media_manifest["episodes"]
                      if item["episode_index"] == episode_index), None)
        if entry is None or entry["file"] != f"episode_{episode_index:03d}.mp4":
            raise ValueError("Verified episode preview is unavailable")
        video = safe_path(video_root, entry["file"])
        if sha256(video) != entry["sha256"]:
            raise ValueError("Episode preview hash changed; refusing to analyse it")
        return video, entry["sha256"]

    def prepare_timeline(self, record, source):
        folder = self.folder / record["id"]
        provenance = {}
        if record["source"] == "episode":
            original, original_hash = self.verified_episode_video(record["episode_index"])
            video = folder / "original.mp4"
            shutil.copyfile(original, video)
            if sha256(video) != original_hash:
                raise ValueError("Episode preview changed while copying")
            provenance = {"original_run": self.evaluation_dir.name,
                          "episode_index": record["episode_index"], "source_kind": "episode_preview"}
        else:
            original = safe_path(folder, source["video"])
            _, suffix = video_format(original)
            video = folder / f"original{suffix}"
            original.rename(video)
        files = [{"path": video.name, "sha256": sha256(video), "bytes": video.stat().st_size}]
        prepared = prepare_timeline(video, folder, sampling=record["timeline_step"],
                                    format_name=video_format(video)[0],
                                    validate_dimensions=validate_image_dimensions)
        inputs = {**prepared, **provenance, "task": record["task"], "source": record["source"],
                  "analysis": "timeline", "sampling": record["timeline_step"], "files": files}
        write_json(folder / "inputs.json", inputs)
        return inputs

    async def infer_timeline(self, record, inputs):
        folder = self.folder / record["id"]
        prefix = f"/media/jobs/{record['id']}"
        frames_by_index = {frame["frame_index"]: frame for frame in inputs["frames"]}
        timeline = {"sampling": record["timeline_step"], "duration_seconds": inputs["duration_seconds"],
                    "video_frame_count": inputs["video_frame_count"], "threshold": self.threshold,
                    "hold_seconds": 0.5, "points": [], **completion_summary([], self.threshold, 0.5)}
        result = {"kind": "timeline", "probability": None, "predicted_success": None,
                  "inference_seconds": 0.0, "frames": [], "video_url": f"{prefix}/{inputs['video']}",
                  "timeline": timeline}
        total = len(inputs["points"])
        self.update(record, status="inferencing", message=f"Evaluating timeline: 0/{total}", result=result,
                    progress={"completed": 0, "total": total, "analyzed_until": None})
        for position, planned in enumerate(inputs["points"]):
            if not self.accepting:
                raise ValueError("Server stopped before the timeline completed; partial scores were preserved")
            current_frames = [frames_by_index[index] for index in planned["input_indices"]]
            call_folder = folder / "calls" / f"{position:06d}"
            call_folder.mkdir(parents=True)
            call_frames = [{**frame, "path": f"../../{frame['path']}"} for frame in current_frames]
            write_json(call_folder / "inputs.json", {"call_index": position, "task": record["task"],
                       **planned, "frames": call_frames})
            started = time.monotonic()
            probability = await asyncio.to_thread(self.runner, record["task"], call_frames,
                                                   call_folder, self.runtime, self.endpoint)
            probability = validate_probability(probability)
            elapsed = time.monotonic() - started
            point = {**planned, "call_index": position, "probability": probability,
                     "inference_seconds": elapsed}
            write_json(call_folder / "result.json", point)
            timeline["points"].append(point)
            timeline.update(completion_summary(timeline["points"], self.threshold, 0.5))
            result.update(probability=probability, predicted_success=probability >= self.threshold,
                          inference_seconds=result["inference_seconds"] + elapsed,
                          frames=[self.public_frame(frame, prefix) for frame in current_frames])
            self.update(record, message=f"Evaluating timeline: {position + 1}/{total}", result=result,
                        progress={"completed": position + 1, "total": total,
                                  "analyzed_until": planned["timestamp"]})
        self.update(record, status="complete", message="Timeline evaluation complete", finished_at=now())

    def timeline_media_names(self, job_id):
        if job_id not in self.timeline_media_files:
            folder = self.folder / job_id
            inputs = json.loads(safe_path(folder, "inputs.json").read_text())
            self.timeline_media_files[job_id] = {Path(frame["path"]).name for frame in inputs["frames"]}
            self.timeline_media_files[job_id].add(Path(inputs["video"]).name)
        return self.timeline_media_files[job_id]

    async def worker(self):
        while True:
            job_id = await self.queue.get()
            if job_id is None:
                self.queue.task_done()
                return
            record = self.records[job_id]
            self.active_id = job_id
            try:
                self.update(record, status="preparing", message="Preparing causal video timeline"
                            if record["analysis"] == "timeline" else "Validating media and preparing 10 frames")
                inputs = await asyncio.to_thread(self.prepare, record, self.sources.pop(job_id))
                if record["analysis"] == "timeline":
                    await self.infer_timeline(record, inputs)
                    continue
                self.update(record, status="inferencing", message="RoboJev is evaluating task completion")
                started = time.monotonic()
                probability = await asyncio.to_thread(self.runner, record["task"], inputs["frames"],
                    self.folder / job_id, self.runtime, self.endpoint)
                probability = validate_probability(probability)
                result = {"probability": probability, "predicted_success": probability >= self.threshold,
                          "inference_seconds": time.monotonic() - started,
                          "frames": [self.public_frame(frame, f"/media/jobs/{job_id}") for frame in inputs["frames"]],
                          "video_url": f"/media/jobs/{job_id}/{inputs['video']}" if inputs["video"] else None}
                self.update(record, status="complete", message="Evaluation complete", result=result, finished_at=now(),
                            progress={"completed": 1, "total": 1,
                                      "analyzed_until": inputs["frames"][-1]["episode_timestamp"]})
            except Exception as exc:
                LOG.exception("Job %s failed", job_id)
                message = str(exc)
                for root in (self.runtime, self.evaluation_dir):
                    message = message.replace(str(root), "[local storage]")
                self.update(record, status="error", message="Evaluation failed", error=message[:1000], finished_at=now())
            finally:
                self.active_id = None
                self.queue.task_done()

    @staticmethod
    def public_frame(frame, prefix):
        return {"url": f"{prefix}/{Path(frame['path']).name}", "camera": frame["camera"],
                "role": frame["role"], "episode_timestamp": frame["episode_timestamp"]}

    def evaluation_media(self, episode_index):
        episode = self.episodes.get(episode_index)
        if episode is None:
            return {}
        paths = [frame["path"] for frame in episode["frames"]] + [episode["contact_sheet"]["path"]]
        allowed = {Path(path).name: safe_path(self.evaluation_dir, path) for path in paths}
        video_name = f"episode_{episode_index:03d}.mp4"
        video_root = self.runtime / "web" / "evaluation-media"
        try:
            allowed[video_name] = safe_path(video_root, video_name)
        except ValueError:
            pass
        return allowed

    def evaluation(self):
        results = {result["episode_index"]: result for result in self.results}
        episodes = []
        for index, episode in self.episodes.items():
            result = results.get(index, {})
            prefix = f"/media/evaluation/{index}"
            video_name = f"episode_{index:03d}.mp4"
            episodes.append({"episode_index": index, "task": episode["task"],
                "probability": result.get("probability"), "predicted_success": result.get("predicted_success"),
                "duration_seconds": episode["duration_seconds"], "elapsed_seconds": result.get("elapsed_seconds"),
                "contact_sheet_url": f"{prefix}/{Path(episode['contact_sheet']['path']).name}",
                "video_url": f"{prefix}/{video_name}" if video_name in self.evaluation_media(index) else None,
                "frames": [self.public_frame(frame, prefix) for frame in episode["frames"]]})
        return {"dataset_id": self.manifest["dataset"]["repo_id"],
                "run_id": self.evaluation_dir.name if self.evaluation_dir is not None else None,
                "seed": self.manifest["sampling"]["seed"], "threshold": self.threshold,
                "summary": self.summary, "episodes": episodes}


def create_app(runtime_dir=None, *, runner=None, queue_size=16):
    runtime = Path(runtime_dir or os.environ.get("ROBOJEV_RUNTIME_DIR", PROJECT_ROOT / ".local/robojev")).resolve()
    configured_evaluation = os.environ.get("ROBOJEV_EVALUATION_DIR")
    evaluation_dir = Path(configured_evaluation or runtime / "runs" / DEFAULT_RUN).resolve()
    if configured_evaluation is None and not evaluation_dir.exists():
        evaluation_dir = None
    endpoint = os.environ.get("ROBOJEV_MODEL_ENDPOINT", "http://127.0.0.1:8000").rstrip("/")
    parsed = urlparse(endpoint)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment):
        raise ValueError("ROBOJEV_MODEL_ENDPOINT must be an HTTP loopback address")

    @asynccontextmanager
    async def lifespan(app):
        jobs = Jobs(runtime, evaluation_dir, endpoint, runner, queue_size)
        app.state.jobs = jobs
        worker = asyncio.create_task(jobs.worker())
        try:
            yield
        finally:
            jobs.accepting = False
            while not jobs.queue.empty():
                job_id = jobs.queue.get_nowait()
                jobs.update(jobs.records[job_id], status="error", message="Server stopped before inference",
                            error="Resubmit this job after the server restarts")
                jobs.queue.task_done()
            jobs.queue.put_nowait(None)
            await worker

    app = FastAPI(title="RoboJev local review", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(UploadLimitMiddleware)

    @app.get("/api/status")
    async def status():
        online = False
        try:
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                response = await client.get(f"{endpoint}/v1/models")
                online = response.is_success and any(model.get("id") == "robojev" for model in response.json().get("data", []))
        except (httpx.HTTPError, ValueError, TypeError):
            pass
        jobs = app.state.jobs
        return {"model_online": online, "model": "RoboJev-27B", "device": "RTX PRO 6000",
                "precision": "BF16", "queue_length": jobs.queue.qsize(), "active_job_id": jobs.active_id,
                "threshold": jobs.threshold, "max_upload_bytes": MAX_UPLOAD_BYTES, "main_frame_count": FRAME_COUNT,
                "max_timeline_points": MAX_TIMELINE_POINTS, "timeline_steps": ["frame", "0.5s"]}

    @app.get("/api/evaluation")
    async def evaluation():
        return app.state.jobs.evaluation()

    @app.get("/api/export/results.csv")
    async def export():
        if evaluation_dir is None:
            raise HTTPException(404, "No historical evaluation is configured")
        return FileResponse(safe_path(evaluation_dir, "results.csv"), media_type="text/csv", filename="results.csv")

    @app.get("/api/export/episodes/{episode_index}/frames.zip")
    def export_episode_frames(episode_index: int):
        jobs = app.state.jobs
        episode = jobs.episodes.get(episode_index)
        if episode is None:
            raise HTTPException(404, "Episode not found")
        frames = [frame for frame in episode["frames"] if frame["role"] == "main"]
        if len(frames) != FRAME_COUNT or any(frame["camera"] != MAIN_CAMERA for frame in frames):
            raise HTTPException(409, "Episode must contain exactly 10 prepared main-camera frames")
        frames.sort(key=lambda frame: frame["episode_timestamp"])
        output, metadata = BytesIO(), []
        with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
            for position, frame in enumerate(frames, start=1):
                try:
                    source = safe_path(evaluation_dir, frame["path"])
                    content = source.read_bytes()
                except (OSError, ValueError):
                    raise HTTPException(409, "A prepared frame is missing or outside the evaluation directory") from None
                if hashlib.sha256(content).hexdigest() != frame["sha256"]:
                    raise HTTPException(409, "Original prepared frame hash changed; export refused")
                filename = f"{position:02d}_head_cam{source.suffix.lower()}"
                archive.writestr(filename, content)
                metadata.append({"position": position, "filename": filename, "camera": frame["camera"],
                    "role": "main", "episode_timestamp": frame["episode_timestamp"],
                    "episode_frame": frame.get("episode_frame"), "source_timestamp": frame.get("source_timestamp"),
                    "source_frame": frame.get("source_frame"), "sha256": frame["sha256"]})
            manifest = {"schema_version": 1, "dataset": jobs.manifest["dataset"],
                "run_id": evaluation_dir.name, "episode_index": episode_index, "task": episode["task"],
                "duration_seconds": episode["duration_seconds"], "frame_count": FRAME_COUNT,
                "main_camera": MAIN_CAMERA, "frames": metadata}
            archive.writestr("manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            timestamps = StringIO(newline="")
            writer = csv.DictWriter(timestamps, fieldnames=["position", "filename", "episode_timestamp",
                "episode_frame", "source_timestamp", "source_frame", "camera", "sha256"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(metadata)
            archive.writestr("timestamps.csv", timestamps.getvalue())
            archive.writestr("task.txt", episode["task"] + "\n")
        filename = f"robojev_episode_{episode_index:03d}_10frames.zip"
        return Response(output.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/api/jobs")
    async def list_jobs():
        return {"jobs": sorted(app.state.jobs.records.values(), key=lambda job: job["created_at"], reverse=True)[:20]}

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str):
        if not JOB_ID.fullmatch(job_id) or job_id not in app.state.jobs.records:
            raise HTTPException(404, "Job not found")
        return app.state.jobs.records[job_id]

    @app.post("/api/jobs/episode/{episode_index}", status_code=202)
    async def rerun_episode(episode_index: int, request: Request):
        jobs = app.state.jobs
        episode = jobs.episodes.get(episode_index)
        if episode is None:
            raise HTTPException(404, "Episode not found")
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(422, "Expected a JSON object") from None
        if not isinstance(payload, dict) or set(payload) - {"task"}:
            raise HTTPException(422, "Expected an optional task field")
        record = jobs.create(task_text(payload.get("task", episode["task"])), "episode", episode_index)
        jobs.enqueue(record, {})
        return dict(record)

    @app.post("/api/jobs/episode/{episode_index}/timeline", status_code=202)
    async def episode_timeline(episode_index: int, request: Request):
        jobs = app.state.jobs
        episode = jobs.episodes.get(episode_index)
        if episode is None:
            raise HTTPException(404, "Episode not found")
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(422, "Expected a JSON object") from None
        if not isinstance(payload, dict) or set(payload) - {"timeline_step"}:
            raise HTTPException(422, "Expected an optional timeline_step field")
        analysis, sampling = analysis_options("timeline", payload.get("timeline_step", "frame"))
        record = jobs.create(episode["task"], "episode", episode_index, analysis=analysis, sampling=sampling)
        jobs.enqueue(record, {})
        return dict(record)

    @app.post("/api/jobs", status_code=202)
    async def upload(request: Request):
        jobs = app.state.jobs
        jobs.available()
        async with request.form(max_files=12, max_fields=3, max_part_size=8192) as form:
            if set(form) - {"task", "analysis", "timeline_step", "frames", "video", "left_view", "right_view"}:
                raise HTTPException(422, "Unexpected upload field")
            if len(form.getlist("task")) != 1:
                raise HTTPException(422, "Provide one task instruction")
            task = task_text(form.get("task"))
            for key in ("analysis", "timeline_step"):
                if len(form.getlist(key)) > 1:
                    raise HTTPException(422, f"Provide only one {key}")
            analysis, sampling = analysis_options(form.get("analysis", "single"), form.get("timeline_step", "frame"))
            for key in ("video", "left_view", "right_view"):
                if len(form.getlist(key)) > 1:
                    raise HTTPException(422, f"Provide only one {key}")
            video, frames = form.get("video"), form.getlist("frames")
            if (video is not None and frames) or (video is None and len(frames) != FRAME_COUNT):
                raise HTTPException(422, "Upload one video or exactly 10 ordered main-camera images")
            if analysis == "timeline" and (video is None or "left_view" in form or "right_view" in form):
                raise HTTPException(422, "Timeline analysis requires a video without final auxiliary views")
            uploads = [(key, value) for key, value in form.multi_items()
                       if key not in {"task", "analysis", "timeline_step"}]
            if any(not isinstance(value, UploadFile) for _, value in uploads):
                raise HTTPException(422, "Media fields must contain files")
            if sum(value.size or 0 for _, value in uploads) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Total upload must be at most 512 MiB")
            if any((value.size or 0) > MAX_IMAGE_BYTES for key, value in uploads if key != "video"):
                raise HTTPException(413, "Each image must be at most 20 MiB")
            if any(not value.size for _, value in uploads):
                raise HTTPException(422, "Uploaded files must not be empty")
            record = jobs.create(task, "upload", analysis=analysis, sampling=sampling)
            folder = jobs.folder / record["id"]
            source = {"files": [], "frames": [], "views": {}, "video": None}
            try:
                for index, (key, value) in enumerate(uploads):
                    name = f"upload_{index:02d}.bin"
                    with (folder / name).open("wb") as destination:
                        while chunk := await value.read(1024 * 1024):
                            await asyncio.to_thread(destination.write, chunk)
                    source["files"].append(name)
                    if key == "frames":
                        source["frames"].append(name)
                    elif key == "video":
                        source["video"] = name
                    else:
                        source["views"][OTHER_CAMERAS[0 if key == "left_view" else 1]] = name
                jobs.enqueue(record, source)
            except BaseException:
                shutil.rmtree(folder)
                raise
            return dict(record)

    @app.get("/media/evaluation/{episode_index}/{filename}")
    async def evaluation_media(episode_index: int, filename: str):
        try:
            path = app.state.jobs.evaluation_media(episode_index).get(filename)
        except ValueError:
            path = None
        if path is None:
            raise HTTPException(404, "Media not found")
        return FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/media/jobs/{job_id}/{filename}")
    async def job_media(job_id: str, filename: str):
        jobs = app.state.jobs
        if not JOB_ID.fullmatch(job_id) or job_id not in jobs.records:
            raise HTTPException(404, "Media not found")
        record = jobs.records[job_id]
        result = record.get("result") or {}
        urls = [frame["url"] for frame in result.get("frames", [])] + [result.get("video_url")]
        try:
            allowed = f"/media/jobs/{job_id}/{filename}" in urls
            if result.get("kind") == "timeline":
                allowed = allowed or filename in jobs.timeline_media_names(job_id)
            if not allowed:
                raise ValueError("Media is not part of this job")
            path = safe_path(jobs.folder / job_id, filename)
        except (ValueError, OSError, KeyError):
            raise HTTPException(404, "Media not found") from None
        return FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})

    app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True, check_dir=False), name="web")
    return app


app = create_app()
