"""Local HTTP checks; inference is replaced so these never load or call a GPU."""

from io import BytesIO
import csv
import json
from pathlib import Path
import threading
import time
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image
import pytest

import web_app


def client_for(app):
    return TestClient(app, headers={"X-RoboJev-Request": "1"})


def image_bytes():
    output = BytesIO()
    Image.new("RGB", (24, 16), "red").save(output, "PNG")
    return output.getvalue()


@pytest.fixture
def runtime(tmp_path):
    run = tmp_path / "runs" / web_app.DEFAULT_RUN
    episode = run / "episode_079"
    episode.mkdir(parents=True)
    frames = []
    for index in range(12):
        path = episode / f"frame_{index:02d}.png"
        path.write_bytes(image_bytes())
        frames.append({"path": str(path.relative_to(run)), "sha256": web_app.sha256(path),
                       "camera": web_app.MAIN_CAMERA if index < 10 else web_app.OTHER_CAMERAS[index - 10],
                       "role": "main" if index < 10 else "final_view",
                       "episode_timestamp": index / 15})
    (episode / "contact.jpg").write_bytes(image_bytes())
    manifest = {"dataset": {"repo_id": "kimyg119/Box_Pickup_pallete_261020"},
                "sampling": {"seed": 20261028}, "evaluation": {"threshold": 0.5},
                "episodes": [{"episode_index": 79, "task": "Pick up boxes.", "duration_seconds": 14,
                              "frames": frames, "contact_sheet": {"path": "episode_079/contact.jpg"}}]}
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "results.json").write_text(json.dumps([{"episode_index": 79, "probability": 0.9757149692865084,
        "predicted_success": True, "elapsed_seconds": 1.7800659500062466, "status": "ok"}]))
    (run / "summary.json").write_text(json.dumps({"completed_count": 1, "accuracy": None}))
    (run / "results.csv").write_text("episode_index,probability\n79,0.9757149692865084\n")
    return tmp_path


def files(count=10, content=None):
    return [("frames", (f"../../frame-{i}.png", image_bytes() if content is None else content, "image/png"))
            for i in range(count)]


def wait_done(client, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record["status"] in {"complete", "error"}:
            return record
        time.sleep(0.01)
    pytest.fail("Job did not finish")


def test_historical_values_export_and_media_are_preserved(runtime):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        data = client.get("/api/evaluation").json()
        assert data["seed"] == 20261028
        assert data["episodes"][0]["probability"] == 0.9757149692865084
        assert data["episodes"][0]["elapsed_seconds"] == 1.7800659500062466
        assert data["summary"]["accuracy"] is None
        assert len(data["episodes"][0]["frames"]) == 12
        assert client.get(data["episodes"][0]["frames"][0]["url"]).content == image_bytes()
        assert client.get("/api/export/results.csv").text.endswith("79,0.9757149692865084\n")
        assert data["episodes"][0]["video_url"] is None


def test_fresh_runtime_can_evaluate_uploads_without_historical_records(tmp_path, monkeypatch):
    monkeypatch.delenv("ROBOJEV_EVALUATION_DIR", raising=False)
    with client_for(web_app.create_app(tmp_path, runner=lambda *_: 0.8)) as client:
        data = client.get("/api/evaluation").json()
        assert data["episodes"] == []
        assert data["dataset_id"] is None
        assert data["summary"]["completed_count"] == 0
        assert client.get("/api/export/results.csv").status_code == 404
        response = client.post("/api/jobs", data={"task": "Pick up boxes."}, files=files())
        assert response.status_code == 202
        record = wait_done(client, response.json()["id"])
        assert record["status"] == "complete"
        assert record["result"]["probability"] == 0.8
    assert not (tmp_path / "runs" / web_app.DEFAULT_RUN).exists()


def test_explicit_missing_evaluation_directory_is_not_silently_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOJEV_EVALUATION_DIR", str(tmp_path / "missing-run"))
    with pytest.raises(FileNotFoundError), client_for(web_app.create_app(tmp_path)):
        pass


@pytest.mark.parametrize("count", [0, 1, 9, 11])
def test_upload_requires_exactly_ten_images(runtime, count):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        assert client.post("/api/jobs", data={"task": "Move box"}, files=files(count)).status_code == 422
        assert client.get("/api/jobs").json() == {"jobs": []}


def test_upload_rejects_empty_task_and_video_plus_frames(runtime):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        assert client.post("/api/jobs", data={"task": " "}, files=files()).status_code == 422
        both = files() + [("video", ("a.mp4", b"video", "video/mp4"))]
        assert client.post("/api/jobs", data={"task": "Move"}, files=both).status_code == 422


def test_upload_result_frames_and_hashes_are_saved_under_generated_names(runtime):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        accepted = client.post("/api/jobs", data={"task": "Move box"}, files=files())
        assert accepted.status_code == 202
        record = wait_done(client, accepted.json()["id"])
        assert record["status"] == "complete"
        assert record["result"]["probability"] == 0.8
        assert record["result"]["predicted_success"] is True
        assert len(record["result"]["frames"]) == 10
        assert client.get(record["result"]["frames"][0]["url"]).status_code == 200
        folder = runtime / "web" / "jobs" / record["id"]
        metadata = json.loads((folder / "inputs.json").read_text())
        assert len(metadata["frames"]) == 10
        assert all(len(frame["sha256"]) == 64 for frame in metadata["frames"])
        assert json.loads((folder / "job.json").read_text())["status"] == "complete"
        assert not (runtime / "frame-0.png").exists()


def test_inference_failure_is_visible_and_worker_processes_next_job(runtime):
    def judge(task, *_):
        if task == "fail":
            raise ValueError("Missing decision token")
        return 0.2

    with client_for(web_app.create_app(runtime, runner=judge)) as client:
        failed = client.post("/api/jobs/episode/79", json={"task": "fail"}).json()
        record = wait_done(client, failed["id"])
        assert record["status"] == "error"
        assert "Missing decision token" in record["error"]
        success = client.post("/api/jobs/episode/79", json={}).json()
        record = wait_done(client, success["id"])
        assert record["status"] == "complete"
        assert record["result"]["predicted_success"] is False
        assert len(record["result"]["frames"]) == 12


def test_queue_is_bounded_and_reports_actual_inference_stage(runtime):
    started, release = threading.Event(), threading.Event()

    def judge(*_):
        started.set()
        assert release.wait(5)
        return 0.7

    with client_for(web_app.create_app(runtime, runner=judge, queue_size=1)) as client:
        try:
            first = client.post("/api/jobs/episode/79", json={}).json()
            assert started.wait(2)
            assert client.get(f"/api/jobs/{first['id']}").json()["status"] == "inferencing"
            second = client.post("/api/jobs/episode/79", json={})
            assert second.status_code == 202
            assert second.json()["status"] == "queued"
            assert client.post("/api/jobs/episode/79", json={}).status_code == 429
        finally:
            release.set()
        assert wait_done(client, first["id"])["status"] == "complete"
        assert wait_done(client, second.json()["id"])["status"] == "complete"


def test_invalid_media_never_reaches_inference(runtime):
    def judge(*_):
        pytest.fail("Invalid media reached inference")

    with client_for(web_app.create_app(runtime, runner=judge)) as client:
        response = client.post("/api/jobs", data={"task": "Move"}, files=files(content=b"not a picture"))
        if response.status_code == 202:
            assert wait_done(client, response.json()["id"])["status"] == "error"
        else:
            assert response.status_code == 422


@pytest.mark.parametrize("path", ["/media/evaluation/79/manifest.json", "/media/evaluation/79/response.json",
    "/media/evaluation/79/%2e%2e%2fmanifest.json", "/media/jobs/not-a-uuid/job.json",
    "/.local/robojev/model/decision.json", "/api/jobs/%2e%2e%2fmodel"])
def test_private_files_and_path_traversal_are_not_served(runtime, path):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        assert client.get(path).status_code == 404


def test_body_limit_rejects_before_creating_a_job(runtime, monkeypatch):
    monkeypatch.setattr(web_app, "MAX_UPLOAD_BYTES", 1024)
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        response = client.post("/api/jobs", content=b"x" * 70000,
                               headers={"content-type": "multipart/form-data; boundary=fake"})
        assert response.status_code == 413
        assert client.get("/api/jobs").json() == {"jobs": []}


def test_video_sampling_includes_actual_first_and_last_frames(tmp_path):
    import av
    video = tmp_path / "input.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 24, 16, "yuv420p"
        for i in range(20):
            frame = av.VideoFrame.from_image(Image.new("RGB", (24, 16), (i * 10, 0, 0)))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    frames = web_app.extract_video_frames(video, tmp_path)
    assert len(frames) == 10
    assert frames[0]["episode_timestamp"] == 0
    assert frames[-1]["episode_timestamp"] == pytest.approx(1.9)
    assert Image.open(tmp_path / frames[-1]["path"]).getpixel((0, 0))[0] > 180


def test_changed_original_frame_prevents_episode_inference(runtime):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        (runtime / "runs" / web_app.DEFAULT_RUN / "episode_079" / "frame_00.png").write_bytes(b"changed")
        response = client.post("/api/jobs/episode/79", json={})
        assert wait_done(client, response.json()["id"])["status"] == "error"


def test_cross_origin_forms_cannot_start_jobs(runtime):
    with TestClient(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        assert client.post("/api/jobs/episode/79", json={}).status_code == 403
        assert client.post("/api/jobs", data={"task": "Move"}, files=files()).status_code == 403
        assert client.get("/api/jobs").json() == {"jobs": []}


def test_restart_marks_interrupted_jobs_and_preserves_finished_results(runtime):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        finished = client.post("/api/jobs/episode/79", json={}).json()
        assert wait_done(client, finished["id"])["status"] == "complete"
    unfinished_id = "a" * 32
    folder = runtime / "web" / "jobs" / unfinished_id
    folder.mkdir()
    record = {**finished, "id": unfinished_id, "status": "inferencing"}
    (folder / "job.json").write_text(json.dumps(record))
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        assert client.get(f"/api/jobs/{finished['id']}").json()["status"] == "complete"
        interrupted = client.get(f"/api/jobs/{unfinished_id}").json()
        assert interrupted["status"] == "error"
        assert "stopped" in interrupted["error"]


def test_multipart_file_limit_and_image_byte_limit(runtime, monkeypatch):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        assert client.post("/api/jobs", data={"task": "Move"}, files=files(13)).status_code in {400, 422}
        monkeypatch.setattr(web_app, "MAX_IMAGE_BYTES", 10)
        assert client.post("/api/jobs", data={"task": "Move"}, files=files()).status_code == 413


def test_video_sampling_uses_vfr_timestamps_and_rejects_short_clips(tmp_path):
    import av
    from fractions import Fraction

    for length in (8, 20):
        video = tmp_path / f"vfr-{length}.mp4"
        with av.open(str(video), "w") as container:
            stream = container.add_stream("mpeg4", rate=10)
            stream.width, stream.height, stream.pix_fmt = 24, 16, "yuv420p"
            stream.time_base = Fraction(1, 10)
            for i in range(length):
                frame = av.VideoFrame.from_image(Image.new("RGB", (24, 16), (i * 10, 0, 0)))
                frame.pts = i if i < 10 else (i - 9) * 10
                frame.time_base = Fraction(1, 10)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        if length < 10:
            with pytest.raises(ValueError, match="at least 10"):
                web_app.extract_video_frames(video, tmp_path)
        else:
            frames = web_app.extract_video_frames(video, tmp_path)
            assert frames[0]["episode_timestamp"] == 0
            assert frames[-1]["episode_timestamp"] == 10
            assert frames[4]["episode_timestamp"] == pytest.approx(4)


def test_job_json_and_symlinks_are_not_public_media(runtime):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        job = client.post("/api/jobs/episode/79", json={}).json()
        result = wait_done(client, job["id"])
        assert client.get(f"/media/jobs/{job['id']}/job.json").status_code == 404
        frame = runtime / "web" / "jobs" / job["id"] / "frame_00.png"
        frame.unlink()
        frame.symlink_to(runtime / "runs" / web_app.DEFAULT_RUN / "manifest.json")
        assert client.get(result["result"]["frames"][0]["url"]).status_code == 404


def test_official_adapter_records_and_rejects_missing_decision_logprob(runtime, monkeypatch):
    import requests

    model = runtime / "model"
    model.mkdir()
    (model / "download_revision.json").write_text(json.dumps({
        "model_id": web_app.MODEL_ID, "revision": web_app.MODEL_REVISION}))
    (model / "decision.json").write_text(json.dumps({
        "frames": 10, "image_short_side": 288, "tokens": {"false": 1, "true": 2}}))
    (model / "robojev.py").write_text('''import requests
class RoboJev:
    def __init__(self, url, model, decision):
        self.url = url
    def done(self, task, attempt, views, camera):
        assert len(attempt) == 10 and len(views) == 2
        requests.post(self.url + '/v1/chat/completions', json={'task': task})
        return 0.8
''')

    def response(session, *args, **kwargs):
        assert session.trust_env is False
        result = requests.Response()
        result.status_code = 200
        result._content = json.dumps({"choices": [{"logprobs": {"content": [{"top_logprobs": [
            {"token": "token_id:1", "logprob": -1.0}]}]}}]}).encode()
        return result

    original_post = requests.post
    monkeypatch.setattr(requests.Session, "post", response)
    with client_for(web_app.create_app(runtime)) as client:
        job = client.post("/api/jobs/episode/79", json={}).json()
        record = wait_done(client, job["id"])
        assert record["status"] == "error"
        assert "Missing decision token 2" in record["error"]
        raw = list((runtime / "web" / "jobs" / job["id"]).glob("response_*.json"))
        assert len(raw) == 1
        assert json.loads(raw[0].read_text())["http_status"] == 200
        assert requests.post is original_post


def test_streamed_body_limit_is_enforced_without_content_length(runtime, monkeypatch):
    monkeypatch.setattr(web_app, "MAX_UPLOAD_BYTES", 1024)
    boundary = b"--frame-boundary\r\nContent-Disposition: form-data; name=\"video\"; filename=\"clip.mp4\"\r\n\r\n"
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        response = client.post("/api/jobs", content=iter([boundary, b"x" * 70000]),
                               headers={"content-type": "multipart/form-data; boundary=frame-boundary"})
        assert response.status_code == 413
        assert client.get("/api/jobs").json() == {"jobs": []}


def test_image_dimension_limit_rejects_before_inference(runtime):
    output = BytesIO()
    Image.new("RGB", (8193, 8), "red").save(output, "PNG")
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        response = client.post("/api/jobs", data={"task": "Move"}, files=files(content=output.getvalue()))
        record = wait_done(client, response.json()["id"])
        assert record["status"] == "error"
        assert "dimensions" in record["error"]


def test_playlist_and_fake_video_never_reach_inference(runtime):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        response = client.post("/api/jobs", data={"task": "Move"},
            files={"video": ("clip.mp4", b"#EXTM3U\nhttp://localhost:8000/private\n", "video/mp4")})
        record = wait_done(client, response.json()["id"])
        assert record["status"] == "error"
        assert "Video must be" in record["error"]


@pytest.mark.parametrize("size", [(8192, 8), (8, 8192)])
def test_extreme_image_aspect_ratio_is_rejected_before_pixel_load(tmp_path, monkeypatch, size):
    from PIL import PngImagePlugin

    source, destination = tmp_path / "extreme.png", tmp_path / "normalized.png"
    Image.new("RGB", size, "red").save(source)

    def unexpected_load(*_):
        pytest.fail("Extreme-aspect image pixels were loaded before rejection")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", unexpected_load)
    with pytest.raises(ValueError, match="aspect ratio"):
        web_app.normalized_image(source, destination)
    assert not destination.exists()


def test_extreme_video_aspect_ratio_is_rejected_before_frame_conversion(tmp_path):
    import av

    source = tmp_path / "extreme.mp4"
    with av.open(str(source), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 4096, 16, "yuv420p"
        for _ in range(10):
            frame = av.VideoFrame.from_image(Image.new("RGB", (4096, 16), "red"))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with pytest.raises(ValueError, match="aspect ratio"):
        web_app.extract_video_frames(source, tmp_path)
    assert not list(tmp_path.glob("main_*.png"))


@pytest.mark.parametrize("atom", [b"free", b"wide", b"skip"])
def test_valid_mov_without_leading_ftyp_atom_is_accepted(tmp_path, atom):
    import av

    source = tmp_path / "leading-atom.mov"
    with av.open(str(source), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 24, 16, "yuv420p"
        for index in range(20):
            frame = av.VideoFrame.from_image(Image.new("RGB", (24, 16), (index * 10, 0, 0)))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    content = bytearray(source.read_bytes())
    assert content[4:8] == b"ftyp"
    content[4:8] = atom
    source.write_bytes(content)
    with av.open(str(source), format="mov") as container:
        assert len(list(container.decode(video=0))) == 20
    frames = web_app.extract_video_frames(source, tmp_path)
    assert len(frames) == 10
    assert frames[0]["episode_timestamp"] == 0
    assert frames[-1]["episode_timestamp"] == pytest.approx(1.9)


def test_episode_frame_download_has_ten_ordered_original_images_and_metadata(runtime):
    run = runtime / "runs" / web_app.DEFAULT_RUN
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    originals = []
    for index, frame in enumerate(manifest["episodes"][0]["frames"][:10]):
        path = run / frame["path"]
        Image.new("RGB", (24, 16), (index * 20, 0, 0)).save(path)
        frame["sha256"] = web_app.sha256(path)
        originals.append(path.read_bytes())
    manifest_path.write_text(json.dumps(manifest))
    original_manifest = manifest_path.read_bytes()
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        response = client.get("/api/export/episodes/79/frames.zip")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/zip"
        assert "robojev_episode_079_10frames.zip" in response.headers["content-disposition"]
        with ZipFile(BytesIO(response.content)) as archive:
            images = [name for name in archive.namelist() if name.endswith(".png")]
            assert images == [f"{index:02d}_head_cam.png" for index in range(1, 11)]
            assert set(archive.namelist()) == set(images) | {"manifest.json", "timestamps.csv", "task.txt"}
            assert [archive.read(name) for name in images] == originals
            metadata = json.loads(archive.read("manifest.json"))
            assert metadata["episode_index"] == 79
            assert metadata["frame_count"] == 10
            assert metadata["task"] == "Pick up boxes."
            assert archive.read("task.txt").decode() == "Pick up boxes.\n"
            timestamps = list(csv.DictReader(archive.read("timestamps.csv").decode().splitlines()))
            assert len(timestamps) == 10
            assert timestamps[0]["filename"] == "01_head_cam.png"
            assert timestamps[-1]["filename"] == "10_head_cam.png"
            assert timestamps[0]["episode_timestamp"] == "0.0"
            assert timestamps[-1]["episode_timestamp"] == "0.6"
        assert manifest_path.read_bytes() == original_manifest
        assert client.get("/api/jobs").json() == {"jobs": []}


def test_episode_frame_download_rejects_unknown_episode(runtime):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        assert client.get("/api/export/episodes/12345/frames.zip").status_code == 404


@pytest.mark.parametrize("damage", ["corrupt", "missing", "symlink"])
def test_episode_frame_download_rejects_changed_or_unsafe_source(runtime, damage):
    with client_for(web_app.create_app(runtime, runner=lambda *_: 0.8)) as client:
        path = runtime / "runs" / web_app.DEFAULT_RUN / "episode_079" / "frame_00.png"
        if damage == "corrupt":
            path.write_bytes(b"changed original")
        else:
            path.unlink()
            if damage == "symlink":
                outside = runtime / "private.txt"
                outside.write_text("private contents")
                path.symlink_to(outside)
        response = client.get("/api/export/episodes/79/frames.zip")
        assert response.status_code == 409
        assert response.headers["content-type"] == "application/json"


def timeline_video_bytes(tmp_path, count=12):
    import av

    path = tmp_path / "timeline-input.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 24, 16, "yuv420p"
        for index in range(count):
            frame = av.VideoFrame.from_image(Image.new("RGB", (24, 16), (index * 15, 0, 0)))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path.read_bytes()


def test_timeline_publishes_real_incremental_scores_and_causal_inputs(runtime):
    started, release = threading.Event(), threading.Event()
    calls = []

    def judge(task, frames, folder, *_):
        index = max(frame["frame_index"] for frame in frames)
        assert len(frames) == 10
        assert all(frame["role"] == "main" for frame in frames)
        assert all(frame["episode_timestamp"] <= index / 10 + 1e-8 for frame in frames)
        assert all(web_app.sha256(folder / frame["path"]) == frame["sha256"] for frame in frames)
        calls.append([frame["frame_index"] for frame in frames])
        if index == 1:
            started.set()
            assert release.wait(5)
        return 0.2 if index < 2 else 0.9

    video = timeline_video_bytes(runtime)
    with client_for(web_app.create_app(runtime, runner=judge)) as client:
        try:
            response = client.post("/api/jobs", data={"task": "Pick up boxes.", "analysis": "timeline"},
                                   files={"video": ("clip.mp4", video, "video/mp4")})
            assert response.status_code == 202
            job = response.json()
            assert started.wait(3)
            partial = client.get(f"/api/jobs/{job['id']}").json()
            assert partial["analysis"] == "timeline"
            assert partial["status"] == "inferencing"
            assert partial["progress"] == {"completed": 1, "total": 12, "analyzed_until": 0.0}
            assert partial["result"]["timeline"]["points"][0]["probability"] == 0.2
            assert partial["result"]["timeline"]["completion_time"] is None
            assert client.get(partial["result"]["video_url"], headers={"Range": "bytes=0-31"}).status_code == 206
            folder = runtime / "web" / "jobs" / job["id"]
            persisted = json.loads((folder / "job.json").read_text())
            assert len(persisted["result"]["timeline"]["points"]) == 1
        finally:
            release.set()
        complete = wait_done(client, job["id"])
        assert complete["status"] == "complete"
        assert complete["progress"] == {"completed": 12, "total": 12, "analyzed_until": 1.1}
        timeline = complete["result"]["timeline"]
        assert len(timeline["points"]) == len(calls) == 12
        assert calls[0] == [0] * 10
        assert all(max(indices) == index for index, indices in enumerate(calls))
        assert timeline["completion_time"] == pytest.approx(0.2)
        assert timeline["completion_confirmed_at"] == pytest.approx(0.7)
        assert timeline["first_crossing_time"] == pytest.approx(0.2)
        assert [point["input_indices"] for point in timeline["points"]] == calls
        for index in range(12):
            call_inputs = json.loads((folder / "calls" / f"{index:06d}" / "inputs.json").read_text())
            assert call_inputs["frame_index"] == index
            assert call_inputs["input_indices"] == calls[index]
        inputs = json.loads((folder / "inputs.json").read_text())
        current = {Path(frame["url"]).name for frame in complete["result"]["frames"]}
        earlier = next(frame["path"] for frame in inputs["frames"] if frame["path"] not in current)
        assert client.get(f"/media/jobs/{job['id']}/{earlier}").status_code == 200
        assert client.get(f"/media/jobs/{job['id']}/original.mp4").status_code == 404


@pytest.mark.parametrize("data,extra,mode", [
    ({"analysis": "unknown"}, [], "video"),
    ({"analysis": "timeline", "timeline_step": "nope"}, [], "video"),
    ({"analysis": "timeline"}, [], "frames"),
    ({"analysis": "timeline"}, [("left_view", ("end.png", image_bytes(), "image/png"))], "video"),
    ({"analysis": "single", "timeline_step": "0.5s"}, [], "video"),
])
def test_invalid_timeline_request_never_enqueues(runtime, data, extra, mode):
    media = files() if mode == "frames" else [("video", ("clip.mp4", b"not needed", "video/mp4"))]
    with client_for(web_app.create_app(runtime, runner=lambda *_: pytest.fail("Invalid request reached inference"))) as client:
        response = client.post("/api/jobs", data={"task": "Move", **data}, files=media + extra)
        assert response.status_code == 422
        assert client.get("/api/jobs").json() == {"jobs": []}


def test_timeline_error_and_restart_keep_partial_scores_and_next_job_works(runtime):
    def judge(task, frames, *_):
        if "frame_index" in frames[0] and max(frame["frame_index"] for frame in frames) == 2:
            raise ValueError("Decision API failed")
        return 0.7

    video = timeline_video_bytes(runtime, count=4)
    with client_for(web_app.create_app(runtime, runner=judge)) as client:
        job = client.post("/api/jobs", data={"task": "Move", "analysis": "timeline"},
                          files={"video": ("clip.mp4", video, "video/mp4")}).json()
        partial = wait_done(client, job["id"])
        assert partial["status"] == "error"
        assert partial["progress"]["completed"] == 2
        assert len(partial["result"]["timeline"]["points"]) == 2
        assert partial["result"]["probability"] == 0.7
        next_job = client.post("/api/jobs/episode/79", json={}).json()
        assert wait_done(client, next_job["id"])["status"] == "complete"
    path = runtime / "web" / "jobs" / job["id"] / "job.json"
    partial["status"] = "inferencing"
    path.write_text(json.dumps(partial))
    with client_for(web_app.create_app(runtime, runner=lambda *_: pytest.fail("Restore reran inference"))) as client:
        restored = client.get(f"/api/jobs/{job['id']}").json()
        assert restored["status"] == "error"
        assert restored["result"] == partial["result"]
        assert restored["progress"] == partial["progress"]
        assert client.get(restored["result"]["video_url"]).status_code == 200


@pytest.mark.parametrize("damage", [None, "preview", "manifest"])
def test_episode_timeline_requires_verified_preview_and_excludes_final_views(runtime, damage):
    video_root = runtime / "web" / "evaluation-media"
    video_root.mkdir(parents=True)
    video = video_root / "episode_079.mp4"
    video.write_bytes(timeline_video_bytes(runtime, count=4))
    original_manifest = runtime / "runs" / web_app.DEFAULT_RUN / "manifest.json"
    original_manifest_bytes = original_manifest.read_bytes()
    media_manifest = {"evaluation_manifest_sha256": web_app.sha256(original_manifest),
                      "episodes": [{"episode_index": 79, "file": video.name, "sha256": web_app.sha256(video)}]}
    if damage == "preview":
        video.write_bytes(b"changed")
    if damage == "manifest":
        media_manifest["evaluation_manifest_sha256"] = "0" * 64
    (video_root / "media-manifest.json").write_text(json.dumps(media_manifest))
    calls = []

    def judge(task, frames, *_):
        calls.append(frames)
        assert all(frame["role"] == "main" for frame in frames)
        return 0.3

    with client_for(web_app.create_app(runtime, runner=judge)) as client:
        assert client.post("/api/jobs/episode/12345/timeline", json={}).status_code == 404
        assert client.post("/api/jobs/episode/79/timeline", json={"timeline_step": []}).status_code == 422
        job = client.post("/api/jobs/episode/79/timeline", json={"timeline_step": "0.5s"}).json()
        result = wait_done(client, job["id"])
        assert result["source"] == "episode"
        assert result["analysis"] == "timeline"
        if damage:
            assert result["status"] == "error"
            assert not calls
        else:
            assert result["status"] == "complete"
            assert result["result"]["timeline"]["sampling"] == "0.5s"
            assert len(calls) == 2
        assert original_manifest.read_bytes() == original_manifest_bytes
