import math

import pytest

from evaluate import (
    episode_window,
    extract_frame,
    resume_evaluation,
    sample_episodes,
    summarize,
    uniform_indices,
    validate_probability,
    validate_response,
)


def test_sampling_is_reproducible_unique_and_uses_episode_ids():
    ids = list(range(100))
    first = sample_episodes(ids, 10, 20261028)
    assert first == sample_episodes(ids, 10, 20261028)
    assert len(first) == len(set(first)) == 10
    assert set(first) <= set(ids)
    assert sample_episodes([100, 200, 300], 3, 42) == [300, 100, 200]


@pytest.mark.parametrize("count", [0, 101])
def test_invalid_episode_count_is_rejected(count):
    with pytest.raises(ValueError):
        sample_episodes(list(range(100)), count, 42)


def test_frame_window_does_not_include_neighboring_episodes():
    camera = "observation.images.head_cam"
    row = {
        "length": 253,
        f"videos/{camera}/from_timestamp": 287 / 15,
        f"videos/{camera}/to_timestamp": 540 / 15,
    }
    start, end = episode_window(row, camera, 15)
    selected = [start + i for i in uniform_indices(row["length"], 10)]
    assert (start, end) == (287, 540)
    assert len(selected) == len(set(selected)) == 10
    assert selected[0] == 287
    assert selected[-1] == 539
    assert all(start <= i < end for i in selected)


def test_inconsistent_metadata_boundary_is_rejected():
    row = {
        "length": 10,
        "videos/head/from_timestamp": 0,
        "videos/head/to_timestamp": 1,
    }
    with pytest.raises(ValueError, match="boundary"):
        episode_window(row, "head", 15)


def test_errors_are_excluded_from_predicted_success_rate():
    rows = [
        {"status": "ok", "probability": 0.9},
        {"status": "ok", "probability": 0.2},
        {"status": "error", "error": "HTTP timeout"},
    ]
    summary = summarize(rows, selected_count=4, threshold=0.5)
    assert summary["selected_count"] == 4
    assert summary["completed_count"] == 2
    assert summary["error_count"] == 1
    assert summary["pending_count"] == 1
    assert summary["predicted_success_count"] == 1
    assert summary["predicted_success_rate"] == 0.5
    assert summary["accuracy"] is None
    assert summarize([], 10, 0.5)["predicted_success_rate"] is None


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -0.1, 1.1])
def test_invalid_probability_is_an_error(value):
    with pytest.raises(ValueError):
        validate_probability(value)


def response(entries):
    return {"choices": [{"logprobs": {"content": [{"top_logprobs": [
        {"token": token, "logprob": value} for token, value in entries.items()
    ]}]}}]}


def test_both_decision_token_logprobs_are_required():
    assert validate_response(response({"token_id:3721": -2.0, "token_id:1802": -0.2}), [3721, 1802])
    with pytest.raises(ValueError, match="3721"):
        validate_response(response({"token_id:1802": -0.2}), [3721, 1802])
    with pytest.raises(ValueError, match="finite"):
        validate_response(response({"token_id:3721": -math.inf, "token_id:1802": -0.2}), [3721, 1802])


@pytest.mark.parametrize("key", [
    "model_repo", "model_revision", "client_sha256", "decision_sha256",
    "evaluator_sha256", "threshold", "server", "served_model_name",
])
def test_resume_rejects_changed_evaluation_settings(key):
    previous = {k: "old" for k in [
        "model_repo", "model_revision", "client_sha256", "decision_sha256",
        "evaluator_sha256", "threshold", "server", "served_model_name", "started_at",
    ]}
    with pytest.raises(ValueError, match=key):
        resume_evaluation(previous, {**previous, key: "new"})
    current = resume_evaluation(previous, {**previous, "started_at": "new"})
    assert current["started_at"] == "old"
    assert current["resumed_at"] == "new"


def test_exact_video_seek_preserves_episode_boundaries(tmp_path):
    av = pytest.importorskip("av")
    from PIL import Image

    path = tmp_path / "three_episodes.mp4"
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=15)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": "2", "crf": "0"}
        for index in range(15):
            frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (index * 10,) * 3))
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    with av.open(str(path)) as source:
        for index in [9, 5, 7, 9]:
            image, timestamp = extract_frame(source, index, 15)
            assert timestamp == pytest.approx(index / 15)
            assert image.getpixel((16, 16))[0] == pytest.approx(index * 10, abs=3)
