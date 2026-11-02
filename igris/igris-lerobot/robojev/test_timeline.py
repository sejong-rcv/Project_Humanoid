"""Timeline checks use tiny synthetic videos and never load or call a model."""

from fractions import Fraction
import hashlib

import av
from PIL import Image
import pytest

import timeline


def validate_dimensions(width, height):
    assert 8 <= width <= 8192 and 8 <= height <= 8192


def make_video(path, timestamps, *, origin=0):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 24, 16, "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "18"}
        stream.codec_context.max_b_frames = 0
        for index, timestamp in enumerate(timestamps):
            frame = av.VideoFrame.from_image(Image.new("RGB", (24, 16), (index * 20, 25, 50)))
            frame.pts, frame.time_base = round((origin + timestamp) * 1000), Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_every_prefix_uses_only_seen_images_and_includes_current_frame():
    timestamps = [0, .01, .06, .07, .12, .4, .41, .9, 1.0, 1.1, 1.3, 1.9]
    for end in range(len(timestamps)):
        indices = timeline.prefix_indices(timestamps, end)
        assert len(indices) == 10
        assert indices[0] == 0 and indices[-1] == end
        assert indices == sorted(indices)
        assert all(0 <= index <= end for index in indices)
        if end >= 9:
            assert len(set(indices)) == 10
    assert timeline.prefix_indices(timestamps, 0) == [0] * 10


def test_sampling_uses_elapsed_time_not_frame_number():
    times = [index / 100 for index in range(100)] + [2.0, 3.0, 4.0, 5.0]
    picked = timeline.prefix_indices(times, len(times) - 1)
    assert len([index for index in picked if times[index] >= 2]) >= 3
    assert picked[-1] == 103


def test_completion_requires_consecutive_held_evidence_and_retains_first_confirmation():
    points = [{"timestamp": t, "probability": p} for t, p in
              [(0, .9), (.25, .2), (.5, .8), (.75, .7), (1, .6), (1.25, .1), (2, .9)]]
    summary = timeline.completion_summary(points)
    assert summary == {"first_crossing_time": 0, "completion_time": .5,
                       "completion_confirmed_at": 1}
    assert timeline.completion_summary(points[:4])["completion_time"] is None
    assert timeline.completion_summary([]) == {
        "first_crossing_time": None, "completion_time": None, "completion_confirmed_at": None}


def test_vfr_preparation_normalizes_preview_pts_and_keeps_causal_inputs(tmp_path):
    source = tmp_path / "input.mp4"
    timestamps = [0, .04, .12, .23, .5, .51, .7, 1.1, 1.3, 1.5, 1.8]
    make_video(source, timestamps, origin=2)
    output = tmp_path / "output"
    output.mkdir()
    prepared = timeline.prepare_timeline(source, output, sampling="frame", format_name="mov",
                                         validate_dimensions=validate_dimensions)
    assert prepared["video_frame_count"] == len(timestamps)
    assert len(prepared["points"]) == len(timestamps)
    assert [p["timestamp"] for p in prepared["points"]] == pytest.approx(timestamps, abs=1e-6)
    assert prepared["duration_seconds"] > timestamps[-1]
    by_index = {f["frame_index"]: f for f in prepared["frames"]}
    for point in prepared["points"]:
        assert point["frame_index"] == max(point["input_indices"])
        assert all(by_index[index]["episode_timestamp"] <= point["timestamp"]
                   for index in point["input_indices"])
    for frame in prepared["frames"]:
        content = (output / frame["path"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == frame["sha256"]
        with Image.open(output / frame["path"]) as image:
            assert min(image.size) == 288
    with av.open(output / prepared["video"]) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert stream.pix_fmt == "yuv420p"
        decoded = list(container.decode(stream))
        assert [f.time for f in decoded] == pytest.approx(timestamps, abs=1e-6)
        assert len(decoded) == len(timestamps)


def test_half_second_sampling_reports_real_frame_times_and_actual_last(tmp_path):
    source = tmp_path / "input.mp4"
    timestamps = [0, .1, .2, .3, .4, .65, .7, 1.05, 1.1, 1.3, 1.8]
    make_video(source, timestamps)
    output = tmp_path / "output"
    output.mkdir()
    prepared = timeline.prepare_timeline(source, output, sampling="0.5s", format_name="mov",
                                         validate_dimensions=validate_dimensions)
    assert [p["timestamp"] for p in prepared["points"]] == pytest.approx([0, .4, .7, 1.3, 1.8])
    assert prepared["points"][-1]["frame_index"] == 10


def test_short_video_repeats_only_existing_frames(tmp_path):
    source = tmp_path / "input.mp4"
    make_video(source, [0, .1, .2])
    output = tmp_path / "output"
    output.mkdir()
    prepared = timeline.prepare_timeline(source, output, sampling="frame", format_name="mov",
                                         validate_dimensions=validate_dimensions)
    assert len(prepared["points"]) == 3
    assert prepared["points"][0]["input_indices"] == [0] * 10
    assert max(prepared["points"][1]["input_indices"]) == 1


def test_frame_mode_does_not_silently_downsample_above_budget(tmp_path, monkeypatch):
    source = tmp_path / "input.mp4"
    make_video(source, [0, .1, .2, .3])
    monkeypatch.setattr(timeline, "MAX_TIMELINE_POINTS", 3)
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(ValueError, match="0.5"):
        timeline.prepare_timeline(source, output, sampling="frame", format_name="mov",
                                  validate_dimensions=validate_dimensions)
    assert list(output.iterdir()) == []


def test_decode_pixel_budget_rejects_before_creating_media(tmp_path, monkeypatch):
    source = tmp_path / "input.mp4"
    make_video(source, [0, .1, .2])
    monkeypatch.setattr(timeline, "MAX_VIDEO_PIXELS", 500)
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(ValueError, match="bounded"):
        timeline.prepare_timeline(source, output, sampling="frame", format_name="mov",
                                  validate_dimensions=validate_dimensions)
    assert list(output.iterdir()) == []
