"""Causal video inputs and completion-event detection for RoboJev timelines."""

from bisect import bisect_left, bisect_right
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import time

import av
from PIL import Image


FRAME_COUNT = 10
MAIN_CAMERA = "observation.images.head_cam"
MODEL_IMAGE_SHORT_SIDE = 288
MAX_TIMELINE_POINTS = 1800
MAX_VIDEO_FRAMES = 54_000
MAX_VIDEO_PIXELS = 8_000_000_000
MAX_VIDEO_SECONDS = 600
PREVIEW_TIME_BASE = Fraction(1, 1_000_000)
DECODE_OPTIONS = {"protocol_whitelist": "pipe", "enable_drefs": "0"}


def prefix_indices(timestamps, end_index, count=FRAME_COUNT):
    """Pick a timestamp-uniform causal prefix; repeat observed images when needed."""
    if not timestamps or not 0 <= end_index < len(timestamps) or count < 2:
        raise ValueError("A prefix needs a valid final frame and at least two sample slots")
    chosen = [0]
    start, span = timestamps[0], timestamps[end_index] - timestamps[0]
    distinct = end_index + 1 >= count
    for position in range(1, count - 1):
        target = start + position * span / (count - 1)
        candidate = min(end_index, bisect_left(timestamps, target, 0, end_index + 1))
        if candidate and abs(timestamps[candidate - 1] - target) <= abs(timestamps[candidate] - target):
            candidate -= 1
        if distinct:
            candidate = max(chosen[-1] + 1, min(candidate, end_index - count + 1 + position))
        chosen.append(candidate)
    return chosen + [end_index]


def completion_summary(points, threshold=.5, hold_seconds=.5):
    """Return the first sustained completion signal, retaining later score drops."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1 or not math.isfinite(hold_seconds) or hold_seconds < 0:
        raise ValueError("Completion threshold and hold duration are invalid")
    result = {"first_crossing_time": None, "completion_time": None, "completion_confirmed_at": None}
    run_start = None
    for point in points:
        if point["probability"] >= threshold:
            timestamp = point["timestamp"]
            if result["first_crossing_time"] is None:
                result["first_crossing_time"] = timestamp
            if run_start is None:
                run_start = timestamp
            if result["completion_time"] is None and timestamp - run_start >= hold_seconds - 1e-9:
                result["completion_time"] = run_start
                result["completion_confirmed_at"] = timestamp
        else:
            run_start = None
    return result


def _scan_video(source, format_name, validate_dimensions, sampling, started):
    timestamps, last_duration, dimensions = [], None, None
    pixel_count = 0
    with Path(source).open("rb") as file, av.open(file, format=format_name, options=DECODE_OPTIONS) as container:
        if not container.streams.video:
            raise ValueError("The uploaded file contains no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 2
        validate_dimensions(stream.width, stream.height)
        rate = stream.average_rate
        for frame in container.decode(stream):
            validate_dimensions(frame.width, frame.height)
            if dimensions is None:
                dimensions = (frame.width, frame.height)
            if dimensions != (frame.width, frame.height):
                raise ValueError("Timeline video resolution must remain constant")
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
            if sampling == "frame" and len(timestamps) > MAX_TIMELINE_POINTS:
                raise ValueError(f"Frame analysis is limited to {MAX_TIMELINE_POINTS} evaluations; choose 0.5-second mode or a shorter clip")
            duration = float(frame.duration * frame.time_base) if frame.duration and frame.time_base else None
            last_duration = duration if duration and math.isfinite(duration) and duration > 0 else None
    if not timestamps:
        raise ValueError("Video must contain at least one decodable frame")
    if not rate or not 0 < float(rate) <= 240:
        rate = Fraction(30, 1)
    if last_duration is None:
        last_duration = timestamps[-1] - timestamps[-2] if len(timestamps) > 1 else float(1 / rate)
    origin = timestamps[0]
    relative = [stamp - origin for stamp in timestamps]
    if relative[-1] + last_duration > MAX_VIDEO_SECONDS + 1e-6:
        raise ValueError("Video exceeds the 10-minute duration limit; upload a shorter clip")
    return relative, origin, last_duration, dimensions, rate


def _point_indices(timestamps, sampling):
    if sampling == "frame":
        indices = list(range(len(timestamps)))
    else:
        indices = [0]
        for step in range(1, math.floor(timestamps[-1] / .5) + 1):
            index = max(0, bisect_right(timestamps, step * .5 + 1e-9) - 1)
            if index != indices[-1]:
                indices.append(index)
        if indices[-1] != len(timestamps) - 1:
            indices.append(len(timestamps) - 1)
    if len(indices) > MAX_TIMELINE_POINTS:
        raise ValueError(f"Timeline is limited to {MAX_TIMELINE_POINTS} evaluations; use a shorter clip or 0.5-second mode")
    return indices


def prepare_timeline(source, folder, *, sampling, format_name, validate_dimensions):
    """Prepare verified causal image prefixes and a timestamp-matched browser video."""
    if sampling not in {"frame", "0.5s"}:
        raise ValueError("Timeline sampling must be frame or 0.5s")
    if format_name not in {"mov", "matroska", "avi"}:
        raise ValueError("Unsupported video container")
    started = time.monotonic()
    timestamps, origin, last_duration, dimensions, rate = _scan_video(
        source, format_name, validate_dimensions, sampling, started)
    points = [{"frame_index": index, "timestamp": timestamps[index],
               "input_indices": prefix_indices(timestamps, index)}
              for index in _point_indices(timestamps, sampling)]
    wanted = {index for point in points for index in point["input_indices"]}
    folder = Path(folder)
    preview_path = folder / "timeline.mp4"
    temporary = folder / "timeline.partial.mp4"
    scale = min(1, 960 / dimensions[0], 960 / dimensions[1])
    preview_size = tuple(max(2, 2 * round(side * scale / 2)) for side in dimensions)
    durations = [b - a for a, b in zip(timestamps, timestamps[1:])] + [last_duration]
    pts_values = [round(timestamp / PREVIEW_TIME_BASE) for timestamp in timestamps]
    if any(b <= a for a, b in zip(pts_values, pts_values[1:])):
        raise ValueError("Video frame timestamps are too close for the browser preview")
    duration_by_pts = {pts: duration for pts, duration in zip(pts_values, durations)}
    frames, created = [], []
    decoded_count = 0
    try:
        with Path(source).open("rb") as file, av.open(file, format=format_name, options=DECODE_OPTIONS) as container, \
                av.open(str(temporary), "w", format="mp4", options={"movflags": "+faststart"}) as preview:
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            stream.codec_context.thread_count = 2
            encoded = preview.add_stream("libx264", rate=rate)
            encoded.width, encoded.height = preview_size
            encoded.pix_fmt = "yuv420p"
            encoded.time_base = PREVIEW_TIME_BASE
            encoded.codec_context.time_base = PREVIEW_TIME_BASE
            encoded.codec_context.thread_count = 2
            encoded.codec_context.max_b_frames = 0
            encoded.options = {"preset": "veryfast", "tune": "zerolatency", "crf": "22"}

            def mux(packets):
                for packet in packets:
                    normalized_pts = round(packet.pts * packet.time_base / PREVIEW_TIME_BASE)
                    packet.duration = max(1, round(duration_by_pts[normalized_pts] / packet.time_base))
                    preview.mux(packet)

            for index, frame in enumerate(container.decode(stream)):
                if time.monotonic() - started > 90:
                    raise ValueError("Timeline preparation took too long; upload a shorter clip")
                if index >= len(timestamps) or frame.time is None or abs(float(frame.time) - origin - timestamps[index]) > 1e-6:
                    raise ValueError("Video did not decode consistently")
                validate_dimensions(frame.width, frame.height)
                if dimensions != (frame.width, frame.height):
                    raise ValueError("Video dimensions changed between decoding passes")
                if index in wanted:
                    image = frame.to_image().convert("RGB")
                    factor = MODEL_IMAGE_SHORT_SIDE / min(image.size)
                    image = image.resize((round(image.width * factor), round(image.height * factor)), Image.Resampling.BICUBIC)
                    path = folder / f"timeline_{index:06d}.png"
                    image.save(path, "PNG", compress_level=1)
                    created.append(path)
                    frames.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                   "camera": MAIN_CAMERA, "role": "main", "episode_timestamp": timestamps[index],
                                   "frame_index": index})
                output_frame = frame.reformat(width=preview_size[0], height=preview_size[1], format="yuv420p")
                output_frame.pts, output_frame.time_base = pts_values[index], PREVIEW_TIME_BASE
                mux(encoded.encode(output_frame))
                decoded_count += 1
            mux(encoded.encode())
        if decoded_count != len(timestamps) or len(frames) != len(wanted):
            raise ValueError("Video did not decode consistently")
        temporary.replace(preview_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return {"frames": frames, "points": points, "video": preview_path.name,
            "duration_seconds": timestamps[-1] + last_duration, "video_frame_count": len(timestamps),
            "timestamp_origin_seconds": origin, "cached_image_short_side": MODEL_IMAGE_SHORT_SIDE,
            "preview_dimensions": list(preview_size), "preview_sha256": hashlib.sha256(preview_path.read_bytes()).hexdigest()}
