"""Create verified browser previews from an existing RoboJev evaluation manifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CAMERA = "observation.images.head_cam"
DEFAULT_RUN = "box-pickup-20261028-seed20261028"
ENCODING = {"codec": "h264", "pixel_format": "yuv420p", "width": 960,
            "height": 540, "crf": 22, "preset": "medium", "faststart": True}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr[-4000:]}")
    return result.stdout


def probe(path: Path, count_frames: bool = False) -> dict:
    command = ["ffprobe", "-v", "error"]
    if count_frames:
        command.append("-count_frames")
    command.extend(["-show_streams", "-of", "json", str(path)])
    streams = json.loads(run(command))["streams"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        raise ValueError(f"Expected one video stream and no other streams: {path}")
    return streams[0]


def has_faststart(path: Path) -> bool:
    """Check the MP4 top-level boxes rather than relying on encoder options."""
    with path.open("rb") as source:
        size = path.stat().st_size
        while source.tell() < size:
            header = source.read(8)
            if len(header) != 8:
                return False
            length, kind = struct.unpack(">I4s", header)
            header_size = 8
            if length == 1:
                extended = source.read(8)
                if len(extended) != 8:
                    return False
                length = struct.unpack(">Q", extended)[0]
                header_size = 16
            if kind == b"moov":
                return True
            if kind == b"mdat" or length < header_size:
                return False
            source.seek(length - header_size, 1)
    return False


def validate_clip(path: Path, length: int, fps: int) -> dict:
    stream = probe(path, count_frames=True)
    actual = {
        "frame_count": int(stream["nb_read_frames"]),
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "duration_seconds": float(stream["duration"]),
        "width": stream["width"], "height": stream["height"],
        "codec": stream["codec_name"], "pixel_format": stream["pix_fmt"],
        "faststart": has_faststart(path),
    }
    if (actual["frame_count"] != length or actual["fps"] != fps
            or not math.isclose(actual["duration_seconds"], length / fps, abs_tol=1e-5)
            or float(stream["start_time"]) != 0
            or any(actual[key] != ENCODING[key] for key in
                   ("width", "height", "codec", "pixel_format", "faststart"))):
        raise ValueError(f"Clip verification failed for {path}: {actual}")
    return actual


def write_manifest(path: Path, value: dict) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".media-manifest-", suffix=".json", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as target:
            json.dump(value, target, indent=2, allow_nan=False)
            target.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(manifest_path: Path, output_dir: Path) -> dict:
    manifest_path = manifest_path.resolve(strict=True)
    output_dir = output_dir.resolve()
    original_hash = sha256(manifest_path)
    original = json.loads(manifest_path.read_text())
    fps = original["dataset"]["fps"]
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError("Preview preparation requires a positive integer dataset FPS")
    sources = {source["hub_path"]: source for source in original["source_files"]}
    episodes = original["episodes"]
    if len({row["episode_index"] for row in episodes}) != len(episodes):
        raise ValueError("Duplicate episode IDs in evaluation manifest")
    source_hashes = {}
    for row in episodes:
        window = row["video_windows"][CAMERA]
        start, end = window["start_frame"], window["end_frame_exclusive"]
        if (not isinstance(start, int) or not isinstance(end, int) or start < 0
                or end <= start or end - start != row["length"]
                or not math.isclose(window["from_timestamp"], start / fps, abs_tol=1e-5)
                or not math.isclose(window["to_timestamp_exclusive"], end / fps, abs_tol=1e-5)):
            raise ValueError(f"Invalid video boundary for episode {row['episode_index']}")
        source = sources[window["source"]]
        source_path = Path(source["local_path"]).resolve(strict=True)
        if source_path not in source_hashes:
            source_hashes[source_path] = sha256(source_path)
        if source_hashes[source_path] != source["sha256"]:
            raise ValueError(f"Original source hash differs from evaluation manifest: {source_path}")

    for source_path in source_hashes:
        stream = probe(source_path)
        if (Fraction(stream["avg_frame_rate"]) != fps
                or Fraction(stream["r_frame_rate"]) != fps
                or float(stream["start_time"]) != 0
                or (stream["width"], stream["height"]) != (1280, 720)):
            raise ValueError(f"Unexpected original video timing or dimensions: {source_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "media-manifest.json"
    identity = {"schema_version": 1, "evaluation_manifest": str(manifest_path),
                "evaluation_manifest_sha256": original_hash, "camera": CAMERA,
                "encoding": ENCODING, "dataset": original["dataset"]}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if any(metadata.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Existing media belongs to another input or encoding; choose a new output directory: {output_dir}")
    else:
        metadata = {**identity, "created_at": datetime.now(timezone.utc).isoformat(), "episodes": []}
    saved = {row["episode_index"]: row for row in metadata["episodes"]}
    if len(saved) != len(metadata["episodes"]) or not set(saved).issubset({row["episode_index"] for row in episodes}):
        raise ValueError("Existing media manifest contains unexpected or duplicate episodes")

    for row in episodes:
        episode_index = row["episode_index"]
        window = row["video_windows"][CAMERA]
        source = sources[window["source"]]
        source_path = Path(source["local_path"]).resolve(strict=True)
        target = output_dir / f"episode_{episode_index:03d}.mp4"
        provenance = {"hub_path": source["hub_path"], "local_path": str(source_path),
                      "sha256": source["sha256"], "start_frame": window["start_frame"],
                      "end_frame_exclusive": window["end_frame_exclusive"]}
        if target.exists():
            entry = saved.get(episode_index)
            if (entry is None or entry.get("file") != target.name
                    or entry.get("source") != provenance
                    or entry.get("sha256") != sha256(target)):
                raise ValueError(f"Refusing to overwrite existing unverified output: {target}")
            verified = validate_clip(target, row["length"], fps)
            if any(entry.get(key) != value for key, value in verified.items()):
                raise ValueError(f"Existing clip metadata differs from actual video: {target}")
            print(f"verified {target.name}: {row['length']} frames", flush=True)
            continue
        if episode_index in saved:
            raise ValueError(f"Recorded preview is missing; preserve this run and choose a new output directory: {target}")
        descriptor, name = tempfile.mkstemp(prefix=f".episode_{episode_index:03d}-", suffix=".mp4", dir=output_dir)
        os.close(descriptor)
        temporary = Path(name)
        try:
            # Whole-second seeking is an exact frame boundary for integer FPS.
            # trim then selects frames by their decoded index, including the final frame.
            seek_seconds, offset = divmod(window["start_frame"], fps)
            filters = (f"trim=start_frame={offset}:end_frame={offset + row['length']},"
                       "setpts=PTS-STARTPTS,scale=960:540:flags=lanczos,setsar=1")
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                 "-hwaccel", "none", "-threads", "2", "-ss", str(seek_seconds),
                 "-i", str(source_path), "-map", "0:v:0", "-an", "-sn", "-dn",
                 "-filter_threads", "1", "-vf", filters, "-frames:v", str(row["length"]),
                 "-fps_mode", "passthrough", "-c:v", "libx264", "-threads", "2",
                 "-preset", ENCODING["preset"], "-crf", str(ENCODING["crf"]),
                 "-pix_fmt", ENCODING["pixel_format"], "-movflags", "+faststart", str(temporary)])
            verified = validate_clip(temporary, row["length"], fps)
            entry = {"episode_index": episode_index, "file": target.name, "source": provenance,
                     "sha256": sha256(temporary), "bytes": temporary.stat().st_size, **verified}
            os.link(temporary, target)
            metadata["episodes"].append(entry)
            write_manifest(metadata_path, metadata)
            print(f"created {target.name}: {row['length']} frames, {entry['bytes']} bytes", flush=True)
        finally:
            temporary.unlink(missing_ok=True)

    if sha256(manifest_path) != original_hash or any(sha256(path) != digest for path, digest in source_hashes.items()):
        raise ValueError("An original input changed during preview preparation")
    return metadata


def main() -> None:
    runtime = Path(os.environ.get("ROBOJEV_RUNTIME_DIR", PROJECT_ROOT / ".local/robojev"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=runtime / "runs" / DEFAULT_RUN / "manifest.json")
    parser.add_argument("--output-dir", type=Path, default=runtime / "web/evaluation-media")
    args = parser.parse_args()
    result = prepare(args.manifest, args.output_dir)
    print(f"Verified {len(result['episodes'])} browser clips in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
