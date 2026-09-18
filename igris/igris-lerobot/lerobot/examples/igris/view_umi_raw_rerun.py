"""Plot every original UMI pose component against time alongside the original videos."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import rerun as rr
import rerun.blueprint as rrb


def hashes(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and ".cache" not in path.relative_to(root).parts:
            with path.open("rb") as stream:
                result[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def build(args):
    root, output = args.root.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Output must be outside the source dataset")
    output.mkdir(parents=True, exist_ok=False)
    before = hashes(root)
    info = json.loads((root / "meta/info.json").read_text())
    rows = ds.dataset(root / "data", format="parquet").to_table().to_pandas()
    rows = rows[rows.episode_index == args.episode].sort_values("frame_index")
    meta = ds.dataset(root / "meta/episodes", format="parquet").to_table().to_pandas()
    meta = meta[meta.episode_index == args.episode].iloc[0]
    count = len(rows)
    assert count == int(meta.length) and count > 0
    np.testing.assert_array_equal(rows.frame_index, np.arange(count))
    state = np.stack(rows["observation.state"])
    names = info["features"]["observation.state"]["names"]
    poses = {
        side: state[:, [names.index(f"{side}_ee.{axis}") for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")]]
        for side in ("left", "right")
    }
    for pose in poses.values():
        assert np.isfinite(pose).all()
        np.testing.assert_allclose(np.linalg.norm(pose[:, 3:], axis=1), 1, atol=1e-5)
    times = rows.timestamp.to_numpy(dtype=float)
    assert np.all(np.diff(times) > 0)
    indexes = [
        rr.TimeColumn("frame_index", sequence=rows.frame_index),
        rr.TimeColumn("timestamp", duration=times),
    ]
    rr.init("UMI_test_v1_20260910_173715 | original pose time series", strict=True)
    recording = output / "umi_original.rrd"
    rr.save(recording)
    axes = ("x", "y", "z", "qx", "qy", "qz", "qw")
    colors = ([245, 85, 85], [80, 215, 115], [95, 155, 255], [240, 205, 75])
    for side, pose in poses.items():
        for j, axis in enumerate(axes):
            group = "position" if j < 3 else "quaternion"
            path = f"observation/pose_components/{side}/{group}/{axis}"
            rr.log(
                path,
                rr.SeriesLines(names=axis, colors=colors[j if j < 3 else j - 3], widths=1.5),
                static=True,
            )
            rr.send_columns(path, indexes=indexes, columns=rr.Scalars.columns(scalars=pose[:, j]))
            np.testing.assert_array_equal(pose[:, j], state[:, names.index(f"{side}_ee.{axis}")])

    video_counts = {}
    for key, feature in info["features"].items():
        if feature["dtype"] != "video":
            continue
        path = root / info["video_path"].format(
            video_key=key,
            chunk_index=int(meta[f"videos/{key}/chunk_index"]),
            file_index=int(meta[f"videos/{key}/file_index"]),
        )
        asset = rr.AssetVideo(path=path)
        pts = asset.read_frame_timestamps_nanos()
        start, end = (float(meta[f"videos/{key}/{boundary}_timestamp"]) for boundary in ("from", "to"))
        pts = pts[(pts >= round(start * 1e9)) & (pts < round(end * 1e9))]
        assert len(pts) == count
        np.testing.assert_allclose(pts * 1e-9 - start, times, atol=1e-5)
        entity = key.replace(".", "/")
        rr.log(entity, asset, static=True)
        rr.send_columns(entity, indexes=indexes, columns=rr.VideoFrameReference.columns_nanos(pts))
        video_counts[key] = len(pts)
    for key in rows:
        if key.startswith("observation.") or key == "action":
            values = np.stack(rows[key])
            rr.send_columns(
                key.replace(".", "/"),
                indexes=indexes,
                columns=rr.Scalars.columns(scalars=values.ravel()).partition(
                    np.full(count, values.shape[1] if values.ndim > 1 else 1)
                ),
            )
    for i in range(count):
        rr.set_time("frame_index", sequence=i)
        rr.set_time("timestamp", duration=times[i])
        text = [
            f"Original dataset | frame {i}/{count - 1} | {times[i]:.3f} s",
            "Original OpenVR coordinates | xyz metres, quaternion xyzw | horizontal axis: dataset time (seconds)",
        ]
        for side, pose in poses.items():
            text.append(
                f"{side.upper():5s} xyz {np.array2string(pose[i, :3], precision=4)}  xyzw {np.array2string(pose[i, 3:], precision=4)}"
            )
        rr.log("observation/readout", rr.TextDocument("\n".join(text)))

    def video(name):
        return rrb.Spatial2DView(origin=f"observation/images/{name}", name=name)

    def plot(side, group):
        unit = "x, y, z [m]" if group == "position" else "qx, qy, qz, qw"
        return rrb.TimeSeriesView(
            origin=f"observation/pose_components/{side}/{group}",
            name=f"{side.upper()} | {unit} vs t [s]",
            axis_x=rrb.TimeAxis(
                link="Independent",
                view_range=rr.datatypes.TimeRange(
                    rrb.TimeRangeBoundary.absolute(seconds=float(times[0]) - 1),
                    rrb.TimeRangeBoundary.absolute(seconds=float(times[-1]) + 1),
                ),
            ),
            time_ranges=[
                rrb.VisibleTimeRange(
                    "timestamp", start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()
                )
            ],
        )

    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Horizontal(plot("left", "position"), plot("right", "position")),
                rrb.Horizontal(plot("left", "quaternion"), plot("right", "quaternion")),
                rrb.TextDocumentView(origin="observation/readout", name="Original pose values"),
                row_shares=[0.43, 0.43, 0.14],
            ),
            rrb.Vertical(
                video("head_cam"),
                rrb.Horizontal(video("left_cam"), video("right_cam")),
                rrb.Horizontal(video("tactile_left_heatmap"), video("tactile_right_heatmap")),
                row_shares=[0.44, 0.36, 0.20],
            ),
            column_shares=[0.60, 0.40],
        ),
        rrb.TimePanel(state="Collapsed", timeline="timestamp", play_state="Playing", loop_mode="All"),
        rrb.BlueprintPanel(state="Collapsed"),
        rrb.SelectionPanel(state="Collapsed"),
    )
    rr.send_blueprint(blueprint, make_active=True)
    rr.disconnect()
    assert before == hashes(root), "Source dataset changed"
    report = dict(
        source=str(root),
        frames=count,
        video_frames=video_counts,
        source_sha256=before,
        source_unchanged=True,
        coordinate_transform=False,
        position_scale=1,
        robot_visualization=False,
        ik=False,
        pose_plot_components=list(axes),
        pose_plot_series_count=14,
        plot_time_axis="timestamp (seconds)",
        recording=str(recording),
    )
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if args.view:
        executable = shutil.which("rerun")
        environment = os.environ.copy()
        environment["PATH"] = str(args.ffmpeg.resolve().parent) + os.pathsep + environment["PATH"]
        with (output / "viewer.log").open("w") as log:
            process = subprocess.Popen(
                [executable, "--new", "--window-size", "1920x1200", str(recording)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
        (output / "viewer.pid").write_text(str(process.pid) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--ffmpeg", type=Path, default=Path("/usr/bin/ffmpeg"))
    build(parser.parse_args())
