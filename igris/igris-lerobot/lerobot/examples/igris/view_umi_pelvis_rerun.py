"""View both UMI observation poses, a pelvis-root IGRIS-C URDF, and original videos.

Run with uv run --no-sync --with yourdfpy python examples/igris/view_umi_pelvis_rerun.py --help.
The reference-pose JSON maps URDF joint names to radians. Only visualization outputs are written.
"""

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
import yourdfpy
from make_umi_relative import matrix_poses, pose_matrices

SCENE = "observation/pelvis"
SIDES = ("left", "right")
COLORS = ([35, 205, 240], [245, 90, 170])


def pelvis_basis(raw):
    """OpenVR +Y becomes pelvis +Z; initial right-to-left hand span becomes +Y."""
    up = np.array([0.0, 1.0, 0.0])
    left = raw["left"][0, :3] - raw["right"][0, :3]
    left = left - up * np.dot(up, left)
    if np.linalg.norm(left) < 0.05:
        raise ValueError("Initial horizontal hand span must exceed 5 cm")
    left /= np.linalg.norm(left)
    return np.stack([np.cross(left, up), left, up])


def align_to_pelvis(raw, anchor, basis):
    """Use one gravity-preserving world basis and per-hand first-pose offsets."""
    source = pose_matrices(raw)
    target = np.tile(np.eye(4), (len(raw), 1, 1))
    target[:, :3, 3] = anchor[:3, 3] + (raw[:, :3] - raw[0, :3]) @ basis.T
    mount = source[0, :3, :3].T @ basis.T @ anchor[:3, :3]
    target[:, :3, :3] = basis @ source[:, :3, :3] @ mount
    target = matrix_poses(target)
    np.testing.assert_allclose(pose_matrices(target[:1])[0], anchor, atol=1e-6)
    return target


def source_hashes(root):
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and ".cache" not in path.relative_to(root).parts:
            with path.open("rb") as stream:
                hashes[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def axes(path, length, labels=None):
    rr.log(
        path,
        rr.Arrows3D(
            origins=np.zeros((3, 3)),
            vectors=np.eye(3) * length,
            colors=[[245, 65, 65], [60, 205, 90], [70, 130, 255]],
            radii=0.0025,
            labels=labels,
            show_labels=labels is not None,
        ),
        static=True,
    )


def log_robot(urdf, motion, indexes, configuration):
    pelvis_from_base = np.linalg.inv(urdf.get_transform("pelvis"))
    paths = {}
    for node in urdf.scene.graph.nodes_geometry:
        transform, geometry = urdf.scene.graph[node]
        mesh = urdf.scene.geometry[geometry]
        transform = pelvis_from_base @ transform
        link = urdf.scene.graph.transforms.parents[node]
        path = f"{SCENE}/IGRIS_C/{link}/{node}"
        paths[node] = path
        if motion is None:
            rr.log(path, rr.Transform3D(translation=transform[:3, 3], mat3x3=transform[:3, :3]), static=True)
        rr.log(
            path,
            rr.Mesh3D(
                vertex_positions=mesh.vertices,
                triangle_indices=mesh.faces,
                vertex_normals=mesh.vertex_normals,
                albedo_factor=[165, 179, 195, 255],
            ),
            static=True,
        )
    if motion is not None:
        moving = {node: np.empty((len(motion["q_sdk"]), 4, 4)) for node in paths}
        for i, q in enumerate(motion["q_sdk"]):
            urdf.update_cfg({**configuration, **dict(zip(motion["joint_names"], q, strict=True))})
            for node in paths:
                moving[node][i] = pelvis_from_base @ urdf.scene.graph[node][0]
            actual = np.stack([urdf.get_transform(f"end_effector_{side}", "pelvis") for side in SIDES])
            np.testing.assert_allclose(actual, pose_matrices(motion["fk_xyzw"][i]), atol=2e-6)
            if i % 500 == 0:
                print(f"URDF animation {i}/{len(motion['q_sdk'])}", flush=True)
        for node, transforms in moving.items():
            rr.send_columns(
                paths[node],
                indexes=indexes,
                columns=rr.Transform3D.columns(
                    translation=transforms[:, :3, 3], mat3x3=transforms[:, :3, :3]
                ),
            )
    return len(urdf.scene.graph.nodes_geometry)


def build(args):
    root, output = args.root.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Visualization output must be outside the source dataset")
    output.mkdir(parents=True, exist_ok=False)
    before = source_hashes(root)
    info = json.loads((root / "meta/info.json").read_text())
    rows = ds.dataset(root / "data", format="parquet").to_table().to_pandas()
    rows = rows[rows.episode_index == args.episode].sort_values("frame_index")
    if rows.empty:
        raise ValueError(f"No frames for episode {args.episode}")
    meta = ds.dataset(root / "meta/episodes", format="parquet").to_table().to_pandas()
    meta = meta[meta.episode_index == args.episode].iloc[0]
    count = len(rows)
    assert count == int(meta.length)
    np.testing.assert_array_equal(rows.frame_index, np.arange(count))
    names = info["features"]["observation.state"]["names"]
    state = np.stack(rows["observation.state"])
    raw = {
        side: state[:, [names.index(f"{side}_ee.{axis}") for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")]]
        for side in SIDES
    }
    timestamps = rows.timestamp.to_numpy(dtype=float)
    host = np.stack(rows["observation.sensor_bundle_time_s"]).ravel().astype(float)
    host -= host[0]
    assert np.isfinite(state).all() and np.all(np.diff(timestamps) > 0) and np.all(np.diff(host) > 0)
    indexes = [
        rr.TimeColumn("frame_index", sequence=rows.frame_index),
        rr.TimeColumn("timestamp", duration=timestamps),
        rr.TimeColumn("host_elapsed", duration=host),
    ]

    urdf_path = args.urdf.resolve()
    urdf = yourdfpy.URDF.load(
        urdf_path,
        load_collision_meshes=False,
        filename_handler=lambda fname: str(
            urdf_path.parent.parent / fname.removeprefix("package://igris_c_description/")
        ),
    )
    configuration = json.loads(args.reference_pose.read_text())
    if set(configuration) - set(urdf.joint_map) or not np.isfinite(list(configuration.values())).all():
        raise ValueError("Reference pose must map known URDF joints to finite radians")
    urdf.update_cfg(configuration)
    anchors = {side: urdf.get_transform(f"end_effector_{side}", "pelvis") for side in SIDES}
    basis = pelvis_basis(raw)
    aligned = {side: align_to_pelvis(raw[side], anchors[side], basis) for side in SIDES}
    motion = None if args.joint_trajectory is None else np.load(args.joint_trajectory, allow_pickle=False)
    position_scale = (
        float(motion["position_scale"]) if motion is not None and "position_scale" in motion else 1.0
    )
    if not np.isfinite(position_scale) or not 0 < position_scale <= 1:
        raise ValueError("Position scale must be in (0,1]")
    for pose in aligned.values():
        pose[:, :3] = pose[0, :3] + position_scale * (pose[:, :3] - pose[0, :3])
    if motion is not None:
        assert motion["q_sdk"].shape == (count, len(motion["joint_names"]))
        assert np.isfinite(motion["q_sdk"]).all()
        np.testing.assert_array_equal(motion["frame_index"], rows.frame_index)
        np.testing.assert_allclose(motion["host_elapsed"], host, atol=1e-6)
        np.testing.assert_allclose(
            motion["targets_xyzw"], np.stack([aligned[s] for s in SIDES], axis=1), atol=1e-6
        )
    videos = {}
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
        start = float(meta[f"videos/{key}/from_timestamp"])
        end = float(meta[f"videos/{key}/to_timestamp"])
        selected = pts[(pts >= round(start * 1e9)) & (pts < round(end * 1e9))]
        assert len(selected) == count, (key, len(selected), count)
        np.testing.assert_allclose(selected * 1e-9 - start, timestamps, atol=1e-5)
        videos[key.removeprefix("observation.images.")] = (asset, selected)

    def image_view(name):
        return rrb.Spatial2DView(origin=f"observation/images/{name}", name=name)

    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(
                    origin=SCENE,
                    name="Observation | LEFT + RIGHT 6D pose | IGRIS-C pelvis",
                    background=[24, 30, 40],
                    line_grid=rrb.LineGrid3D(spacing=0.2),
                    eye_controls=rrb.EyeControls3D(
                        kind="Orbital",
                        position=[1.1, -1.25, 0.55],
                        look_target=[0.15, 0, -0.04],
                        eye_up=[0, 0, 1],
                    ),
                ),
                rrb.TextDocumentView(origin="observation/pose_readout", name="Pelvis pose / assumptions"),
                row_shares=[0.78, 0.22],
            ),
            rrb.Vertical(
                image_view("head_cam"),
                rrb.Horizontal(image_view("left_cam"), image_view("right_cam")),
                rrb.Horizontal(image_view("tactile_left_heatmap"), image_view("tactile_right_heatmap")),
                row_shares=[0.44, 0.36, 0.20],
            ),
            column_shares=[0.65, 0.35],
        ),
        rrb.TimePanel(
            state="Collapsed",
            timeline="frame_index",
            fps=info["fps"],
            play_state="Playing" if motion is not None else "Paused",
            loop_mode="All",
        ),
        rrb.BlueprintPanel(state="Collapsed"),
        rrb.SelectionPanel(state="Collapsed"),
    )
    mode = f"waist yaw + arm IK | scale {position_scale:.2f}" if motion is not None else "reference URDF"
    rr.init(f"UMI | pelvis-aligned bilateral observation | {mode} | episode {args.episode}", strict=True)
    recording = output / "umi_pelvis.rrd"
    rr.save(recording, default_blueprint=blueprint)
    rr.send_blueprint(blueprint, make_active=True)
    rr.log(SCENE, rr.ViewCoordinates.FLU, static=True)
    mesh_count = log_robot(urdf, motion, indexes, configuration)
    axes(f"{SCENE}/pelvis_axes", 0.25, ["X forward", "Y left", "Z up"])
    rr.log(
        f"{SCENE}/pelvis_origin",
        rr.Points3D([[0, 0, 0]], radii=0.015, labels=["pelvis (0,0,0)"]),
        static=True,
    )
    for side, color in zip(SIDES, COLORS, strict=True):
        pose = aligned[side]
        path = f"{SCENE}/{side}_ee"
        rr.send_columns(
            path,
            indexes=indexes,
            columns=rr.Transform3D.columns(translation=pose[:, :3], quaternion=pose[:, 3:]),
        )
        axes(f"{path}/axes", 0.11)
        rr.log(
            f"{path}/origin",
            rr.Points3D([[0, 0, 0]], radii=0.014, colors=color, labels=[f"{side.upper()} 6D"]),
            static=True,
        )
        rr.log(
            f"{SCENE}/{side}_trajectory",
            rr.LineStrips3D(pose[:, :3], colors=[*color, 120], radii=0.0015),
            static=True,
        )
        for axis, values in zip(("x", "y", "z", "qx", "qy", "qz", "qw"), pose.T, strict=True):
            rr.send_columns(
                f"observation/pelvis_pose/{side}/{axis}",
                indexes=indexes,
                columns=rr.Scalars.columns(scalars=values),
            )
    for name, (asset, pts) in videos.items():
        path = f"observation/images/{name}"
        rr.log(path, asset, static=True)
        rr.send_columns(path, indexes=indexes, columns=rr.VideoFrameReference.columns_nanos(pts))
    if motion is not None:
        for j, side in enumerate(SIDES):
            actual = motion["fk_xyzw"][:, j]
            path = f"{SCENE}/{side}_FK"
            rr.send_columns(
                path,
                indexes=indexes,
                columns=rr.Transform3D.columns(translation=actual[:, :3], quaternion=actual[:, 3:]),
            )
            axes(f"{path}/axes", 0.07)
            rr.log(
                f"{path}/point",
                rr.Points3D([[0, 0, 0]], radii=0.009, colors=[255, 220, 90], labels=[f"{side.upper()} FK"]),
                static=True,
            )
        rr.send_columns(
            "robot/waist_yaw_rad",
            indexes=indexes,
            columns=rr.Scalars.columns(scalars=motion["waist_yaw_rad"]),
        )
        rr.send_columns(
            "robot/q",
            indexes=indexes,
            columns=rr.Scalars.columns(scalars=motion["q_sdk"].ravel()).partition(
                np.full(count, len(motion["joint_names"]))
            ),
        )
    for key in rows.columns:
        if key.startswith("observation.") or key == "action":
            values = np.stack(rows[key])
            columns = rr.Scalars.columns(scalars=values.ravel()).partition(
                np.full(count, values.shape[1] if values.ndim > 1 else 1)
            )
            rr.send_columns(key.replace(".", "/"), indexes=indexes, columns=columns)
    for i in range(count):
        rr.set_time("frame_index", sequence=i)
        rr.set_time("timestamp", duration=timestamps[i])
        rr.set_time("host_elapsed", duration=host[i])
        lines = [
            f"Frame {i} / {count - 1} | dataset {timestamps[i]:.3f} s | host {host[i]:.3f} s",
            "Pelvis FLU | xyz metres; quaternion xyzw | axes: X red, Y green, Z blue",
        ]
        for side in SIDES:
            pose = aligned[side][i]
            lines.append(
                f"{side.upper():5s} xyz {np.array2string(pose[:3], precision=4)}  xyzw {np.array2string(pose[3:], precision=4)}"
            )
        if motion is not None:
            pos = motion["position_error_m"][i] * 1000
            rot = np.rad2deg(motion["orientation_error_rad"][i])
            lines.append(
                f"Waist yaw {np.rad2deg(motion['waist_yaw_rad'][i]):+.1f} deg | FK error L/R: {pos[0]:.1f}/{pos[1]:.1f} mm, {rot[0]:.1f}/{rot[1]:.1f} deg"
            )
            lines.append("IK: " + ("PASS" if motion["success"][i] else str(motion["reasons"][i])))
            for j, side in enumerate(SIDES):
                rr.log(
                    f"{SCENE}/{side}_error",
                    rr.LineStrips3D(
                        [motion["fk_xyzw"][i, j, :3], aligned[side][i, :3]],
                        colors=[255, 175, 45],
                        radii=0.002,
                    ),
                )
        lines += [
            f"Position scale {position_scale:.2f}; OpenVR +Y -> pelvis +Z; first hand poses aligned to URDF end_effectors.",
            "URDF = offline IK candidates, estimated waist yaw. Space: play/pause. Drag timeline: seek."
            if motion is not None
            else "URDF = static reference pose; body motion unobserved. Space: play/pause. Drag timeline: seek.",
        ]
        rr.log("observation/pose_readout", rr.TextDocument("\n".join(lines)))
    rr.disconnect()
    after = source_hashes(root)
    assert before == after, "Source dataset changed while building visualization"
    np.savez_compressed(
        output / "pelvis_poses.npz",
        left=aligned["left"],
        right=aligned["right"],
        raw_left=raw["left"],
        raw_right=raw["right"],
        timestamp=timestamps,
        host_elapsed=host,
        frame_index=rows.frame_index,
        frame="pelvis",
        pose_order="xyz_xyzw",
        position_scale=position_scale,
    )
    report = {
        "source": str(root),
        "source_sha256": before,
        "source_unchanged": True,
        "frames": count,
        "episode": args.episode,
        "urdf": str(urdf_path),
        "urdf_sha256": hashlib.sha256(urdf_path.read_bytes()).hexdigest(),
        "visual_meshes": mesh_count,
        "reference_q": configuration,
        "anchors_pelvis": {side: matrix_poses(anchors[side][None])[0].tolist() for side in SIDES},
        "formula": "p(t)=p0+C*(raw_p(t)-raw_p0); R(t)=C*raw_R(t)*raw_R0.T*C.T*R0",
        "world_to_pelvis_rotation": basis.tolist(),
        "tracker_mount": "constant per-hand rotation fitted to first FK pose; zero lever-arm offset",
        "position_scale": position_scale,
        "position_scale_formula": "p_scaled(t) = p(0) + scale * (p(t) - p(0)); orientations unchanged",
        "interpolation": False,
        "robot_pose": mode,
        "joint_trajectory": str(args.joint_trajectory) if motion is not None else None,
        "ik_success_count": int(np.count_nonzero(motion["success"])) if motion is not None else None,
        "video_frames": {name: len(pts) for name, (_, pts) in videos.items()},
        "hardware_commands_sent": 0,
    }
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"recording": str(recording), "frames": count, "meshes": mesh_count, "videos": len(videos)}
        )
    )
    if args.view:
        environment = os.environ.copy()
        if args.ffmpeg:
            environment["PATH"] = f"{args.ffmpeg.resolve().parent}{os.pathsep}{environment['PATH']}"
        with (output / "viewer.log").open("w") as log:
            process = subprocess.Popen(
                [shutil.which("rerun"), "--new", "--window-size", "1920x1200", str(recording)],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=environment,
            )
        (output / "viewer.pid").write_text(str(process.pid) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--reference-pose", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the dataset")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--ffmpeg", type=Path, help="FFmpeg >= 5.1 binary for the native viewer")
    parser.add_argument(
        "--joint-trajectory", type=Path, help="Offline q_trajectory.npz with one candidate per original frame"
    )
    build(parser.parse_args())
