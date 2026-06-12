#!/usr/bin/env python3
import argparse
import copy
from pathlib import Path

import cv2
import numpy as np

from trajectory_table_common import (
    average_transforms,
    camera_matrix_from_intrinsics,
    detect_marker,
    dictionary_from_name,
    draw_axes,
    draw_polyline,
    estimate_cv_camera_marker,
    invert_transform,
    load_json,
    project_world_point,
    put_label,
    require_aruco,
    transform_from_list_pose,
    transform_from_pose,
    transform_to_dict,
    unity_camera_marker_from_cv,
    write_json,
)

TARGET_CONTROLLER = "right_controller"
CONTROLLER_CALIBRATION_PATH = None
LEFT_CONTROLLER_CALIBRATION_PATH = None
RIGHT_CONTROLLER_CALIBRATION_PATH = None
DICTIONARY = "DICT_6X6_100"
TABLE_MARKER_ID = 1
TABLE_MARKER_SIZE_METERS = 0.08
AXIS_LENGTH_METERS = TABLE_MARKER_SIZE_METERS * 0.5
TRAJECTORY_AXIS_LENGTH_METERS = 0.025
OUTPUT_DIR_NAME = "table_trajectory_reprojection"
OUTPUT_TRAJECTORY_JSON = "trajectory_in_table_marker.json"
OUTPUT_CALIBRATED_TRAJECTORY_JSON = "calibrated_trajectory_in_table_marker.json"
RECORDING_CALIBRATED_TRAJECTORY_JSON = "calibrated_trajectory_in_table_marker.json"
CONTROLLER_COLORS = {
    "left_controller": (255, 0, 255),
    "right_controller": (0, 255, 255),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Project an ArucoTrajectoryCapture controller trajectory onto table-marker reference images.")
    parser.add_argument("session_dir", type=Path, help="ArucoTrajectoryCaptures session folder containing session.json.")
    parser.add_argument("calibration_json", nargs="?", type=Path, help="Optional legacy calibration path for TARGET_CONTROLLER.")
    parser.add_argument("--left-calibration", type=Path, help="Optional controller_marker_calibration_left_controller.json path.")
    parser.add_argument("--right-calibration", type=Path, help="Optional controller_marker_calibration_right_controller.json path.")
    return parser.parse_args()


def controllers_to_project(session, args):
    explicit_controllers = []
    if args.left_calibration is not None:
        explicit_controllers.append("left_controller")
    if args.right_calibration is not None:
        explicit_controllers.append("right_controller")
    if explicit_controllers:
        return tuple(explicit_controllers)

    if TARGET_CONTROLLER == "both_controllers":
        return ("left_controller", "right_controller")
    if session.get("target_controller") == "both_controllers" and args.calibration_json is None:
        return ("left_controller", "right_controller")
    if TARGET_CONTROLLER in ("left_controller", "right_controller"):
        return (TARGET_CONTROLLER,)
    target = session.get("target_controller")
    if target == "both_controllers":
        return ("left_controller", "right_controller")
    if target in ("left_controller", "right_controller"):
        return (target,)
    raise ValueError('TARGET_CONTROLLER must be "left_controller", "right_controller", or "both_controllers".')


def resolve_calibration_path(session_dir, controller, args):
    explicit_path = args.left_calibration if controller == "left_controller" else args.right_calibration
    if explicit_path is not None:
        return explicit_path

    configured_path = LEFT_CONTROLLER_CALIBRATION_PATH if controller == "left_controller" else RIGHT_CONTROLLER_CALIBRATION_PATH
    if configured_path is not None:
        return Path(configured_path)

    if args.calibration_json is not None and TARGET_CONTROLLER == controller:
        return args.calibration_json

    if CONTROLLER_CALIBRATION_PATH is not None:
        return Path(CONTROLLER_CALIBRATION_PATH)

    return None


def load_controller_marker_transform(calibration_path):
    if calibration_path is None:
        return np.eye(4, dtype=np.float64), None, "controller"

    calibration = load_json(calibration_path)
    summary = calibration.get("summary")
    if not summary:
        raise ValueError(f"Controller calibration JSON does not contain a summary field: {calibration_path}")

    return transform_from_list_pose(summary["mean_controller_marker"]), str(calibration_path), "controller_marker"


def detect_reference_tables(session_dir, session):
    detector = cv2.aruco.ArucoDetector(dictionary_from_name(DICTIONARY), cv2.aruco.DetectorParameters())
    detections = []
    for reference in session.get("references", []):
        image = cv2.imread(str(session_dir / reference["image_png"]), cv2.IMREAD_COLOR)
        if image is None:
            print(f"{reference['image_png']}: could not read image")
            continue

        camera_matrix = camera_matrix_from_intrinsics(reference["intrinsics"])
        corners_px = detect_marker(image, detector, TABLE_MARKER_ID)
        if corners_px is None:
            print(f"{reference['image_png']}: table marker not found")
            continue

        t_cv_camera_table = estimate_cv_camera_marker(corners_px, camera_matrix, TABLE_MARKER_SIZE_METERS)
        if t_cv_camera_table is None:
            print(f"{reference['image_png']}: solvePnP failed")
            continue

        t_camera_table = unity_camera_marker_from_cv(t_cv_camera_table)
        t_world_camera = transform_from_pose(reference["world_camera"])
        t_world_table = t_world_camera @ t_camera_table
        detections.append(
            {
                "reference": reference,
                "corners_px": corners_px,
                "t_cv_camera_table": t_cv_camera_table,
                "t_world_camera": t_world_camera,
                "t_world_table": t_world_table,
                "camera_matrix": camera_matrix,
            }
        )
        print(f"{reference['image_png']}: table marker found")
    return detections


def build_trajectory(session, controller, t_controller_marker, t_world_table):
    t_table_world = invert_transform(t_world_table)
    rows = []
    world_marker_points = []
    world_marker_transforms = []
    for sample in session.get("trajectory", []):
        target = sample.get(controller)
        if target is None and session.get("target_controller") == controller:
            target = sample.get("target_controller", {})
        if target is None:
            continue
        if not target.get("valid", False):
            continue

        t_world_controller = transform_from_pose(target)
        t_world_marker = t_world_controller @ t_controller_marker
        t_table_marker = t_table_world @ t_world_marker
        rows.append(
            {
                "sample_index": sample["sample_index"],
                "unity_time": sample["unity_time"],
                "realtime_since_startup": sample["realtime_since_startup"],
                "controller": controller,
                "world_controller": transform_to_dict(t_world_controller),
                "world_controller_marker": transform_to_dict(t_world_marker),
                "table_controller_marker": transform_to_dict(t_table_marker),
            }
        )
        world_marker_points.append(t_world_marker[:3, 3])
        world_marker_transforms.append(t_world_marker)
    return rows, world_marker_points, world_marker_transforms


def relative_to_session(session_dir, path):
    try:
        return str(path.relative_to(session_dir))
    except ValueError:
        return str(path)


def vector3_to_object(values):
    return {
        "x": float(values[0]),
        "y": float(values[1]),
        "z": float(values[2]),
    }


def quaternion_to_object(values):
    return {
        "x": float(values[0]),
        "y": float(values[1]),
        "z": float(values[2]),
        "w": float(values[3]),
    }


def pose_metadata_from_transform(sample, transform, controller, projection_source, calibration_path):
    pose = transform_to_dict(transform)
    return {
        "valid": True,
        "unity_time": sample.get("unity_time", 0.0),
        "realtime_since_startup": sample.get("realtime_since_startup", 0.0),
        "recording_time_since_start": sample.get("recording_time_since_start", 0.0),
        "sample_utc": sample.get("saved_utc", sample.get("sample_utc", "")),
        "position": vector3_to_object(pose["position"]),
        "rotation_xyzw": quaternion_to_object(pose["rotation_xyzw"]),
        "coordinate_frame": "table_marker",
        "pose_meaning": "controller_marker" if projection_source == "controller_marker" else "controller",
        "source_controller": controller,
        "projection_source": projection_source,
        "controller_calibration_path": calibration_path or "",
    }


def invalid_pose_metadata(sample, controller, reason):
    return {
        "valid": False,
        "unity_time": sample.get("unity_time", 0.0),
        "realtime_since_startup": sample.get("realtime_since_startup", 0.0),
        "recording_time_since_start": sample.get("recording_time_since_start", 0.0),
        "sample_utc": sample.get("saved_utc", sample.get("sample_utc", "")),
        "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rotation_xyzw": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 0.0},
        "coordinate_frame": "table_marker",
        "pose_meaning": "controller_marker",
        "source_controller": controller,
        "projection_source": "",
        "controller_calibration_path": "",
        "invalid_reason": reason,
    }


def load_projection_configs(controllers, args):
    configs = {}
    for controller in controllers:
        calibration_path = resolve_calibration_path(args.session_dir, controller, args)
        t_controller_marker, calibration_path_text, projection_source = load_controller_marker_transform(calibration_path)
        configs[controller] = {
            "t_controller_marker": t_controller_marker,
            "controller_calibration_path": calibration_path_text,
            "projection_source": projection_source,
        }
    return configs


def build_tracks_for_session(session, controllers, args, t_world_table):
    tracks = {}
    direct_tracks = {}
    projection_configs = load_projection_configs(controllers, args)
    for controller in controllers:
        direct_rows, direct_points, direct_transforms = build_trajectory(session, controller, np.eye(4, dtype=np.float64), t_world_table)
        direct_tracks[controller] = {
            "projection_source": "controller",
            "controller_calibration_path": None,
            "trajectory": direct_rows,
            "world_points": direct_points,
            "world_transforms": direct_transforms,
        }

        config = projection_configs[controller]
        trajectory_rows, world_marker_points, world_marker_transforms = build_trajectory(
            session,
            controller,
            config["t_controller_marker"],
            t_world_table,
        )
        tracks[controller] = {
            "projection_source": config["projection_source"],
            "controller_calibration_path": config["controller_calibration_path"],
            "trajectory": trajectory_rows,
            "world_points": world_marker_points,
            "world_transforms": world_marker_transforms,
        }
    return direct_tracks, tracks


def serializable_tracks(tracks):
    return {
        controller: {
            "projection_source": track["projection_source"],
            "controller_calibration_path": track["controller_calibration_path"],
            "trajectory": track["trajectory"],
        }
        for controller, track in tracks.items()
    }


def build_calibrated_recording_like_source(recording, session, controllers, args, t_world_table, source_trajectory_json):
    output = copy.deepcopy(recording)
    projection_configs = load_projection_configs(controllers, args)
    t_table_world = invert_transform(t_world_table)
    target_controller = session.get("target_controller", TARGET_CONTROLLER)
    output["source_trajectory_json"] = source_trajectory_json
    output["coordinate_frame"] = "table_marker"
    output["pose_meaning"] = "controller_marker"
    output["target_controller"] = target_controller
    output["projected_controllers"] = list(controllers)
    output["world_table"] = transform_to_dict(t_world_table)
    output["controller_calibrations"] = {
        controller: {
            "projection_source": config["projection_source"],
            "controller_calibration_path": config["controller_calibration_path"],
        }
        for controller, config in projection_configs.items()
    }

    calibrated_samples = []
    for sample in recording.get("trajectory", []):
        calibrated_sample = copy.deepcopy(sample)
        for controller in ("left_controller", "right_controller"):
            if controller not in controllers:
                calibrated_sample[controller] = invalid_pose_metadata(sample, controller, "not_projected")
                continue

            source_pose = sample.get(controller)
            if source_pose is None and session.get("target_controller") == controller:
                source_pose = sample.get("target_controller")
            if source_pose is None or not source_pose.get("valid", False):
                calibrated_sample[controller] = invalid_pose_metadata(sample, controller, "source_pose_invalid")
                continue

            config = projection_configs[controller]
            t_world_controller = transform_from_pose(source_pose)
            t_world_marker = t_world_controller @ config["t_controller_marker"]
            t_table_marker = t_table_world @ t_world_marker
            calibrated_sample[controller] = pose_metadata_from_transform(
                sample,
                t_table_marker,
                controller,
                config["projection_source"],
                config["controller_calibration_path"],
            )

        if target_controller in ("left_controller", "right_controller"):
            calibrated_sample["target_controller"] = copy.deepcopy(calibrated_sample[target_controller])
        else:
            calibrated_sample["target_controller"] = invalid_pose_metadata(sample, "target_controller", "both_controllers")

        calibrated_samples.append(calibrated_sample)

    output["trajectory"] = calibrated_samples
    output["sample_count"] = len(calibrated_samples)
    return output


def write_recording_calibrated_trajectories(session_dir, session, controllers, args, t_world_table):
    written = 0
    for trajectory_path in sorted(session_dir.glob("recording_*/trajectory.json")):
        recording = load_json(trajectory_path)
        output = build_calibrated_recording_like_source(
            recording,
            session,
            controllers,
            args,
            t_world_table,
            relative_to_session(session_dir, trajectory_path),
        )
        output_path = trajectory_path.parent / RECORDING_CALIBRATED_TRAJECTORY_JSON
        write_json(output_path, output)
        written += 1
        print(f"Recording calibrated trajectory JSON: {output_path.resolve()}")
    return written


def draw_world_transform_axes(image, camera_matrix, t_world_camera, t_world_object, axis_length):
    origin_world = t_world_object[:3, 3]
    origin = project_world_point(origin_world, t_world_camera, camera_matrix)
    if origin is None:
        return None

    h, w = image.shape[:2]
    rect = (0, 0, w, h)
    axis_specs = (
        (np.array([axis_length, 0.0, 0.0]), (0, 0, 255)),
        (np.array([0.0, axis_length, 0.0]), (0, 255, 0)),
        (np.array([0.0, 0.0, axis_length]), (255, 0, 0)),
    )
    origin_i = tuple(np.round(origin).astype(int))
    for local_axis, color in axis_specs:
        endpoint_world = origin_world + (t_world_object[:3, :3] @ local_axis)
        endpoint = project_world_point(endpoint_world, t_world_camera, camera_matrix)
        if endpoint is None:
            continue
        endpoint_i = tuple(np.round(endpoint).astype(int))
        ok, p0, p1 = cv2.clipLine(rect, origin_i, endpoint_i)
        if ok:
            cv2.line(image, p0, p1, color, 2, cv2.LINE_AA)
    return origin


def draw_start_end(image, projected, controller, color):
    if not projected:
        return

    short_name = "L" if controller == "left_controller" else "R"
    for label, pixel in (("START", projected[0]), ("END", projected[-1])):
        point = tuple(np.round(pixel).astype(int))
        cv2.circle(image, point, 7, color, -1, cv2.LINE_AA)
        cv2.circle(image, point, 10, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, f"{short_name} {label}", (point[0] + 10, point[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)


def draw_track_panel(session_dir, detection, tracks, title):
    reference = detection["reference"]
    image = cv2.imread(str(session_dir / reference["image_png"]), cv2.IMREAD_COLOR)
    if image is None:
        return None

    camera_matrix = detection["camera_matrix"]
    cv2.aruco.drawDetectedMarkers(
        image,
        [detection["corners_px"].reshape(1, 4, 2).astype(np.float32)],
        np.array([[TABLE_MARKER_ID]], dtype=np.int32),
    )
    draw_axes(image, camera_matrix, detection["t_cv_camera_table"], AXIS_LENGTH_METERS)

    h, w = image.shape[:2]
    total_projected = 0
    labels = []
    for controller, track in tracks.items():
        projected = []
        for transform in track["world_transforms"]:
            pixel = draw_world_transform_axes(image, camera_matrix, detection["t_world_camera"], transform, TRAJECTORY_AXIS_LENGTH_METERS)
            if pixel is None:
                continue
            if -w <= pixel[0] <= 2 * w and -h <= pixel[1] <= 2 * h:
                projected.append(pixel)

        color = CONTROLLER_COLORS.get(controller, (0, 255, 255))
        draw_polyline(image, projected, color, 2)
        for pixel in projected:
            cv2.circle(image, tuple(np.round(pixel).astype(int)), 3, color, -1, cv2.LINE_AA)
        draw_start_end(image, projected, controller, color)
        total_projected += len(projected)
        labels.append(f"{controller}:{len(projected)}")

    put_label(image, f"{title} {Path(reference['image_png']).name} {', '.join(labels)} total={total_projected}")
    return image


def draw_reprojection_pair(session_dir, detection, direct_tracks, calibrated_tracks, output_dir):
    direct = draw_track_panel(session_dir, detection, direct_tracks, "direct")
    calibrated = draw_track_panel(session_dir, detection, calibrated_tracks, "calibrated")
    if direct is None or calibrated is None:
        return False

    separator = np.full((direct.shape[0], 8, 3), 255, dtype=np.uint8)
    pair = np.concatenate([direct, separator, calibrated], axis=1)
    output_path = output_dir / f"{Path(detection['reference']['image_png']).stem}_trajectory_pair.png"
    cv2.imwrite(str(output_path), pair)
    return True


def positive_number(value):
    return isinstance(value, (int, float)) and value > 0


def rate_stats(values):
    values = [value for value in values if positive_number(value)]
    if len(values) < 2:
        return None

    deltas = [b - a for a, b in zip(values, values[1:]) if b > a]
    if not deltas:
        return None

    duration = values[-1] - values[0]
    if duration <= 0:
        return None

    return {
        "count": len(values),
        "duration": duration,
        "rate": (len(values) - 1) / duration,
        "mean_dt": float(np.mean(deltas)),
        "median_dt": float(np.median(deltas)),
        "min_dt": min(deltas),
        "max_dt": max(deltas),
    }


def format_rate_stats(stats):
    if stats is None:
        return "n/a"

    return (
        f"n={stats['count']} duration={stats['duration']:.3f}s rate={stats['rate']:.3f}Hz "
        f"dt_ms mean/median/min/max="
        f"{stats['mean_dt'] * 1000:.1f}/{stats['median_dt'] * 1000:.1f}/"
        f"{stats['min_dt'] * 1000:.1f}/{stats['max_dt'] * 1000:.1f}"
    )


def unique_consecutive(values):
    unique = []
    for value in values:
        if not unique or value != unique[-1]:
            unique.append(value)
    return unique


def print_recording_rate_summary(session_dir):
    recording_paths = sorted(session_dir.glob("recording_*/trajectory.json"))
    if not recording_paths:
        print("Recording rate summary: no recording_*/trajectory.json files found")
        return

    print("Recording rate summary:")
    total_samples = 0
    total_images = 0
    active_controller_intervals = 0
    active_controller_duration = 0.0
    active_image_intervals = 0
    active_image_duration = 0.0

    for trajectory_path in recording_paths:
        recording = load_json(trajectory_path)
        trajectory = recording.get("trajectory", [])
        controller_times = [sample.get("realtime_since_startup") for sample in trajectory]
        image_times = [
            sample.get("saved_camera_image", {}).get("timestamp_seconds_monotonic")
            for sample in trajectory
            if sample.get("saved_camera_image", {}).get("valid", False)
        ]
        image_times = [value for value in image_times if positive_number(value)]
        unique_image_times = unique_consecutive(image_times)
        controller_stats = rate_stats(controller_times)
        image_stats = rate_stats(unique_image_times)
        left_valid = sum(1 for sample in trajectory if sample.get("left_controller", {}).get("valid", False))
        right_valid = sum(1 for sample in trajectory if sample.get("right_controller", {}).get("valid", False))
        image_paths = [
            sample.get("saved_camera_image", {}).get("image_png")
            for sample in trajectory
            if sample.get("saved_camera_image", {}).get("image_png")
        ]

        if controller_stats is not None:
            active_controller_intervals += controller_stats["count"] - 1
            active_controller_duration += controller_stats["duration"]
        if image_stats is not None:
            active_image_intervals += image_stats["count"] - 1
            active_image_duration += image_stats["duration"]

        total_samples += len(trajectory)
        total_images += len(image_paths)
        duplicate_image_timestamps = len(image_times) - len(unique_image_times)
        print(f"  {trajectory_path.parent.name}:")
        print(
            f"    samples={len(trajectory)} image_paths={len(image_paths)} "
            f"left_valid={left_valid} right_valid={right_valid} image_ts_duplicates={duplicate_image_timestamps}"
        )
        print(f"    controller_hz: {format_rate_stats(controller_stats)}")
        print(f"    image_fps:     {format_rate_stats(image_stats)}")

    if active_controller_duration > 0 or active_image_duration > 0:
        print("  active total:")
        if active_controller_duration > 0:
            print(
                f"    controller_hz={active_controller_intervals / active_controller_duration:.3f} "
                f"samples={total_samples}"
            )
        if active_image_duration > 0:
            print(
                f"    image_fps={active_image_intervals / active_image_duration:.3f} "
                f"images={total_images}"
            )


def main():
    args = parse_args()
    require_aruco()

    session = load_json(args.session_dir / "session.json")
    controllers = controllers_to_project(session, args)
    if session.get("target_controller") not in controllers + ("both_controllers",):
        print(f"Warning: session target_controller={session.get('target_controller')} but script TARGET_CONTROLLER={TARGET_CONTROLLER}")

    detections = detect_reference_tables(args.session_dir, session)
    if not detections:
        raise SystemExit("No valid table marker detections. Capture reference images where the table marker is fully visible.")

    t_world_table = average_transforms([detection["t_world_table"] for detection in detections])
    direct_tracks, tracks = build_tracks_for_session(session, controllers, args, t_world_table)
    for controller in controllers:
        calibration_path = resolve_calibration_path(args.session_dir, controller, args)
        if calibration_path is None:
            print(f"{controller}: no calibration JSON; projecting controller trajectory directly")
        else:
            print(f"{controller}: using calibration {calibration_path}")

    output = {
        "session_id": session.get("session_id", args.session_dir.name),
        "target_controller": TARGET_CONTROLLER,
        "projected_controllers": list(controllers),
        "dictionary": DICTIONARY,
        "table_marker_id": TABLE_MARKER_ID,
        "table_marker_size_m": TABLE_MARKER_SIZE_METERS,
        "world_table": transform_to_dict(t_world_table),
        "trajectories": serializable_tracks(tracks),
        "direct_trajectories": serializable_tracks(direct_tracks),
    }
    if len(controllers) == 1:
        controller = controllers[0]
        output["projection_source"] = tracks[controller]["projection_source"]
        output["controller_calibration_path"] = tracks[controller]["controller_calibration_path"]
        output["trajectory"] = tracks[controller]["trajectory"]

    trajectory_path = args.session_dir / OUTPUT_TRAJECTORY_JSON
    write_json(trajectory_path, output)

    output_dir = args.session_dir / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    calibrated_trajectory_path = output_dir / OUTPUT_CALIBRATED_TRAJECTORY_JSON
    write_json(
        calibrated_trajectory_path,
        {
            "session_id": output["session_id"],
            "target_controller": output["target_controller"],
            "projected_controllers": output["projected_controllers"],
            "dictionary": output["dictionary"],
            "table_marker_id": output["table_marker_id"],
            "table_marker_size_m": output["table_marker_size_m"],
            "world_table": output["world_table"],
            "trajectories": output["trajectories"],
        },
    )
    written = 0
    for detection in detections:
        if draw_reprojection_pair(args.session_dir, detection, direct_tracks, tracks, output_dir):
            written += 1
    recording_json_count = write_recording_calibrated_trajectories(args.session_dir, session, controllers, args, t_world_table)

    sample_count = sum(len(track["trajectory"]) for track in tracks.values())
    print(f"Wrote {trajectory_path} with {sample_count} trajectory sample(s)")
    print(f"Wrote {written} reprojection image(s) to {output_dir}")
    print(f"Wrote {recording_json_count} recording calibrated trajectory JSON file(s)")
    print(f"Output JSON: {trajectory_path.resolve()}")
    print(f"Calibrated trajectory JSON: {calibrated_trajectory_path.resolve()}")
    print(f"Output folder: {output_dir.resolve()}")
    print_recording_rate_summary(args.session_dir)


if __name__ == "__main__":
    main()
