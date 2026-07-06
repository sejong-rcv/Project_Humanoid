#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproject a UMICalibration controller-marker result onto saved debug PNGs."
    )
    parser.add_argument(
        "path",
        type=Path,
        help="UMICalibration session folder or controller_marker_calibration_*.json.",
    )
    parser.add_argument(
        "--include-mismatched-target",
        action="store_true",
        help="Also process debug packets whose target_controller label does not match the calibration JSON.",
    )
    return parser.parse_args()


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def vec3(data):
    return np.array([data["x"], data["y"], data["z"]], dtype=np.float64)


def quat_xyzw(data):
    q = np.array([data["x"], data["y"], data["z"], data["w"]], dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def quat_to_matrix(q):
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def transform_matrix(position, rotation_xyzw):
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = quat_to_matrix(rotation_xyzw)
    t[:3, 3] = position
    return t


def transform_from_pose(pose):
    return transform_matrix(vec3(pose["position"]), quat_xyzw(pose["rotation_xyzw"]))


def invert_transform(t):
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = t[:3, :3].T
    inv[:3, 3] = -(t[:3, :3].T @ t[:3, 3])
    return inv


def marker_object_points(marker_size):
    half = marker_size * 0.5
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )


def marker_axis_points(marker_size):
    length = marker_size * 0.65
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [length, 0.0, 0.0],
            [0.0, length, 0.0],
            [0.0, 0.0, length],
        ],
        dtype=np.float64,
    )


def project_unity_camera_points(points_camera, camera_matrix):
    fx = float(camera_matrix["fx"])
    fy = float(camera_matrix["fy"])
    cx = float(camera_matrix["cx"])
    cy = float(camera_matrix["cy"])
    z = points_camera[:, 2]
    valid = z > 1e-6
    pixels = np.full((points_camera.shape[0], 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = fx * points_camera[valid, 0] / z[valid] + cx
    pixels[valid, 1] = cy - fy * points_camera[valid, 1] / z[valid]
    return pixels, valid


def transform_points(t, points):
    hom = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    return (t @ hom.T).T[:, :3]


def draw_polyline(image, points, color, thickness=2, closed=True):
    if np.any(~np.isfinite(points)):
        return
    pts = np.round(points).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(image, [pts], closed, color, thickness, cv2.LINE_AA)


def draw_axes(image, projected_axis):
    if np.any(~np.isfinite(projected_axis)):
        return
    origin = tuple(np.round(projected_axis[0]).astype(int))
    axis_x = tuple(np.round(projected_axis[1]).astype(int))
    axis_y = tuple(np.round(projected_axis[2]).astype(int))
    axis_z = tuple(np.round(projected_axis[3]).astype(int))
    cv2.line(image, origin, axis_x, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.line(image, origin, axis_y, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.line(image, origin, axis_z, (255, 0, 0), 3, cv2.LINE_AA)


def rms_px(a, b):
    return float(np.sqrt(np.mean(np.sum((a.reshape(-1, 2) - b.reshape(-1, 2)) ** 2, axis=1))))


def resolve_paths(path):
    if path.is_file():
        calibration_path = path
        session_dir = path.parent
    else:
        session_dir = path
        calibration_files = sorted(session_dir.glob("controller_marker_calibration_*_controller.json"))
        if not calibration_files:
            raise SystemExit(f"No controller_marker_calibration_*_controller.json found in {session_dir}")
        if len(calibration_files) > 1:
            names = ", ".join(p.name for p in calibration_files)
            raise SystemExit(f"Multiple calibration files found. Pass one explicitly: {names}")
        calibration_path = calibration_files[0]

    debug_dir = session_dir / "debug_compare"
    if not debug_dir.is_dir():
        raise SystemExit(f"Missing debug_compare folder: {debug_dir}")
    return session_dir, debug_dir, calibration_path


def reproject_packet(packet_path, calibration, output_dir):
    packet = load_json(packet_path)
    image_path = packet_path.parent / packet["image_png"]
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read {image_path}")

    t_controller_marker = transform_from_pose(calibration["summary"]["mean_controller_marker"])
    t_world_controller = transform_from_pose(packet["unity_online"]["world_controller"])
    t_world_camera = transform_from_pose(packet["world_camera"])
    t_world_marker = t_world_controller @ t_controller_marker
    t_camera_marker = invert_transform(t_world_camera) @ t_world_marker

    object_corners = marker_object_points(float(calibration["marker_size_m"]))
    corners_camera = transform_points(t_camera_marker, object_corners)
    projected_corners, corners_valid = project_unity_camera_points(corners_camera, packet["camera_matrix"])

    axes_camera = transform_points(t_camera_marker, marker_axis_points(float(calibration["marker_size_m"])))
    projected_axes, axes_valid = project_unity_camera_points(axes_camera, packet["camera_matrix"])

    unity_corners = np.array(packet["unity_online"]["corners_px"], dtype=np.float64).reshape(4, 2)
    draw_polyline(image, unity_corners, (0, 255, 255), thickness=2, closed=True)
    draw_polyline(image, projected_corners, (255, 0, 255), thickness=2, closed=True)
    draw_axes(image, projected_axes)

    error = None
    if np.all(corners_valid):
        error = {
            "corner_rms_px": rms_px(projected_corners, unity_corners),
            "corner_errors_px": np.linalg.norm(projected_corners - unity_corners, axis=1).tolist(),
        }

    label = (
        f"{packet['camera']}_{packet['capture_index']:03d} "
        f"yellow=UnityDetect magenta=CalibReproj"
    )
    if error is not None:
        label += f" rms={error['corner_rms_px']:.2f}px"
    cv2.putText(image, label, (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

    output_name = packet_path.name.replace("_unity_online.json", "_calibration_reprojection.png")
    output_path = output_dir / output_name
    cv2.imwrite(str(output_path), image)

    result = {
        "source_unity_online_json": packet_path.name,
        "image_png": packet["image_png"],
        "output_png": output_path.name,
        "camera": packet["camera"],
        "capture_index": packet["capture_index"],
        "target_controller": calibration["target_controller"],
        "packet_target_controller": packet["target_controller"],
        "projected_all_corners": bool(np.all(corners_valid)),
        "projected_all_axes": bool(np.all(axes_valid)),
        "projected_corners_px": projected_corners.tolist(),
        "unity_online_corners_px": unity_corners.tolist(),
        "pixel_error": error,
    }
    return result


def main():
    args = parse_args()
    _session_dir, debug_dir, calibration_path = resolve_paths(args.path)
    calibration = load_json(calibration_path)
    if calibration.get("sample_count", 0) <= 0 or calibration.get("summary", {}).get("mean_controller_marker") is None:
        raise SystemExit(f"Calibration has no mean_controller_marker: {calibration_path}")

    output_dir = debug_dir / "reprojection"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for packet_path in sorted(debug_dir.glob("*_unity_online.json")):
        packet = load_json(packet_path)
        if packet.get("target_controller") != calibration.get("target_controller") and not args.include_mismatched_target:
            continue
        result = reproject_packet(packet_path, calibration, output_dir)
        results.append(result)
        err = result.get("pixel_error")
        if err is None:
            print(f"{packet_path.name}: projection invalid")
        else:
            print(f"{packet_path.name}: reprojection rms={err['corner_rms_px']:.2f}px -> {result['output_png']}")

    if not results:
        raise SystemExit(
            f"No matching debug packets for {calibration.get('target_controller')}. "
            "Use --include-mismatched-target only for diagnosing old mislabeled captures."
        )

    summary_path = output_dir / "reprojection_summary.json"
    summary_path.write_text(json.dumps({"calibration_json": calibration_path.name, "results": results}, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
