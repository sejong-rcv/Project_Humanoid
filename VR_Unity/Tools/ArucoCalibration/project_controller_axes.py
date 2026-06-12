#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

TARGET_CONTROLLER = "left_controller"
CAMERAS = ("left", "right")
AXIS_LENGTH_METERS = 0.04
OUTPUT_DIR_NAME = "controller_axes_reprojection"


def parse_args():
    parser = argparse.ArgumentParser(description="Project calibrated controller axes onto captured ArUco PNG images.")
    parser.add_argument("session_dir", type=Path, help="Session folder, for example ArucoCalibrationCaptures/20260605_052602.")
    parser.add_argument(
        "--target",
        choices=("left", "right"),
        default=TARGET_CONTROLLER.replace("_controller", ""),
        help="Controller side to project. Defaults to TARGET_CONTROLLER.",
    )
    return parser.parse_args()


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def require_aruco():
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco is missing. Install opencv-contrib-python, not opencv-python.")


def dictionary_from_name(name):
    if not hasattr(cv2.aruco, name):
        names = sorted(n for n in dir(cv2.aruco) if n.startswith("DICT_"))
        raise ValueError(f"Unknown dictionary {name}. Known examples: {', '.join(names[:12])}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def quat_to_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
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


def transform_from_dict(data):
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = quat_to_matrix(np.array(data["rotation_xyzw"], dtype=np.float64))
    t[:3, 3] = np.array(data["position"], dtype=np.float64)
    return t


def invert_transform(t):
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = t[:3, :3].T
    inv[:3, 3] = -(t[:3, :3].T @ t[:3, 3])
    return inv


def load_image(session_dir, camera_meta):
    png_path = session_dir / camera_meta["image_png"]
    image = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read {png_path}.")
    return image


def camera_matrix_from_meta(camera_meta):
    width = float(camera_meta["resolution"]["x"])
    height = float(camera_meta["resolution"]["y"])
    sensor_width = float(camera_meta["sensor_resolution"]["x"])
    sensor_height = float(camera_meta["sensor_resolution"]["y"])
    fx = float(camera_meta["focal_length"]["x"])
    fy = float(camera_meta["focal_length"]["y"])
    cx = float(camera_meta["principal_point"]["x"])
    cy = float(camera_meta["principal_point"]["y"])

    scale_x = width / sensor_width
    scale_y = height / sensor_height
    crop_scale = max(scale_x, scale_y)
    scaled_sensor_width = sensor_width * crop_scale
    scaled_sensor_height = sensor_height * crop_scale
    crop_x = (scaled_sensor_width - width) * 0.5
    crop_y = (scaled_sensor_height - height) * 0.5

    return np.array(
        [
            [fx * crop_scale, 0.0, cx * crop_scale - crop_x],
            [0.0, fy * crop_scale, cy * crop_scale - crop_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def marker_object_points(marker_size):
    s = marker_size * 0.5
    return np.array(
        [
            [-s, s, 0.0],
            [s, s, 0.0],
            [s, -s, 0.0],
            [-s, -s, 0.0],
        ],
        dtype=np.float64,
    )


def detect_markers(image, detector):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return [], None
    return corners, ids


def marker_center_px(marker_corners):
    return np.mean(marker_corners.reshape(4, 2), axis=0)


def marker_options(corners, ids, marker_id):
    options = []
    if ids is None:
        return options
    for index, (marker_corners, current_id) in enumerate(zip(corners, ids.flatten()), start=1):
        if int(current_id) == marker_id:
            options.append(
                {
                    "choice": index,
                    "marker_id": marker_id,
                    "corners": marker_corners,
                    "center_px": marker_center_px(marker_corners),
                }
            )
    return options


def draw_marker_choices(image, options, sample, camera):
    output = image.copy()
    if options:
        corners = [option["corners"] for option in options]
        ids = np.array([[option["marker_id"]] for option in options], dtype=np.int32)
        cv2.aruco.drawDetectedMarkers(output, corners, ids)

    for option in options:
        center = option["center_px"].round().astype(int)
        label = f"{option['choice']}: id={option['marker_id']}"
        cv2.putText(output, label, tuple(center), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)

    title = f"{camera}_{sample['capture_index']:03d}: press number or click marker, q/esc quits"
    cv2.putText(output, title, (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    return output


def choose_marker_in_window(image, options, sample, camera):
    window_name = "Select axes reprojection marker"
    preview = draw_marker_choices(image, options, sample, camera)
    selected = {"option": None}

    def on_mouse(event, x, y, _flags, _userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        click = np.array([x, y], dtype=np.float64)
        selected["option"] = min(options, key=lambda option: float(np.linalg.norm(option["center_px"] - click)))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    cv2.imshow(window_name, preview)
    choices = ", ".join(f"{option['choice']}:id={option['marker_id']}" for option in options)
    print(f"{window_name}: choose in OpenCV window ({choices}); press number key or click marker")

    try:
        while selected["option"] is None:
            key = cv2.waitKeyEx(0)
            if key in (ord("q"), ord("Q"), 27):
                raise SystemExit("Marker selection cancelled.")
            if ord("0") <= key <= ord("9"):
                choice = key - ord("0")
                selected["option"] = next((option for option in options if option["choice"] == choice), None)
    finally:
        cv2.destroyWindow(window_name)

    return selected["option"]


def calibration_marker_centers(calibration):
    centers = {}
    for sample in calibration.get("samples", []):
        center = sample.get("marker_center_px")
        if center is None:
            continue
        centers[(int(sample["capture_index"]), sample["camera"])] = np.array(center, dtype=np.float64)
    return centers


def detect_selected_marker(image, detector, marker_id, sample, camera, selected_centers):
    corners, ids = detect_markers(image, detector)
    options = marker_options(corners, ids, marker_id)
    if not options:
        return None, None
    if len(options) == 1:
        option = options[0]
    else:
        expected_center = selected_centers.get((int(sample["capture_index"]), camera))
        if expected_center is not None:
            option = min(options, key=lambda current: float(np.linalg.norm(current["center_px"] - expected_center)))
        else:
            option = choose_marker_in_window(image, options, sample, camera)
    return option["corners"].reshape(4, 2).astype(np.float64), option


def estimate_cv_camera_marker(corners_px, camera_matrix, marker_size):
    ok, rvec, tvec = cv2.solvePnP(
        marker_object_points(marker_size),
        corners_px,
        camera_matrix,
        np.zeros((5, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(marker_object_points(marker_size), corners_px, camera_matrix, np.zeros((5, 1), dtype=np.float64))
    if not ok:
        return None

    r_cv, _ = cv2.Rodrigues(rvec)
    t_cv_marker = np.eye(4, dtype=np.float64)
    t_cv_marker[:3, :3] = r_cv
    t_cv_marker[:3, 3] = tvec.reshape(3)
    return t_cv_marker


def matrix_to_rvec_tvec(t):
    rvec, _ = cv2.Rodrigues(t[:3, :3])
    return rvec, t[:3, 3].reshape(3, 1)


def draw_controller_axes(image, camera_matrix, t_cv_controller):
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [AXIS_LENGTH_METERS, 0.0, 0.0],
            [0.0, AXIS_LENGTH_METERS, 0.0],
            [0.0, 0.0, AXIS_LENGTH_METERS],
        ],
        dtype=np.float64,
    )
    rvec, tvec = matrix_to_rvec_tvec(t_cv_controller)
    projected, _ = cv2.projectPoints(points, rvec, tvec, camera_matrix, np.zeros((5, 1), dtype=np.float64))
    projected = projected.reshape(-1, 2).round().astype(int)
    origin, x_axis, y_axis, z_axis = [tuple(p) for p in projected]

    cv2.circle(image, origin, 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(image, origin, x_axis, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.line(image, origin, y_axis, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.line(image, origin, z_axis, (255, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, "X", x_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "Y", y_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(image, "Z", z_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)


def main():
    args = parse_args()
    require_aruco()
    target_controller = f"{args.target}_controller"

    metadata = load_json(args.session_dir / "metadata.json")
    calibration_path = args.session_dir / f"controller_marker_calibration_{target_controller}.json"
    calibration = load_json(calibration_path)
    summary = calibration.get("summary")
    if not summary:
        raise SystemExit(f"No summary found in {calibration_path}")

    dictionary = calibration["dictionary"]
    marker_id = int(calibration["marker_id"])
    marker_size = float(calibration["marker_size_m"])
    selected_centers = calibration_marker_centers(calibration)
    detector = cv2.aruco.ArucoDetector(dictionary_from_name(dictionary), cv2.aruco.DetectorParameters())

    t_controller_marker = transform_from_dict(summary["mean_controller_marker"])
    t_marker_controller_calib = invert_transform(t_controller_marker)
    flip_marker_y = np.diag([1.0, -1.0, 1.0, 1.0])

    output_dir = args.session_dir / OUTPUT_DIR_NAME / target_controller
    output_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for sample in sorted(metadata.get("samples", []), key=lambda s: s["capture_index"]):
        for camera in CAMERAS:
            camera_meta = sample[f"{camera}_camera"]
            image = load_image(args.session_dir, camera_meta)
            corners_px, marker_detection = detect_selected_marker(image, detector, marker_id, sample, camera, selected_centers)
            if corners_px is None:
                print(f"{camera}_{sample['capture_index']:03d}: marker not found")
                continue

            camera_matrix = camera_matrix_from_meta(camera_meta)
            t_cv_marker = estimate_cv_camera_marker(corners_px, camera_matrix, marker_size)
            if t_cv_marker is None:
                print(f"{camera}_{sample['capture_index']:03d}: solvePnP failed")
                continue

            t_cv_controller = t_cv_marker @ flip_marker_y @ t_marker_controller_calib
            cv2.aruco.drawDetectedMarkers(image, [corners_px.reshape(1, 4, 2).astype(np.float32)], np.array([[marker_id]], dtype=np.int32))
            draw_controller_axes(image, camera_matrix, t_cv_controller)

            output_path = output_dir / f"{camera}_{sample['capture_index']:03d}_controller_axes.png"
            cv2.imwrite(str(output_path), image)
            written += 1
            print(f"Wrote {output_path} using marker choice {marker_detection['choice']}")

    print(f"Wrote {written} reprojection image(s) to {output_dir}")


if __name__ == "__main__":
    main()
