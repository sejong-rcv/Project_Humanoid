#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

TARGET_CONTROLLER = "left_controller"
CAMERAS = ("left", "right")
DICTIONARY = "DICT_6X6_100"
MARKER_ID = 0
MARKER_SIZE_METERS = 0.04
PREFER_IMAGE = "png"


def parse_args():
    parser = argparse.ArgumentParser(description="Estimate controller-to-marker transforms from one capture session.")
    parser.add_argument("session_dir", type=Path, help="Session folder, for example ArucoCalibrationCaptures/20260605_052602.")
    parser.add_argument(
        "--target",
        choices=("left", "right"),
        default=TARGET_CONTROLLER.replace("_controller", ""),
        help="Controller side to calibrate. Defaults to TARGET_CONTROLLER.",
    )
    parser.add_argument("--marker-id", type=int, help="ArUco marker id to use. If omitted, choose from detected markers.")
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


def vec3(data):
    return np.array([data["x"], data["y"], data["z"]], dtype=np.float64)


def quat_xyzw(data):
    q = np.array([data["x"], data["y"], data["z"], data["w"]], dtype=np.float64)
    return q / np.linalg.norm(q)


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


def matrix_to_quat_xyzw(r):
    trace = np.trace(r)
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array(
            [
                (r[2, 1] - r[1, 2]) / s,
                (r[0, 2] - r[2, 0]) / s,
                (r[1, 0] - r[0, 1]) / s,
                0.25 * s,
            ],
            dtype=np.float64,
        )
    else:
        i = int(np.argmax(np.diag(r)))
        if i == 0:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q = np.array([0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s])
        elif i == 1:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q = np.array([(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s])
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q = np.array([(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s])
    return q / np.linalg.norm(q)


def transform_matrix(position, rotation_xyzw):
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = quat_to_matrix(rotation_xyzw)
    t[:3, 3] = position
    return t


def invert_transform(t):
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = t[:3, :3].T
    inv[:3, 3] = -(t[:3, :3].T @ t[:3, 3])
    return inv


def load_image(session_dir, camera_meta):
    width = int(camera_meta["resolution"]["x"])
    height = int(camera_meta["resolution"]["y"])
    rgba_path = session_dir / camera_meta["image_rgba"]
    png_path = session_dir / camera_meta["image_png"]

    if PREFER_IMAGE == "rgba" and rgba_path.exists():
        data = np.fromfile(rgba_path, dtype=np.uint8)
        expected = width * height * 4
        if data.size < expected:
            raise ValueError(f"{rgba_path} has {data.size} bytes, expected at least {expected}.")
        rgba = data[:expected].reshape((height, width, 4))
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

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


def marker_object_points():
    s = MARKER_SIZE_METERS * 0.5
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


def marker_options(corners, ids, marker_id=None):
    options = []
    if ids is None:
        return options
    for index, (marker_corners, current_id) in enumerate(zip(corners, ids.flatten()), start=1):
        current_id = int(current_id)
        if marker_id is not None and current_id != marker_id:
            continue
        options.append(
            {
                "choice": index,
                "marker_id": current_id,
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


def find_marker_selection_frame(session_dir, metadata, detector, marker_id=None):
    fallback = None
    for sample in sorted(metadata.get("samples", []), key=lambda s: s["capture_index"]):
        for camera in CAMERAS:
            camera_meta = sample[f"{camera}_camera"]
            image = load_image(session_dir, camera_meta)
            corners, ids = detect_markers(image, detector)
            options = marker_options(corners, ids, marker_id)
            if not options:
                continue

            frame = (sample, camera, image, options)
            if fallback is None:
                fallback = frame
            if len(options) > 1:
                return frame
    return fallback


def choose_marker_in_window(image, options, sample, camera, window_name):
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


def marker_selection_from_option(option, camera):
    return {
        "marker_id": option["marker_id"],
        "initial_camera": camera,
        "initial_choice": option["choice"],
        "initial_center_px": option["center_px"].tolist(),
    }


def choose_marker_selection(session_dir, metadata, detector, requested_marker_id):
    frame = find_marker_selection_frame(session_dir, metadata, detector, requested_marker_id)
    if frame is None:
        marker_id = requested_marker_id if requested_marker_id is not None else MARKER_ID
        print(f"No ArUco markers found while choosing marker; falling back to marker_id={marker_id}")
        return {
            "marker_id": marker_id,
            "initial_camera": None,
            "initial_choice": None,
            "initial_center_px": None,
        }

    sample, camera, image, options = frame
    if len(options) == 1:
        option = options[0]
        print(f"Using only detected marker {option['choice']}: id={option['marker_id']}")
        return marker_selection_from_option(option, camera)

    option = choose_marker_in_window(image, options, sample, camera, "Select calibration marker")
    return marker_selection_from_option(option, camera)


def choose_duplicate_marker(image, options, sample, camera):
    return choose_marker_in_window(image, options, sample, camera, "Select calibration marker")


def detect_selected_marker(image, detector, selection, sample, camera):
    corners, ids = detect_markers(image, detector)
    options = marker_options(corners, ids, selection["marker_id"])
    if not options:
        return None, None

    if len(options) == 1:
        option = options[0]
    else:
        option = choose_duplicate_marker(image, options, sample, camera)

    return option["corners"].reshape(4, 2).astype(np.float64), option


def estimate_camera_marker(corners_px, camera_meta):
    ok, rvec, tvec = cv2.solvePnP(
        marker_object_points(),
        corners_px,
        camera_matrix_from_meta(camera_meta),
        np.zeros((5, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(marker_object_points(), corners_px, camera_matrix_from_meta(camera_meta), np.zeros((5, 1), dtype=np.float64))
    if not ok:
        return None

    r_cv, _ = cv2.Rodrigues(rvec)
    flip_y = np.diag([1.0, -1.0, 1.0])

    # Convert OpenCV camera coordinates (x right, y down, z forward) to Unity PCA camera coordinates (x right, y up, z forward).
    t_camera_marker = np.eye(4, dtype=np.float64)
    t_camera_marker[:3, :3] = flip_y @ r_cv @ flip_y
    t_camera_marker[:3, 3] = flip_y @ tvec.reshape(3)
    return t_camera_marker


def transform_to_dict(t):
    return {
        "position": t[:3, 3].tolist(),
        "rotation_xyzw": matrix_to_quat_xyzw(t[:3, :3]).tolist(),
    }


def mean_quaternion(quats):
    aligned = quats.copy()
    for i in range(1, len(aligned)):
        if np.dot(aligned[0], aligned[i]) < 0.0:
            aligned[i] *= -1.0
    q = np.mean(aligned, axis=0)
    return q / np.linalg.norm(q)


def rotation_angle_degrees(a, b):
    delta = np.clip(abs(np.dot(a, b)), -1.0, 1.0)
    return float(np.degrees(2.0 * math.acos(delta)))


def summarize_transforms(samples):
    transforms = [sample["controller_marker"] for sample in samples]
    if not transforms:
        return None

    positions = np.array([t["position"] for t in transforms], dtype=np.float64)
    quats = np.array([t["rotation_xyzw"] for t in transforms], dtype=np.float64)
    mean_q = mean_quaternion(quats)
    return {
        "sample_count": int(len(transforms)),
        "mean_controller_marker": {
            "position": np.mean(positions, axis=0).tolist(),
            "rotation_xyzw": mean_q.tolist(),
        },
        "std_position_m": np.std(positions, axis=0).tolist(),
        "rms_position_error_m": float(np.sqrt(np.mean(np.sum((positions - np.mean(positions, axis=0)) ** 2, axis=1)))),
        "max_position_error_m": float(np.max(np.linalg.norm(positions - np.mean(positions, axis=0), axis=1))),
        "rms_rotation_error_deg": float(np.sqrt(np.mean([rotation_angle_degrees(q, mean_q) ** 2 for q in quats]))),
        "max_rotation_error_deg": float(np.max([rotation_angle_degrees(q, mean_q) for q in quats])),
    }


def main():
    args = parse_args()
    require_aruco()
    target_controller = f"{args.target}_controller"

    metadata = load_json(args.session_dir / "metadata.json")
    detector = cv2.aruco.ArucoDetector(dictionary_from_name(DICTIONARY), cv2.aruco.DetectorParameters())
    marker_selection = choose_marker_selection(args.session_dir, metadata, detector, args.marker_id)
    marker_id = marker_selection["marker_id"]
    print(f"Calibrating {target_controller} with marker_id={marker_id}")

    samples = []
    per_camera_counts = {camera: 0 for camera in CAMERAS}
    for sample in metadata.get("samples", []):
        controller_meta = sample[target_controller]
        if not controller_meta.get("valid", False):
            print(f"{sample['capture_index']:03d}: {target_controller} pose not valid")
            continue

        t_world_controller = transform_matrix(vec3(controller_meta["position"]), quat_xyzw(controller_meta["rotation_xyzw"]))

        for camera in CAMERAS:
            camera_meta = sample[f"{camera}_camera"]
            image = load_image(args.session_dir, camera_meta)
            corners_px, marker_detection = detect_selected_marker(image, detector, marker_selection, sample, camera)
            if corners_px is None:
                print(f"{camera}_{sample['capture_index']:03d}: marker not found")
                continue

            t_camera_marker = estimate_camera_marker(corners_px, camera_meta)
            if t_camera_marker is None:
                print(f"{camera}_{sample['capture_index']:03d}: solvePnP failed")
                continue

            t_world_camera = transform_matrix(vec3(camera_meta["position"]), quat_xyzw(camera_meta["rotation_xyzw"]))
            t_world_marker = t_world_camera @ t_camera_marker
            t_controller_marker = invert_transform(t_world_controller) @ t_world_marker
            world_delta = t_world_marker[:3, 3] - t_world_controller[:3, 3]

            samples.append(
                {
                    "capture_index": sample["capture_index"],
                    "capture_id": sample["capture_id"],
                    "camera": camera,
                    "target_controller": target_controller,
                    "marker_id": marker_id,
                    "marker_detection_choice": marker_detection["choice"],
                    "marker_center_px": marker_detection["center_px"].tolist(),
                    "world_controller": transform_to_dict(t_world_controller),
                    "world_marker": transform_to_dict(t_world_marker),
                    "world_marker_minus_controller_m": world_delta.tolist(),
                    "world_distance_m": float(np.linalg.norm(world_delta)),
                    "camera_marker": transform_to_dict(t_camera_marker),
                    "controller_marker": transform_to_dict(t_controller_marker),
                    "marker_controller": transform_to_dict(invert_transform(t_controller_marker)),
                    "corners_px": corners_px.tolist(),
                }
            )
            per_camera_counts[camera] += 1
            print(f"{camera}_{sample['capture_index']:03d}: marker found")

    summary = summarize_transforms(samples)

    output = {
        "session_id": metadata.get("session_id", args.session_dir.name),
        "target_controller": target_controller,
        "cameras": list(CAMERAS),
        "dictionary": DICTIONARY,
        "marker_id": marker_id,
        "marker_size_m": MARKER_SIZE_METERS,
        "marker_selection": {
            "initial_camera": marker_selection["initial_camera"],
            "initial_choice": marker_selection["initial_choice"],
            "initial_center_px": marker_selection["initial_center_px"],
        },
        "image_source": PREFER_IMAGE,
        "sample_count": len(samples),
        "per_camera_counts": per_camera_counts,
        "summary": summary,
        "samples": samples,
        "notes": [
            "controller_marker means T_controller_marker = inverse(T_world_controller) * T_world_marker.",
            "world_controller and world_marker are in the Quest/Unity world coordinate frame.",
            "world_marker_minus_controller_m is world_marker.position - world_controller.position.",
            "Both left and right camera detections are combined for the selected target controller.",
            "Distortion coefficients are assumed to be zero.",
        ],
    }

    output_path = args.session_dir / f"controller_marker_calibration_{target_controller}.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")
    if summary is None:
        print(f"{target_controller}: no usable samples")
        return

    camera_counts = " ".join(f"{camera}={per_camera_counts[camera]}" for camera in CAMERAS)
    print(
        f"{target_controller}: samples={summary['sample_count']} {camera_counts} "
        f"rms_pos={summary['rms_position_error_m']:.4f}m "
        f"rms_rot={summary['rms_rotation_error_deg']:.2f}deg"
    )


if __name__ == "__main__":
    main()
