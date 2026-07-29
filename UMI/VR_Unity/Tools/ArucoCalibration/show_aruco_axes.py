#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CAMERA = "left"
DICTIONARY = "DICT_6X6_100"
MARKER_ID = 0
MARKER_SIZE_METERS = 0.10
AXIS_LENGTH_METERS = MARKER_SIZE_METERS * 0.5
PREFER_IMAGE = "png"
START_CAPTURE_INDEX = 1


def parse_args():
    parser = argparse.ArgumentParser(description="Show ArUco detections with 3D axes for a capture session.")
    parser.add_argument("session_dir", type=Path, help="Session folder, for example ArucoCalibrationCaptures/20260605_050402.")
    return parser.parse_args()


def require_aruco():
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco is missing. Install opencv-contrib-python, not opencv-python.")


def load_metadata(session_dir):
    with (session_dir / "metadata.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def dictionary_from_name(name):
    if not hasattr(cv2.aruco, name):
        names = sorted(n for n in dir(cv2.aruco) if n.startswith("DICT_"))
        raise ValueError(f"Unknown dictionary {name}. Known examples: {', '.join(names[:12])}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def load_image(session_dir, camera_meta, prefer):
    width = int(camera_meta["resolution"]["x"])
    height = int(camera_meta["resolution"]["y"])
    rgba_path = session_dir / camera_meta["image_rgba"]
    png_path = session_dir / camera_meta["image_png"]

    if prefer == "rgba" and rgba_path.exists():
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


def filter_markers(corners, ids, marker_id):
    if ids is None or marker_id is None:
        return corners, ids

    kept_corners = []
    kept_ids = []
    for marker_corners, current_id in zip(corners, ids.flatten()):
        if int(current_id) == marker_id:
            kept_corners.append(marker_corners)
            kept_ids.append([int(current_id)])

    if not kept_ids:
        return [], None
    return kept_corners, np.array(kept_ids, dtype=np.int32)


def draw_axes(image, corners, ids, camera_matrix, marker_size, axis_length):
    output = image.copy()
    cv2.aruco.drawDetectedMarkers(output, corners, ids)
    object_points = marker_object_points(marker_size)
    dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    for marker_corners in corners:
        image_points = marker_corners.reshape(4, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(object_points, image_points, camera_matrix, dist_coeffs)
        if ok:
            cv2.drawFrameAxes(output, camera_matrix, dist_coeffs, rvec, tvec, axis_length)
    return output


def put_label(image, sample, camera, marker_count):
    label = f"{camera}_{sample['capture_index']:03d}  markers={marker_count}  q/esc=quit  n/space=next  p=prev"
    cv2.putText(image, label, (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)


def main():
    args = parse_args()
    require_aruco()
    print(f"camera={CAMERA} dictionary={DICTIONARY} marker_id={MARKER_ID} marker_size_m={MARKER_SIZE_METERS} image={PREFER_IMAGE}")
    metadata = load_metadata(args.session_dir)
    samples = sorted(metadata.get("samples", []), key=lambda s: s["capture_index"])
    if not samples:
        raise SystemExit(f"No samples found in {args.session_dir / 'metadata.json'}")

    detector = cv2.aruco.ArucoDetector(dictionary_from_name(DICTIONARY), cv2.aruco.DetectorParameters())

    index = max(0, next((i for i, sample in enumerate(samples) if sample["capture_index"] >= START_CAPTURE_INDEX), 0))
    while 0 <= index < len(samples):
        sample = samples[index]
        camera_meta = sample[f"{CAMERA}_camera"]
        image = load_image(args.session_dir, camera_meta, PREFER_IMAGE)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        corners, ids = filter_markers(corners, ids, MARKER_ID)
        marker_count = 0 if ids is None else len(ids)

        if marker_count:
            camera_matrix = camera_matrix_from_meta(camera_meta)
            image = draw_axes(image, corners, ids, camera_matrix, MARKER_SIZE_METERS, AXIS_LENGTH_METERS)
            print(f"{CAMERA}_{sample['capture_index']:03d}: detected {marker_count} marker(s)")
        put_label(image, sample, CAMERA, marker_count)

        cv2.imshow("ArUco axes preview", image)
        key = cv2.waitKeyEx(0)
        if key in (ord("q"), ord("Q"), 27):
            cv2.destroyAllWindows()
            return
        if key in (ord("p"), ord("P"), ord("a"), ord("A")):
            index = max(0, index - 1)
        elif key in (ord("n"), ord("N"), ord(" "), 13, 83):
            index = min(len(samples) - 1, index + 1)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
