#!/usr/bin/env python3
import argparse
from pathlib import Path

import cv2
import numpy as np

from trajectory_table_common import (
    camera_matrix_from_intrinsics,
    detect_marker,
    dictionary_from_name,
    draw_axes,
    load_json,
    put_label,
    require_aruco,
    summarize_world_table,
    transform_from_pose,
    transform_to_dict,
    unity_camera_marker_from_cv,
    estimate_cv_camera_marker,
    write_json,
)

DICTIONARY = "DICT_6X6_100"
TABLE_MARKER_ID = 1
TABLE_MARKER_SIZE_METERS = 0.08
AXIS_LENGTH_METERS = TABLE_MARKER_SIZE_METERS * 0.5
OUTPUT_JSON = "table_marker_references.json"
OUTPUT_DIR_NAME = "table_marker_reference_detections"


def parse_args():
    parser = argparse.ArgumentParser(description="Detect the table ArUco marker in ArucoTrajectoryCapture reference images.")
    parser.add_argument("session_dir", type=Path, help="ArucoTrajectoryCaptures session folder containing session.json.")
    return parser.parse_args()


def main():
    args = parse_args()
    require_aruco()
    session = load_json(args.session_dir / "session.json")
    detector = cv2.aruco.ArucoDetector(dictionary_from_name(DICTIONARY), cv2.aruco.DetectorParameters())

    output_dir = args.session_dir / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    detections = []
    world_table_transforms = []
    for reference in session.get("references", []):
        image_path = args.session_dir / reference["image_png"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"{reference['image_png']}: could not read image")
            continue

        camera_matrix = camera_matrix_from_intrinsics(reference["intrinsics"])
        corners_px = detect_marker(image, detector, TABLE_MARKER_ID)
        if corners_px is None:
            print(f"{reference['image_png']}: table marker not found")
            detections.append(
                {
                    "reference_index": reference["reference_index"],
                    "camera": reference["camera"],
                    "image_png": reference["image_png"],
                    "valid": False,
                }
            )
            put_label(image, f"{reference['image_png']} marker not found")
        else:
            t_cv_camera_table = estimate_cv_camera_marker(corners_px, camera_matrix, TABLE_MARKER_SIZE_METERS)
            if t_cv_camera_table is None:
                print(f"{reference['image_png']}: solvePnP failed")
                continue

            t_camera_table = unity_camera_marker_from_cv(t_cv_camera_table)
            t_world_camera = transform_from_pose(reference["world_camera"])
            t_world_table = t_world_camera @ t_camera_table
            world_table_transforms.append(t_world_table)

            cv2.aruco.drawDetectedMarkers(image, [corners_px.reshape(1, 4, 2).astype(np.float32)], np.array([[TABLE_MARKER_ID]], dtype=np.int32))
            draw_axes(image, camera_matrix, t_cv_camera_table, AXIS_LENGTH_METERS)
            put_label(image, f"{reference['image_png']} table marker id={TABLE_MARKER_ID}")
            detections.append(
                {
                    "reference_index": reference["reference_index"],
                    "camera": reference["camera"],
                    "image_png": reference["image_png"],
                    "valid": True,
                    "corners_px": corners_px.tolist(),
                    "camera_table": transform_to_dict(t_camera_table),
                    "world_table": transform_to_dict(t_world_table),
                }
            )
            print(f"{reference['image_png']}: table marker found")

        output_path = output_dir / f"{Path(reference['image_png']).stem}_table_marker.png"
        cv2.imwrite(str(output_path), image)

    output = {
        "session_id": session.get("session_id", args.session_dir.name),
        "dictionary": DICTIONARY,
        "table_marker_id": TABLE_MARKER_ID,
        "table_marker_size_m": TABLE_MARKER_SIZE_METERS,
        "detections": detections,
        "summary": summarize_world_table(world_table_transforms),
    }
    output_path = args.session_dir / OUTPUT_JSON
    write_json(output_path, output)
    valid_count = sum(1 for detection in detections if detection.get("valid", False))
    print(f"Wrote {output_path} with {valid_count} valid detection(s)")
    print(f"Wrote annotated images to {output_dir}")


if __name__ == "__main__":
    main()
