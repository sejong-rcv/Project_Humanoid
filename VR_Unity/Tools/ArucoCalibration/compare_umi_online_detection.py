#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

cv2 = None
np = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare UMICalibration Unity online ArUco results against Python/OpenCV detection on saved debug PNGs."
    )
    parser.add_argument(
        "paths",
        type=Path,
        nargs="+",
        help="One or more UMICalibration session folders or debug_compare folders.",
    )
    return parser.parse_args()


def require_aruco():
    global cv2, np
    if np is None:
        import numpy as np_module
        np = np_module
    if cv2 is None:
        import cv2 as cv2_module
        cv2 = cv2_module
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco is missing. Install opencv-contrib-python, not opencv-python.")


def dictionary_from_name(name):
    mapping = {
        "Dict4X4_50": cv2.aruco.DICT_4X4_50,
        "Dict6X6_100": cv2.aruco.DICT_6X6_100,
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dictionary {name}")
    return cv2.aruco.getPredefinedDictionary(mapping[name])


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
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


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


def pose_dict(t):
    q = matrix_to_quat_xyzw(t[:3, :3])
    return {
        "position": {
            "x": float(t[0, 3]),
            "y": float(t[1, 3]),
            "z": float(t[2, 3]),
        },
        "rotation_xyzw": {
            "x": float(q[0]),
            "y": float(q[1]),
            "z": float(q[2]),
            "w": float(q[3]),
        },
    }


def camera_matrix(packet):
    k = packet["camera_matrix"]
    return np.array(
        [
            [float(k["fx"]), 0.0, float(k["cx"])],
            [0.0, float(k["fy"]), float(k["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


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


def marker_center(corners):
    return np.mean(corners.reshape(4, 2), axis=0)


def detect_marker(image, packet):
    detector = cv2.aruco.ArucoDetector(dictionary_from_name(packet["dictionary"]), cv2.aruco.DetectorParameters())
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None

    candidates = []
    for marker_corners, marker_id in zip(corners, ids.flatten()):
        if int(marker_id) == int(packet["marker_id"]):
            candidates.append(marker_corners.reshape(4, 2).astype(np.float64))
    if not candidates:
        return None

    unity_center = packet["unity_online"]["marker_center_px"]
    target_center = np.array([unity_center["x"], unity_center["y"]], dtype=np.float64)
    return min(candidates, key=lambda c: float(np.linalg.norm(marker_center(c) - target_center)))


def estimate_camera_marker(corners_px, packet):
    ok, rvec, tvec = cv2.solvePnP(
        marker_object_points(float(packet["marker_size_m"])),
        corners_px,
        camera_matrix(packet),
        np.zeros((5, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(
            marker_object_points(float(packet["marker_size_m"])),
            corners_px,
            camera_matrix(packet),
            np.zeros((5, 1), dtype=np.float64),
        )
    if not ok:
        return None

    r_cv, _ = cv2.Rodrigues(rvec)
    flip_y = np.diag([1.0, -1.0, 1.0])
    t_camera_marker = np.eye(4, dtype=np.float64)
    t_camera_marker[:3, :3] = flip_y @ r_cv @ flip_y
    t_camera_marker[:3, 3] = flip_y @ tvec.reshape(3)
    return t_camera_marker


def rotation_error_deg(a, b):
    qa = matrix_to_quat_xyzw(a[:3, :3])
    qb = matrix_to_quat_xyzw(b[:3, :3])
    dot = np.clip(abs(float(np.dot(qa, qb))), -1.0, 1.0)
    return float(np.degrees(2.0 * math.acos(dot)))


def transform_error(a, b):
    return {
        "translation_error_m": float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
        "translation_error_mm": float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000.0),
        "rotation_error_deg": rotation_error_deg(a, b),
    }


def corners_rms_px(a, b):
    return float(np.sqrt(np.mean(np.sum((a.reshape(4, 2) - b.reshape(4, 2)) ** 2, axis=1))))


def flip_corners_y(corners, image_height):
    flipped = corners.copy()
    flipped[:, 1] = float(image_height - 1) - flipped[:, 1]
    return flipped


def numeric_stats(values):
    if not values:
        return None
    return {
        "min": float(min(values)),
        "mean": float(sum(values) / len(values)),
        "max": float(max(values)),
    }


def summarize_results(results):
    solved = [result for result in results if result.get("python_solvepnp_ok")]
    summary = {
        "total_packets": len(results),
        "python_found_marker": sum(1 for result in results if result.get("python_found_marker")),
        "python_solvepnp_ok": len(solved),
        "python_marker_detection_failed": sum(1 for result in results if not result.get("python_found_marker")),
        "python_solvepnp_failed": sum(
            1 for result in results if result.get("python_found_marker") and not result.get("python_solvepnp_ok")
        ),
    }
    if not solved:
        return summary

    summary["corner_rms_px_raw"] = numeric_stats([result["corner_rms_px_raw"] for result in solved])
    summary["corner_rms_px_y_flipped"] = numeric_stats([result["corner_rms_px_y_flipped"] for result in solved])
    summary["errors"] = {}
    for transform_name in ["T_camera_marker", "T_world_marker", "T_controller_marker"]:
        summary["errors"][transform_name] = {
            "translation_error_mm": numeric_stats(
                [result["errors"][transform_name]["translation_error_mm"] for result in solved]
            ),
            "rotation_error_deg": numeric_stats(
                [result["errors"][transform_name]["rotation_error_deg"] for result in solved]
            ),
        }

    worst_corner = max(solved, key=lambda result: result["corner_rms_px_y_flipped"])
    worst_controller_translation = max(
        solved, key=lambda result: result["errors"]["T_controller_marker"]["translation_error_mm"]
    )
    worst_controller_rotation = max(
        solved, key=lambda result: result["errors"]["T_controller_marker"]["rotation_error_deg"]
    )
    summary["worst"] = {
        "corner_rms_px_y_flipped": {
            "value": float(worst_corner["corner_rms_px_y_flipped"]),
            "source_unity_online_json": worst_corner["source_unity_online_json"],
            "debug_dir": worst_corner.get("debug_dir", ""),
        },
        "T_controller_marker_translation_error_mm": {
            "value": float(worst_controller_translation["errors"]["T_controller_marker"]["translation_error_mm"]),
            "source_unity_online_json": worst_controller_translation["source_unity_online_json"],
            "debug_dir": worst_controller_translation.get("debug_dir", ""),
        },
        "T_controller_marker_rotation_error_deg": {
            "value": float(worst_controller_rotation["errors"]["T_controller_marker"]["rotation_error_deg"]),
            "source_unity_online_json": worst_controller_rotation["source_unity_online_json"],
            "debug_dir": worst_controller_rotation.get("debug_dir", ""),
        },
    }
    return summary


def print_summary(label, summary):
    print(f"\nSummary: {label}")
    print(
        f"  packets={summary['total_packets']} "
        f"found={summary['python_found_marker']}/{summary['total_packets']} "
        f"solvePnP={summary['python_solvepnp_ok']}/{summary['total_packets']}"
    )
    if summary["python_solvepnp_ok"] == 0:
        return

    raw = summary["corner_rms_px_raw"]
    flipped = summary["corner_rms_px_y_flipped"]
    print(f"  corner_rms_raw_px mean/max={raw['mean']:.3f}/{raw['max']:.3f}")
    print(f"  corner_rms_y_flipped_px mean/max={flipped['mean']:.3f}/{flipped['max']:.3f}")
    for transform_name in ["T_camera_marker", "T_world_marker", "T_controller_marker"]:
        transform_summary = summary["errors"][transform_name]
        trans = transform_summary["translation_error_mm"]
        rot = transform_summary["rotation_error_deg"]
        print(
            f"  {transform_name} mean/max="
            f"{trans['mean']:.3f}/{trans['max']:.3f}mm, "
            f"{rot['mean']:.4f}/{rot['max']:.4f}deg"
        )


def compare_packet(packet_path):
    with packet_path.open("r", encoding="utf-8") as f:
        packet = json.load(f)

    image_path = packet_path.parent / packet["image_png"]
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read {image_path}")

    corners = detect_marker(image, packet)
    output = {
        "source_unity_online_json": packet_path.name,
        "image_png": packet["image_png"],
        "camera": packet["camera"],
        "capture_index": packet["capture_index"],
        "marker_id": packet["marker_id"],
        "marker_size_m": packet["marker_size_m"],
        "python_found_marker": corners is not None,
    }
    if corners is None:
        return output

    t_camera_marker = estimate_camera_marker(corners, packet)
    if t_camera_marker is None:
        output["python_solvepnp_ok"] = False
        return output

    output["python_solvepnp_ok"] = True
    t_world_camera = transform_from_pose(packet["world_camera"])
    t_world_controller = transform_from_pose(packet["unity_online"]["world_controller"])
    t_world_marker = t_world_camera @ t_camera_marker
    t_controller_marker = invert_transform(t_world_controller) @ t_world_marker

    unity_corners = np.array(packet["unity_online"]["corners_px"], dtype=np.float64).reshape(4, 2)
    unity_camera_marker = transform_from_pose(packet["unity_online"]["camera_marker"])
    unity_world_marker = transform_from_pose(packet["unity_online"]["world_marker"])
    unity_controller_marker = transform_from_pose(packet["unity_online"]["controller_marker"])

    corners_y_flipped = flip_corners_y(corners, image.shape[0])

    output.update(
        {
            "corner_rms_px": corners_rms_px(corners, unity_corners),
            "corner_rms_px_raw": corners_rms_px(corners, unity_corners),
            "corner_rms_px_y_flipped": corners_rms_px(corners_y_flipped, unity_corners),
            "errors": {
                "T_camera_marker": transform_error(t_camera_marker, unity_camera_marker),
                "T_world_marker": transform_error(t_world_marker, unity_world_marker),
                "T_controller_marker": transform_error(t_controller_marker, unity_controller_marker),
            },
            "python": {
                "corners_px": corners.tolist(),
                "camera_marker": pose_dict(t_camera_marker),
                "world_marker": pose_dict(t_world_marker),
                "controller_marker": pose_dict(t_controller_marker),
            },
            "unity_online": {
                "corners_px": unity_corners.tolist(),
                "camera_marker": packet["unity_online"]["camera_marker"],
                "world_marker": packet["unity_online"]["world_marker"],
                "controller_marker": packet["unity_online"]["controller_marker"],
            },
        }
    )
    return output


def resolve_debug_dir(path):
    return path / "debug_compare" if (path / "debug_compare").is_dir() else path


def compare_debug_dir(debug_dir):
    packet_paths = sorted(debug_dir.glob("*_unity_online.json"))
    if not packet_paths:
        print(f"{debug_dir}: no *_unity_online.json files found")
        return []

    results = []
    for packet_path in packet_paths:
        result = compare_packet(packet_path)
        result["debug_dir"] = str(debug_dir)
        output_path = packet_path.with_name(packet_path.name.replace("_unity_online.json", "_python_compare.json"))
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        results.append(result)
        prefix = f"{debug_dir.parent.name}/{packet_path.name}" if debug_dir.name == "debug_compare" else packet_path.name
        if result.get("python_solvepnp_ok"):
            err = result["errors"]["T_controller_marker"]
            print(
                f"{prefix}: corner_yflip_rms={result['corner_rms_px_y_flipped']:.3f}px "
                f"T_controller_marker={err['translation_error_mm']:.2f}mm/{err['rotation_error_deg']:.2f}deg"
            )
        else:
            print(f"{prefix}: Python marker detection/solvePnP failed")

    summary = summarize_results(results)
    summary_path = debug_dir / "python_compare_summary.json"
    summary_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print_summary(str(debug_dir), summary)
    print(f"Wrote {summary_path}")
    return results


def main():
    args = parse_args()
    require_aruco()
    all_results = []
    debug_dirs = [resolve_debug_dir(path) for path in args.paths]
    for debug_dir in debug_dirs:
        all_results.extend(compare_debug_dir(debug_dir))

    if not all_results:
        raise SystemExit("No comparable UMICalibration debug packets found.")

    if len(debug_dirs) > 1:
        common_parent = Path.cwd()
        summary = summarize_results(all_results)
        summary_path = common_parent / "umi_online_python_compare_summary.json"
        summary_path.write_text(json.dumps({"summary": summary, "results": all_results}, indent=2), encoding="utf-8")
        print_summary("all debug dirs", summary)
        print(f"Wrote combined summary {summary_path}")


if __name__ == "__main__":
    main()
