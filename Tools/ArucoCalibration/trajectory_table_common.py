import json
import math
from pathlib import Path

import cv2
import numpy as np


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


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


def quat_array_xyzw(data):
    q = np.array(data, dtype=np.float64)
    return q / np.linalg.norm(q)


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


def transform_from_pose(data):
    return transform_matrix(vec3(data["position"]), quat_xyzw(data["rotation_xyzw"]))


def transform_from_list_pose(data):
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = quat_to_matrix(quat_array_xyzw(data["rotation_xyzw"]))
    t[:3, 3] = np.array(data["position"], dtype=np.float64)
    return t


def invert_transform(t):
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = t[:3, :3].T
    inv[:3, 3] = -(t[:3, :3].T @ t[:3, 3])
    return inv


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


def average_transforms(transforms):
    positions = np.array([t[:3, 3] for t in transforms], dtype=np.float64)
    quats = np.array([matrix_to_quat_xyzw(t[:3, :3]) for t in transforms], dtype=np.float64)
    return transform_matrix(np.mean(positions, axis=0), mean_quaternion(quats))


def rotation_angle_degrees(a, b):
    delta = np.clip(abs(np.dot(a, b)), -1.0, 1.0)
    return float(np.degrees(2.0 * math.acos(delta)))


def summarize_world_table(transforms):
    if not transforms:
        return None
    mean_t = average_transforms(transforms)
    mean_q = matrix_to_quat_xyzw(mean_t[:3, :3])
    positions = np.array([t[:3, 3] for t in transforms], dtype=np.float64)
    quats = np.array([matrix_to_quat_xyzw(t[:3, :3]) for t in transforms], dtype=np.float64)
    return {
        "count": int(len(transforms)),
        "mean_world_table": transform_to_dict(mean_t),
        "std_position_m": np.std(positions, axis=0).tolist(),
        "rms_position_error_m": float(np.sqrt(np.mean(np.sum((positions - mean_t[:3, 3]) ** 2, axis=1)))),
        "max_position_error_m": float(np.max(np.linalg.norm(positions - mean_t[:3, 3], axis=1))),
        "rms_rotation_error_deg": float(np.sqrt(np.mean([rotation_angle_degrees(q, mean_q) ** 2 for q in quats]))),
        "max_rotation_error_deg": float(np.max([rotation_angle_degrees(q, mean_q) for q in quats])),
    }


def camera_matrix_from_intrinsics(intrinsics):
    resolution = intrinsics["resolution"]
    sensor_resolution = intrinsics["sensor_resolution"]
    focal_length = intrinsics["focal_length"]
    principal_point = intrinsics["principal_point"]

    width = float(resolution["x"])
    height = float(resolution["y"])
    sensor_width = float(sensor_resolution["x"])
    sensor_height = float(sensor_resolution["y"])
    fx = float(focal_length["x"])
    fy = float(focal_length["y"])
    cx = float(principal_point["x"])
    cy = float(principal_point["y"])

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


def detect_marker(image, detector, marker_id):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    for marker_corners, current_id in zip(corners, ids.flatten()):
        if int(current_id) == marker_id:
            return marker_corners.reshape(4, 2).astype(np.float64)
    return None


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


def unity_camera_marker_from_cv(t_cv_marker):
    flip_y = np.diag([1.0, -1.0, 1.0])
    t_camera_marker = np.eye(4, dtype=np.float64)
    t_camera_marker[:3, :3] = flip_y @ t_cv_marker[:3, :3] @ flip_y
    t_camera_marker[:3, 3] = flip_y @ t_cv_marker[:3, 3]
    return t_camera_marker


def cv_camera_marker_from_unity(t_camera_marker):
    flip_y = np.diag([1.0, -1.0, 1.0])
    t_cv_marker = np.eye(4, dtype=np.float64)
    t_cv_marker[:3, :3] = flip_y @ t_camera_marker[:3, :3] @ flip_y
    t_cv_marker[:3, 3] = flip_y @ t_camera_marker[:3, 3]
    return t_cv_marker


def project_world_point(world_point, t_world_camera, camera_matrix):
    p_world = np.append(np.array(world_point, dtype=np.float64), 1.0)
    p_camera = (invert_transform(t_world_camera) @ p_world)[:3]
    if p_camera[2] <= 0.0:
        return None

    p_cv = np.array([p_camera[0], -p_camera[1], p_camera[2]], dtype=np.float64)
    pixel_h = camera_matrix @ p_cv
    return pixel_h[:2] / pixel_h[2]


def matrix_to_rvec_tvec(t):
    rvec, _ = cv2.Rodrigues(t[:3, :3])
    return rvec, t[:3, 3].reshape(3, 1)


def draw_axes(image, camera_matrix, t_cv_marker, axis_length):
    dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    rvec, tvec = matrix_to_rvec_tvec(t_cv_marker)
    cv2.drawFrameAxes(image, camera_matrix, dist_coeffs, rvec, tvec, axis_length)


def draw_polyline(image, points, color, thickness=2):
    if len(points) < 2:
        return
    pts = np.round(np.array(points, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(image, [pts], False, color, thickness, cv2.LINE_AA)


def put_label(image, text):
    cv2.putText(image, text, (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2, cv2.LINE_AA)
