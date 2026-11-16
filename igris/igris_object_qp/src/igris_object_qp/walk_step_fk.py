"""NumPy-only measured-foot forward kinematics for the IGRIS-C model.

Sole contact is approximated by the four corners of the lowest, flat surface
of each foot collision mesh's local bounds.  This uses the packaged geometry
rather than the ankle origin, but remains a rigid-body geometric estimate: it
does not model sole deformation, terrain, root translation, contact, or slip.
Rotation-only IMU compensation makes common rigid root translation cancel.
Because a periodic gait may lift the opposite foot while the selected foot is
landing, this estimate can recognize one step after the next physical step has
already begun; the step engine still zeros immediately on that estimate.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re
import struct
from typing import Mapping
import xml.etree.ElementTree as ET

import numpy as np

from .walk_step_engine import FootSample


_Q31_NAMES = (
    "waist_yaw", "waist_roll", "waist_pitch",
    "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee_pitch", "l_ankle_pitch", "l_ankle_roll",
    "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee_pitch", "r_ankle_pitch", "r_ankle_roll",
    "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow_pitch",
    "l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
    "r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow_pitch",
    "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch", "neck_yaw", "neck_pitch",
)
_Q_INDEX = {name: index for index, name in enumerate(_Q31_NAMES)}
_FOOT_LINKS = ("l_foot_original", "r_foot_original")


def _vector(text: str | None, size: int, default: tuple[float, ...]) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=float)
    values = np.fromstring(text, sep=" ", dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"invalid URDF vector: {text!r}")
    return values


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if axis.shape != (3,) or not np.isfinite(axis).all() or norm < 1e-12:
        raise ValueError("joint axis must be finite and nonzero")
    x, y, z = axis / norm
    c, s, d = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array([
        [c + x*x*d, x*y*d - z*s, x*z*d + y*s],
        [y*x*d + z*s, c + y*y*d, y*z*d - x*s],
        [z*x*d - y*s, z*y*d + x*s, c + z*z*d],
    ])


def _rpy(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    return _axis_angle(np.array([0., 0., 1.]), yaw) @ _axis_angle(
        np.array([0., 1., 0.]), pitch
    ) @ _axis_angle(np.array([1., 0., 0.]), roll)


def _transform(xyz: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = xyz
    return result


def _quaternion_rotation(wxyz) -> np.ndarray:
    quaternion = np.asarray(wxyz, dtype=float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("finite nonzero wxyz quaternion required")
    norm = np.linalg.norm(quaternion)
    if norm < 1e-12:
        raise ValueError("finite nonzero wxyz quaternion required")
    w, x, y, z = quaternion / norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


@lru_cache(maxsize=None)
def _stl_bounds(path_text: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    data = Path(path_text).read_bytes()
    vertices: np.ndarray
    if len(data) >= 84:
        triangles = struct.unpack_from("<I", data, 80)[0]
        expected = 84 + triangles * 50
    else:
        expected = -1
    if expected == len(data):
        record = np.dtype([
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ])
        vertices = np.frombuffer(data, dtype=record, offset=84, count=triangles)["vertices"].reshape(-1, 3)
    else:
        matches = re.findall(rb"\bvertex\s+([^\r\n]+)", data, flags=re.IGNORECASE)
        vertices = np.asarray([[float(value) for value in row.split()] for row in matches], dtype=float)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError(f"invalid or empty STL mesh: {path_text}")
    return tuple(vertices.min(axis=0)), tuple(vertices.max(axis=0))


class FootKinematics:
    """Evaluate gravity-aligned sole clearance from measured SDK-order q31."""

    def __init__(
        self,
        urdf_path: str | Path,
        *,
        torso_to_imu_wxyz=(math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0),
        sole_points=None,
    ) -> None:
        self.urdf_path = Path(urdf_path).expanduser().resolve()
        if not self.urdf_path.is_file():
            raise ValueError(f"URDF file does not exist: {self.urdf_path}")
        self._R_T_I = _quaternion_rotation(torso_to_imu_wxyz)
        root = ET.parse(self.urdf_path).getroot()
        self._joints = self._parse_joints(root)
        missing = [name for name in _Q31_NAMES if name not in self._joints]
        if missing:
            raise ValueError(f"URDF is missing q31 joints: {missing}")
        self._chains = tuple(self._chain_to(link) for link in _FOOT_LINKS)
        self._waist_chain = tuple(self._joints[name] for name in ("waist_pitch", "waist_roll", "waist_yaw"))
        self._sole_points = self._resolve_sole_points(root, sole_points)

    def _parse_joints(self, root: ET.Element) -> dict[str, dict]:
        joints: dict[str, dict] = {}
        for element in root.findall("joint"):
            name = element.get("name")
            parent = element.find("parent")
            child = element.find("child")
            if not name or parent is None or child is None:
                raise ValueError("URDF joint requires name, parent, and child")
            origin = element.find("origin")
            xyz = _vector(None if origin is None else origin.get("xyz"), 3, (0., 0., 0.))
            rpy = _vector(None if origin is None else origin.get("rpy"), 3, (0., 0., 0.))
            axis_element = element.find("axis")
            axis = _vector(None if axis_element is None else axis_element.get("xyz"), 3, (1., 0., 0.))
            joints[name] = {
                "name": name,
                "type": element.get("type", "fixed"),
                "parent": parent.get("link"),
                "child": child.get("link"),
                "origin": _transform(xyz, _rpy(rpy)),
                "axis": axis,
            }
        return joints

    def _chain_to(self, target: str) -> tuple[dict, ...]:
        by_child = {joint["child"]: joint for joint in self._joints.values()}
        reverse: list[dict] = []
        link = target
        while link != "pelvis":
            try:
                joint = by_child[link]
            except KeyError as exc:
                raise ValueError(f"no pelvis chain to URDF link {target!r}") from exc
            reverse.append(joint)
            link = joint["parent"]
        return tuple(reversed(reverse))

    def _mesh_path(self, filename: str) -> Path:
        prefix = "package://"
        if filename.startswith(prefix):
            relative = filename[len(prefix):]
            parts = Path(relative).parts
            if len(parts) < 2:
                raise ValueError(f"invalid package mesh URI: {filename}")
            candidate = self.urdf_path.parent.parent.joinpath(*parts[1:])
        else:
            candidate = self.urdf_path.parent / filename
        candidate = candidate.resolve()
        if not candidate.is_file():
            raise ValueError(f"collision mesh does not exist: {candidate}")
        return candidate

    def _collision_corners(self, root: ET.Element, link_name: str) -> np.ndarray:
        link = next((element for element in root.findall("link") if element.get("name") == link_name), None)
        if link is None:
            raise ValueError(f"URDF is missing foot link {link_name!r}")
        collision = link.find("collision")
        mesh = None if collision is None else collision.find("geometry/mesh")
        if collision is None or mesh is None or not mesh.get("filename"):
            raise ValueError(f"foot link {link_name!r} requires collision mesh geometry")
        scale = _vector(mesh.get("scale"), 3, (1., 1., 1.))
        if np.any(scale <= 0.0):
            raise ValueError("collision mesh scale must be positive")
        lower, upper = (np.asarray(value) for value in _stl_bounds(str(self._mesh_path(mesh.get("filename")))))
        lower, upper = lower * scale, upper * scale
        corners = np.array([
            [lower[0], lower[1], lower[2]],
            [lower[0], upper[1], lower[2]],
            [upper[0], lower[1], lower[2]],
            [upper[0], upper[1], lower[2]],
        ])
        origin = collision.find("origin")
        xyz = _vector(None if origin is None else origin.get("xyz"), 3, (0., 0., 0.))
        rpy = _vector(None if origin is None else origin.get("rpy"), 3, (0., 0., 0.))
        return corners @ _rpy(rpy).T + xyz

    @staticmethod
    def _validated_points(points, label: str) -> np.ndarray:
        result = np.asarray(points, dtype=float)
        if result.ndim != 2 or result.shape[1] != 3 or not len(result) or not np.isfinite(result).all():
            raise ValueError(f"{label} sole points must have finite shape (N, 3)")
        return result.copy()

    def _resolve_sole_points(self, root: ET.Element, supplied) -> tuple[np.ndarray, np.ndarray]:
        if supplied is None:
            return tuple(self._collision_corners(root, link) for link in _FOOT_LINKS)  # type: ignore[return-value]
        if isinstance(supplied, Mapping):
            left = supplied.get("left")
            right = supplied.get("right")
            if left is None or right is None:
                raise ValueError("sole_points mapping requires left and right")
            return self._validated_points(left, "left"), self._validated_points(right, "right")
        try:
            array = np.asarray(supplied, dtype=float)
        except ValueError:
            array = np.empty((0,))
        if array.ndim == 2:
            shared = self._validated_points(array, "shared")
            return shared.copy(), shared.copy()
        if len(supplied) != 2:
            raise ValueError("sole_points requires shared (N,3) or a left/right pair")
        return self._validated_points(supplied[0], "left"), self._validated_points(supplied[1], "right")

    def _chain_transform(self, chain: tuple[dict, ...], q: np.ndarray) -> np.ndarray:
        result = np.eye(4)
        for joint in chain:
            result = result @ joint["origin"]
            if joint["type"] in ("revolute", "continuous"):
                result = result @ _transform(np.zeros(3), _axis_angle(joint["axis"], q[_Q_INDEX[joint["name"]]]))
            elif joint["type"] == "prismatic":
                result = result @ _transform(joint["axis"] * q[_Q_INDEX[joint["name"]]], np.eye(3))
            elif joint["type"] != "fixed":
                raise ValueError(f"unsupported URDF joint type: {joint['type']}")
        return result

    def _q31(self, joint_q31) -> np.ndarray:
        q = np.asarray(joint_q31, dtype=float)
        if q.shape != (31,) or not np.isfinite(q).all():
            raise ValueError("finite SDK-order joint_q31 required (not motor_q or target_q)")
        return q

    def raw_sole_positions(self, joint_q31) -> tuple[np.ndarray, np.ndarray]:
        """Return all contact-corner positions in pelvis coordinates (metres)."""
        q = self._q31(joint_q31)
        output = []
        for chain, points in zip(self._chains, self._sole_points):
            transform = self._chain_transform(chain, q)
            output.append(points @ transform[:3, :3].T + transform[:3, 3])
        return output[0], output[1]

    def _pelvis_to_torso(self, q: np.ndarray) -> np.ndarray:
        result = np.eye(4)
        for joint in self._waist_chain:
            result = result @ joint["origin"]
            result = result @ _transform(np.zeros(3), _axis_angle(joint["axis"], q[_Q_INDEX[joint["name"]]]))
        return result[:3, :3]

    def sample(self, joint_q31, imu_wxyz, at) -> FootSample:
        q = self._q31(joint_q31)
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at):
            raise ValueError("sample time must be finite")
        R_W_I = _quaternion_rotation(imu_wxyz)
        R_P_T = self._pelvis_to_torso(q)
        up_P = R_P_T @ self._R_T_I @ R_W_I.T @ np.array([0., 0., 1.])
        up_P /= np.linalg.norm(up_P)
        positions = self.raw_sole_positions(q)
        raw_heights = [float(np.min(points @ up_P)) for points in positions]
        floor = min(raw_heights)
        return FootSample(float(at), (raw_heights[0] - floor, raw_heights[1] - floor))


__all__ = ["FootKinematics"]
