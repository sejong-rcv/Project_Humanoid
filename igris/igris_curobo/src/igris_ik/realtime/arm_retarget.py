"""Human limb directions -> Igris arm goals, independent for each arm.

Inspired by ROBOTIS arm_retargeting.py; no AI Worker link lengths or offsets.
All observations use the same fixed, robot-axis-aligned frame as the controller poses.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ArmObservation:
    points: np.ndarray  # (left/right, shoulder/elbow/wrist, xyz), metres
    origin_id: str
    t_capture: float


def _directions(points):
    points = np.asarray(points, dtype=float)
    if points.shape != (2, 3, 3) or not np.isfinite(points).all():
        raise ValueError("arms require six finite xyz positions")
    vectors = np.diff(points, axis=1)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(lengths < .03) or np.any(lengths > 1.):
        raise ValueError("arm segments must be between 0.03 and 1 metre")
    return vectors / lengths, lengths


def parse_arm_observation(value, capture):
    if value is None:
        return None
    if not isinstance(value, dict) or type(value.get("version")) is not int or value["version"] != 1:
        raise ValueError("arms.version must be 1")
    if type(value.get("valid")) is not bool:
        raise ValueError("arms.valid must be bool")
    if not value["valid"]:
        return None
    if value.get("frame") != "robot_base":
        raise ValueError("arms.frame must match controller robot_base axes")
    origin = value.get("origin_id")
    if not isinstance(origin, str) or not origin:
        raise ValueError("arms.origin_id is required")
    try:
        stamp = float(value["t_capture"])
        points = np.asarray([[value[side][key] for key in ("shoulder", "elbow", "wrist")]
                             for side in ("left", "right")], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid arm observation") from exc
    if not math.isfinite(stamp) or abs(stamp - capture) > .03:
        raise ValueError("arm/controller capture skew exceeds 30 ms")
    _directions(points)
    return ArmObservation(points, origin, stamp)


class ArmRetargeter:
    """Scale limb directions to measured robot geometry, preserving the clutch pose.

    Constant clutch offsets avoid a jump when operator and robot start differently.
    Consequently the output is a delta retarget, not an exact rigid two-link chain.
    The real robot's joint limits and geometry are enforced by IK.
    """
    def __init__(self, human, robot, *, yaw):
        _, self.lengths = _directions(robot)
        self.shoulders = np.asarray(robot)[:, 0].copy()
        c, s = math.cos(yaw), math.sin(yaw)
        self.rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]])
        self.offset = np.asarray(robot)[:, 1:] - self._raw(human)

    def _raw(self, human):
        directions, _ = _directions(human)
        segments = (directions @ self.rotation.T) * self.lengths
        return self.shoulders[:, None, :] + np.cumsum(segments, axis=1)

    def map(self, human, *, shoulders=None, offset_rotation=None):
        """Move robot shoulder anchors with the torso without rotating observations twice."""
        offset = self.offset if offset_rotation is None else self.offset @ np.asarray(offset_rotation).T
        result = self._raw(human) + offset
        if shoulders is not None:
            result += (np.asarray(shoulders) - self.shoulders)[:, None, :]
        return result
