"""Gravity-aligned bilateral palm targets for read-only robot preview."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from igris_pyroki._rigid import quaternion_conjugate, rotate_vector
from igris_pyroki.geometry import HandPoses, Pose


def _quaternion_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to normalized wxyz."""

    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        value = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        axis = int(np.argmax(np.diag(matrix)))
        first, second = ((1, 2), (0, 2), (0, 1))[axis]
        scale = 2.0 * np.sqrt(
            1.0 + matrix[axis, axis] - matrix[first, first] - matrix[second, second]
        )
        value = np.empty(4)
        value[axis + 1] = 0.25 * scale
        value[0] = (matrix[second, first] - matrix[first, second]) / scale
        value[first + 1] = (matrix[axis, first] + matrix[first, axis]) / scale
        value[second + 1] = (matrix[axis, second] + matrix[second, axis]) / scale
    return value / np.linalg.norm(value)


def gravity_aligned_palm_targets(
    palms: HandPoses,
    *,
    pelvis_wxyz: Sequence[float],
) -> HandPoses:
    """Keep palm centers while making +Z world-up and +X face inward.

    Inputs and outputs are expressed in the pelvis frame. ``pelvis_wxyz`` is
    the LowState/IMU-derived world orientation of that pelvis frame.
    """

    if not isinstance(palms, HandPoses):
        raise ValueError("palms must be a HandPoses value")
    orientation = Pose([0.0, 0.0, 0.0], pelvis_wxyz).wxyz
    up = rotate_vector(quaternion_conjugate(orientation), [0.0, 0.0, 1.0])
    separation = palms.right.position - palms.left.position
    horizontal = separation - up * float(separation @ up)
    norm = float(np.linalg.norm(horizontal))
    if norm < 1.0e-9:
        raise ValueError("palm centers must have non-zero horizontal separation")
    left_x = horizontal / norm

    def target(position: np.ndarray, frame_x: np.ndarray) -> Pose:
        frame_y = np.cross(up, frame_x)
        frame_y /= np.linalg.norm(frame_y)
        rotation = np.column_stack((frame_x, frame_y, up))
        return Pose(position, _quaternion_from_matrix(rotation))

    return HandPoses(
        target(palms.left.position, left_x),
        target(palms.right.position, -left_x),
    )
