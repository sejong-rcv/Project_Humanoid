"""Ground-parallel bilateral palm targets for read-only robot preview."""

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
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        value = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        value = np.array(
            [
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ]
        )
    else:
        scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        value = np.array(
            [
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    return value / np.linalg.norm(value)


def ground_parallel_palm_targets(
    palms: HandPoses,
    *,
    pelvis_wxyz: Sequence[float],
) -> HandPoses:
    """Make palm +X face inward and the RCV thumbless axes ground-parallel.

    Inputs and outputs are expressed in the pelvis frame. ``pelvis_wxyz`` is
    the LowState/IMU-derived world orientation of that pelvis frame.  For the
    mirrored RCV contact frames, left +Y and right -Y point toward the
    thumbless sides.  Their closest world-horizontal directions are selected.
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
    def target(
        current: Pose,
        frame_x: np.ndarray,
        thumbless_y_sign: float,
    ) -> Pose:
        edge = np.cross(up, frame_x)
        edge /= np.linalg.norm(edge)
        current_edge = rotate_vector(
            current.wxyz, [0.0, thumbless_y_sign, 0.0]
        )
        if float(edge @ current_edge) < 0.0:
            edge = -edge
        frame_y = edge / thumbless_y_sign
        frame_z = np.cross(frame_x, frame_y)
        frame_z /= np.linalg.norm(frame_z)
        rotation = np.column_stack((frame_x, frame_y, frame_z))
        return Pose(current.position, _quaternion_from_matrix(rotation))

    return HandPoses(
        target(palms.left, left_x, 1.0),
        target(palms.right, -left_x, -1.0),
    )
