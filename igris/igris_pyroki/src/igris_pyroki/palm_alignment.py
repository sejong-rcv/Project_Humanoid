"""IMU-ground-aligned hand-root targets for read-only robot preview."""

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


def ground_normal_hand_root_targets(
    hands: HandPoses,
    *,
    pelvis_wxyz: Sequence[float],
) -> HandPoses:
    """Point each hand-root +X up while keeping +Y/+Z in the ground plane.

    Inputs and outputs are expressed in the pelvis frame. ``pelvis_wxyz`` is
    the LowState/IMU-derived world orientation of that pelvis frame. Rotation
    about the ground normal is chosen by projecting the current hand-root +Y
    into the ground plane, minimizing unnecessary heading change.
    """

    if not isinstance(hands, HandPoses):
        raise ValueError("hands must be a HandPoses value")
    orientation = Pose([0.0, 0.0, 0.0], pelvis_wxyz).wxyz
    up = rotate_vector(quaternion_conjugate(orientation), [0.0, 0.0, 1.0])

    def target(current: Pose) -> Pose:
        current_y = rotate_vector(current.wxyz, [0.0, 1.0, 0.0])
        frame_y = current_y - up * float(current_y @ up)
        norm = float(np.linalg.norm(frame_y))
        if norm < 1.0e-9:
            current_z = rotate_vector(current.wxyz, [0.0, 0.0, 1.0])
            frame_z = current_z - up * float(current_z @ up)
            frame_z_norm = float(np.linalg.norm(frame_z))
            if frame_z_norm < 1.0e-9:
                raise ValueError("hand-root heading is degenerate")
            frame_z /= frame_z_norm
            frame_y = np.cross(frame_z, up)
        else:
            frame_y /= norm
        frame_z = np.cross(up, frame_y)
        frame_z /= np.linalg.norm(frame_z)
        frame_y = np.cross(frame_z, up)
        frame_y /= np.linalg.norm(frame_y)
        rotation = np.column_stack((up, frame_y, frame_z))
        return Pose(current.position, _quaternion_from_matrix(rotation))

    return HandPoses(
        target(hands.left),
        target(hands.right),
    )
