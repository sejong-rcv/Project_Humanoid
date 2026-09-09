"""Gravity-aligned frame ``G`` <-> pelvis frame ``P``, from the robot's IMU (pure numpy).

Why: the IK root is the pelvis link ``P``, but the walker (``WALK_LOW``) tilts the pelvis under
load (sim measured pitch -1..+6 deg, roll +-1.7 deg, load-correlated bias). Human labels and
hand-held targets are given against gravity, so targets are authored in the **gravity-aligned
frame** ``G`` -- origin at the pelvis origin, ``z`` opposite gravity, yaw taken from the pelvis
-- and turned into ``P`` right before the solve.

IMU convention (sim measured + vendor ``igris_c_gmt_public/src/modules/state_handler.cpp``
lines 22-43): ``LowState.imu_state.quaternion`` is **wxyz**, the world pose of the IMU site.
The site sits on ``base_link`` (the pelvis) with ``quat = (0.7071068, 0, 0.7071068, 0)``
(+90 deg about y; MJCF ``base_link_imu_site``, the robot is mounted the same way), hence::

    R_base = R(q_imu) @ R_y(-pi/2)                 # ComputeBaseLinkRotm
    g_P    = R_base.T @ (0, 0, -1)                 # ComputeProjectedGravity

Checked in sim against ``base_odom``: ``g_P`` error 0.01. ``imu_state.rpy`` is garbage in sim
-- do not use it. The accelerometer reads about (-9.8, 0, 0) at rest (the IMU x axis is down).

Measured 2026-09-07: the site actually hangs off ``torso``, *above* the waist joints, so
``R_base`` is the torso pose -- :func:`pelvis_wxyz_from_torso_imu` takes the waist angle back
out for the drawn pelvis (in ``WALK_LOW`` the two differ by ~30 deg).

``G`` and ``P`` differ by a yaw-free **tilt**: with ``u_P = -g_P`` ("up" in pelvis
coordinates), :func:`tilt_rotation` is the minimal rotation taking ``(0, 0, 1)`` to ``u_P``,
and it maps ``G`` coordinates into ``P``::

    p_P = R_PG @ p_G        R_P = R_PG @ R_G       # shared origin, no translation
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from igris_ik.geometry import Pose, UpperBodyTargets, conjugate_wxyz, multiply_wxyz

# base_link_imu_site, +90 deg about the base y axis (MJCF and the robot alike)
IMU_MOUNT_WXYZ = (0.7071068, 0.0, 0.7071068, 0.0)
_MOUNT_INVERSE = conjugate_wxyz(IMU_MOUNT_WXYZ)
_WORLD_GRAVITY = np.asarray([0.0, 0.0, -1.0])


def _unit(wxyz: Sequence[float], label: str = "q_imu") -> np.ndarray:
    quaternion = np.asarray(wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"{label} must be a finite non-zero quaternion")
    return quaternion / norm


def _matrix(wxyz: Sequence[float]) -> np.ndarray:
    """The 3x3 rotation of a wxyz quaternion."""
    w, x, y, z = _unit(wxyz, "quaternion")
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def base_rotation_from_imu(q_imu_wxyz: Sequence[float]) -> np.ndarray:
    """World rotation of the IMU's body -- the **torso**: ``R(q_imu) @ R_y(-pi/2)``.

    Written as one quaternion product because ``R_y(-pi/2)`` is exactly the inverse of the
    site mount :data:`IMU_MOUNT_WXYZ`.
    """
    return _matrix(multiply_wxyz(_unit(q_imu_wxyz), _MOUNT_INVERSE))


def gravity_in_base(q_imu_wxyz: Sequence[float]) -> np.ndarray:
    """Projected gravity in the pelvis frame: ``R_base.T @ (0, 0, -1)``, unit length."""
    return base_rotation_from_imu(q_imu_wxyz).T @ _WORLD_GRAVITY


def _tilt_wxyz(up: np.ndarray) -> np.ndarray:
    """The minimal rotation taking ``(0, 0, 1)`` onto the unit vector ``up``, as wxyz.

    Minimal (axis ``(0, 0, 1) x up``, angle ``acos(up . z)``) is what makes it yaw-free.
    """
    half = 1.0 + up[2]
    if half < 1e-9:  # upside down: 180 deg about any axis in the xy plane
        return np.asarray([0.0, 1.0, 0.0, 0.0])
    quaternion = np.asarray([half, -up[1], up[0], 0.0])
    return quaternion / np.linalg.norm(quaternion)


def tilt_quaternion(q_imu_wxyz: Sequence[float]) -> np.ndarray:
    """``R_PG`` as a wxyz quaternion: the minimal rotation of ``(0, 0, 1)`` onto ``-g_P``.

    Yaw-free, so ``G`` keeps the pelvis yaw and differs from ``P`` by the tilt alone.
    """
    return _tilt_wxyz(-gravity_in_base(q_imu_wxyz))  # unit: R_base is orthonormal


def tilt_rotation(q_imu_wxyz: Sequence[float]) -> np.ndarray:
    """``R_PG`` as a 3x3 matrix: ``p_P = R_PG @ p_G``, ``R_P = R_PG @ R_G``."""
    return _matrix(tilt_quaternion(q_imu_wxyz))


def pelvis_tilt_deg(q_imu_wxyz: Sequence[float]) -> tuple[float, float]:
    """``(pitch_deg, roll_deg)`` of the pelvis, read off ``g_P``.

    ``pitch = atan2(g_x, -g_z)`` and ``roll = atan2(-g_y, -g_z)``: each is positive for a
    positive rotation of the base about its own y (nose down) and x axis respectively.
    """
    return _tilt_deg(gravity_in_base(q_imu_wxyz))


def _tilt_deg(gravity: np.ndarray) -> tuple[float, float]:
    return (
        math.degrees(math.atan2(gravity[0], -gravity[2])),
        math.degrees(math.atan2(-gravity[1], -gravity[2])),
    )


def _pelvis_rotation(
    q_imu_wxyz: Sequence[float], torso_in_pelvis_wxyz: Sequence[float]
) -> np.ndarray:
    """World rotation of the pelvis: the IMU's torso pose with the waist angle taken out."""
    return base_rotation_from_imu(q_imu_wxyz) @ _matrix(torso_in_pelvis_wxyz).T


def pelvis_wxyz_from_torso_imu(
    q_imu_wxyz: Sequence[float], torso_in_pelvis_wxyz: Sequence[float]
) -> np.ndarray:
    """``R_GP`` as wxyz: the pelvis' yaw-free world tilt, the waist angle removed.

    What the drawn pelvis (viser ``/igris/pelvis``, the MuJoCo base body) is oriented with.
    ``torso_in_pelvis_wxyz`` is the torso's rotation in the pelvis frame, i.e. FK over the
    measured waist joints; identity gives back ``conjugate(tilt_quaternion(q_imu))``.
    """
    up = _pelvis_rotation(q_imu_wxyz, torso_in_pelvis_wxyz).T @ -_WORLD_GRAVITY
    return conjugate_wxyz(_tilt_wxyz(up))


def pelvis_tilt_deg_from_torso_imu(
    q_imu_wxyz: Sequence[float], torso_in_pelvis_wxyz: Sequence[float]
) -> tuple[float, float]:
    """:func:`pelvis_tilt_deg` with the waist angle taken out of the torso IMU reading."""
    return _tilt_deg(_pelvis_rotation(q_imu_wxyz, torso_in_pelvis_wxyz).T @ _WORLD_GRAVITY)


def _rotated(targets: UpperBodyTargets, wxyz: np.ndarray) -> UpperBodyTargets:
    matrix = _matrix(wxyz)

    def turn(pose: Pose | None) -> Pose | None:
        if pose is None:
            return None
        return Pose(matrix @ pose.position, multiply_wxyz(wxyz, pose.wxyz))

    return UpperBodyTargets(
        left=turn(targets.left),
        right=turn(targets.right),
        head=turn(targets.head),
        torso=turn(targets.torso),
        torso_yaw=targets.torso_yaw,  # the tilt is yaw-free, so a yaw hint carries over
    )


def targets_gravity_to_pelvis(
    targets: UpperBodyTargets, q_imu_wxyz: Sequence[float]
) -> UpperBodyTargets:
    """Targets authored in ``G`` as the pelvis-frame targets the solver takes. ``None`` passes."""
    return _rotated(targets, tilt_quaternion(q_imu_wxyz))


def targets_pelvis_to_gravity(
    targets: UpperBodyTargets, q_imu_wxyz: Sequence[float]
) -> UpperBodyTargets:
    """The inverse of :func:`targets_gravity_to_pelvis` -- FK output back into ``G``."""
    return _rotated(targets, conjugate_wxyz(tilt_quaternion(q_imu_wxyz)))
