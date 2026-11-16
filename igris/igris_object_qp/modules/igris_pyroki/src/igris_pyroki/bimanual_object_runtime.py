"""RCV-hand geometry helpers shared by replay and live object control.

This module has no DDS, Viser, robot backend, or command-delivery dependency.
It converts calibrated hand-root poses into object/contact geometry and
integrates accepted object twists.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from igris_pyroki.assets import DEFAULT_HAND_Q, HAND_JOINT_NAMES
from igris_pyroki.constants import PALM_CENTER_OFFSET_M
from igris_pyroki.bimanual_virtual_object import (
    compose_pose_wxyz_xyz,
    invert_pose_wxyz_xyz,
    normalize_hands_wxyz_xyz,
    normalize_pose_wxyz_xyz,
    quaternion_multiply_wxyz,
    rotate_vector_wxyz,
)
from igris_pyroki.palm_alignment import _quaternion_from_matrix


BOX_CONTACT_EDGE_ROLL_DEG_LEFT_RIGHT = (45.0, -45.0)
MCP_FLEXION_DEG = 40.0
CONTACT_LOCAL_Y_ROTATION_DEG = -40.0


def rcv_hand_q_with_mcp_flexion(flexion_deg: float) -> np.ndarray:
    """Return the calibrated RCV hand model pose for a bilateral MCP angle."""

    if not math.isfinite(flexion_deg):
        raise ValueError("MCP flexion must be finite")
    hand_q = np.asarray(DEFAULT_HAND_Q, dtype=np.float64).copy()
    value = math.radians(float(flexion_deg))
    hand_q[HAND_JOINT_NAMES.index("l_hand_dof_joint_mcp")] = value
    hand_q[HAND_JOINT_NAMES.index("r_hand_dof_joint_mcp")] = value
    return hand_q


def integrate_spatial_object_twist(
    T_W_O: Sequence[float], spatial_twist: Sequence[float], dt_s: float
) -> np.ndarray:
    """Integrate ``[world linear, world angular]`` with a left quaternion step."""

    pose = normalize_pose_wxyz_xyz(T_W_O, name="T_W_O")
    twist = np.asarray(spatial_twist, dtype=np.float64)
    if twist.shape != (6,) or not np.isfinite(twist).all():
        raise ValueError("spatial_twist must contain six finite values")
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive")
    rotation_vector = dt_s * twist[3:]
    angle = float(np.linalg.norm(rotation_vector))
    if angle <= 1.0e-12:
        delta = np.concatenate(([1.0], 0.5 * rotation_vector))
    else:
        delta = np.concatenate(
            ([math.cos(0.5 * angle)], math.sin(0.5 * angle) * rotation_vector / angle)
        )
    quaternion = quaternion_multiply_wxyz(delta, pose[:4])
    return normalize_pose_wxyz_xyz(
        np.concatenate((quaternion, pose[4:] + dt_s * twist[:3])),
        name="integrated_T_W_O",
    )


def advance_object_state(
    T_W_O: Sequence[float],
    candidate_twist: Sequence[float],
    dt_s: float,
    *,
    accepted: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Atomically advance an accepted object state or hold and clear memory."""

    pose = normalize_pose_wxyz_xyz(T_W_O, name="T_W_O")
    if not accepted:
        return pose, np.zeros(6, dtype=np.float64)
    twist = np.asarray(candidate_twist, dtype=np.float64)
    return integrate_spatial_object_twist(pose, twist, dt_s), twist.copy()


def palm_center_poses_wxyz_xyz(
    hand_roots_wxyz_xyz: object, root_to_palms: object | None = None
) -> np.ndarray:
    """Return physical palm-contact poses using the calibrated offsets."""

    hands = normalize_hands_wxyz_xyz(hand_roots_wxyz_xyz, name="hand_roots")
    if root_to_palms is None:
        root_to_palms = np.tile(
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, PALM_CENTER_OFFSET_M], (2, 1)
        )
    offsets = normalize_hands_wxyz_xyz(root_to_palms, name="root_to_palms")
    return np.stack(
        [compose_pose_wxyz_xyz(hand, contact) for hand, contact in zip(hands, offsets, strict=True)]
    )


def calibrate_box_contacts(root_to_palms: object) -> np.ndarray:
    """Move 5 cm toward MCP and align the box-edge frame about palm +X."""

    offsets = normalize_hands_wxyz_xyz(root_to_palms, name="root_to_palms")
    adjusted = []
    for offset, roll_deg in zip(
        offsets, BOX_CONTACT_EDGE_ROLL_DEG_LEFT_RIGHT, strict=True
    ):
        half = math.radians(roll_deg) / 2.0
        correction = np.array(
            [math.cos(half), math.sin(half), 0.0, 0.0, 0.0, 0.0, -0.05]
        )
        adjusted.append(compose_pose_wxyz_xyz(offset, correction))
    return np.stack(adjusted)


def tilt_contact_about_local_y(pose: object) -> np.ndarray:
    """Rotate the hand about the contact origin along contact-local -Y."""

    half = math.radians(CONTACT_LOCAL_Y_ROTATION_DEG) / 2.0
    return compose_pose_wxyz_xyz(
        pose,
        np.array([math.cos(half), 0.0, math.sin(half), 0.0, 0.0, 0.0, 0.0]),
    )


def shortest_hemisphere_slerp_wxyz(
    start_wxyz: object, target_wxyz: object, fraction: float
) -> np.ndarray:
    """Interpolate rotations while treating q and -q as the same pose."""
    start=np.asarray(start_wxyz,dtype=np.float64);target=np.asarray(target_wxyz,dtype=np.float64)
    if start.shape!=(4,) or target.shape!=(4,) or not np.isfinite(start).all() or not np.isfinite(target).all():
        raise ValueError("SLERP inputs must be finite wxyz quaternions")
    start_norm=float(np.linalg.norm(start));target_norm=float(np.linalg.norm(target))
    if start_norm<=0. or target_norm<=0.:raise ValueError("SLERP inputs must be nonzero")
    start/=start_norm;target/=target_norm;dot=float(start@target)
    if dot<0.:target=-target;dot=-dot
    unit=float(np.clip(fraction,0.,1.));dot=float(np.clip(dot,-1.,1.))
    if dot>1.-1.e-10:result=(1.-unit)*start+unit*target
    else:
        angle=math.acos(dot)
        result=(math.sin((1.-unit)*angle)*start+math.sin(unit*angle)*target)/math.sin(angle)
    return result/np.linalg.norm(result)


def capture_palm_frame_geometry(
    measured_hands_wxyz_xyz: object,
    *,
    width_m: float,
    clearance_m: float,
    grasp_axis: int,
    root_to_palms: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return object pose, root attachments, and tilted box-face contacts."""

    if isinstance(grasp_axis, bool) or int(grasp_axis) != 1:
        raise ValueError("palm-frame object control supports grasp_axis=1")
    width, clearance = float(width_m), float(clearance_m)
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("width_m must be finite and positive")
    if not math.isfinite(clearance) or clearance < 0.0:
        raise ValueError("clearance_m must be finite and non-negative")
    hands = normalize_hands_wxyz_xyz(measured_hands_wxyz_xyz, name="measured_hands")
    if root_to_palms is None:
        root_to_palms = np.tile(
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, PALM_CENTER_OFFSET_M], (2, 1)
        )
    offsets = normalize_hands_wxyz_xyz(root_to_palms, name="root_to_palms")
    palms = palm_center_poses_wxyz_xyz(hands, offsets)
    direction = rotate_vector_wxyz(palms[1, :4], [1.0, 0.0, 0.0])
    finger = rotate_vector_wxyz(palms[1, :4], [0.0, 0.0, 1.0])
    up = np.cross(finger, direction)
    half_gap = width / 2.0 + clearance
    obj = np.concatenate(
        (
            _quaternion_from_matrix(np.column_stack((finger, direction, up))),
            palms[1, 4:] + half_gap * direction,
        )
    )
    world_contacts = []
    for sign in (1.0, -1.0):
        inward = -sign * direction
        lateral = np.cross(finger, inward)
        world_contacts.append(
            tilt_contact_about_local_y(
                np.concatenate(
                    (
                        _quaternion_from_matrix(
                            np.column_stack((inward, lateral, finger))
                        ),
                        obj[4:] + sign * half_gap * direction,
                    )
                )
            )
        )
    inv_obj = invert_pose_wxyz_xyz(obj)
    sites = np.stack(
        [compose_pose_wxyz_xyz(inv_obj, contact) for contact in world_contacts]
    )
    attachments = np.stack(
        [
            compose_pose_wxyz_xyz(site, invert_pose_wxyz_xyz(offset))
            for site, offset in zip(sites, offsets, strict=True)
        ]
    )
    return obj, attachments, sites


def object_goal_from_right_hand(
    T_W_R_goal: Sequence[float], T_O_R: Sequence[float]
) -> np.ndarray:
    """Map an unmodified right-hand input through its captured attachment."""

    return compose_pose_wxyz_xyz(T_W_R_goal, invert_pose_wxyz_xyz(T_O_R))


__all__ = (
    "BOX_CONTACT_EDGE_ROLL_DEG_LEFT_RIGHT",
    "CONTACT_LOCAL_Y_ROTATION_DEG",
    "MCP_FLEXION_DEG",
    "advance_object_state",
    "calibrate_box_contacts",
    "capture_palm_frame_geometry",
    "integrate_spatial_object_twist",
    "object_goal_from_right_hand",
    "palm_center_poses_wxyz_xyz",
    "rcv_hand_q_with_mcp_flexion",
    "tilt_contact_about_local_y",
)
