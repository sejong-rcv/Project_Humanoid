"""Stable, transport-free entry point for object-centric bimanual control.

This facade intentionally contains no DDS, WebSocket, Viser, robot SDK, or
hardware ownership code.  Researchers can build and test object geometry and
differential-QP logic here, then connect the resulting targets to a runtime.
"""

from igris_pyroki.bimanual_movel import LinearVelocityConstraints, VelocityBounds
from igris_pyroki.bimanual_object_qp import (
    BimanualObjectQPConfig,
    BimanualObjectQPDiagnostics,
    BimanualObjectQPResult,
    solve_bimanual_object_qp,
)
from igris_pyroki.bimanual_object_width import (
    resize_attachments,
    solve_variable_width_qp,
)
from igris_pyroki.bimanual_object_runtime import (
    BOX_CONTACT_EDGE_ROLL_DEG_LEFT_RIGHT,
    CONTACT_LOCAL_Y_ROTATION_DEG,
    MCP_FLEXION_DEG,
    advance_object_state,
    calibrate_box_contacts,
    capture_palm_frame_geometry,
    object_goal_from_right_hand,
    palm_center_poses_wxyz_xyz,
    rcv_hand_q_with_mcp_flexion,
)
from igris_pyroki.bimanual_virtual_object import (
    BimanualVirtualObject,
    GaugeRebaseResult,
    SideGraspConfig,
    VirtualObjectMode,
    VirtualObjectOutput,
    compose_pose_wxyz_xyz,
    invert_pose_wxyz_xyz,
    normalize_hands_wxyz_xyz,
    normalize_pose_wxyz_xyz,
    pose_residual,
    rebase_captured_virtual_object,
    rotate_vector_wxyz,
    side_grasp_attachments,
)

__all__ = (
    "BimanualObjectQPConfig",
    "BimanualObjectQPDiagnostics",
    "BimanualObjectQPResult",
    "BOX_CONTACT_EDGE_ROLL_DEG_LEFT_RIGHT",
    "BimanualVirtualObject",
    "GaugeRebaseResult",
    "LinearVelocityConstraints",
    "CONTACT_LOCAL_Y_ROTATION_DEG",
    "MCP_FLEXION_DEG",
    "SideGraspConfig",
    "VelocityBounds",
    "VirtualObjectMode",
    "VirtualObjectOutput",
    "compose_pose_wxyz_xyz",
    "advance_object_state",
    "calibrate_box_contacts",
    "capture_palm_frame_geometry",
    "invert_pose_wxyz_xyz",
    "object_goal_from_right_hand",
    "palm_center_poses_wxyz_xyz",
    "normalize_hands_wxyz_xyz",
    "normalize_pose_wxyz_xyz",
    "pose_residual",
    "rebase_captured_virtual_object",
    "resize_attachments",
    "rcv_hand_q_with_mcp_flexion",
    "rotate_vector_wxyz",
    "side_grasp_attachments",
    "solve_bimanual_object_qp",
    "solve_variable_width_qp",
)
