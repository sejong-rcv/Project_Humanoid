import sys
import subprocess

import numpy as np

import igris_pyroki.bimanual_object as api


EXPECTED_API = {
    "BOX_CONTACT_EDGE_ROLL_DEG_LEFT_RIGHT",
    "BimanualObjectQPConfig",
    "BimanualObjectQPDiagnostics",
    "BimanualObjectQPResult",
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
}


def test_facade_is_explicit():
    assert set(api.__all__) == EXPECTED_API


def test_facade_import_is_transport_free_in_clean_process():
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import igris_pyroki.bimanual_object; "
            "assert not {'cyclonedds', 'viser', 'igris_c_sdk'} & set(sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr


def test_facade_solves_synthetic_object_motion():
    identity = np.eye(6)
    zeros = np.zeros((6, 6))
    result = api.solve_bimanual_object_qp(
        np.column_stack((identity, zeros)),
        np.column_stack((zeros, identity)),
        identity,
        identity,
        np.zeros(6),
        np.zeros(6),
        np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.05]),
        np.zeros(12),
        np.zeros(6),
        api.VelocityBounds(-np.ones(12), np.ones(12), "test"),
    )
    assert result.success
    np.testing.assert_allclose(result.attachment_residuals, 0.0, atol=1e-8)
