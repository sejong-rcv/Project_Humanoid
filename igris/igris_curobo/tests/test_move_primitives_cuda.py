"""Real cuRobo verification at IGRIS's current end_effector_left/right TCPs."""
import numpy as np
import pytest

from tests.cuda import CUDA_AVAILABLE

pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason='CUDA required')


def test_movej_and_movel_at_current_igris_tcp():
    from igris_ik.assets import HAND_TOOL_FRAMES
    from igris_ik.configuration import RobotConfiguration
    from igris_ik.constants import FIXED_SDK_INDICES
    from igris_ik.hand_ik import BimanualIK, HandIKConfig
    from igris_ik.robot import BimanualTrajectoryPlanner, TrajectoryLimits
    from igris_ik.workspace import FixedWaistWorkspace

    ik = BimanualIK(HandIKConfig(recovery_after_frames=0), tool_frames=HAND_TOOL_FRAMES)
    q = ik.default_configuration().q_sdk.copy()
    q[[15, 22]] = -.5; q[[16, 23]] = [.4, -.4]; q[[18, 25]] = -1.7
    capture = RobotConfiguration.from_sdk(q)
    ik.warmup(capture)
    assert not ik.constraint_reasons(q)
    hands = ik.forward(capture)
    fk = ik.model.forward_full(q)
    for actual, name in zip((hands.left, hands.right), HAND_TOOL_FRAMES):
        np.testing.assert_allclose(actual.position, fk[name][0], atol=1e-7)
        np.testing.assert_allclose(actual.wxyz, fk[name][1], atol=1e-7)
    planner = BimanualTrajectoryPlanner(ik, FixedWaistWorkspace.igris_default())
    joint = planner.plan_move_j(capture, {'l_shoulder_pitch': -.48}, duration_s=1., rate_hz=30.)
    pose = planner.plan_move_l(capture, left=hands.left.translated([.01, 0., .005]),
                               right=hands.right.translated([.01, 0., .005]),
                               duration_s=1., rate_hz=30., limits=TrajectoryLimits())
    np.testing.assert_array_equal(joint.full_q[0], q)
    np.testing.assert_array_equal(pose.command.full_q[0], q)
    for plan in (joint, pose.command):
        np.testing.assert_array_equal(plan.full_q[:, FIXED_SDK_INDICES],
                                     np.tile(q[FIXED_SDK_INDICES], (len(plan.full_q), 1)))
        assert plan.max_joint_velocity_rad_s <= .1 + 1e-8
        assert plan.max_joint_acceleration_rad_s2 <= .5 + 1e-8
        for frame in plan.full_q:
            assert not ik.constraint_reasons(frame)
    assert pose.max_position_residual_m <= .005
    assert pose.max_orientation_residual_rad <= .05
    print({'movej_s': joint.duration_s, 'movel_s': pose.command.duration_s,
           'position_m': pose.max_position_residual_m,
           'orientation_rad': pose.max_orientation_residual_rad,
           'velocity_rad_s': pose.command.max_joint_velocity_rad_s,
           'acceleration_rad_s2': pose.command.max_joint_acceleration_rad_s2})
