"""Torso retargeting, frame rejection and independent guarded waist commands."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from igris_ik.assets import load_default_pose
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.gui.robot_monitor import RobotMonitor
from igris_ik.gui.vr_feedback import FeedbackGeometry, pose_dict
from igris_ik.realtime.retarget import DeltaCalibration, hmd_waist_yaw
from igris_ik.realtime.robot_control import ArmController, ControlConfig
from igris_ik.robot.action_chunk import PoseActionChunk
from tests.test_robot_control import _state


def test_rigid_operator_turn_is_removed_once_before_arm_ik():
    op = UpperBodyTargets(Pose([.4, .2, .3], [1, 0, 0, 0]),
                          Pose([.4, -.2, .3], [1, 0, 0, 0]),
                          head=Pose([0, 0, .6], [1, 0, 0, 0]))
    robot = UpperBodyTargets(op.left, op.right, torso=Pose([0, 0, 0], [1, 0, 0, 0]))
    calibration = DeltaCalibration(body_relative=True, direct_hmd_yaw=True)
    calibration.calibrate(op, robot)
    for yaw in np.deg2rad([-45, 0, 45, 90]):
        rotation = Rotation.from_euler('z', yaw)
        def turn(pose):
            return Pose(rotation.as_matrix() @ pose.position+[.12, -.04, .02],
                        (rotation*Rotation.from_quat(pose.wxyz[[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]])
        turned = UpperBodyTargets(turn(op.left), turn(op.right), head=turn(op.head))
        target = calibration.map(turned)
        for side in ('left', 'right'):
            np.testing.assert_allclose(getattr(target, side).position, getattr(robot, side).position, atol=1e-12)
            np.testing.assert_allclose(getattr(target, side).wxyz, getattr(robot, side).wxyz, atol=1e-12)
        assert hmd_waist_yaw(turned.head, 0., 0., [-2., 2.]) == pytest.approx(-yaw)
    moved = UpperBodyTargets(turned.left.translated(rotation.apply([.03, 0, 0])), turned.right, head=turned.head)
    np.testing.assert_allclose(calibration.map(moved).left.position, robot.left.position+[.03, 0, 0], atol=1e-12)
    with pytest.raises(ValueError, match='torso'):
        PoseActionChunk(np.zeros((20, 7)), np.zeros((20, 7)), np.zeros(20), frame='pelvis')


def test_direct_waist_and_collision_stop_never_change_arm_command():
    q = np.zeros(31); q[1:3] = [.1, -.1]
    checks = []
    def guard(start, candidate):
        checks.append(candidate.copy())
        return 'full_body_collision' if candidate[0] > .1 else None
    controller = ArmController(ControlConfig(command_waist=True, accel_rad_s2=2.),
                               np.full(31, -2.), np.full(31, 2.), command_guard=guard)
    monitor = RobotMonitor.__new__(RobotMonitor)
    monitor._lock = threading.Lock(); monitor._waist_target = None
    monitor.ik = SimpleNamespace(config=SimpleNamespace(base_link='torso'))
    monitor.controller = controller
    controller.arm(_state(q)); controller.follow()
    monitor.set_waist_yaw_target(.5)
    np.testing.assert_array_equal(monitor._waist_target, [.5, 0., 0.])
    for i in range(100):
        before = controller.q_cmd
        command = controller.tick((i+1)*.02, _state(before, (i+1)*.02), np.zeros(14),
                                  ik_q_waist=monitor._waist_target)
        np.testing.assert_array_equal(command.q[15:29], np.zeros(14))
        if controller.last_trip:
            np.testing.assert_array_equal(command.q, before)
            break
    assert controller.last_trip == 'full_body_collision' and checks[-1][0] > .1


def test_torso_targets_are_displayed_in_measured_pelvis_coordinates():
    geometry = FeedbackGeometry()
    q = load_default_pose().q_sdk.copy(); q[:3] = [.5, 0., 0.]
    geometry.update(q)
    poses = [pose_dict(geometry.urdf.get_transform(f'end_effector_{side}', 'torso')) for side in ('left', 'right')]
    target = UpperBodyTargets(*(Pose(p['position'], p['wxyz']) for p in poses))
    state = SimpleNamespace(q=q, joint_offsets=None, t_wall=1., joint_offsets_t_wall=None)
    packet = geometry.packet(state, q, q, dict(mode='FOLLOWING', last_trip=None), target, target, {}, 'torso')
    assert packet['target_frame'] == 'torso'
    assert max(packet['request_error_m'].values()) < 1e-12
    assert max(packet['request_orientation_error_rad'].values()) < 1e-12


def test_fixed_arm_target_is_a_validated_hold_not_another_ik_solve():
    from igris_ik.realtime.cartesian import track_step
    from igris_ik.robot_geometry import RobotGeometry
    pose = Pose([.4, .2, .3], [1, 0, 0, 0])
    target = UpperBodyTargets(pose, pose)
    checked = SimpleNamespace(success=True)
    monitor = SimpleNamespace(ik=SimpleNamespace(config=SimpleNamespace(base_link='torso')),
                              check_cartesian_hold=lambda: checked)
    result, accepted, fraction = track_step(monitor, target, target, .02)
    assert result is checked and accepted is target and fraction == 1.
    geometry = RobotGeometry()
    assert ('pelvis', 'r_upper_leg') not in geometry.command_pairs
    assert ('pelvis', 'l_hand_root') in geometry.command_pairs
    assert ('torso', 'l_hand_root') in geometry.command_pairs
