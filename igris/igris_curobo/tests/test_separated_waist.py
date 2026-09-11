"""Prescribed waist never becomes an arm IK variable or bypasses command safety."""
import numpy as np

from igris_ik import IKConfig
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.realtime.separated_waist import SeparatedWaistIK


def test_prescribed_yaw_fixed_roll_pitch_offsets_and_motion_gates():
    ik = SeparatedWaistIK(IKConfig(waist_mode='fixed', torso_yaw_only=True,
        rest_weight=5/64, null_space_weight={'arm':.016,'waist_yaw':.1,'waist_roll':.2,'waist_pitch':.2,'neck':.05},
        hand_axes_weight=(1,1,1,.5,.5,.5), local_num_iters=40,
        local_acceleration_weight=.001/64, local_joint_limit_weight=100000., recovery_after_frames=0))
    q = ik.default_configuration().q_sdk.copy()
    q[15:29] = [-.65,.48,-.10,-1.84,.49,.11,.40,-.65,-.48,.09,-1.85,-.48,-.11,.41]
    ik.lock_to(q, joint_offsets=.005*np.sin(np.arange(31)))
    ik.set_waist_reference(q)
    ik.warmup(q)
    assert set(ik.model.active_joint_names) == set(URDF_JOINT_NAMES[15:29])
    assert not any(ik.config.head_axes_weight) and not any(ik.config.torso_axes_weight)
    target_q=q.copy();target_q[0]+=.01
    target=ik.forward(target_q)
    assert ik.check_configuration(q,ik.forward(q),update_warm_start=True).success
    result=ik.solve(q,target)
    assert result.success,result.reasons
    np.testing.assert_allclose(result.q_sdk[:3],target_q[:3],atol=2e-6)
    assert ik.check_motion(q,result.configuration,target).success
    too_far=target_q.copy();too_far[0]+=.05
    check=ik.check_motion(target_q,too_far,ik.forward(too_far))
    assert not check.success and 'joint_step_limit' in check.reasons
    outside=q.copy();outside[1]=np.deg2rad(20.)
    check=ik.check_configuration(outside,ik.forward(outside))
    assert not check.feasible and 'joint_limits' in check.reasons
    # Queries must use the requested waist despite temporary collision-sample locks.
    again=ik.forward(target_q)
    np.testing.assert_allclose(again.left.position,target.left.position,atol=2e-6)


def test_cartesian_hold_keeps_commanded_waist_with_arm_only_solver():
    import threading
    from types import SimpleNamespace
    from igris_ik.configuration import RobotConfiguration
    from igris_ik.gui.robot_monitor import RobotMonitor
    from igris_ik.joint_map import ActiveJointMap
    monitor=RobotMonitor.__new__(RobotMonitor)
    monitor._lock=threading.Lock()
    held=np.zeros(31);held[:3]=[.4,.01,-.02];held[15:29]=.1
    measured=held.copy();measured[:3]=0.;measured[3]=.3
    monitor._ik_configuration=RobotConfiguration.from_sdk(held)
    monitor.control=SimpleNamespace(command_waist=True)
    monitor._seed=lambda:RobotConfiguration.from_sdk(measured)
    monitor.ik=SimpleNamespace(joint_map=ActiveJointMap.from_names(URDF_JOINT_NAMES[15:29]),
                              forward=lambda q:None,check_configuration=lambda q,t:q)
    result=monitor.check_cartesian_hold()
    np.testing.assert_array_equal(result[:3],held[:3])
    np.testing.assert_array_equal(result[15:29],held[15:29])
    assert result[3]==measured[3]
