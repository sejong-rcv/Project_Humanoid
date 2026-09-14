"""VR targets progress on a common Cartesian segment, never past rejected waypoints."""
import numpy as np
import pytest
from igris_ik.geometry import Pose, UpperBodyTargets


def test_waypoint_is_linear_synchronized_and_rotation_rate_bounded():
    from igris_ik.realtime.cartesian import waypoint
    zero=UpperBodyTargets(Pose([0,.2,0],[1,0,0,0]),Pose([0,-.2,0],[1,0,0,0]),torso=Pose([0,0,0],[1,0,0,0]))
    goal=UpperBodyTargets(zero.left.translated([.1,0,0]),zero.right.translated([.05,0,0]),torso=Pose([0,0,0],[0,0,0,1]))
    target,alpha=waypoint(zero,goal,.02)
    np.testing.assert_allclose(target.left.position,[.1*alpha,.2,0])
    np.testing.assert_allclose(target.right.position,[.05*alpha,-.2,0])
    assert 0<alpha<1
    assert np.linalg.norm(target.left.position-zero.left.position)<=.15*.02+1e-12
    assert 2*np.arccos(target.torso.wxyz[0])<=.6*.02+1e-12
    same,_=waypoint(zero,zero,.02)
    np.testing.assert_allclose(same.left.position,zero.left.position)
    neg=UpperBodyTargets(zero.left,zero.right,torso=Pose([0,0,0],[-1,0,0,0]))
    _,fraction=waypoint(zero,neg,.02)
    assert fraction==1.


@pytest.mark.parametrize('dt',[0,-1,float('nan'),float('inf')])
def test_invalid_step_time_rejected(dt):
    from igris_ik.realtime.cartesian import waypoint
    p=Pose([0,0,0],[1,0,0,0]);t=UpperBodyTargets(p,p,torso=p)
    with pytest.raises(ValueError):waypoint(t,t,dt)


def test_joint_limit_failure_is_not_reported_as_collision():
    from igris_ik import UpperBodyIK, IKConfig
    ik=UpperBodyIK(IKConfig())
    q=ik.default_configuration().q_sdk.copy();q[[15,22]]=-.5;q[[16,23]]=[.4,-.4];q[[18,25]]=-1.7
    ik.lock_to(q)
    # Beyond the right wrist pitch limit, away from the torso/other hand.
    q[28]=.71
    result=ik.check_configuration(q,ik.forward(q))
    assert result.collision_free
    assert not result.success and not result.feasible
    assert 'joint_limits' in result.reasons and 'self_collision' not in result.reasons


@pytest.mark.parametrize("threshold,want_fraction",[(.001,.0075),(0.,0.)])
def test_failed_waypoint_backs_off_from_same_origin_and_does_not_claim_endpoint(threshold,want_fraction):
    from types import SimpleNamespace
    from igris_ik.realtime.cartesian import track_step
    p=Pose([0,0,0],[1,0,0,0]);start=UpperBodyTargets(p,p,torso=p)
    goal=UpperBodyTargets(p.translated([.1,0,0]),p.translated([.1,0,0]),torso=p)
    class Monitor:
        def __init__(self):self.points=[]
        def set_hand_targets(self,left,right,torso,**options):
            assert options['reject_invalid'] and options['cartesian_step']
            self.points.append(left.position[0])
            return SimpleNamespace(success=left.position[0]<=threshold)
    m=Monitor();result,target,fraction=track_step(m,start,goal,.02)
    assert result.success == bool(want_fraction)
    assert fraction==pytest.approx(want_fraction)
    np.testing.assert_allclose(m.points,[.003,.0015,.00075])
    assert target.left.position[0]==pytest.approx(.1*want_fraction)


def test_motion_gate_rejects_joint_step_even_when_both_endpoints_are_safe():
    from igris_ik import UpperBodyIK,IKConfig
    ik=UpperBodyIK(IKConfig());q=ik.default_configuration().q_sdk.copy()
    q[[15,22]]=-.5;q[[16,23]]=[.4,-.4];q[[18,25]]=-1.7;ik.lock_to(q)
    far=q.copy();far[15]-=.08
    assert ik.check_configuration(far,ik.forward(far)).success
    result=ik.check_motion(q,far,ik.forward(far))
    assert not result.success and result.collision_free and not result.feasible
    assert 'joint_step_limit' in result.reasons
    near=q.copy();near[15]-=.01
    assert ik.check_motion(q,near,ik.forward(near)).success


def test_reclutch_anchors_existing_preload_without_a_new_joint_move():
    import threading
    from igris_ik import UpperBodyIK,IKConfig,RobotConfiguration
    from igris_ik.gui.robot_monitor import RobotMonitor
    ik=UpperBodyIK(IKConfig());held=ik.default_configuration().q_sdk.copy()
    held[[15,22]]=-.5;held[[16,23]]=[.4,-.4];held[[18,25]]=-1.7;ik.lock_to(held)
    m=RobotMonitor.__new__(RobotMonitor);m._lock=threading.Lock();m.ik=ik
    m._apply_targets=lambda target:None  # GUI-only pose widgets
    measured=held.copy();measured[18]+=.2
    m._ik_configuration=RobotConfiguration.from_sdk(measured)
    result=m.begin_cartesian(RobotConfiguration.from_sdk(held))
    assert result.success and m._ik_ok
    np.testing.assert_array_equal(m._ik_configuration.q_sdk,held)
    np.testing.assert_allclose(ik.warm_start()[0].cpu().numpy().ravel(),ik.joint_map.sdk_to_active(held),atol=1e-7)
