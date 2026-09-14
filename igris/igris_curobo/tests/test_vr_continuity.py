"""Continuous IK across balance updates, bounded commands, and hard clutch stops."""
import threading
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from igris_ik import UpperBodyIK, RobotConfiguration
from igris_ik.geometry import Pose
from igris_ik.gui.robot_monitor import RobotMonitor
from igris_ik.result import SolveResult, IKDiagnostics
from igris_ik.realtime.robot_control import ArmController, ControlConfig
from tests.test_robot_control import _state


def test_balance_relock_preserves_seed_but_explicit_rearm_resets_it():
    ik=UpperBodyIK.__new__(UpperBodyIK);ik._lock=threading.RLock()
    ik.config=SimpleNamespace(third_keypoint='head')
    locks=[];ik.model=SimpleNamespace(locked_joint_values={'l_knee_pitch':0.},relock=lambda values,**kw: locks.append(values))
    ik._global=object();ik._local=object()
    seed=object();velocity=object();ik._prev_solution=seed;ik._prev_velocity=velocity;ik._local_failures=3
    q=np.zeros(31);q[6]=.4
    ik.lock_to(RobotConfiguration.from_sdk(q),preserve_warm_start=True)
    assert locks and ik._prev_solution is seed and ik._prev_velocity is velocity
    ik.lock_to(RobotConfiguration.from_sdk(q))
    assert ik._prev_solution is None


@pytest.mark.parametrize('resolve',[False,True])
@pytest.mark.parametrize('joint',[0,15])
def test_large_local_or_global_solution_never_enters_command_cache(resolve,joint):
    m=RobotMonitor.__new__(RobotMonitor);m._lock=threading.Lock()
    m.control=ControlConfig(command_waist=True);m.branch_guard_rad=.1;m.branch_guard_rejections=0
    m._third_keypoint='head';m.gravity_align=False;m._align_quat=lambda:None
    q0=RobotConfiguration.from_sdk(np.zeros(31));m._seed=lambda:q0
    m._ik_configuration=q0;m._ik_ok=True;m._ik_arm_q=np.zeros(14)
    m.left=m.right=m.third=Pose([0,0,0],[1,0,0,0])
    stops=[];m.controller=SimpleNamespace(mode='FOLLOWING',stop=lambda reason:stops.append(reason))
    m.resolve_on_failure=resolve
    warm=object();restores=[]
    q=np.zeros(31);q[joint]=.2
    result=SolveResult(RobotConfiguration.from_sdk(q),True,True,(),IKDiagnostics(0,0,0,0,0,0,False))
    m.ik=SimpleNamespace(solve=lambda *a,**kw:result,check_configuration=lambda *a,**kw:replace(result,success=False),warm_start=lambda:warm,reset=lambda:None,restore_warm_start=restores.append)
    rejected=m._solve()
    assert 'ik_branch_jump' in rejected.reasons
    assert stops==['ik_branch_jump']
    np.testing.assert_array_equal(m._ik_arm_q,np.zeros(14))
    assert m._ik_configuration is q0 and restores[-1] is warm


def test_acceleration_bound_reversal_settling_and_release():
    c=ArmController(ControlConfig(slew_rad_s=.5,accel_rad_s2=2.,command_waist=True),np.full(31,-1.),np.ones(31))
    c.arm(_state(np.zeros(31)));c.follow()
    q=c.q_cmd;velocity=np.zeros(31);now=0.
    for i in range(400):
        dt=.02 if i==0 else [.0008,.02,.0392][i%3];now+=dt
        target=.5 if i<35 else -.2
        command=c.tick(now,_state(q,now),np.full(14,target),ik_q_waist=np.full(3,target))
        v=(command.q-q)/dt
        assert np.max(abs(v))<=.5+1e-8
        assert np.max(abs(v-velocity))<=2.*dt+1e-8
        q=command.q.copy();velocity=v
    np.testing.assert_allclose(q[np.r_[0:3,15:29]],-.2,atol=1e-6)
    c.stop('reference_released');frozen=c.q_cmd
    for i in range(10):
        now+=.02
        np.testing.assert_array_equal(c.tick(now,_state(frozen,now),np.ones(14),ik_q_waist=np.ones(3)).q,frozen)
    c.follow();cmd=c.tick(now+.02,_state(frozen,now+.02),np.ones(14),ik_q_waist=np.ones(3))
    assert np.max(abs(cmd.q-frozen))<=2.*.02**2+1e-9


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf')])
def test_acceleration_limit_must_be_positive(value):
    with pytest.raises(ValueError):ControlConfig(accel_rad_s2=value)


@pytest.mark.parametrize('failure',[None,'collision','intermediate_residual','endpoint_residual'])
def test_global_recovery_checks_intermediate_poses_before_accepting(failure):
    m=RobotMonitor.__new__(RobotMonitor);m._lock=threading.Lock()
    m.control=ControlConfig(command_waist=True);m.branch_guard_rad=.1
    m.controller=SimpleNamespace(mode='FOLLOWING');m._ik_ok=True
    q0=RobotConfiguration.from_sdk(np.zeros(31));m._ik_configuration=q0
    q=np.zeros(31);q[15]=.3;q[6]=.4
    result=SolveResult(RobotConfiguration.from_sdk(q),True,True,(),IKDiagnostics(0,0,0,0,0,0,True))
    checked=[];committed=[]
    def check(q, targets, *, update_warm_start=False):
        checked.append(q.copy())
        collision_free=bool(failure!='collision' or q[15]<.04)
        residual=bool((failure=='intermediate_residual' and q[15]<.04) or failure=='endpoint_residual')
        ok=collision_free and not residual
        if update_warm_start and ok:committed.append(q.copy())
        return SolveResult(RobotConfiguration.from_sdk(q),ok,collision_free,() if ok else ('rejected',),result.diagnostics)
    m.ik=SimpleNamespace(check_configuration=check)
    recovered=m._continue_recovery(result,q0,None)
    if failure in ('collision','endpoint_residual'):
        assert recovered is None and not committed
    else:
        assert recovered.success and m._on_branch(recovered,q0)
        assert recovered.q_sdk[15]==pytest.approx(.09)
        assert recovered.q_sdk[6]==.4
        assert len(checked)>=5 and len(committed)==1
        assert max(np.diff([0]+[x[15] for x in checked]))<=.02


@pytest.mark.parametrize('jump',[False,True])
def test_rejected_candidate_preserves_cache_warm_start_and_following(jump):
    m=RobotMonitor.__new__(RobotMonitor);m._lock=threading.Lock()
    m.control=ControlConfig(command_waist=True);m.branch_guard_rad=.1;m.branch_guard_rejections=0
    m._third_keypoint='head';m.gravity_align=False;m._align_quat=lambda:None
    q0=RobotConfiguration.from_sdk(np.zeros(31));m._seed=lambda:q0
    m._ik_configuration=q0;m._ik_ok=True;m._ik_arm_q=np.zeros(14)
    m.left=m.right=m.third=Pose([0,0,0],[1,0,0,0]);m.resolve_on_failure=False
    stops=[];m.controller=SimpleNamespace(mode='FOLLOWING',stop=stops.append)
    q=np.zeros(31);q[15]=.2 if jump else .03
    result=SolveResult(RobotConfiguration.from_sdk(q),jump,jump,() if jump else ('self_collision',),IKDiagnostics(0,0,0,0,0,0,False))
    warm=object();restores=[]
    m.ik=SimpleNamespace(solve=lambda *a,**kw:result,warm_start=lambda:warm,restore_warm_start=restores.append)
    rejected=m._solve(reject_invalid=True)
    assert not rejected.success and not stops
    assert m._ik_configuration is q0 and m._ik_ok and restores[-1] is warm
    np.testing.assert_array_equal(m._ik_arm_q,np.zeros(14))


def test_explicit_initial_wrist_gain_is_retained_and_bounds_follow_up_tuning():
    from igris_ik.realtime.robot_control import ARM_GAIN_INIT
    c=ArmController(ControlConfig(arm_gains={**ARM_GAIN_INIT,'wrist':(60.,3.)}),np.full(31,-3.),np.full(31,3.))
    c.set_gains('wrist',100.,3.)
    np.testing.assert_array_equal(c._gain_target['wrist'],[60.,3.])


@pytest.mark.parametrize('simulation,kp',[(False,60.),(True,90.)])
def test_wrist_comparison_is_bounded_and_simulation_only(simulation,kp):
    from igris_ik.realtime.vr_teleop import run_vr_teleop
    with pytest.raises(ValueError,match='wrist_kp'):
        run_vr_teleop('127.0.0.1',5557,state_endpoint='',cmd_endpoint='',simulation=simulation,wrist_kp=kp)


@pytest.mark.parametrize('simulation,overrides',[
    (False, {}), (False, {'wrist': (400., 5.)}), (True, {'wrist': (400.01, 5.)}),
    (True, {'shoulder': (401., 5.)}), (True, {'elbow': (400., 5.01)}),
])
def test_sim_arm_gain_experiment_rejects_hardware_and_out_of_bounds(simulation, overrides):
    from igris_ik.realtime.robot_control import ARM_GAIN_INIT
    from igris_ik.realtime.vr_teleop import run_vr_teleop
    with pytest.raises(ValueError, match='sim_arm_gains'):
        run_vr_teleop('127.0.0.1', 5557, state_endpoint='', cmd_endpoint='',
                     simulation=simulation, sim_arm_gains={**{g:(kp,min(kd,5.)) for g,(kp,kd) in ARM_GAIN_INIT.items()}, **overrides})
