import json

import pytest

from igris_object_qp import post_grasp_pose
from igris_object_qp.ready_trial import execute_ready
from igris_object_qp.ready_gains import ARM_NAMES,READY_PD,enter_ready_gains,restore_tracking_gains
from test_post_grasp_pose import saved_pose
from test_ready_gains import motion_fixture


def lowcmd_config(saved_pose, *, zero_positions=False):
    path,data=saved_pose
    data.update(source_topic='rt/lowcmd',captured_kinematic_modes=[1]*5,
                apply_captured_gains=True,
                captured_kp=[150.,150.,150.,100.,20.,20.,20.]*2,
                captured_kd=[5.,5.,5.,5.,3.,3.,3.,5.,5.,5.,3.,3.,3.,3.])
    if zero_positions:data['positions']=[0.]*14
    path.write_text(json.dumps(data))
    return path,data


def test_plan_preserves_captured_lowcmd_targets_and_pd(saved_pose):
    _,data=lowcmd_config(saved_pose)
    plan=post_grasp_pose.plan_post_grasp_pose([0.]*31)
    assert plan.poses[-1].tolist()==data['positions']
    assert plan.captured_arm_gains[ARM_NAMES[0]]=={'kp':150.,'kd':5.}
    assert plan.captured_arm_gains[ARM_NAMES[3]]=={'kp':100.,'kd':5.}
    assert plan.captured_arm_gains[ARM_NAMES[10]]=={'kp':100.,'kd':3.}
    assert set(plan.captured_arm_gains)==set(ARM_NAMES)


@pytest.mark.parametrize('overlay',[False,True])
def test_execute_captured_pd_then_ready_then_tracking_restores_correct_gains(saved_pose,overlay):
    lowcmd_config(saved_pose,zero_positions=True)
    plan=post_grasp_pose.plan_post_grasp_pose([0.]*31)
    m,commands,_=motion_fixture(overlay)
    original=m.gains_snapshot(ARM_NAMES)
    servo=m.servo
    def sink(targets,*,duration,interpolation=None,velocity_limits=None,duration_unit='s'):
        return servo(targets,duration=duration,duration_unit=duration_unit,interpolation=interpolation)
    m.servo=sink
    assert execute_ready(m,plan,lambda:False,lambda _:None)=='ENDED'
    assert commands[-1]['kp'][15:29]==[150.,150.,150.,100.,20.,20.,20.]*2
    assert commands[-1]['kd'][15:29]==[5.,5.,5.,5.,3.,3.,3.,5.,5.,5.,3.,3.,3.,3.]
    assert enter_ready_gains(m,lambda:False)
    assert m.gains_snapshot(ARM_NAMES)==READY_PD
    assert execute_ready(m,plan,lambda:False,lambda _:None)=='ENDED'
    assert commands[-1]['kp'][18]==100. and commands[-1]['kd'][25]==3.
    assert restore_tracking_gains(m,lambda:False)
    assert m.gains_snapshot(ARM_NAMES)==original
    for command in commands:
        assert command['q']==[0.]*31
        assert command['kp'][:15]+command['kp'][29:]==[200.]*17
        assert command['kd'][:15]+command['kd'][29:]==[5.]*17


@pytest.mark.parametrize('bad',['nan','negative','short','object','motor_space','missing','bool_flag'])
def test_invalid_captured_command_metadata_is_rejected(saved_pose,bad):
    path,data=lowcmd_config(saved_pose)
    if bad=='nan':data['captured_kp'][0]=float('nan')
    elif bad=='negative':data['captured_kd'][0]=-1.
    elif bad=='short':data['captured_kp'].pop()
    elif bad=='object':data['captured_kd']={}
    elif bad=='motor_space':data['captured_kinematic_modes'][3]=0
    elif bad=='missing':data.pop('captured_kp')
    else:data['apply_captured_gains']='true'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):post_grasp_pose.plan_post_grasp_pose([0.]*31)


def test_cancel_captured_gain_ramp_retains_partial_gains_and_sends_no_restore(saved_pose):
    lowcmd_config(saved_pose,zero_positions=True)
    plan=post_grasp_pose.plan_post_grasp_pose([0.]*31)
    m,commands,_=motion_fixture()
    assert execute_ready(m,plan,lambda:len(commands)>=5,lambda _:None)=='CANCELLED'
    assert len(commands)==5
    partial=m.gains_snapshot(ARM_NAMES)
    assert not restore_tracking_gains(m,lambda:True)
    assert len(commands)==5 and m.gains_snapshot(ARM_NAMES)==partial
