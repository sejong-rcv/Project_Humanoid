"""CPU-only load-governor fixtures. They make no hardware safety claim."""
from copy import deepcopy
import json
import numpy as np
import pytest
from igris_object_qp.tow_load_governor import LoadSettings, TowLoadGovernor, governor_from_environment
from igris_object_qp.wrist_pjs_numpy import wrist_motor

CONTEXT=dict(source='send_handover_target',source_mode='TOW3',normal_tow3=True,
             status='TRACKING',input_fresh=True)


def test_numpy_wrist_matches_26_manufacturer_command_goldens():
    from pathlib import Path
    data=json.loads((Path(__file__).parent/'fixtures/wrist_pjs_vendor_golden.json').read_text())
    assert len(data['rows'])==26
    for r in data['rows']:
        q=np.array(r['q']);motor,j=wrist_motor(r['side'],q)
        np.testing.assert_allclose(motor,r['motor'],atol=1e-12,rtol=0)
        numeric=np.stack([(wrist_motor(r['side'],q+d)[0]-wrist_motor(r['side'],q-d)[0])/2e-6
                         for d in np.eye(2)*1e-6],axis=-1)
        np.testing.assert_allclose(j,numeric,atol=1e-7,rtol=0)


def sample(torque=0.,now=1.,previous=None):
    q=np.zeros(31) if previous is None else np.asarray(previous).copy()
    command=dict(q=q.tolist(),kp=[90.]*31,kd=[3.]*31,dq=[0.]*31,tau=[0.]*31,
                 kinematic_modes=[1]*5)
    motor=q.copy()
    for side,ids in [('left',[20,21]),('right',[27,28])]:motor[ids]=wrist_motor(side,q[ids])[0]
    # Measured motor is behind the desired reference, maintaining support error.
    sign=np.sign(torque)
    motor[[19,20,21,26,27,28]]-=sign*.03
    states=[dict(index=i,q=float(motor[i]),tau_est=float(torque),status_bits=0) for i in range(31)]
    state=dict(load_observation=dict(source='raw_dds_lowstate',receive_monotonic_s=now-.005,
        motor_states=states,joint_states=deepcopy(states)))
    return command,state,q


def apply(g,c,s,p,now=1.,context=None):
    return g.apply(c,s,p.tolist(),now=now,dt=.01,context=CONTEXT if context is None else context,
                   velocity_caps=[.4]*3+[.5]+[.8]*3+[.4]*3+[.5]+[.8]*3)


def governor():return TowLoadGovernor(LoadSettings(onset_nm=6.,full_nm=7.5,release_nm=5.))


def test_motor_temperature_is_optional_display_only_and_keeps_motor_order():
    c,s,p=sample(1.);c['q'][20]=.002
    expected,_=apply(governor(),c,s,p)
    values=[41,42.5,None,float('nan'),'bad',False]
    for index,value in zip([19,20,21,26,27,28],values):
        s['load_observation']['motor_states'][index]['temperature']=value
    actual,diagnostic=apply(governor(),c,s,p)
    assert actual==expected
    assert diagnostic['motor_temperature_c']==[41.,42.5,None,None,None,None]
    json.dumps(diagnostic,allow_nan=False)


def test_low_load_exact_passthrough_and_no_input_mutation():
    c,s,p=sample(1.);c['q'][15]=.002;c['q'][20]=.002;c['q'][28]=.003
    original=deepcopy((c,s));q,d=apply(governor(),c,s,p)
    assert q==c['q'] and original==(c,s) and d['proximal_common_scale']==1.


@pytest.mark.parametrize('sign',[-1,1])
def test_support_hold_does_not_relieve_preload(sign):
    c,s,p=sample(sign*8.)
    q,d=apply(governor(),c,s,p)
    np.testing.assert_array_equal(q,p)
    assert d['automatic_release'] is False


@pytest.mark.parametrize('side,ids', [('left',[20,21]),('right',[27,28])])
@pytest.mark.parametrize('sign',[-1,1])
def test_pjs_pair_projection_blocks_loading_motor_but_preserves_unloading(side,ids,sign):
    c,s,p=sample(sign*8.)
    old,j=wrist_motor(side,p[ids])
    requested=np.linalg.solve(j,np.array([.001,-.001])*sign)
    for i,v in zip(ids,requested):c['q'][i]+=float(v)
    q,d=apply(governor(),c,s,p)
    actual=wrist_motor(side,np.array(q)[ids])[0]-old
    assert sign*actual[0]<=1e-10
    assert sign*actual[1]<-1e-7
    assert np.linalg.norm(np.array(q)[ids])>0


@pytest.mark.parametrize('side,ids,pose,sign',[
    ('left',[20,21],[-.3,-.1],1),('right',[27,28],[.3,-.1],-1)])
def test_curved_boundary_preserves_unloading_away_from_zero(side,ids,pose,sign):
    p=np.zeros(31);p[ids]=pose
    c,s,p=sample(sign*8.,previous=p)
    old,j=wrist_motor(side,p[ids])
    requested=np.linalg.solve(j,np.array([.003,-.003])*sign)
    for i,v in zip(ids,requested):c['q'][i]+=float(v)
    q,d=apply(governor(),c,s,p)
    actual=wrist_motor(side,np.array(q)[ids])[0]-old
    assert sign*actual[0]<=2e-11
    assert sign*actual[1]<-.001  # Do not discard feasible unloading to meet bound.


@pytest.mark.parametrize('side,ids,pose,sign',[
    ('left',[20,21],[-.3,-.1],1),('right',[27,28],[.3,-.1],-1)])
@pytest.mark.parametrize('wanted',[[.0001,.003],[.003,.0001]])
def test_requested_loading_must_not_turn_into_automatic_unloading(side,ids,pose,sign,wanted):
    p=np.zeros(31);p[ids]=pose
    c,s,p=sample(sign*8.,previous=p)
    old,j=wrist_motor(side,p[ids])
    requested=np.linalg.solve(j,np.array(wanted)*sign)
    for i,v in zip(ids,requested):c['q'][i]+=float(v)
    exact=wrist_motor(side,np.array(c['q'])[ids])[0]-old
    assert np.all(sign*exact>0)
    q,d=apply(governor(),c,s,p)
    actual=wrist_motor(side,np.array(q)[ids])[0]-old
    np.testing.assert_allclose(actual,0.,atol=3e-11,rtol=0)


@pytest.mark.parametrize('sign',[-1,1])
def test_yaw_loading_blocked_unloading_allowed_both_sides(sign):
    c,s,p=sample(sign*8.);c['q'][19]=sign*.001;c['q'][26]=-sign*.001
    q,d=apply(governor(),c,s,p)
    assert q[19]==0 and q[26]==c['q'][26]


def test_full_load_stops_both_proximal_arms_not_waist():
    c,s,p=sample(8.);c['q'][15]=.001;c['q'][22]=-.001;c['q'][0]=.002
    q,d=apply(governor(),c,s,p)
    assert q[15]==q[22]==0 and q[0]==.002 and d['proximal_common_scale']==0


def test_sustained_rise_scales_bilateral_proximal_then_recovers_gradually():
    g=governor()
    for k in range(30):
        c,s,p=sample(6.1+k*.02,now=1.+k*.01)
        c['q'][15]=c['q'][22]=.002
        q,d=apply(g,c,s,p,now=1.+k*.01)
    assert 0<d['proximal_common_scale']<1 and q[15]==q[22]<.002
    c,s,p=sample(0.,now=1.3);c['q'][15]=.002
    q,d2=apply(g,c,s,p,now=1.3)
    assert d['proximal_common_scale']<d2['proximal_common_scale']<1


@pytest.mark.parametrize('problem',['missing','stale','status','nan','mjs'])
def test_unavailable_load_holds_arm_reference_without_modifying_other_axes(problem):
    c,s,p=sample();c['q'][15]=.001;c['q'][0]=.002
    if problem=='missing':s={}
    if problem=='stale':s['load_observation']['receive_monotonic_s']=.5
    if problem=='status':s['load_observation']['motor_states'][27]['status_bits']=4
    if problem=='nan':s['load_observation']['motor_states'][27]['tau_est']=float('nan')
    if problem=='mjs':c['kinematic_modes'][4]=0
    q,d=apply(governor(),c,s,p)
    assert q[15:29]==p[15:29].tolist() and q[0]==.002 and d['holding']


def test_non_tow3_passthrough_no_load_feedback_required():
    c,s,p=sample();c['q'][20]=.001
    q,d=apply(governor(),c,{},p,context=dict(CONTEXT,source_mode='QP'))
    assert q==c['q'] and not d['active']


def test_explicit_settings_required_and_no_default_activation(monkeypatch):
    monkeypatch.delenv('IGRIS_TOW_LOAD_GOVERNOR_CONFIG',raising=False)
    with governor_from_environment(object()) as g:assert g is None
    for params in [(6,5,4),(6,9,5),(6,7,6)]:
        with pytest.raises(ValueError):LoadSettings(*params)


def test_core_final_sample_and_antiwindup_with_fake_backend():
    from test_hoist_session import fixture_backend
    from igris_core import Robot
    from igris_object_qp.hoist_hold import hoist_motion
    from igris_object_qp.tow3_continuous import Tow3ContinuousHandover,send_handover_target
    from test_phased_tracking import QP
    from pathlib import Path
    b=fixture_backend();base_snapshot=b.snapshot
    load=[8.]
    def snapshot():
        s=base_snapshot()
        c,raw,p=sample(load[0],now=b.clock(),previous=s['joint_q'])
        s['load_observation']=raw['load_observation']
        return s
    b.snapshot=snapshot
    profile=Path(__file__).parents[1]/'config/ig17.hoist_object_qp.toml'
    with Robot(config=profile,backend=b,minimum_motion_duration_s=.01) as robot:
        robot.attach_low()
        with hoist_motion(robot) as motion:
            motion.set_tow_load_filter(governor())
            initial=motion._current_q.copy()
            h=Tow3ContinuousHandover(initial,QP(),initial);h.enable();h.elapsed=3.;h.reanchor=False
            target=np.array(initial);target[15]+=.1;target[22]+=.1
            before=len(b.published)
            started=b.clock()
            for k in range(20):
                q,status=h.step(target,fresh=True,now=k*.02)
                assert send_handover_target(motion,h,q,allow_waist=True,stopped=lambda:False,
                    observation_context=dict(status=status,input_fresh=True))
                np.testing.assert_array_equal(motion._current_q[15:29],initial[15:29])
                np.testing.assert_array_equal(h.q,motion._current_q)
                assert not h.reanchor and h.mode=='TOW3'
            assert len(b.published)==before+40  # two time slots, even while held
            assert b.clock()-started==pytest.approx(.4)  # preserve 20ms planner cadence
            load[0]=0.
            for k in range(60):
                q,status=h.step(target,fresh=True,now=1+k*.02)
                assert send_handover_target(motion,h,q,allow_waist=True,stopped=lambda:False,
                    observation_context=dict(status=status,input_fresh=True))
                assert abs(h.q[15]-initial[15])<.1
            assert h.q[15]>initial[15]
            assert motion.trace[-1]['tow_load_filter']['active']
