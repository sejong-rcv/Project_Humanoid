"""CPU-only synthetic predictor checks; prescribed torque is not feedback simulation."""
from copy import deepcopy
import json

import numpy as np
import pytest

from igris_object_qp.tow_load_governor import LoadSettings, TowLoadGovernor, validate_session_config
from igris_object_qp.wrist_pjs_numpy import wrist_motor
from test_tow_load_governor import CONTEXT, apply, sample


def predicted_settings(**overrides):
    values=dict(onset_nm=6.,full_nm=7.5,release_nm=5.,prediction_enabled=True)
    values.update(overrides)
    return LoadSettings(**values)


def stamped(torque, k, *, receive_step=.01, source_step=.01, sequence=None):
    now=20.+k*receive_step
    command,state,previous=sample(torque,now=now)
    source=10.+k*source_step
    sec=int(source); nanosec=round((source-sec)*1e9)
    state['load_observation']['source_header']=dict(
        sequence=k if sequence is None else sequence,
        timestamp=dict(sec=sec,nanosec=nanosec))
    return command,state,previous,now


def drive(g, loads, *, command_motor=19, receive_step=.01, source_step=.01):
    rows=[]
    for k,load in enumerate(loads):
        c,s,p,now=stamped(load,k,receive_step=receive_step,source_step=source_step)
        c['q'][command_motor]=.002
        q,d=apply(g,c,s,p,now=now)
        rows.append((q,d,s))
    return rows


def test_defaults_off_and_positional_compatibility_match_legacy_history():
    assert LoadSettings(6.,7.5,5.).prediction_enabled is False
    a=TowLoadGovernor(LoadSettings(6.,7.5,5.))
    b=TowLoadGovernor(LoadSettings(6.,7.5,5.,.1,.15,.1,.5,False))
    for k,load in enumerate([1.,5.9,6.2,6.8,7.6,4.9,4.8]):
        c,s,p,now=stamped(load,k)
        c['q'][0]=.003;c['q'][15]=.002;c['q'][19]=.001;c['q'][20]=.002
        qa,da=apply(a,deepcopy(c),deepcopy(s),p,now=now)
        qb,db=apply(b,deepcopy(c),deepcopy(s),p,now=now)
        assert qa==qb and da['raw_motor_scales']==db['raw_motor_scales']
        assert da['motor_scales']==da['raw_motor_scales']


@pytest.mark.parametrize('bad',[
    dict(prediction_enabled=1),dict(prediction_window_s=True),
    dict(prediction_horizon_s='0.08'),dict(prediction_scale_floor=0),
    dict(prediction_scale_floor=.2),dict(prediction_scale_floor=1.1),
    dict(prediction_uplift_fraction=False),dict(prediction_uplift_fraction=.9)])
def test_prediction_config_has_explicit_typed_validation(bad):
    with pytest.raises(ValueError): predicted_settings(**bad)


def test_approved_prediction_limit_boundaries_are_accepted():
    assert predicted_settings(prediction_scale_floor=.60).prediction_scale_floor==.60
    assert predicted_settings(prediction_uplift_fraction=.50).prediction_uplift_fraction==.50


def test_config_roundtrip_adds_defaults_without_enabling_prediction():
    old=validate_session_config(dict(enabled=True,settings=dict(onset_nm=6.,full_nm=7.5,release_nm=5.)))
    assert old['settings']['prediction_enabled'] is False
    new=validate_session_config(dict(enabled=True,settings=dict(
        onset_nm=6.,full_nm=7.5,release_nm=5.,prediction_enabled=True)))
    assert new['settings']['prediction_enabled'] is True
    json.dumps(new,allow_nan=False)


def test_static_low_and_exploratory_noise_band_do_not_suppress():
    for loads in ([5.7]*12,[5.70,5.72,5.69,5.73,5.70,5.72,5.71,5.70]):
        rows=drive(TowLoadGovernor(predicted_settings()),loads)
        assert all(d['motor_scales']==[1.]*6 for _,d,_ in rows)
        assert not rows[-1][1]['prediction_valid']


@pytest.mark.parametrize('sign',[-1.,1.])
def test_rising_signed_ramp_previews_before_raw_onset_and_respects_floor(sign):
    rows=drive(TowLoadGovernor(predicted_settings()),[sign*(5.70+.04*k) for k in range(6)])
    q,d,_=rows[-1]
    assert abs(d['motor_abs_tau_nm'][0])<6.
    assert d['raw_motor_scales'][0]==1.
    assert .60<=d['predictive_motor_scales'][0]<1.
    assert d['effective_motor_scales'][0]==d['motor_scales'][0]<1.
    assert d['prediction_valid']
    assert (abs(q[19])<.002 if sign>0 else q[19]==.002)  # negative torque makes +q unloading
    assert d['proximal_common_scale']==1. and not d['raw_escalated']


def test_prediction_recovers_independently_while_load_remains_above_raw_release():
    g=TowLoadGovernor(predicted_settings())
    rows=drive(g,[5.70+.04*k for k in range(6)])
    low=rows[-1][1]['predictive_motor_scales'][0]
    # Continue unique source/receive metadata instead of restarting sequence.
    recovered=[]
    for k in range(6,31):
        c,s,p,now=stamped(5.5,k);c['q'][19]=.002
        _,d=apply(g,c,s,p,now=now);recovered.append(d)
    assert recovered[-1]['raw_motor_scales'][0]==1.
    assert low<recovered[-1]['predictive_motor_scales'][0]<=1.
    assert recovered[-1]['prediction_reason']=='below_noise_band'


def test_full_raw_threshold_overrides_predictive_smoothing_immediately():
    g=TowLoadGovernor(predicted_settings())
    drive(g,[5.70+.04*k for k in range(6)])
    c,s,p,now=stamped(8.,6);c['q'][15]=c['q'][19]=.002;c['q'][0]=.004
    q,d=apply(g,c,s,p,now=now)
    assert d['raw_motor_scales']==[0.]*6 and d['motor_scales']==[0.]*6
    assert d['proximal_common_scale']==0. and q[15]==q[19]==0. and q[0]==.004


def test_predictive_pair_projection_preserves_requested_unload_and_non_arm_axes():
    g=TowLoadGovernor(predicted_settings())
    drive(g,[5.70+.04*k for k in range(6)])
    c,s,p,now=stamped(5.9,6);c['q'][0]=.003
    old,j=wrist_motor('left',p[[20,21]])
    requested=np.linalg.solve(j,np.array([.001,-.001]))
    c['q'][20],c['q'][21]=requested
    q,d=apply(g,c,s,p,now=now)
    actual=wrist_motor('left',np.array(q)[[20,21]])[0]-old
    assert actual[0]<.001 and actual[1]<-1e-7 and q[0]==.003
    assert 0<=d['motor_scales'][1]<=d['raw_motor_scales'][1]
    signed_proxy=90.*actual
    pair=d['pairs'][0]
    assert np.all(signed_proxy<=np.array(pair['motor_bound_proxy_nm'])+2e-9)
    assert np.all(signed_proxy>=np.array(pair['motor_lower_proxy_nm'])-2e-9)


def test_unresolved_below_onset_sign_disables_only_extra_prediction():
    g=TowLoadGovernor(predicted_settings())
    rows=drive(g,[5.70+.04*k for k in range(6)])
    c,s,p,now=stamped(5.9,6);c['q'][19]=.002
    # Yaw measured position equal to reference makes alignment unresolved.
    s['load_observation']['motor_states'][19]['q']=0.
    q,d=apply(g,c,s,p,now=now)
    assert d['predictive_motor_scales'][0]<1.
    assert d['effective_motor_scales'][0]==d['raw_motor_scales'][0]==1.
    assert d['prediction_direction_enabled'][0] is False
    assert d['prediction_direction_reason'][0]=='torque_error_unresolved_below_onset'
    assert q[19]==c['q'][19]


@pytest.mark.parametrize('header',[
    {'sequence':1,'timestamp':{'sec':10**400,'nanosec':0}},
    {'sequence':1,'timestamp':{'sec':1,'nanosec':float('inf')}},
    {'sequence':float('nan'),'timestamp':{'sec':1,'nanosec':0}},
])
def test_invalid_or_nonfinite_prediction_metadata_is_json_safe_legacy_fallback(header):
    g=TowLoadGovernor(predicted_settings())
    c,s,p,now=stamped(1.,0);c['q'][19]=.002
    s['load_observation']['source_header']=header
    q,d=apply(g,c,s,p,now=now)
    assert q==c['q'] and not d.get('holding')
    assert d['raw_motor_scales']==d['effective_motor_scales']==[1.]*6
    assert d['prediction_valid'] is False and 'metadata' in d['prediction_reason']
    json.dumps(d,allow_nan=False)


@pytest.mark.parametrize('mutation,reason',[
    ('missing','missing header'),('duplicate','duplicate_snapshot'),
    ('reorder','metadata_regression'),('gap','sample_gap'),('reset','metadata_regression')])
def test_invalid_duplicate_reordered_gapped_and_time_reset_evidence(mutation,reason):
    g=TowLoadGovernor(predicted_settings())
    for k in range(3):
        c,s,p,now=stamped(5.7+.04*k,k);apply(g,c,s,p,now=now)
    c,s,p,now=stamped(5.9,3)
    if mutation=='missing': del s['load_observation']['source_header']
    elif mutation=='duplicate':
        c,s,p,now=stamped(5.78,2)
    elif mutation=='reorder': s['load_observation']['source_header']['sequence']=1
    elif mutation=='gap':
        c,s,p,now=stamped(5.9,3,source_step=.03,receive_step=.03)
    elif mutation=='reset': s['load_observation']['source_header']['timestamp']=dict(sec=1,nanosec=0)
    _,d=apply(g,c,s,p,now=now)
    assert reason in d['prediction_reason']
    assert not d['prediction_valid']
    if mutation!='duplicate': assert d['predictive_motor_scales']==[1.]*6


def test_duplicate_and_receive_burst_do_not_consume_attack_time():
    g=TowLoadGovernor(predicted_settings())
    rows=drive(g,[5.70+.04*k for k in range(4)],receive_step=.001,source_step=.01)
    scale=rows[-1][1]['predictive_motor_scales'][0]
    c,s,p,now=stamped(5.82,3,receive_step=.001,source_step=.01)
    _,duplicate=apply(g,c,s,p,now=now)
    assert duplicate['prediction_sample_count']==4
    assert duplicate['predictive_motor_scales'][0]==scale
    # Only 1 ms receive intervals were available, so catch-up source time was not used.
    assert scale>.95


def test_increasing_sequence_jumps_are_valid_sampling_continuity():
    g=TowLoadGovernor(predicted_settings());last=None
    for k,sequence in enumerate([10,14,21,40,41]):
        c,s,p,now=stamped(5.70+.04*k,k,sequence=sequence)
        _,last=apply(g,c,s,p,now=now)
    assert last['prediction_sample_count']==5
    assert last['prediction_reason']=='credible_rise'


def test_non_tow3_resets_predictor_and_existing_bad_raw_state_still_holds():
    g=TowLoadGovernor(predicted_settings());drive(g,[5.70+.04*k for k in range(5)])
    c,s,p,now=stamped(5.9,5)
    q,d=apply(g,c,s,p,now=now,context=dict(CONTEXT,source_mode='QP'))
    assert q==c['q'] and not d['active'] and len(g.prediction_history)==0
    c,s,p,now=stamped(5.9,6);s['load_observation']['motor_states'][20]['status_bits']=1
    q,d=apply(g,c,s,p,now=now)
    assert d['holding'] and q[15:29]==p[15:29].tolist()
    c,s,p,now=stamped(5.9,7);s['load_observation']['receive_monotonic_s']=now-.2
    q,d=apply(g,c,s,p,now=now)
    assert d['holding'] and 'stale LowState' in d['reason']
    c,s,p,now=stamped(6.2,8)
    s['load_observation']['motor_states'][19]['q']=0.
    q,d=apply(g,c,s,p,now=now)
    assert d['holding'] and 'sign unresolved' in d['reason']


def test_prediction_enabled_fake_backend_keeps_slots_sync_and_non_tow3_passthrough():
    from pathlib import Path
    from test_hoist_session import fixture_backend
    from test_phased_tracking import QP
    from igris_core import Robot,URDF_JOINT_NAMES
    from igris_object_qp.hoist_hold import hoist_motion
    from igris_object_qp.tow3_continuous import Tow3ContinuousHandover,send_handover_target

    backend=fixture_backend();base_snapshot=backend.snapshot
    sequence=[0]
    def snapshot():
        state=base_snapshot();sequence[0]+=1
        source=100.+sequence[0]*.01;sec=int(source)
        _,raw,_=sample(5.70+min(sequence[0],40)*.01,now=backend.clock(),previous=state['joint_q'])
        raw['load_observation']['source_header']=dict(sequence=sequence[0],timestamp=dict(
            sec=sec,nanosec=round((source-sec)*1e9)))
        state['load_observation']=raw['load_observation']
        return state
    backend.snapshot=snapshot
    profile=Path(__file__).parents[1]/'config/ig17.hoist_object_qp.toml'
    with Robot(config=profile,backend=backend,minimum_motion_duration_s=.01) as robot:
        robot.attach_low()
        with hoist_motion(robot) as motion:
            motion.set_tow_load_filter(TowLoadGovernor(predicted_settings()))
            # No TOW3 provenance: exact ordinary servo behavior and predictor reset.
            before_q=motion._current_q.copy();motion.servo({URDF_JOINT_NAMES[19]:before_q[19]+.001},
                duration=.01,interpolation='linear')
            assert motion._current_q[19]==pytest.approx(before_q[19]+.001)
            assert motion.trace[-1]['tow_load_filter']['reason']=='not_normal_tow3'
            initial=motion._current_q.copy()
            bridge=Tow3ContinuousHandover(initial,QP(),initial)
            bridge.enable();bridge.elapsed=3.;bridge.reanchor=False
            target=np.array(initial);target[19]+=.1
            before=len(backend.published);started=backend.clock();diagnostics=[]
            for k in range(20):
                q,status=bridge.step(target,fresh=True,now=k*.02)
                assert send_handover_target(motion,bridge,q,allow_waist=True,stopped=lambda:False,
                    observation_context=dict(status=status,input_fresh=True))
                np.testing.assert_array_equal(bridge.q,motion._current_q)
                assert not bridge.reanchor and bridge.mode=='TOW3'
                diagnostics.extend(t['tow_load_filter'] for t in motion.trace[-2:])
            assert len(backend.published)==before+40
            assert backend.clock()-started==pytest.approx(.4)
            assert all(d['prediction_reason']!='duplicate_snapshot' for d in diagnostics)
            assert any(min(d['effective_motor_scales'])<min(d['raw_motor_scales']) for d in diagnostics)
