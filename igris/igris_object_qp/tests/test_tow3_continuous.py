import numpy as np
import pytest
from igris_object_qp.integrated_handover import IntegratedHandover
from igris_object_qp.tow3_continuous import (Tow3ContinuousHandover, append_waist_velocity_event,
    send_handover_target)
from igris_object_qp.tow3_continuous import WaistTargetInterpolator, append_waist_alignment_event
from test_phased_tracking import QP


def test_walk_stale_start_reproduces_fault_and_shared_origin_fixes_it(tmp_path):
    from test_walk_low_authority import backend, PolicyOwnedWalkRobot
    from igris_object_qp.hoist_session import ready_tow3_trial
    b=backend()
    with PolicyOwnedWalkRobot(backend=b,walk_low_minimum_motion_duration_s=.01,
                             walk_low_max_velocity_rad_s=1.) as robot:
        robot.prepare()
        with robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch']) as motion:
            old=motion._current_q.copy();old[16]+=.02
            h=Tow3ContinuousHandover(old,QP(),old)
            with pytest.raises(ValueError,match='l_shoulder_roll trajectory exceeds 1 rad/s'):
                send_handover_target(motion,h,old,allow_waist=True,stopped=lambda:False)
            initial=motion._current_q.copy();count=len(b.published)
            ready_tow3_trial(motion,[(old[15:29],0.)],tmp_path,
                lambda:len(b.published)>=count+4,lambda *args:None,
                qp=QP(),held_q=old,skip_ready=True,continuous_tow3=True)
            np.testing.assert_array_equal(motion._current_q,initial)
            assert (tmp_path/'handover_origin.json').is_file()


@pytest.mark.parametrize('shoulder_interpolation_enabled', [True, False])
def test_walk_filter_and_core_velocity_contract(shoulder_interpolation_enabled):
    from test_walk_low_authority import backend, PolicyOwnedWalkRobot
    b=backend()
    with PolicyOwnedWalkRobot(backend=b,walk_low_minimum_motion_duration_s=.01,
                             walk_low_max_velocity_rad_s=1.) as robot:
        robot.prepare()
        with robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch']) as motion:
            h=Tow3ContinuousHandover(motion._current_q,QP(),motion._current_q);h.enable()
            raw=h.q.copy();raw[16]=.35;raw[18]=-.5;raw[19]=.5
            for k in range(230):
                q,_=h.step(raw,fresh=True,waist_axis=.5,
                    shoulder_interpolation_enabled=shoulder_interpolation_enabled)
                assert send_handover_target(motion,h,q,allow_waist=True,stopped=lambda:False)
                np.testing.assert_allclose(motion._current_q,h.q)
            assert 'linear' in {t['interpolation'] for t in motion.trace}


def make():
    h=Tow3ContinuousHandover(np.zeros(31),QP(),np.zeros(31));h.enable()
    return h


@pytest.mark.parametrize('shoulder_interpolation_enabled', [True, False])
def test_entry_target_is_copied_reached_then_live_tracking_is_bounded(shoulder_interpolation_enabled):
    held=np.zeros(31);held[17]=-.64;held[0]=-1.266
    h=Tow3ContinuousHandover(held,None,held)
    source=held.copy();source[17]=-.2;source[1:3]=[.08,-.06]
    captured=source.copy();h.enable(source)
    source[17]=.1;source[1:3]=[-.1,.1]  # Incoming input must not retarget the entry blend.
    reached=False;previous=held.copy();streamed=False
    for _ in range(350):
        q,status=h.step(source,fresh=True,shoulder_interpolation_enabled=shoulder_interpolation_enabled)
        assert q[0]==held[0]
        h.limits.validate(q)
        if h.entry_target is not None:
            assert status=='BLENDING' and h.stream_samples.shape==(2,31)
            assert held[17]-1e-9<=q[17]<=captured[17]+1e-9
            velocity=np.diff(np.vstack([previous,h.stream_samples]),axis=0)[:,15:29]/.01
            assert np.all(abs(velocity)<=h.tracker.limits.velocity.ravel()+1e-10)
            if np.max(np.abs(q[[1,2,17]]-captured[[1,2,17]]))<1e-8:
                reached=True
        else:
            assert reached and status=='TRACKING'
            assert h.stream_samples is not None
            if not streamed and shoulder_interpolation_enabled:
                velocity=np.diff(np.vstack([previous,h.stream_samples]),axis=0)[:,15:29]/.01
                assert np.max(np.abs(velocity[0]))<=h.tracker.limits.shoulder/.25*.01+1e-9
            streamed=True
        previous=q
    assert streamed
    np.testing.assert_allclose(q[[1,2,17]],source[[1,2,17]],atol=1e-8)


@pytest.mark.parametrize('interruption',['gap','invalid','pause','hold','ready','qp','projection'])
def test_entry_snapshot_never_masks_interruption_or_replays_after_recovery(interruption):
    h=make();source=np.zeros(31);source[17]=.3;h.enable(source)
    for _ in range(20):h.step(source,fresh=True)
    held=h.q.copy()
    incoming=source.copy();fresh=True
    if interruption=='gap':fresh=False
    elif interruption=='invalid':incoming[17]=np.nan
    elif interruption=='projection':h.acknowledge(held)
    else:h.action({'pause':'pause','hold':'arm_hold','ready':'ready','qp':'qp'}[interruption])
    q,status=h.step(incoming,fresh=fresh)
    assert h.entry_target is None
    if interruption in ('gap','invalid','pause','hold'):
        np.testing.assert_array_equal(q,held)
    if interruption=='invalid':assert status=='INPUT_REJECTED'
    source[17]=-.1;h.action('tow3_reconnect');h.enable(source)
    for _ in range(200):q,status=h.step(source,fresh=True)
    assert status=='TRACKING' and q[17]==pytest.approx(-.1,abs=1e-8)


@pytest.mark.parametrize('source', [[0.]*14, [float('nan')]*31, ['bad']*31])
def test_invalid_entry_snapshot_uses_existing_input_rejection(source):
    h=make();h.enable(source)
    q,status=h.step(source,fresh=True)
    assert status=='INPUT_REJECTED' and h.input_event['kind']=='rejected'
    assert h.entry_target is None
    np.testing.assert_array_equal(q,np.zeros(31))


def test_captured_goal_keeps_wrist_conditioning_and_live_waist_diagnostics():
    h=make();source=np.zeros(31);source[20:22]=h.limits.upper[5:7]+.1
    h.enable(source)
    captured=h.entry_target.copy()
    h.limits.validate(captured)
    assert not np.array_equal(captured[20:22],source[20:22])
    h.step(source,fresh=True,source_received_ns=1_000_000_000)
    source[1]=.08
    h.step(source,fresh=True,source_received_ns=1_020_000_000)
    assert h.waist_diagnostics['input_delta_rate_rad_s'][1]==pytest.approx(4.)
    assert h.waist_diagnostics['target_pose_rad'][1]==0.
    np.testing.assert_array_equal(h.entry_target,captured)


def test_shoulder_toggle_keeps_entry_blend_waist_and_other_arm_joints():
    on, off = make(), make()
    raw = np.zeros(31);raw[15]=.4;raw[22]=.4;raw[18]=-.3;raw[25]=-.3;raw[1:3]=.1
    for _ in range(100):
        q, status = on.step(raw, fresh=True)
        actual, off_status = off.step(raw, fresh=True, shoulder_interpolation_enabled=False)
        assert status == off_status == 'BLENDING'
        np.testing.assert_array_equal(actual, q)
    other = [i for i in range(31) if i not in (15,16,17,22,23,24)]
    for _ in range(30):
        on.step(raw, fresh=True)
        off.step(raw, fresh=True, shoulder_interpolation_enabled=False)
        np.testing.assert_array_equal(off.stream_samples[:,other], on.stream_samples[:,other])
    assert off.q[15] > on.q[15]
    held = off.q.copy()
    q, status = off.step(raw, fresh=False, shoulder_interpolation_enabled=False)
    assert status == 'INPUT_HOLD' and off.stream_samples is None
    np.testing.assert_array_equal(q, held)


def test_observation_preserves_commands_and_tracker_through_modes():
    from test_hoist_session import fixture_backend
    from igris_core import Robot
    from igris_object_qp.hoist_hold import hoist_motion
    from pathlib import Path
    from copy import deepcopy
    profile=Path(__file__).parents[1]/'config/ig17.hoist_object_qp.toml'
    def run(observe):
        b=fixture_backend();records=[];states=[]
        with Robot(config=profile,backend=b,minimum_motion_duration_s=.01) as robot:
            robot.attach_low()
            with hoist_motion(robot) as motion:
                if observe:motion.set_load_observer(records.append)
                h=Tow3ContinuousHandover(motion._current_q,QP(),motion._current_q);h.enable()
                raw=h.q.copy();raw[17]=.08
                for k in range(245):
                    action={112:'qp',120:'tow3',226:'arm_hold',229:'arm_hold',232:'pause',234:'enable',240:'ready'}.get(k)
                    if action:h.action(action)
                    fresh=k!=239
                    q,status=h.step(raw,fresh=fresh,now=k*.02)
                    before=(h.q.copy(),h.tracker.q.copy(),h.tracker.velocity.copy(),h.elapsed,h.reanchor)
                    assert send_handover_target(motion,h,q,allow_waist=True,stopped=lambda:False,
                        observation_context=dict(status=status,input_fresh=fresh,planning_monotonic_s=k*.02))
                    for a,c in zip(before[:3],(h.q,h.tracker.q,h.tracker.velocity)):
                        np.testing.assert_array_equal(a,c)
                    assert before[3:]==(h.elapsed,h.reanchor)
                    states.append((h.q.tolist(),h.tracker.velocity.tolist(),h.elapsed,h.reanchor,h.mode,status))
                    assert motion._load_observation_context is None
                trace=deepcopy(motion.trace)
        return b,records,states,trace
    off,_,off_states,off_trace=run(False)
    on,records,on_states,on_trace=run(True)
    assert off.published==on.published and off.events==on.events and off.now==on.now
    assert off_states==on_states and off_trace==on_trace
    assert [r['command'] for r in records]==on.published
    assert any(r['context']['normal_tow3'] for r in records)
    assert any(r['context']['source_mode']=='QP' for r in records)
    for r in records:
        if r['context']['source_mode']=='QP' or r['context']['status']!='TRACKING':
            assert not r['context']['normal_tow3']


def test_qp_path_exactly_matches_legacy_including_rejection():
    new=make();old=IntegratedHandover(np.zeros(31),QP(),np.zeros(31));old.enable()
    new.action('qp');old.action('qp')
    for k in range(160):
        if k==140:new.qp.rejected=old.qp.rejected=True
        q,status=new.step(np.zeros(31),fresh=True,now=k*.02,waist_axis=.5)
        old_q,old_status=old.step(np.zeros(31),fresh=True,now=k*.02,waist_axis=.5)
        assert new.stream_samples is None
        assert status==old_status
        np.testing.assert_array_equal(q,old_q)


def test_only_normal_tow3_streams_and_transition_matches_legacy():
    h=make();old=IntegratedHandover(np.zeros(31),QP(),np.zeros(31));old.enable()
    raw=np.zeros(31);raw[15]=.4;raw[19]=.6;raw[18]=-.6
    last_v=None;count=0
    for k in range(250):
        start=h.q.copy();q,status=h.step(raw,fresh=True)
        if h.stream_samples is None:
            old_q,_=old.step(raw,fresh=True)
            np.testing.assert_array_equal(q,old_q)
        else:
            count+=1
            v=np.diff(np.vstack([start,h.stream_samples]),axis=0)[:,15:29]/.01
            assert np.all(abs(v)<=h.tracker.limits.velocity.ravel()+1e-10)
            if last_v is None:last_v=np.zeros(14)
            a=np.diff(np.vstack([last_v,v]),axis=0)/.01
            assert np.all(abs(a)<=h.tracker.limits.velocity.ravel()/.25+1e-10)
            last_v=v[-1]
            np.testing.assert_array_equal(q,h.stream_samples[-1])
    assert count>100


@pytest.mark.parametrize('action',['pause','arm_hold','ready','qp','gap'])
def test_leaving_tow3_clears_continuous_velocity(action):
    h=make();raw=np.zeros(31);raw[15]=1.
    for k in range(120):h.step(raw,fresh=True)
    held=h.q.copy()
    if action!='gap':h.action(action)
    q,status=h.step(raw,fresh=action!='gap')
    assert h.stream_samples is None
    assert np.all(h.tracker.velocity==0)
    if action in ('pause','arm_hold','gap'):np.testing.assert_array_equal(q[15:29],held[15:29])


def test_core_routing_stops_between_samples_and_discards_projection():
    h=make()
    for k in range(101):q,_=h.step(np.zeros(31),fresh=True)
    assert h.stream_samples is not None
    class Motion:
        def __init__(self):self.calls=[];self.project=False
        def servo(self,command,**kwargs):
            self.calls.append((command,kwargs))
            return dict(boundary_projected=self.project,applied_target_q=[0.]*31)
    m=Motion()
    assert send_handover_target(m,h,q,allow_waist=True,stopped=lambda:False)
    assert [kw['duration'] for _,kw in m.calls]==[.01,.01]
    assert all(kw['interpolation']=='linear' for _,kw in m.calls)
    m=Motion()
    assert not send_handover_target(m,h,q,allow_waist=True,stopped=lambda:len(m.calls)>0)
    assert len(m.calls)==1
    m=Motion();m.project=True
    assert send_handover_target(m,h,q,allow_waist=True,stopped=lambda:False)
    assert len(m.calls)==2 and h.stream_samples is None and h.reanchor
    assert h.boundary_warning
    m=Motion()
    assert send_handover_target(m,h,h.q,allow_waist=True,stopped=lambda:False)
    assert m.calls[0][1]=={'duration':.02}  # Legacy QP/transitions unchanged.


def test_provenance_fault_and_stop_do_not_leak_context():
    h=make()
    for k in range(101):q,_=h.step(np.zeros(31),fresh=True)
    class Motion:
        _load_observer = object()
        _load_observation_context = None
        load_observation_errors = 0
        calls = 0
        def servo(self, *args, **kwargs):self.calls+=1
    m=Motion()
    assert send_handover_target(m,h,q,allow_waist=True,stopped=lambda:False,
                               observation_context=object())
    assert m.calls==2 and m.load_observation_errors==1
    assert m._load_observation_context is None
    assert not send_handover_target(m,h,q,allow_waist=True,stopped=lambda:True,
        observation_context=dict(status='TRACKING',input_fresh=True))
    assert m.calls==2 and m._load_observation_context is None


@pytest.mark.parametrize('fault', [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_provenance_context_preserves_interrupts(fault):
    h=make()
    interrupt=fault('manual interruption')
    class InterruptedContext:
        def __iter__(self):raise interrupt
    class Motion:
        _load_observer=object()
        _load_observation_context=None
        load_observation_errors=0
        def servo(self,*args,**kwargs):pytest.fail('must not publish after interruption')
    motion=Motion()
    with pytest.raises(fault) as raised:
        send_handover_target(motion,h,h.q,allow_waist=True,stopped=lambda:False,
                             observation_context=InterruptedContext())
    assert raised.value is interrupt and motion.load_observation_errors==0


def test_qp_entry_from_continuous_uses_applied_pose_and_gap_reblends():
    h=make();raw=np.zeros(31);raw[15]=.6
    for k in range(130):h.step(raw,fresh=True)
    assert h.stream_samples is not None
    held=h.q.copy()
    old=IntegratedHandover(held,QP(),np.zeros(31));old.enable();old.action('qp')
    h.action('qp')
    for k in range(20):
        q,status=h.step(raw,fresh=True)
        old_q,old_status=old.step(raw,fresh=True)
        assert h.stream_samples is None and status==old_status
        np.testing.assert_array_equal(q,old_q)
    h.action('tow3')
    for k in range(130):h.step(raw,fresh=True)
    held=h.q.copy();h.step(None,fresh=False)
    np.testing.assert_array_equal(h.q,held)
    q,_=h.step(raw,fresh=True)
    np.testing.assert_array_equal(q,held)
    assert h.stream_samples is None


def test_tow3_stream_through_real_core_fake_backend():
    from test_hoist_session import fixture_backend
    from igris_core import Robot
    from igris_object_qp.hoist_hold import hoist_motion
    from pathlib import Path
    b=fixture_backend()
    profile=Path(__file__).parents[1]/'config/ig17.hoist_object_qp.toml'
    with Robot(config=profile,backend=b,minimum_motion_duration_s=.01) as robot:
        robot.attach_low()
        with hoist_motion(robot) as motion:
            h=Tow3ContinuousHandover(motion._current_q,QP(),motion._current_q);h.enable()
            raw=h.q.copy();raw[15]=.5;raw[19]=.6
            for k in range(200):
                q,_=h.step(raw,fresh=True)
                assert send_handover_target(motion,h,q,allow_waist=True,stopped=lambda:False)
            assert any(t['interpolation']=='linear' for t in motion.trace)
            assert all(t['interpolation']=='linear' for t in motion.trace)
            np.testing.assert_allclose(motion._current_q,h.q)
            for frame in b.published:
                np.testing.assert_array_equal(frame['q'][3:15],b.published[0]['q'][3:15])


def test_tow_waist_axes_share_continuous_samples_and_core_mapping():
    h=make();raw=np.zeros(31);raw[:3]=[1.1,.08,-.06]
    for _ in range(130):q,status=h.step(raw,fresh=True,waist_axis=.5)
    assert h.stream_samples is not None
    np.testing.assert_allclose(h.stream_samples[-1,1:3],raw[1:3])
    assert q[0] < raw[0]  # Raw TOW3 yaw is ignored; joystick integrates a bounded delta.
    class Motion:
        def __init__(self):self.calls=[]
        def servo(self,command,**kwargs):self.calls.append((command,kwargs))
    motion=Motion()
    assert send_handover_target(motion,h,q,allow_waist=True,stopped=lambda:False)
    assert len(motion.calls)==2
    for command,_ in motion.calls:
        assert command['waist_yaw'] < raw[0]
        assert command['waist_roll'] == pytest.approx(raw[1])
        assert command['waist_pitch'] == pytest.approx(raw[2])


def test_waist_overrun_is_measured_bounded_and_catches_latest_target(tmp_path):
    import json
    h=make()
    raw=np.zeros(31)
    base=10_000_000_000
    for k in range(102):
        q,status=h.step(raw,fresh=True,now=k*.02,
            source_received_ns=base+k*20_000_000)
    assert status=='TRACKING'
    start=h.q.copy()
    raw[1]=.08  # 4 rad/s over the previous 20ms input interval.
    q,status=h.step(raw,fresh=True,now=2.04,
        source_received_ns=base+102*20_000_000)
    diag=h.waist_diagnostics
    assert diag['input_delta_rate_rad_s'][1]==pytest.approx(4.)
    assert diag['required_target_rate_rad_s'][1]==pytest.approx(4.)
    assert diag['over_rate_axes']==['waist_roll']
    assert diag['rate_limited_axes']==['waist_roll']
    assert diag['tracking_error_rad'][1] > 0.07  # Initial offset is ramped, not jumped.
    assert np.max(np.abs(diag['commanded_sample_rates_rad_s']))<=2.2
    assert q[1]>start[1] and q[1]<raw[1]
    assert append_waist_velocity_event(tmp_path,h,at=2.04,
        received_ns=base+102*20_000_000,status=status)
    rows=(tmp_path/'waist_velocity_events.jsonl').read_text().splitlines()
    assert len(rows)==1
    saved=json.loads(rows[0])
    assert saved['input_delta_rate_rad_s'][1]==pytest.approx(4.)
    assert saved['commanded_sample_rates_rad_s'][0][1]<=2.2

    # The latest target replaces the prior one; command speed and acceleration
    # remain bounded while changing direction, with no FIFO replay.
    previous_pose=h.stream_samples[-1,:3].copy()
    previous_rate=(h.stream_samples[-1,:3]-h.stream_samples[-2,:3])/.01
    for k in range(1,131):
        if k==20:raw[1]=.12
        if k==40:raw[1]=-.05
        q,status=h.step(raw,fresh=True,now=2.04+k*.02,
            source_received_ns=base+(102+k)*20_000_000)
        for sample_pose in h.stream_samples[:,:3]:
            rate=(sample_pose-previous_pose)/.01
            assert np.max(np.abs(rate[1:3]))<=2.2+1e-9
            assert np.max(np.abs(rate[1:3]-previous_rate[1:3])/.01) <= (
                8.8+1e-8)
            previous_pose=sample_pose.copy()
            previous_rate=rate
    assert q[1]==pytest.approx(-.05,abs=1e-8)


def test_walk_low_core_accepts_rate_limited_waist_overrun_without_fault():
    from pathlib import Path
    from test_walk_low_authority import backend, PolicyOwnedWalkRobot
    b=backend()
    with PolicyOwnedWalkRobot(backend=b,walk_low_minimum_motion_duration_s=.01,
                             walk_low_max_velocity_rad_s=1.) as robot:
        robot.prepare()
        with robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch']) as motion:
            h=Tow3ContinuousHandover(motion._current_q,QP(),motion._current_q)
            h.enable()
            raw=h.q.copy()
            raw[1]=.08
            base=20_000_000_000
            # The first TOW3 target arrives during the 2s arm blend. It must
            # be rate-conditioned too; a per-axis Core cap alone used to fault.
            q,status=h.step(raw,fresh=True,now=0.,
                source_received_ns=base)
            assert status=='BLENDING'
            assert h.waist_diagnostics['required_target_rate_rad_s'][1]==pytest.approx(4.)
            assert h.waist_diagnostics['over_rate_axes']==['waist_roll']
            assert np.max(np.abs(h.waist_diagnostics['commanded_sample_rates_rad_s']))<=2.2
            assert send_handover_target(motion,h,q,allow_waist=True,
                stopped=lambda:False)
            assert motion._current_q[1]<.08
            for k in range(1,103):
                q,status=h.step(raw,fresh=True,now=k*.02,
                    source_received_ns=base+k*20_000_000)
                assert send_handover_target(motion,h,q,allow_waist=True,
                    stopped=lambda:False)
            assert status=='TRACKING'
            assert abs(motion._current_q[1]-q[1])<1e-10
            assert motion._current_q[1]==pytest.approx(.08)
    assert b.holds==0



def test_waist_interpolator_bounds_command_speed_and_acceleration_latest_wins():
    from igris_object_qp.tow3_continuous import (
        WAIST_ACCELERATION_LIMIT_RAD_S2, WAIST_VELOCITY_LIMIT_RAD_S)
    filt=WaistTargetInterpolator([0.,0.])
    previous_velocity=np.zeros(2)
    for k in range(600):
        if k<80:target=np.array([.4,-.3])
        elif k<120:target=np.array([-.2,.25])
        else:target=np.array([.15,-.1])
        filt.step(target)
        assert np.max(np.abs(filt.velocity))<=WAIST_VELOCITY_LIMIT_RAD_S+1e-10
        assert np.max(np.abs(filt.velocity-previous_velocity)/.01) <= (
            WAIST_ACCELERATION_LIMIT_RAD_S2+1e-8)
        previous_velocity=filt.velocity.copy()
    np.testing.assert_allclose(filt.position,[.15,-.1],atol=1e-8)
    np.testing.assert_allclose(filt.velocity,[0.,0.],atol=1e-8)


def test_initial_waist_alignment_logs_command_target_and_lowstate_once(tmp_path):
    import json
    from igris_object_qp.tow3_continuous import WaistTargetInterpolator
    held=np.zeros(31);held[1:3]=[.1,-.08]
    h=Tow3ContinuousHandover(held,QP(),held);h.enable()
    source=held.copy();source[1:3]=[-.2,.15]
    q,status=h.step(source,fresh=True,source_received_ns=123_000_000)
    assert status=='BLENDING'
    assert held[1] > q[1] > source[1]
    assert held[2] < q[2] < source[2]
    assert isinstance(h._waist_interpolator,WaistTargetInterpolator)
    assert h.waist_alignment_pending['commanded_waist_roll_pitch_rad']==[.1,-.08]
    measured=np.zeros(31);measured[1:3]=[.11,-.07]
    velocity=np.zeros(31);velocity[1:3]=[.03,-.02]
    snapshot=dict(joint_q=measured.tolist(),joint_dq=velocity.tolist(),
                  ages_s=dict(lowstate=.012))
    assert append_waist_alignment_event(tmp_path,h,at=1.2,received_ns=123_000_000,
                                        snapshot=snapshot,status=status)
    rows=(tmp_path/'waist_alignment_events.jsonl').read_text().splitlines()
    assert len(rows)==1
    saved=json.loads(rows[0])
    assert saved['measured_waist_roll_pitch_rad']==[.11,-.07]
    assert saved['measured_waist_roll_pitch_velocity_rad_s']==[.03,-.02]
    np.testing.assert_allclose(saved['initial_target_minus_command_rad'],[-.3,.23])
    assert saved['lowstate_age_s']==pytest.approx(.012)
    assert h.waist_alignment_pending is None
